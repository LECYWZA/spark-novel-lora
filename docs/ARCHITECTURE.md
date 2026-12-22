# Architecture

## Design lineage

This is an independent implementation.  The Boundary-30 / L30–37 LoRA recipe
and 80-tensor adapter layout come from **JordiPosthumus/ExamReflex** (TinyERC1/
TinyERC2): <https://github.com/JordiPosthumus/ExamReflex>.  The adapter target is
the TinyERC2-style LoRA slot of **christopherowen/spark-ds41f**:
<https://github.com/christopherowen/spark-ds41f> (no training code was taken
from either project; see `CITATIONS.md`).  The four-node prefix/suffix TCP
pipeline here is original.

This project trains a small LoRA adapter on a very large MoE model
(DeepSeek-V4.1-Flash-1214-Abliterated: 40 layers, 552B total / ~8B active
parameters) using four DGX Spark nodes (128 GB unified memory each) and **no
NCCL / FSDP / tensor parallelism**.  It is a custom four-stage layer pipeline
over plain TCP.  The design is close in spirit to the public "12 Sparks as one
training fleet" experiments (120B across 2 Sparks, 550B across 8 Sparks, layer
split + TCP) but uses a prefix/suffix split so that four nodes are enough.

## 1. Why prefix / suffix?

Loading all 40 layers in BF16 would need ~1.1 TB.  Even 10 suffix layers need
~270 GB, more than one node.  We exploit the fact that LoRA only touches
layers 30-37:

- **prefix** (layers 0-29, frozen): run each sample forward once and cache the
  hidden state at the layer-29 boundary ("h30 cache").  The 30 layers are split
  over 4 groups; each group holds at most 2 layers per node (54 GB).
- **suffix** (layers 30-39 + norm/head): trained with LoRA on layers 30-37.
  Split 3+3+2+2 layers across the four nodes (81 GB on ranks 0/1, 54 GB on
  ranks 2/3 + head on rank 3).  Forward and backward are pipelined manually.

Because the suffix is only 10 layers, users can also train on a **short
sequence subset** first (see "Data distribution" below) without touching the
full corpus.

## 2. Layer layouts

Prefix groups (`prefix_groups` in config; a group is four node layer lists):

| group | node 0 | node 1 | node 2 | node 3 |
|---|---|---|---|---|
| 0 | 0,1 | 2,3 | 4,5 | 6,7 |
| 1 | 8,9 | 10,11 | 12,13 | *(empty)* |
| 2 | 14,15 | 16,17 | 18,19 | 20,21 |
| 3 | 22,23 | 24,25 | 26,27 | 28,29 |

Layers **1 and 14 are Engram (PLE) layers and must live on rank 0**: the
precomputed Engram rows are read from rank 0's cache and injected with
`Stage.set_engram_precomputed()`; worker ranks do not read the Engram cache.
Group 1 therefore has only six layers, leaving rank 3 with an empty stage
during that group (this is intentional).

Suffix layout (`suffix_layout`):

| node 0 | node 1 | node 2 | node 3 |
|---|---|---|---|
| 30,31,32 | 33,34,35 | 36,37 | 38,39 + norm + LM head |

LoRA is attached to layers 30-37, targets `{wq_a, wkv, wq_b, wo_b, shexp_w2}`
with rank 32, alpha 64 (17.1M trainable parameters).  Rank 3 has no LoRA
parameters but still writes a checkpoint with an empty `lora` dict and the
current `next_batch`, so all four ranks can be checked for step consistency.

## 3. Protocol

`pipeline.py` is a four-process program (one per node):

- Rank 0 is the coordinator and data owner.  Inputs (`.pt` batches, Engram
  cache, h30 cache, checkpoints) live on node 0 only.
- TCP ring: each rank listens on its `nodes[rank].listen` port and connects to
  `nodes[rank].peer = [next_host, next_port]`; rank 3 connects back to rank 0.
- Messages are length-prefixed pickles (`send_obj` / `recv_obj`).
- `prefix` mode: rank 0 sends `build` down the chain, then `fwd` messages and
  receives `fwd_result` from rank 3.  With `prefix_inflight > 1` rank 0 keeps
  multiple batches in flight: workers loop asynchronously (`recv -> run ->
  send -> recv`), so rows overlap across stages.  A receiver thread writes the
  h30/temporary states in FIFO order.  On the measured setup this improved
  prefix throughput from ~2.5-3.1 s/batch to **~0.6 s/batch** and kept all four
  GPUs at ~96% (vs. one GPU at a time in the serial version).
- `suffix` mode: `train_fwd` goes down the chain; rank 3 computes the loss and
  calls backward; gradients (`d_hidden`, `d_pre`) travel back up the chain; each
  rank runs its stage backward and accumulates LoRA gradients; optimizer steps
  happen after `accum` micro-batches.  The backward loss is divided by `accum`
  so the accumulated gradient is the mean microbatch gradient and the effective
  LR equals the configured LR; the logged loss is unscaled.  Rank 0 and workers synchronize optimizer
  steps implicitly by message order.  `save` uses an ack chain: rank 0 waits
  until every worker has written its local `latest.pt` before finishing.
- Resuming: prefix skips batches whose cache/temporary state already exists;
  suffix resumes at `next_batch` stored in each rank's checkpoint.  Partial
  accumulation windows are flushed before saving and at the end of training.

## 4. Data format

Each batch is a `.pt` file `000000.pt`, `000001.pt`, ... with:

```python
{
  "input_ids": LongTensor[B, T],
  "loss_mask": BoolTensor[B, T],      # loss_mask[t]=1 => token t is a target
  "attention_mask": None | LongTensor[B, T],
  "ids": ["sample-id", ...],
}
```

`B=1` in all examples.  For SFT samples, prompt tokens have mask 0 and the
assistant answer + EOS have mask 1.  For LM samples, every token after BOS is a
target.  `tools/make_batches.py` builds such batches from
`sft_train.jsonl` / `lm_train.jsonl`; see `examples/`.

Cache directories (h30 cache, Engram cache, prefix temp) and batch directories
have no configuration/data fingerprint.  **Use `CLEAN=1` (or remove the old
directories) whenever the batch set, tokenization, or layer layout changes.**

## 5. Checkpoint and adapter export

- Each rank saves `latest.pt` = `{"lora": state_dict, "optimizer": state_dict|None,
  "next_batch": int}`.  `trainer/collect_ckpts.sh` copies rank 1..3 checkpoints
  onto node 0.
- `trainer/export_adapter.py` validates all four ranks' `next_batch`, checks the
  expected layers 30-37 and shapes, and writes `adapter_model.safetensors` +
  `adapter_config.json` (80 tensors, r=32, alpha=64).  The format is the
  TinyERC2-compatible 80-tensor layout used by Spark LoRA slots; see
  `docs/LORA_FORMAT.md`.  Other loaders may need a different key mapping.
