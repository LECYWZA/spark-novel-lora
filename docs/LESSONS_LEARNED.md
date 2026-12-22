# Lessons learned (and external evidence)

This project was built empirically on four DGX Sparks.  These notes are meant
to save the next person time; they are not a substitute for reading the code.

## 1. Pipeline design

- **Layer-split + plain TCP works.**  A four-stage ring over TCP moved hidden
  states and gradients fast enough; no NCCL, no FSDP, no tensor parallelism.
  Related public work: the NVIDIA forum thread "Twelve DGX Sparks as one
  training fleet" (120B LoRA across two Sparks, 550B LoRA training across
  eight Sparks, layer split, plain TCP/gloo, explicit per-Spark memory cap).
- **One row in flight leaves most GPUs idle.**  Serial `rank0 -> rank1 ->
  rank2 -> rank3` meant only one stage computed at a time (~25% per-GPU
  average; `nvidia-smi` showed a traveling wave of 1-3 busy GPUs).  Sending
  several rows before waiting (`prefix_inflight=4`, receiver thread) filled the
  pipeline: **~0.6 s/batch vs ~2.5-3.1 s/batch**, all four GPUs ~96%.
- **Empty stages happen.**  Engram layers must stay on rank 0, so prefix group
  1 has only six layers and rank 3 gets an empty stage.  That is expected, not
  a hung node.
- **Backpressure and memory matter more than raw FLOPs.**  `pread` avoided the
  mmap H2D stall but the page cache still ate into the 128 GB pool; per-layer
  `posix_fadvise(DONTNEED)` + `drop_caches` between phases + a memguard were
  what made suffix runs reliable.

## 2. Data distribution is part of the training recipe

Our first adapter ("short512") used the 512 shortest batches:

- distribution: `continue 284 / write_next 1 / lm 227` (44% LM);
- training: 64 steps, 45 min, loss 2.97 -> 2.81, all finite;
- evaluation (16 dev + 9 holdout; stock vs LoRA; 30-char overlap 0%):

| metric | human refs | stock | short512 |
|---|---:|---:|---:|
| mean sentence length | 29.83 | 13.74 | **22.82** |
| sentences >40 chars | 27.13% | 1.34% | **17.06%** |
| sentences <10 chars | 19.76% | 40.76% | **30.35%** |
| mean paragraph length | 37.46 | 23.32 | **29.41** |
| short paragraphs | 48.46% | 70.99% | 65.19% |
| "hai" per 10k | 39.79 | 49.46 | **34.80** |
| "mei" per 10k | 40.05 | 72.35 | **33.79** |
| "no+action" per 10k | 6.07 | 20.96 | **1.69** |
| dialogue ratio | 33.28% | 35.94% | **25.47%** |

The sentence/paragraph metrics moved strongly toward human style, and overlap
with the training corpus was 0%.  But two of 16 dev prompts failed
(`custom_01` produced 11 characters then EOS; `next_01` drifted), and the
dialogue ratio dropped.  Cause: shortest-first selection nearly removed
`write_next` (1 sample) and doubled the LM share (44% vs 21% in the full
corpus).  LM text is pure prose, so the dialogue ratio fell.

**Follow-up:** keep the first 512 (and its caches/checkpoint), then add 988
batches: `continue 500 + write_next 390 + lm 98` -> totals
`784 / 391 / 325` (~52/26/22%), max length 2201.  This is the balanced
"short1500" run.  The lesson generalizes: **stratify by SFT subtype and SFT/LM
ratio before choosing short sequences.**

## 3. Evaluation should be blind and multi-faceted

- Automatic style metrics (sentence/paragraph length, dialogue ratio, banned
  phrase counts, 30-char overlap) catch direction and regressions but not
  coherence.  A small manual read found the early-EOS and drift cases.
- A blind A/B evaluation by a strong external model (stock vs LoRA, labels
  hidden, same prompt) adds a "human feel" signal; include human references as
  a calibration where possible.
- 0% 30-char overlap with the training corpus is a useful anti-memorization
  check, not a quality metric.

## 4. External references that shaped the work

- **JordiPosthumus/ExamReflex** — TinyERC1/TinyERC2 recipe and 80-tensor adapter
  layout reference: <https://github.com/JordiPosthumus/ExamReflex> (this repo's
  trainer is not a fork; see `CITATIONS.md`).
- **christopherowen/spark-ds41f** — Spark deployment stack whose TinyERC2-style
  LoRA slot is the export target: <https://github.com/christopherowen/spark-ds41f>.
- NVIDIA **DGX Spark Playbooks** (UMA note: flush the page cache with
  `sync; echo 3 > /proc/sys/vm/drop_caches`; multi-node Accelerate/FSDP recipes
  for <=70B models; 4-bit recommendations for >8B).
- NVIDIA **NeMo Automodel PR #3766**: integrated-memory checkpoint loading
  fixes (prefault only for integrated GPUs; stage one DCP mmap slice at a time).
- **kreuzhofer/dgx-spark-unsloth-qwen3.5-training**: 67 GB model OOM at 66% due
  to mmap page cache + CUDA tensors in the same UMA pool; fix = eager load +
  `posix_fadvise(POSIX_FADV_DONTNEED)` per shard.
- NVIDIA forum: **"Very slow mmap on DGX Spark"** (no-mmap / fastsafetensors /
  `read_ahead_kb`), **"From_pretrained SUPER slow on DGX Spark"**, and the
  **"Twelve DGX Sparks as one training fleet"** thread.
- **natolambert/dgx-spark-setup** (swap off, cgroup, OOM watchdog; protect SSH)
  and **PromtEngineer/smoldataenvs-grpo-spark** (stop at <5 GB available,
  `cache_evict.py`).
- **ArgentAIOS/dgx-spark-cluster**: GB10 has no GDR; default NCCL configs can
  hang.  Our TCP ring avoids that failure mode.
- The forum FSDP report on 3x Spark (35B model): `from_pretrained` still loaded
  the full model on every rank and OOM'd in backward.  That is why this project
  uses an explicit layer pipeline rather than FSDP.

## 5. LoRA effective strength, gradient accumulation, and blind review

Aggregate style metrics can look excellent while free-running output is broken.
Our first `short512` adapter moved sentence/paragraph metrics toward human
references (table above), yet a blind review of stock vs short512 by Gemini
ranked stock first in all three prompts and found severe degeneration in the
LoRA outputs: Unicode garbage (`¼¾¼¾≡`), leaked code tokens (`pthread`), broken
grammar, and placeholder names ("主角") instead of character names.

The adapter weights explained the failure: comparing `lora_b` Frobenius norms
against the TinyERC2 adapter, short512's B norms were **~7–10x larger**
(e.g. `wq_b` 1.13 vs 0.11, `wo_b` 0.48 vs 0.08), so its effective update
(`B_norm * alpha / rank`) was far stronger than the reference adapter.

Two fixes were applied:

1. **Use a smaller LoRA scale at export for this run.** Re-exporting the same
   short512 weights with `lora_alpha = 8` (`lora_scale = 0.25` instead of 2.0)
   restored coherent prose on a 4-prompt test (`cont_00`, `cont_04`,
   `next_01`, `custom_01`); `custom_01`, which previously emitted 11 characters
   and stopped, produced 827 characters of coherent opening prose. `--alpha`
   is now an `export_adapter.py` flag.  A corrected training run should aim for
   the reference B-norm range and keep alpha=64.
2. **Correct gradient accumulation.** `pipeline.py` summed microbatch gradients
   over `accum` without dividing the loss; the backward loss is now
   `loss / accum` (the logged loss stays unscaled).  This matters for gradient
   clipping and keeps the effective LR equal to the configured LR.  The
   short512/short1500 adapters in this experiment were trained before the fix
   (or with the old accumulation during the resumed steps), which is why they
   are exported with alpha=8; the code in this repo is fixed for future runs.

Lesson: always run free-generation checks (and a blind LLM/human review) and
compare adapter weight norms against a known-good reference; do not trust
aggregate style metrics alone.  A failure can be a scale bug, not a data
problem.

## 6. What we would try next

1. Finish the balanced 1500-batch run and compare blind evaluations
   (stock vs short512 vs short1500) + human calibration.
2. If `write_next` still lags, add longer `write_next` samples in a second
   stage (max T 2200 was chosen for memory safety; a 3-layer suffix at T≈2900
   was at the OOM edge).
3. A second epoch on the balanced set (more optimizer steps) before adding more
   data.
4. For much larger datasets, implement multi-row **suffix** pipelining (forward
   rows in flight + grouped backward) and/or shorter max length; prefix already
   pipelines well.

## 7. short1500 result: readable, mixed, and still not "Gemini style"

The balanced 1500-batch run (continue 784 / write_next 391 / lm 325) was resumed
from next_batch=800 and finished at 1500 with the same accumulation semantics;
the adapter was exported with `alpha=8` to compensate for its ~8–10x larger
`lora_b` norms.

Results (16 dev + 9 holdout held-out books + 5 fully original prompts; 30-char
overlap 0% for both dev and holdout):

- **Readable:** 16/16, 9/9 and 5/5 finished normally; zero garbage tokens, zero
  empty outputs, zero "主角" placeholders.  The short512 corruption is gone.
- **Metrics:** dialogue ratio rose (dev 35.9% → 40.7%), `hai` fell toward human
  (dev 49.5 → 41.9; holdout 48.8 → 31.6), but sentence length stayed close to
  stock (dev 13.7 → 14.1 vs human 29.8), and `没+动作` / `美` were still above
  the human range.  Style metrics alone would have called short1500 a wash.
- **Blind review (Gemini, labels hidden, 6-dim rubric):**
  - vs short512: short1500 won every group; short512 was repeatedly called
    corrupted.
  - vs stock on 7 dev prompts: short1500 won 3 (custom_01 末世, custom_02 都市
    高武, cont_06 全职高手), lost 4 (诡秘/牧神记/女房客/下一章诡秘).
  - vs stock on 3 fully original prompts: short1500 won 1 (convenience store),
    lost 2 (repair shop had a context/action gap; old house had a spatial jump).
  - holdout with human references: human ranked #1 in **4/4**; short1500 was
    above stock in 3/4.  So there is a real human-proximity signal, but human
    text is still clearly ahead.
  - Overall short1500 vs stock: 7:7.  It is a coherent baseline, not yet a
    reliable win over stock.

Why: the training data was pure human webnovels (and holdout human excerpts are
actual book text), so the adapter learned an "average webnovel voice" — shorter
sentences, dense dialogue, still some stock phrases — rather than Gemini's
restraint.  The prompts carried a generic style instruction, not explicit
per-scene style conditions.  Gemini's advice (see `GEMINI_TRAINING_ADVICE.md`)
matches the diagnosis: 70% Gemini-rewritten human scenes + 30% human originals,
SFT-only, 50/30/20 task mix, minimal/varied system prompts, explicit style
conditions, alpha/r = 1 or 0.5, LR 5e-5–1e-4, 1–1.5 epochs, a 6-dim blind rubric,
and a small 200–300-sample trial first.

A 7,500-token suffix is not feasible with the current 3-layer stage (T≈2,900
already OOMs; practical limit ≤~2,200, and short1500's max is 2,201).  Getting to
7,500 would require chunked suffix state passing or a different layer split.
