# spark-novel-lora

**4×DGX Spark layer-pipelined LoRA training for DeepSeek-V4.1-Flash-1214 (web-novel prose style).**

Repository: <https://github.com/LECYWZA/spark-novel-lora> · License: **MIT** (same as TinyERC / ExamReflex) · English | [中文](#中文)

---

## English

### What this is

A reference training stack that fits a **LoRA adapter for DeepSeek-V4.1-Flash-1214-Abliterated**
(40-layer 552B MoE, ~8B active) on **four NVIDIA DGX Spark nodes (GB10, 128 GB unified
memory each)** with no tensor parallelism, no FSDP and no NCCL.

It trains only layers 30–37 (`wq_a`, `wkv`, `wq_b`, `wo_b`, `shexp_w2`; r=32, alpha=64,
17.1M parameters) and uses a **prefix/suffix split**:

- layers 0–29 run once as a *prefix* to cache the hidden state at the layer-29 boundary;
- layers 30–39 run during *suffix* training (manual pipeline forward/backward over TCP).

The repo contains the trainer, the UMA-memory fixes that made it stable on Spark, the
adapter exporter, evaluation utilities, and the lessons from our first runs.

### Status

- ✅ Smoke run passed on 4×DGX Spark (prefix cache written; suffix loss finite; 4 rank
  checkpoints; adapter exported).
- ✅ First adapter (`short512`, 512 batches, 64 steps) trained and evaluated.  Its
  aggregate style metrics looked good, but free generation was corrupted by an
  over-strong adapter (`alpha=64`; `lora_b` norms were ~8–10x the TinyERC2 reference);
  a blind review by Gemini caught garbage tokens, an 11-character early EOS and
  "主角" placeholders.  It is kept as a negative baseline only.
- ✅ **Balanced `short1500`** trained (1,500 batches; suffix next_batch=1500) and exported
  with **`alpha=8`** (`scale 0.25`): 80 tensors, 17.10M params, 68.4 MB.  After the
  alpha fix, 16/16 dev + 9/9 holdout + 5/5 original-prompt outputs finished normally
  with **no garbage tokens, no empty outputs, no placeholder names**; 30-character
  overlap with the training corpus is **0%** (16/16 and 9/9).
- 📊 **Blind evaluation** (`docs/BLIND_EVAL.md`): short1500 beats the broken short512
  everywhere; vs. stock it is 3:4 on 7 dev prompts and 1:2 on 3 fully original prompts
  (7:7 across all direct comparisons); in 4 holdout groups with human references,
  **human was ranked #1 in 4/4** and short1500 was above stock in 3/4.  So this is a
  coherent baseline and a positive signal, but **not yet a clear win over stock and
  not yet Gemini's restrained style**.
- 📌 **What is still missing** (and why): pure human webnovel data plus one generic
  prompt trained an "average webnovel voice", not controllable Gemini-like prose.
  Gemini's own training advice — 70% Gemini-rewritten human scenes + 30% human
  originals, SFT-only, 50/30/20 task mix, minimal/varied system prompts, explicit
  style conditions, alpha/r = 1 or 0.5, LR 5e-5–1e-4, 1–1.5 epochs — is recorded in
  `docs/GEMINI_TRAINING_ADVICE.md`; a v2 dataset (200–300 samples first) is the next
  step.
- ❌ Full-corpus training is not practical on four Sparks: ~70 h+ for 7,527 batches.
  A **7,500-token suffix is not feasible** with the current 3-layer stage: T≈2,900
  already OOM-killed workers after cache flushes; the practical limit is ≤~2,200
  tokens (short1500's max is 2,201).  A 7,500-token run would need chunked suffix
  state passing / a different layer split, not just more cache flushing.

- 🌙 **Overnight multi-version comparison**: 7 versions (skill-only stock,
  v2g/v2h × alpha 8/12/18) × 5 prompts at temperature 0.  Skill-only already
  writes inner thought; v2h-a12/a18 add emotion and cut Q&A; v2g-a18 collapsed
  into repetition.  Also found temp0 is **not bit-deterministic** through
  OpenCode+skill (identical request bodies → two outputs); detailed metrics and
  caveats in `docs/TEMP0_AND_VERSIONS.md`.
- 🔬 **Dialogue/description AI-tics audit**: measured two full human novels
  (756 + 413 chapters) per chapter, then compared model versions on an 8-chapter
  serial.  Model v2h-a12 was 5/5 in the human extreme tail (ledger dialogue:
  6.5-char turns, 76% ≤8 chars, 18% questions; action strings: 27 `没+action`
  / 10k, 67 `V了V` / 10k).  A new prompt fixes quantities; human-only **v2j**
  training fixes habits (v2j-a18: 没+action 22→4.9, turns 7.7→11.8, questions
  19.6→31.1, adjacent short turns 12.3→5.7).  `V了V` and turn length remain
  open; banning `V了V` outright only shifts the tic.  A follow-up round showed
  data filtering alone did not move `V了V` (54/10k); a prompt with positive
  dialogue/description examples and no short reply words did: v2k-a18 + v6.5/6.6
  gives 14–18-char turns, 32–34% questions, 0.9–2.9 adjacent short turns and
  25–38 `V了V`, at the cost of 38–47% dialogue share.  Protocol, thresholds and
  per-chapter tables in `docs/AI_STYLE_AUDIT.md`.  A second reading round found
  a different tell: tactile/grime-word density (quoted draft 85/1k narration vs
  human 2), weather openings (5–6/8 vs human ~15%) and non-causal description;
  a causal-chain prompt cut grime to 8.7 (old street) / 6.1 (city story) but
  shortened dialogue turns.  A follow-up ending audit found human chapters end
  on action (68–72%) or dialogue (24–27%) and only 3.8–4.6% end with a summary;
  model drafts in the city story ended 3/3 with a summary/reflection.  A v7.4
  ending rule brought that to 0/3 and 0/8 while keeping grime at 5.0 (city) and
  9.4 (old street), but long-turn dialogue remains open.  Details in
  `docs/AI_STYLE_AUDIT.md` §§6–7.  A further plain-speech audit: a quoted opening
  packed 3 dramatic verbs in 24 chars (human 1.4–1.6/1k) and the old-street
  chapter used "一下" at 6.6/1k (human 0.7–1.5); audit fields `yixia_per_1k` and
  `dramatic_per_1k` were added and the v7.6 prompt asks for plain actions
  (rain is rain; no 砸得…直响), "一下" ≤2–3 per chapter, and weather openings in
  plain words; see `docs/AI_STYLE_AUDIT.md` §8.  A new adapter (v2m: 50 human rows
  + 7 narration-voice rows, trained with causal/ending prompt) plus v7.6 brought
  "一下" to 0.5–0.6/1k (human 0.7–1.5) and dramatic verbs to 0.3–0.8/1k (human
  1.4–1.6), with zero summary endings; the remaining gap is dialogue turn count
  (32–45/chapter vs human 15–18/1k) and 45–53% dialogue share; see §9.
- 🎭 **Style anchors**: "【风格】修仙" alone did not produce cultivation prose; adding 2–4 hard anchors (灵气/宗门/储物袋/灵邮驿) did.  See `docs/STYLE_ANCHORS.md` for per-genre anchors and the prompt template.
- 🔍 **v2e/v3 checks**: 0% 30-char overlap against the corpus; same-prompt style
  probe shows 日常/恋爱/悬疑 switch but **修仙 needs explicit genre anchors**
  (bare "【风格】修仙" stayed a plain taxi story; anchors brought in 灵邮驿/储物袋/修剑).
- 📝 **Dialogue-heavy failure (v2e/v3)**: a human draft read showed LoRA+skill
  sweet scenes at 63% dialogue (44.5% bakery) — "all talk, dry, stiff".  Root
  cause: our own "go straight into lines / dialogue paragraphs" prompt and
  training prompt.  Rebuilt **v2e** (69 rows; narration-first prompts, low-dialogue
  originals) and a balanced prompt (narration 60–70%, dialogue 30–40%).  Dialogue
  fell to 21–32% across the four prompts (emotion 55%→31.6%); details/role fixes
  are in `docs/BLIND_EVAL.md`.  Human read remains the judge for balance.
- 🧰 **Generation path**: prose is generated by the **OpenCode CLI writer**
  (`opencode run`, agent `writer-read`) calling Spark directly, not by DSH.
  With skills (`novel-gemini-style` + `novel-web-fiction-craft` / 17-book corpus /
  Tomato author-course notes) vs bare: **skill took 1st in 3/3 blind prompts**,
  bare 0/3; LoRA+skill won 2/3, LoRA-bare was last twice.  See `docs/BLIND_EVAL.md`.
- 🧪 **v2b corpus-highlight experiment**: 58 SFT samples built from 17-book + kbiquge
  high-emotion/payoff nodes (19 human anchors + 13 Gemini rewrites + 26 Gemini
  originals for missing genres), trained 3 epochs (21 steps, alpha=12).  On 5
  sweet/payoff/emotion prompts, Gemini ranked **v2b first in 3/5** (both payoff
  prompts + emotion), short1500 first in 2/5 (both sweet), stock first in 0/5.
  Sweetness still lags; next step is more sweet nodes/rewrites and optional DPO.
  Details: `docs/BLIND_EVAL.md`.

See `docs/LESSONS_LEARNED.md`, `docs/BLIND_EVAL.md`, and `docs/GEMINI_TRAINING_ADVICE.md`
for numbers and caveats.

### Hardware and software requirements

| item | tested / recommended |
|---|---|
| compute | 4× NVIDIA DGX Spark (GB10, 128 GB unified memory per node), or 4 equivalent nodes with ≥128 GB UMA each |
| network | direct-attach or switch fabric between the four nodes; plain TCP is used (no RDMA/NCCL required). Our measured ring throughput was ≈5 GB/s |
| CPU/RAM | 20-core Grace CPU per node; the GPU and CPU share the 128 GB pool |
| disk | ~1 TB free for prefix caches + Engram cache for a 1,500-batch run; model weights separately |
| OS | DGX OS / Linux, aarch64, CUDA 13.x |
| Python / PyTorch | Python 3.14.10; `torch 2.16.0.dev20261116+cu135` |
| Transformers | `transformers 5.28.0` containing `transformers.models.deepseek_v41` (PR #50919 lineage). A build **without** `deepseek_v41` cannot run this code. |
| safetensors | `safetensors 0.8.0` (the `pread` backend is required) |
| model | `DeepSeek-V4.1-Flash-1214-Abliterated` checkpoint — **not included**; obtain it under its own license |
| container image | any CUDA 13 / PyTorch image with the above packages; examples assume an image tag `your-training-image:latest` and a container path `/work` for this repo and `/models` for weights |

The code assumes four nodes with the same model files, the same Python stack and
passwordless SSH from node 0 to nodes 1–3.

### Origin

This project began with a concrete frustration: **DeepSeek-V4.1-Flash-1214's Chinese
webnovel prose felt strongly AI-flavored and template-like**; I preferred **Gemini's**
writing style and wanted to move the local model toward it.  I saw
[christopherowen/spark-ds41f](https://github.com/christopherowen/spark-ds41f)
(four Sparks + an external LoRA slot), followed the TinyERC adapter to the LoRA
author's training repository
[JordiPosthumus/ExamReflex](https://github.com/JordiPosthumus/ExamReflex), and
decided to try training a LoRA of my own on the same four Sparks.  With AI
assistance I built this repository and its four-node pipeline.

**Honest status:** this is early-stage work with no substantial breakthrough yet.
I only have four DGX Sparks and no larger cluster; after training, mounting the
adapter through owen's stack did change the generated text, but the quality is
**not yet satisfactory**.  The first `short512` adapter moved several style
metrics toward human references (with clear failure cases); a balanced
1500-batch follow-up is next.  If you need to train your own DeepSeek 1214 LoRA
on DGX Sparks, I hope this repository can help.  All training ran on the four
Sparks; an online AI-agent API was used only as the operator (SSH, experiments,
code) — no cloud GPUs were used for training.  Full story:
[`docs/ORIGIN.md`](docs/ORIGIN.md).

### Repository layout

```
trainer/
  pipeline.py           four-process prefix/suffix pipeline (TCP ring, in-flight prefix)
  stage.py              meta-device model build, layer materialization, LoRA, manual backward
  v41_io.py             safetensors shard reader (pread), FP8/FP4 dequant, weight mapping
  precompute_engram.py  Engram (PLE) row precomputation for layers 1 and 14
  export_adapter.py     80-tensor TinyERC2-compatible adapter exporter
  watchdog.py           no-progress watchdog
  launch.sh             starts ranks 1-3 over SSH and rank 0 locally; memguard; cleanup
  drop_caches_all.sh    page-cache flush helper (UMA)
  collect_ckpts.sh      collect rank 1-3 checkpoints onto node 0
  mock_stage.py         CPU mock Stage used by tests/run_mock.sh
  configs/              example smoke / pilot configs (10.0.0.1-4 placeholders)
tests/
  run_mock.sh           CPU 4-process protocol test (prefix -> suffix -> resume)
  test_real_layer.py    load one real decoder layer from a local checkpoint
tools/
  make_batches.py       tokenize SFT/LM JSONL into .pt batches
eval/
  style_metrics.py      Chinese web-novel style metrics
  eval_compare.py       compare tags against human references
  eval_overlap.py       30-character overlap / anti-memorization check
  gen_outputs.py        OpenAI-compatible generation helper
docs/                   architecture, memory tuning, adapter format, troubleshooting, lessons, references
examples/               data schemas, synthetic samples and a walkthrough
```

### Quick start

**Where things run:** steps 1–4 and 6–7 run **inside the training container** (this
repository mounted at `/work`, model directory at `/models`).  Step 5 (`launch.sh`,
`drop_caches_all.sh`) runs on the **node 0 host**, because it starts Docker containers:
`WORKDIR` and `MODEL_HOST_DIR` are host paths there, while the config path passed to
`launch.sh` is a path *inside* the container (`/work/trainer/configs/...`).

**1. Clone and install**

```bash
git clone https://github.com/LECYWZA/spark-novel-lora.git   # on node 0 host
cd spark-novel-lora
# inside your CUDA 13 / aarch64 container (repo mounted at /work):
pip install -r requirements.txt          # torch/transformers/safetensors, see requirements.txt
```

**2. Prepare data**

Provide `data/train/sft_train.jsonl` and `data/train/lm_train.jsonl` (schemas in
`examples/README.md`). Then:

```bash
python3 tools/make_batches.py --train-dir /work/data/train --out-dir /work/data/pilot \
        --n-sft 1200 --n-lm 300 --max-len 3584
```

This writes `/work/data/pilot/batches/000000.pt ...` (format in `docs/ARCHITECTURE.md`).

**3. Engram token map and rows (optional but required for this model's layers 1/14)**

```bash
python3 - <<'PY'
import torch
from transformers import AutoTokenizer
from transformers.models.deepseek_v41.modeling_deepseek_v41 import build_ngram_token_map
tok = AutoTokenizer.from_pretrained("/models/DeepSeek-V4.1-Flash-1214-Abliterated")
torch.save(build_ngram_token_map(tok), "/work/token_map.pt")
PY

python3 trainer/precompute_engram.py --config /work/trainer/configs/example_pilot.json --max-batches 1500
```

`precompute_engram.py` loads the 98 GB Engram tables for layers 1 and 14 **one at a
time**; node 0 therefore needs ~100 GB free RAM during this step. Do it before launching
the training window.

**4. Edit a config**

Start from `trainer/configs/example_pilot.json`. Required edits:

- `nodes`: bind addresses and peer addresses/ports of your four nodes (the ring is
  `0 -> 1 -> 2 -> 3 -> 0`; rank 0 also listens on the port rank 3 connects back to);
- `batch_dir`, `prefix_tmp_dir`, `h30_cache_dir`, `engram_cache_dir`, `ckpt_dir`
  (these paths are **inside the container**, under `/work/...`);
- `model_dir` (`/models/...` inside the container);
- `max_batches` (e.g. 16 for smoke, 1500 for a pilot);
- optional `prefix_inflight` (default 1 = serial; 4 recommended — see below).

**5. Train**

Run from the **node 0 host** (outside the container). `NODES` lists the four hosts,
node 0 first; `launch.sh` starts ranks 1–3 over SSH and rank 0 locally, each in a
container. `WORKDIR` is the host path of this repo (mounted at `/work`), and
`MODEL_HOST_DIR` is the host path of the model directory (mounted at `/models`). The
config argument is the **container** path `/work/trainer/configs/...`.

```bash
# on node 0 host; adjust NODES / WORKDIR / MODEL_HOST_DIR to your host paths
export NODES="node1 node2 node3 node4"
export WORKDIR=/path/to/spark-novel-lora
export MODEL_HOST_DIR=/path/to/models

# smoke (16 batches) - must be run twice: prefix then suffix
bash trainer/launch.sh prefix /work/trainer/configs/example_smoke.json smoke_prefix
bash trainer/launch.sh suffix /work/trainer/configs/example_smoke.json smoke_suffix

# pilot (1500 batches)
bash trainer/drop_caches_all.sh
MAXSECS=10800 bash trainer/launch.sh prefix /work/trainer/configs/example_pilot.json pilot_prefix
bash trainer/drop_caches_all.sh
MAXSECS=14400 bash trainer/launch.sh suffix /work/trainer/configs/example_pilot.json pilot_suffix
```

- Logs: `$WORKDIR/logs/<tag>_rank{0..3}.log` on node 0.
- Both phases **resume automatically**: prefix skips batches whose h30 cache exists;
  suffix starts at the `next_batch` stored in the checkpoints.
- `launch.sh` cleans only containers named `v41-<tag>-r*`. Do not run broad `pkill`
  or "remove all containers of the image" if the same image runs an inference service.
- `PREFIX_MAXSECS` must be large enough (use 10800 s for ~1000+ batches; an earlier
  3600 s timeout killed a healthy 512-batch prefix run at ~95%).
- `prefix_inflight: 4` is the big prefix speedup; if anything looks wrong, set it back
  to 1 and rerun (cached batches are skipped).

**6. Export the adapter**

```bash
# on node 0 host: collect rank 1-3 checkpoints (host path = $WORKDIR/ckpt/pilot)
bash trainer/collect_ckpts.sh "$WORKDIR/ckpt/pilot"
# inside the container: validate and export
python3 trainer/export_adapter.py --ckpt-dir /work/ckpt/pilot --out-dir /work/adapter-pilot
```

The exporter checks all four ranks and writes `adapter_model.safetensors` +
`adapter_config.json` (80 tensors, 17.1M parameters). See `docs/LORA_FORMAT.md`.

**7. Evaluate (optional)**

`eval/gen_outputs.py` calls any OpenAI-compatible chat endpoint; `eval/eval_compare.py`
compares a stock tag and a LoRA tag against human references; `eval/eval_overlap.py`
checks 30-character overlap with the training text.

```bash
OPENAI_BASE=http://127.0.0.1:8888 OPENAI_API_KEY=... \
  python3 eval/gen_outputs.py --model your-lora-served-name --tag lora_chat --mode chat --prompts prompts.jsonl
python3 eval/eval_compare.py --prompts prompts.jsonl --tags stock_chat,lora_chat --refs refs.jsonl --out report.json
python3 eval/eval_overlap.py --corpus train_text.txt --outputs out/lora_chat.jsonl --field content
```

### Operating rules on Spark (short version)

1. **Use `pread`**, not mmap: `V41_SAFE_OPEN_BACKEND=pread` is already the default in
   `launch.sh`. It avoids a driver stall where `w.to(device)` spins forever on
   mmap-backed pages.
2. **Flush the page cache between phases** (`trainer/drop_caches_all.sh`) and keep the
   per-layer `posix_fadvise(DONTNEED)` enabled. The page cache counts against the same
   128 GB pool as GPU tensors.
3. **Keep the suffix sequence length moderate** (≤ ~2,200 tokens for a 3-layer stage).
   T≈2,900 OOM-killed workers even after cache flushes.
4. **Run the memguard** (built into `launch.sh`, default 1500 MB). It stops the run
   before the kernel OOM killer does.
5. **One heavy job per node.** Stop inference services for the training window.
6. **Cache directories have no fingerprint.** Delete cache / tmp / Engram / ckpt when
   the batches, tokenization or layer layout change.

### Known limitations

- Model-specific: layer indices (Engram 1/14, LoRA 30–37, suffix 30–39), hidden size
  5120, 40 layers and the 80-tensor adapter layout are baked into the configs/exporter.
- Only the last 10 layers are trained; this is a style adapter, not a general
  fine-tune.
- The suffix is serial (one sample in flight). Prefix supports in-flight rows; suffix
  pipelining is future work.
- The pipeline does not support arbitrary `B>1` batches or dynamic padding; all
  examples use `B=1`.
- Training/eval data, model weights, tokenizers and the real experiments' prompts,
  references, logs and adapters are **not** included.
- Evaluation metrics are proxies; human or blind LLM review is still needed.

### Upstream projects and relationship

This repository is independent, not a fork.  Two public projects are directly
relevant; full details and URLs are in [`CITATIONS.md`](CITATIONS.md) and
[`docs/REFERENCES.md`](docs/REFERENCES.md).

- **[christopherowen/spark-ds41f](https://github.com/christopherowen/spark-ds41f)** —
  **Apache-2.0** Spark Docker/vLLM inference and deployment stack.  We target its
  TinyERC2-style 80-tensor LoRA slot format (verified against its
  `spark_ds41/model/lora.py` loader).  **No training code from it is used or
  copied**; our 4-node prefix/suffix trainer is original.
- **[JordiPosthumus/ExamReflex](https://github.com/JordiPosthumus/ExamReflex)** —
  **MIT-licensed** TinyERC1/TinyERC2 training recipe and single-node reference trainer
  (Boundary-30, 17.10M L30–37 LoRA, r=32, alpha=64, 80-tensor adapter layout).
  We follow its recipe and adapter layout, but **do not fork or run its
  trainer**: the reference trainer is single-node `device_map="auto"` and does
  not fit a 552B model across four separate Sparks; the pipeline here is a
  separate four-node implementation.  No ExamReflex code, weights or adapters
  are bundled.

### Not included / license

Code and documentation: **MIT** (see `LICENSE`), following the license of the
TinyERC/ExamReflex training repository (<https://github.com/JordiPosthumus/ExamReflex>,
MIT).  The Spark deployment stack `christopherowen/spark-ds41f` is Apache-2.0; we only
interoperate with its loader/format and do not copy its code.  Model weights,
tokenizers, training corpora and evaluation references are not included and remain
under their own licenses.
Use only data you have the right to use. The adapter format is compatible with
TinyERC2-style 80-tensor loaders; check the license of any base model or adapter you
distribute.

### Credits

The prefix/suffix recipe and adapter layout follow the TinyERC / ExamReflex work
(<https://github.com/JordiPosthumus/ExamReflex>); the 80-tensor adapter target is
the Spark LoRA slot of 
[christopherowen/spark-ds41f](https://github.com/christopherowen/spark-ds41f). The
UMA memory fixes and in-flight pipeline were informed by NVIDIA's DGX Spark
playbooks and public Spark field reports. Full links: `docs/REFERENCES.md` and
`CITATIONS.md`.

---

## 中文

### 这是什么

这是一个在 **4 台 NVIDIA DGX Spark（GB10，每台 128 GB 统一内存）** 上训练
**DeepSeek-V4.1-Flash-1214-Abliterated**（40 层、552B MoE、约 8B 激活）**网文文风 LoRA**
的参考训练栈。它**不用**张量并行、FSDP 或 NCCL，而是自写的四段层切分流水线：

- **prefix**：把 0–29 层跑一遍，只缓存第 29 层输出（h30 cache）；
- **suffix**：训练 30–39 层 + LM head，只对 30–37 层挂 LoRA（`wq_a`/`wkv`/`wq_b`/`wo_b`/`shexp_w2`；r=32、alpha=64，17.1M 参数），手工做流水线前向与反向。

仓库包含训练器、让 4 台 Spark 稳定跑通的 UMA 内存处理、adapter 导出、评测工具，以及第一轮实验的经验总结。

### 当前状态

- ✅ smoke 已通过：prefix 写出 cache，suffix loss 正常，4 个 rank 都有 ckpt，adapter 可导出。
- ✅ 第一版 `short512`（512 批、64 步）已训练并评测。它的自动文风指标看起来变好，但 `alpha=64` 使 LoRA 过强（`lora_b` 范数 ≈ TinyERC2 的 8–10 倍），自由生成出现乱码、11 字提前 EOS、“主角”占位；Gemini 盲评抓到了。现在只作为反例保留。
- ✅ **balanced `short1500`** 已训练（1,500 批；suffix next_batch=1500）并按 **`alpha=8`**（scale 0.25）导出：80 tensor、17.10M 参数、68.4MB。修 alpha 后，16/16 常规 + 9/9 留白 + 5/5 原创题面全部正常结束，**无乱码、无空输出、无“主角”占位**；与训练语料 30 字窗口查重 **0%**。
- 📊 **盲评**（`docs/BLIND_EVAL.md`）：short1500 全面优于崩坏的 short512；对 stock 在 7 条 dev 上 3:4、3 条原创题面 1:2（14 组直接对比 7:7）；4 组留白（含真人参考）里 **真人 4/4 第 1**，short1500 有 3/4 高于 stock。**是可读的 baseline、有正向信号，但还没稳定赢过 stock，也还不是 Gemini 那种克制文风。**
- 📌 **还缺什么**：纯真人网文 + 单一通用 prompt 学到的是“平均网文腔”，不是可控的 Gemini 风格。Gemini 给的建议（70% Gemini 改写真人片段 + 30% 真人精品、SFT-only、50/30/20 任务配比、极简多样 system、显式风格条件、alpha/r=1 或 0.5、LR 5e-5–1e-4、1–1.5 epoch）记录在 `docs/GEMINI_TRAINING_ADVICE.md`；下一步先做 200–300 条 v2 数据。
- ❌ 全量 7,527 批在 4 台上要 ~70 小时以上，不推荐；**7,500 token 的 suffix 当前不可行**：T≈2,900 即使刷缓存也会 OOM，实用上限 ≤约 2,200（short1500 的 max=2,201）。要上 7500 需改成分段 suffix 状态传递/不同层切分，不是光刷缓存能解决。

- 🧪 **v2b 语料高光实验**：从 17 本 + kbiquge 的甜/爽点节点做 58 条 SFT（19 真人高光 + 13 Gemini 改写 + 26 缺失类型 Gemini 原创），训 3 epoch（21 步，alpha=12）。在 5 个甜/爽/情感题上，Gemini 盲评 **v2b 3/5 第 1**（2 个爽点 + 情感），short1500 2/5 第 1（2 个甜题），stock 0/5 第 1。**爽点/情感明显起效，甜点仍不够**；下一步扩甜点 + 可选 DPO。详见 `docs/BLIND_EVAL.md`。
详细数字与复盘见 `docs/LESSONS_LEARNED.md`、`docs/BLIND_EVAL.md`、`docs/GEMINI_TRAINING_ADVICE.md`。

### 机器环境要求

| 项 | 实测 / 推荐 |
|---|---|
| 算力 | 4 台 DGX Spark（GB10，每台 128 GB 统一内存），或 4 台 ≥128 GB UMA 的同类节点 |
| 网络 | 四台之间直连或交换机；只用普通 TCP（不要求 RDMA/NCCL）；实测环网约 5 GB/s |
| CPU/内存 | 每台 20 核 Grace；CPU 与 GPU 共享 128 GB |
| 磁盘 | 1,500 批训练约需 ~1 TB 空闲（prefix 缓存 + Engram 缓存）；模型权重另算 |
| 系统 | DGX OS / Linux，aarch64，CUDA 13.x |
| Python / PyTorch | Python 3.14.10；`torch 2.16.0.dev20261116+cu135` |
| Transformers | 必须包含 `transformers.models.deepseek_v41`（实测 5.28.0，PR #50919 线）；没有该实现的版本跑不了 |
| safetensors | 0.8.0（需要 `pread` 后端） |
| 模型 | `DeepSeek-V4.1-Flash-1214-Abliterated`，**仓库不含权重**，请按模型自身许可获取 |
| 镜像 | 任意 CUDA 13 / PyTorch 镜像；示例假设镜像名 `your-training-image:latest`，容器内本仓库在 `/work`、权重在 `/models` |

默认四台模型文件、Python 环境一致，且 node 0 能免密 SSH 到 node 1–3。

### 项目由来

这个项目源于一个很具体的困扰：**DeepSeek-V4.1-Flash-1214 写中文网文时 AI 味很重、
生成常常是模板式的**；我比较喜欢 **Gemini** 的文风，想把本地模型往那个方向拉。
我看到了 [christopherowen/spark-ds41f](https://github.com/christopherowen/spark-ds41f)
（四台 Spark + 外挂 LoRA 槽），顺着 TinyERC adapter 找到了 LoRA 作者的训练仓库
[JordiPosthumus/ExamReflex](https://github.com/JordiPosthumus/ExamReflex)，就想试试
用自己这四台 Spark 训一个 LoRA；于是借助 AI 搭了这个仓库和四节点流水线。

**实话实说：目前还是早期尝试，还没有取得实质性的突破。** 我只有四台 DGX Spark，
没有更多机器；训练完后用 owen 的仓库挂载我训的 LoRA，生成确实有变化，但**还没有
达到我满意的效果**。第一轮 `short512` 在若干文风指标上朝真人参考靠近了（也有明显
失败样例）；接下来做配比更均衡的 1500 批。如果有人需要用 DGX Spark 训练自己的
DeepSeek 1214 LoRA，希望这个仓库能帮到你。所有模型训练都在四台 DGX Spark 上完成；在线
AI Agent 的 API 只是当“操作员”（SSH、跑实验、协助写代码），训练没有用云端 GPU。
完整由来见 [`docs/ORIGIN.md`](docs/ORIGIN.md)。

### 目录

```
trainer/     四进程训练器、Stage/LoRA、pread 权重加载、Engram 预计算、导出、watchdog、启动脚本、示例配置
tests/       CPU mock 协议测试（prefix→suffix→resume）与单层真实权重测试
tools/       make_batches.py（SFT/LM JSONL → .pt batch）
eval/        网文文风指标、stock vs LoRA 对比、30 字查重、生成脚本
docs/        架构、内存调优、adapter 格式、排障、经验、参考资料
examples/    数据格式、合成样例与使用流程
```

### 快速使用

**执行位置**：第 1–4 步和第 6–7 步在**训练容器内**执行（本仓库挂到 `/work`、模型挂到 `/models`）；第 5 步（`launch.sh`、`drop_caches_all.sh`）在 **node 0 宿主机**执行（因为要起 Docker 容器），此时 `WORKDIR`/`MODEL_HOST_DIR` 是宿主机路径，而传给 `launch.sh` 的配置路径是容器内路径 `/work/...`。

**1. 克隆与安装**

```bash
git clone https://github.com/LECYWZA/spark-novel-lora.git   # 在 node 0 宿主机
git -C spark-novel-lora status
# 在 CUDA 13 / aarch64 训练容器内（仓库挂到 /work）：
pip install -r requirements.txt   # 先装好对应 CUDA 13.5 的 torch，再装 transformers/safetensors
```

**2. 准备数据**

准备 `data/train/sft_train.jsonl` 和 `data/train/lm_train.jsonl`（字段见 `examples/README.md`）：

```bash
python3 tools/make_batches.py --train-dir /work/data/train --out-dir /work/data/pilot \
        --n-sft 1200 --n-lm 300 --max-len 3584
```

输出 `/work/data/pilot/batches/000000.pt ...`，格式见 `docs/ARCHITECTURE.md`。

**3. Engram token map 与预计算（本模型的 1/14 层需要）**

```bash
python3 - <<'PY'
import torch
from transformers import AutoTokenizer
from transformers.models.deepseek_v41.modeling_deepseek_v41 import build_ngram_token_map
tok = AutoTokenizer.from_pretrained("/models/DeepSeek-V4.1-Flash-1214-Abliterated")
torch.save(build_ngram_token_map(tok), "/work/token_map.pt")
PY

python3 trainer/precompute_engram.py --config /work/trainer/configs/example_pilot.json --max-batches 1500
```

预计算会逐层把 98 GB 的 Engram 表读入内存，node 0 需要约 100 GB 空闲 RAM；请在训练窗口前完成。

**4. 修改配置**

从 `trainer/configs/example_pilot.json` 改起：

- `nodes`：四台机器的 bind / peer 地址和端口（环是 `0→1→2→3→0`）；
- `batch_dir`、`prefix_tmp_dir`、`h30_cache_dir`、`engram_cache_dir`、`ckpt_dir`：容器内路径（`/work/...`）；
- `model_dir`：容器内模型路径；
- `max_batches`（smoke 用 16，pilot 用 1500）；
- `prefix_inflight`：默认 1（串行）；推荐 4（多行在途，见下）。

**5. 训练**

在 **node 0 宿主机**运行（容器外）。`NODES` 按“node 0 在前”列四台主机；`launch.sh` 会通过 SSH 在其他三台起容器，本机起 rank 0。`WORKDIR` 是本仓库在宿主机上的路径（挂到容器 `/work`），`MODEL_HOST_DIR` 是模型目录的宿主机路径（挂到 `/models`）；配置参数用**容器内**路径 `/work/trainer/configs/...`。

```bash
# 在 node 0 宿主机；把 NODES / WORKDIR / MODEL_HOST_DIR 换成你的宿主机路径
export NODES="node1 node2 node3 node4"
export WORKDIR=/path/to/spark-novel-lora
export MODEL_HOST_DIR=/path/to/models

# smoke（16 批）：先 prefix，再 suffix
bash trainer/launch.sh prefix /work/trainer/configs/example_smoke.json smoke_prefix
bash trainer/launch.sh suffix /work/trainer/configs/example_smoke.json smoke_suffix

# pilot（1500 批）
bash trainer/drop_caches_all.sh
MAXSECS=10800 bash trainer/launch.sh prefix /work/trainer/configs/example_pilot.json pilot_prefix
bash trainer/drop_caches_all.sh
MAXSECS=14400 bash trainer/launch.sh suffix /work/trainer/configs/example_pilot.json pilot_suffix
```

- 日志：node 0 上的 `$WORKDIR/logs/<tag>_rank{0..3}.log`。
- 两个阶段都会**自动断点续跑**：prefix 跳过已有 h30 cache 的批；suffix 从 ckpt 的 `next_batch` 继续。
- `launch.sh` 只清理自己 tag 的容器 `v41-<tag>-r*`；不要用宽泛的 `pkill` 或“清掉镜像的所有容器”，同镜像可能还在跑推理服务。
- `PREFIX_MAXSECS` 要足够大：1,000+ 批建议 10800 秒（曾因 3600 秒在 512 批跑到 95% 时被杀）。
- `prefix_inflight: 4` 是 prefix 的主要提速项；出问题就改回 1 重跑（已缓存的批会跳过）。

**6. 导出 adapter**

```bash
# on node 0 host: collect rank 1-3 checkpoints (host path = $WORKDIR/ckpt/pilot)
bash trainer/collect_ckpts.sh "$WORKDIR/ckpt/pilot"
# inside the container: validate and export
python3 trainer/export_adapter.py --ckpt-dir /work/ckpt/pilot --out-dir /work/adapter-pilot
```

导出器会校验 4 个 rank、层 30–37、next_batch 和权重形状，写出 `adapter_model.safetensors` + `adapter_config.json`（80 tensor、17.1M 参数，格式见 `docs/LORA_FORMAT.md`）。

**7. 评测（可选）**

```bash
OPENAI_BASE=http://127.0.0.1:8888 OPENAI_API_KEY=... \
  python3 eval/gen_outputs.py --model your-lora-served-name --tag lora_chat --mode chat --prompts prompts.jsonl
python3 eval/eval_compare.py --prompts prompts.jsonl --tags stock_chat,lora_chat --refs refs.jsonl --out report.json
python3 eval/eval_overlap.py --corpus train_text.txt --outputs out/lora_chat.jsonl --field content
```

### Spark 上的操作要点（简版）

1. **用 `pread` 不用 mmap**：`launch.sh` 默认 `V41_SAFE_OPEN_BACKEND=pread`，避免 `w.to(device)` 在 mmap 页上卡死在驱动里。
2. **阶段之间刷 page cache**（`trainer/drop_caches_all.sh`），并保留每层 `posix_fadvise(DONTNEED)`；页缓存和 GPU tensor 抢的是同一块 128 GB。
3. **suffix 序列别太长**（3 层 stage 建议 ≤约 2,200 token）；T≈2,900 即使刷过缓存也会 OOM。
4. **保留 memguard**（`launch.sh` 内置，默认 1500 MB）：在 kernel OOM 杀进程前主动中止。
5. **一台只跑一个重任务**；训练窗口里停掉推理服务。
6. **cache/tmp/Engram/ckpt 没有指纹**；换 batch、换 tokenization、换层布局时务必删除重建。

### 已知限制

- 模型相关常量写死：Engram 层 1/14、LoRA 30–37、suffix 30–39、hidden 5120、40 层、80 tensor 导出格式。
- 只训练最后 10 层中的 LoRA，是文风适配器，不是通用微调。
- suffix 仍是串行（一次一条样本）；prefix 已支持多行在途，suffix 在途是后续工作。
- 不支持任意 `B>1` 或动态 padding；示例都是 `B=1`。
- **不包含**训练/评测数据、模型权重、tokenizer、真实实验的 prompts/refs/日志/adapter。
- 自动指标只是代理，仍需要人工或盲评 LLM 判断文风好坏。

### 上游项目与关系说明

本项目是独立实现，不是任何项目的 fork。直接相关的两个公开仓库如下（完整地址与说明见 [`CITATIONS.md`](CITATIONS.md) 和 [`docs/REFERENCES.md`](docs/REFERENCES.md)）：

- **[christopherowen/spark-ds41f](https://github.com/christopherowen/spark-ds41f)**（**Apache-2.0**）：Spark 上的 Docker/vLLM 推理与部署栈。我们让导出的 adapter 兼容它 TinyERC2 风格的 80-tensor LoRA 槽格式（按其 `spark_ds41/model/lora.py` 加载器核对过键名/形状）。**没有使用或复制它的训练代码**（它本身是推理/部署栈）；本仓库的四节点 prefix/suffix 训练器是原创的。
- **[JordiPosthumus/ExamReflex](https://github.com/JordiPosthumus/ExamReflex)**（**MIT**）：TinyERC1/TinyERC2 的训练配方与单机参考训练器（Boundary-30、L30–37 17.10M LoRA、r=32、alpha=64、80-tensor adapter 布局）。我们沿用其配方与 adapter 布局，但**没有 fork 或运行它的训练器**：它的参考训练器是单机 `device_map="auto"`，装不下 4 台独立 Spark 上的 552B 模型；这里的流水线是另写的四节点实现。仓库不包含 ExamReflex 的代码、权重或 adapter。

### 不包含与许可

代码与文档：**MIT**（见 `LICENSE`），跟随 TinyERC/ExamReflex 训练仓库的许可（<https://github.com/JordiPosthumus/ExamReflex>，MIT）。`christopherowen/spark-ds41f` 部署栈是 Apache-2.0；我们只与它的加载器/格式互操作，没有复制其代码。模型权重、tokenizer、训练语料与评测参考不在仓库内，仍遵循各自许可。adapter 格式兼容 TinyERC2 风格的 80-tensor 加载器；分发前请确认基座模型与 adapter 的许可。

### 致谢

prefix/suffix 配方与 adapter 布局参考 TinyERC / ExamReflex（<https://github.com/JordiPosthumus/ExamReflex>）；80-tensor adapter 的目标格式是 [christopherowen/spark-ds41f](https://github.com/christopherowen/spark-ds41f) 的 Spark LoRA 槽。UMA 内存处理和 in-flight 流水线参考 NVIDIA DGX Spark playbooks 与公开的 Spark 实践经验，完整链接见 `docs/REFERENCES.md` 与 `CITATIONS.md`。
