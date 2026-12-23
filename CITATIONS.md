# Citations and upstream projects

This repository is an **independent** implementation, released under **MIT**
(following the TinyERC/ExamReflex training repo).  It interoperates with, or was
informed by, the following public projects.  No source code, weights, data or
adapters from them are redistributed here.  Please check their licenses and
terms before using or redistributing anything derived from them.

## 1. `christopherowen/spark-ds41f` — Spark inference / deployment stack

- Repository: <https://github.com/christopherowen/spark-ds41f>
- License: **Apache-2.0**
- What it is: reproducible Docker/vLLM deployment, tuning and benchmarks for
  DeepSeek V4.1 Flash on a 4×DGX Spark cluster.
- Relationship to this project:
  - The exported adapter is intended to be loadable by a TinyERC2-style
    80-tensor LoRA slot such as the one in `spark-ds41f` (its
    `spark_ds41/model/lora.py` loader); our `trainer/export_adapter.py` was
    written/verified for that 80-tensor layout and key mapping.
  - **No training code from `spark-ds41f` is used or copied here.** It is an
    inference/deployment stack; the 4-node prefix/suffix trainer in this
    repository is original.  The private deployment/mount script from our
    experiment is not part of this repository.

## 2. `JordiPosthumus/ExamReflex` — TinyERC training recipe / reference trainer

- Repository: <https://github.com/JordiPosthumus/ExamReflex>
- License: **MIT** (Copyright (c) 2026 Jordi Posthumus) — our repository is also
  released under **MIT** to follow the training repository's license.
- TinyERC model family / author page: <https://huggingface.co/JordiHugging>
- What it is: the TinyERC1 / TinyERC2 training recipe and a single-node
  reference trainer: a **Boundary-30** single-pass **L30–37 LoRA** (17.10M
  parameters, r=32, alpha=64, five target projections, 80-tensor native
  adapter layout).
- Relationship to this project:
  - **Recipe and adapter layout reference.**  We use the same LoRA shape
    (L30–37, r=32, alpha=64, targets `wq_a` / `wkv` / `wq_b` / `wo_b` /
    `shexp_w2`) and the same 80-tensor adapter layout; `export_adapter.py`
    implements the export to that layout.
  - **The trainer in this repository is not a fork of ExamReflex.**  Its
    reference trainer is single-node `device_map="auto"` and cannot fit a 552B
    model across four separate 128 GB Sparks.  Our four-stage prefix/suffix
    pipeline (`pipeline.py`, `stage.py`, `v41_io.py`) is a separate
    implementation built for four nodes; it does not run or modify ExamReflex's
    trainer.
  - No ExamReflex code, weights, data or adapters are bundled here.

## 3. NVIDIA DGX Spark references

- DGX Spark Playbooks: <https://github.com/NVIDIA/dgx-spark-playbooks>
  (unified-memory cache-flush notes; multi-node Accelerate/FSDP examples).
- NVIDIA NeMo Automodel PR #3766:
  <https://github.com/NVIDIA-NeMo/Automodel/pull/3766>
  (integrated-memory checkpoint loading / `_rtx_spark` recipes).
- Community Spark reports listed in [`docs/REFERENCES.md`](docs/REFERENCES.md).

## 4. Model and data

- The base model (`DeepSeek-V4.1-Flash-1214-Abliterated`) is **not** included;
  obtain it from its publisher and follow its license.
- Training corpora, evaluation prompts/references, human-written excerpts,
  logs, checkpoints and adapters are **not** included.

If you believe an attribution is missing or inaccurate, please open an issue
with the relevant URL and line reference.


## 5. Issue #1 (community review, 2026-12-23)

- GitHub issue: <https://github.com/LECYWZA/spark-novel-lora/issues/1> by
  [@JordiPosthumus](https://github.com/JordiPosthumus) — detailed notes from TinyERC /
  ExamReflex runs on the L30–37 setup: gradient-checkpointing/sdpa for longer contexts,
  chat/think template alignment, on-policy DPO + KL, per-token loss normalization, and
  an explanation of temp-0 set A/B divergence. No code, weights or data from the issue
  are bundled here; the notes were used to verify and prioritize engineering changes
  (see `docs/AI_STYLE_AUDIT.md` §14).
