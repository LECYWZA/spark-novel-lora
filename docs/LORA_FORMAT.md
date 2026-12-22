# LoRA adapter format (80-tensor TinyERC2-compatible layout)

`trainer/export_adapter.py` writes an adapter that can be loaded by the
a Spark LoRA slot (e.g. spark-ds41f) with an 80-tensor loader.  It is a plain `adapter_model.safetensors` with
no PEFT-specific wrapper; the loader expects 80 tensors:

- 8 layers (30..37) x 5 target modules x 2 tensors (`lora_A`, `lora_B`) = 80.
- Module targets: `wq_a`, `wkv`, `wq_b`, `wo_b`, `shexp_w2`.
- Rank 32, alpha 64 (scale = alpha / rank = 2.0), BF16 tensors.  `--alpha`
  overrides the exported alpha/scale; our first experiment adapters were
  exported with alpha=8 (scale 0.25) because their `lora_b` norms were ~8x the
  TinyERC2 reference; see `LESSONS_LEARNED.md`.
- Key pattern: see `TARGET_KEYS` in `trainer/export_adapter.py`; each key looks
  like `<layer>.<module>.lora_A.weight` / `.lora_B.weight` in the native
  checkpoint layout.  The exporter maps the internal module path names
  (`model.layers.N.self_attn.wq_a`, etc.) to the native loader keys.
- `adapter_config.json` includes `r`, `rank`, `lora_alpha`, `lora_scale`,
  `hidden_size`, `adapter_layers`, `target_modules`, `adapter_sha256` and a
  `source_export` string.

Upstream format references: **JordiPosthumus/ExamReflex**
(<https://github.com/JordiPosthumus/ExamReflex>, TinyERC1/TinyERC2 80-tensor
adapter layout) and **christopherowen/spark-ds41f**
(<https://github.com/christopherowen/spark-ds41f>, Spark LoRA loader which reads
this layout).  This exporter is an independent implementation for the Spark
format; no upstream code is bundled.  See `CITATIONS.md`.

The exporter enforces:

1. `rank0..3/latest.pt` all exist (rank 3 has an empty `lora` dict but carries
   `next_batch`), and all `next_batch` values are equal;
2. all layers 30..37 are present exactly once;
3. every weight has the expected shape for hidden size 5120 and rank 32;
4. `adapter_config.json`'s `adapter_sha256` matches the safetensors file.

Other vLLM/Peft-based loaders will need a different key mapping.  The
checkpoint layout itself (per-rank `{"lora", "optimizer", "next_batch"}`) is
independent of the exporter and is documented in `docs/ARCHITECTURE.md`.
