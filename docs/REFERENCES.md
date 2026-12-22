# References

See also [`../CITATIONS.md`](../CITATIONS.md) for what was used from each project
and what was not.

## Upstream projects

- **christopherowen/spark-ds41f** (Spark Docker/vLLM inference & deployment stack):
  <https://github.com/christopherowen/spark-ds41f> — our exported adapter targets
  its TinyERC2-style 80-tensor LoRA slot; no training code from it is used.
- **JordiPosthumus/ExamReflex** (TinyERC1/TinyERC2 recipe + single-node reference
  trainer): <https://github.com/JordiPosthumus/ExamReflex> — Boundary-30,
  17.10M L30–37 LoRA, r=32/alpha=64, 80-tensor adapter layout.  Used as a recipe
  and format reference; this repo's four-node trainer is original, not a fork.
- TinyERC model family / author page: <https://huggingface.co/JordiHugging>
  (model names and availability may change; check the author's page and licenses).

- NVIDIA DGX Spark Playbooks: <https://github.com/NVIDIA/dgx-spark-playbooks>
  - Unified-memory note in the Unsloth / LLaMA-Factory / PyTorch fine-tune / NeMo playbooks:
    `sync; echo 3 > /proc/sys/vm/drop_caches`.
  - Multi-node fine-tuning with Docker Swarm + Accelerate/FSDP (Llama 3, 3B-70B).
- NVIDIA NeMo Automodel PR #3766 ("support 64 GB RTX Spark training"):
  <https://github.com/NVIDIA-NeMo/Automodel/pull/3766>
- kreuzhofer/dgx-spark-unsloth-qwen3.5-training (66% OOM / page-cache fix):
  <https://github.com/kreuzhofer/dgx-spark-unsloth-qwen3.5-training>
- NVIDIA Developer Forum:
  - "Very slow mmap on DGX Spark": <https://forums.developer.nvidia.com/t/very-slow-mmap-on-dgx-spark-that-affects-model-loading-questions-to-nvidia/349886>
  - "From_pretrained SUPER slow on DGX Spark": <https://forums.developer.nvidia.com/t/from-pretrained-super-slow-on-dgx-spark-100-cpu-my-solution/373341>
  - "FSDP Training on DGX Spark GB10 UMA...": <https://forums.developer.nvidia.com/t/fsdp-training-on-dgx-spark-gb10-uma-from-pretrained-loads-full-model-on-all-ranks-despite-device-map-meta/363945>
  - "Twelve DGX Sparks as one training fleet" (120B pair / 550B x8, layer split + TCP):
    <https://forums.developer.nvidia.com/t/twelve-dgx-sparks-as-one-training-fleet-nemotron-3-super-120b-lora-split-across-two-sparks-at-54k-tokens-and-550b-1-1t-models-on-one-spark/391202>
- natolambert/dgx-spark-setup: <https://github.com/natolambert/dgx-spark-setup>
- PromtEngineer/smoldataenvs-grpo-spark: <https://github.com/PromtEngineer/smoldataenvs-grpo-spark>
- ArgentAIOS/dgx-spark-cluster: <https://github.com/ArgentAIOS/dgx-spark-cluster>
- DeepSeek-V4.1-Flash model family (architecture reference): <https://huggingface.co/deepseek-ai>

No model weights, tokenizers, training corpora, evaluation prompts or human
references are redistributed in this repository.
