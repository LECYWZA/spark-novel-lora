# Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| A layer load hangs in `w.to(device)`; one CPU core 100%, GPU 0%, no I/O | pageable H2D from mmap-backed safetensors (driver spin) | ensure `V41_SAFE_OPEN_BACKEND=pread`; `V41_READ_CLONE=1` as fallback; avoid mmap |
| Kernel OOM kills a worker during suffix | 3-layer stage (~81 GB) + page cache + long-sequence activations | flush caches before suffix; lower max T; keep `memguard`; resume from ckpt |
| `RuntimeError: CUDA out of memory` at suffix start | rank 0/1 stage + activations too big | use shorter sequences or fewer layers per stage; flush caches; check `MemAvailable` on all nodes |
| Prefix takes hours | serial one-row pipeline (one GPU at a time) | set `prefix_inflight: 4` (or `V41_PREFIX_INFLIGHT=4`); watch `pipelined prefix inflight=4` in rank0 log |
| Worker exits 137 / `connection closed` | launch timeout (`MAXSECS`), memguard abort, or OOM | check `*_launch.log`, `*_memguard.log`, `dmesg -T \| grep -i oom`; resume |
| `[watchdog] no progress...` | a rank stalled (driver hang, peer dead) | check logs and GPU state; retry; ensure `V41_SAFE_OPEN_BACKEND=pread` |
| Prefix timeout at ~3600 s | `PREFIX_MAXSECS` too small for the batch count | use 10800 s for ~1000+ batches; prefix resumes from cache |
| `FileNotFoundError: .../batches/000000.pt` | absolute symlinks inside a container that mounts the data at a different path | use relative symlinks or copy the files |
| Cache from an old layout is reused and outputs are wrong | cache/tmp/Engram directories have no config fingerprint | remove cache/tmp/Engram (and ckpt if data changed) before starting |
| Export fails: missing rank3 / next_batch mismatch | worker checkpoint not collected, or one rank died early | run `collect_ckpts.sh`; inspect per-rank logs; export now requires all four ranks |
| Loss looks fine but opening/next-chapter prompts collapse | training subset dominated by `continue`/LM and had almost no `write_next` | keep the SFT subtype ratio; include `write_next` samples |
| Free generation has garbled Unicode/code tokens, generic "主角", or broken grammar while loss/metrics look fine | LoRA effective scale too strong (B norms much larger than the reference adapter); or gradient accumulation not normalized | compare `lora_b` norms with a known-good adapter; lower `--alpha` at export (e.g. 8) or lower LR; divide microbatch loss by `accum`; run blind free-generation review |
| GPU utilization is low / only one GPU works | serial pipeline; one row in flight | enable `prefix_inflight`; check `nvidia-smi` on all nodes; group 1 has an empty rank 3 stage by design |
| `ValueError` about served model name | deploying the adapter into a vLLM stack with profile validation | append the adapter name after stock names; mount adapter dir at `/lora`; `VLLM_DS41_LORA_DIR=/lora`; keep the checkout clean (these are deployment-specific rules; see your serving stack docs) |

## Debugging commands

```bash
# live view
tail -f logs/<tag>_rank0.log
for h in node1 node2 node3 node4; do ssh root@$h "nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv,noheader"; done
# memory / OOM
for h in node1 node2 node3 node4; do ssh root@$h "free -g; dmesg -T | grep -i -E 'oom|killed process' | tail -3"; done
# checkpoints on all nodes
for h in node1 node2 node3 node4; do ssh root@$h "ls -l <ckpt_dir>/rank*/latest.pt"; done
```

## What not to do

- Do not run `pkill` broad patterns on a shared Spark: training containers and
  an inference service may use the same image.
- Do not force the host CUDA driver library into a container that ships a
  compat `libcuda`; on our image that produced SIGBUS.
- Do not flush the page cache mid-step (it stalls the whole node); do it
  between phases.
- Do not commit real corpus, evaluation references, checkpoints, adapters or
  keys to a public repository.
