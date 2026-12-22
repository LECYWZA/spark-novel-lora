# Memory tuning on DGX Spark (unified memory)

The GB10 in a DGX Spark shares one 128 GB LPDDR5x pool between CPU and GPU.
`nvidia-smi` under-reports pressure; use `free -g` / `/proc/meminfo`
`MemAvailable` for planning.  We hit most of the known UMA failure modes; this
page records what actually helped.

## 1. `mmap` -> pageable H2D can stall in the driver

Symptom: a layer load sticks inside `w = w.to(device)`; one CPU core stays at
100%, the GPU sits at 0% / ~12 W, there is no disk I/O, no OOM and no Xid.
`perf`/`py-spy` shows `cuMemcpyHtoDAsync_v2` spinning inside `libcuda` (on our
stack the container's `ldconfig` picked a compat `libcuda.so.620.70.06` while
the host driver was 580.178.04).  It is intermittent and happens with
`torch.cuda` allocator settings both on and off.  The source tensors were
file-backed `Private_Clean` pages from `safetensors` `mmap`.

What did **not** fix it: `expandable_segments` on/off, closing shard handles,
`drop_caches` before the run, stronger memlock limits, pinning, profiling the
GPU.  Forcing the host 580 driver library caused SIGBUS on our image.

**Fix: read shards with `pread` instead of mmap.**

- `V41_SAFE_OPEN_BACKEND=pread` (default in `launch.sh`) makes
  `safetensors.safe_open(..., backend="pread")` read into anonymous memory.
- `V41_READ_CLONE=1` is a fallback: clone the mmap-backed tensor before
  `.to(device)`.  It solves the H2D stall for layer tensors but does not stop
  the page cache from growing.
- Tested: 36 layers with `pread` across 4 runs, zero stalls; 24 layers with
  `clone`, zero stalls; the mmap control still stalled (~2/3 runs).

## 2. Page cache is part of the 128 GB budget

`pread` avoids mmap stalls but still fills the kernel page cache (~7 GB per
layer on this model).  With a 3-layer suffix stage (~81 GB of BF16 weights),
the cache plus activations can exceed the pool.  We saw:

- one suffix attempt OOM-killed the rank-1 Python process while rank 0 had
  only 0.58 GB free;
- a 64-batch run with long sequences (T≈2940) OOM-killed a worker even after
  `drop_caches`, because 3 layers + eager-attention activations were too much.

What helps:

1. **Per-layer `posix_fadvise(DONTNEED)`**: after each layer is loaded,
   `v41_io.drop_shard_cache()` closes the shard handles and asks the kernel to
   drop that shard's pages.  This is the same fix as the community
   `dgx-spark-unsloth` 66%-OOM report.
2. **Flush the cache between phases**, not mid-step:
   `sync; echo 3 > /proc/sys/vm/drop_caches` on every node before prefix and
   before suffix (`trainer/drop_caches_all.sh`).  NVIDIA's DGX Spark playbooks
   explicitly recommend this for UMA memory pressure.
3. **Keep sequence lengths moderate for the suffix.**  Attention activations
   grow faster than linearly with T.  T≈1420-2200 trained safely with 3-layer
   stages; T≈2940 was at the edge and occasionally OOM-killed a worker.

## 3. Active guards

- `launch.sh` runs a `memguard` on all nodes: if `MemAvailable` drops below
  `MEMGUARD_MB` (default 1500 MB), it kills the tagged containers and lets the
  caller retry from checkpoints.  This is better than a kernel OOM kill that
  can also take other processes down.
- `watchdog.py` (`V41_WATCHDOG_SECS=300`): if a rank makes no progress for
  300 s, it prints `[watchdog] no progress...` and exits with code 42.
- `launch.sh` names containers `v41-<tag>-r<rank>` and cleans only that tag.
  Never use a broad `pkill` or "all containers of the image" while another
  service is running.
- Run one heavy job per node at a time.  If you also serve the base model on
  the same Sparks, stop it for the training window and flush caches.

## 4. Data and sequence-length choices matter

Our first "short512" experiment took the 512 shortest batches.  It trained
fine (loss 2.97 -> 2.81, 45 min for 64 steps) but was skewed:
`continue 284 / write_next 1 / lm 227` (44% LM).  Two of 16 eval prompts
failed (an 11-character early EOS on an opening prompt; a next-chapter prompt
drifted).  Keep the SFT subtypes and the LM/SFT ratio close to the full
corpus.  The follow-up 1500-batch balanced subset used
`continue 784 / write_next 391 / lm 325` (roughly 52/26/22%, max length 2201).

Sequence length also controls memory and throughput: at T≈1420 a 512-sample
suffix took ~45 min (64 steps, ~5 s/sample); T≈2200 is manageable with 3-layer
stages, ~2900 is risky.

## 5. Loading speed

The initial loader dequantized 384 experts one by one (~5,400 small kernels):
~69 s per layer, one CPU core at 99%, GPU idle.  Batching the expert
dequantization with `V41_EXPERT_CHUNK=16` brought it to **~6.4 s/layer** (9.5x)
and a 2-layer stage build to ~13 s.  Pre-warming the page cache did not help
and was disabled by default.  `read_ahead_kb=8192` and `fastsafetensors` are
worth trying on other setups, but `pread` + chunked dequant was enough here.

## 6. Observed numbers (4x DGX Spark, 128 GB each)

| item | value |
|---|---|
| model | DeepSeek-V4.1-Flash-1214-Abliterated (40 layers, 552B MoE) |
| prefix stage | 2 layers/node = ~54 GB |
| suffix stage | 3/3/2/2 layers = ~81 GB on ranks 0/1 |
| per-layer load | ~6.4 s (pread, chunk=16) |
| prefetch/in-flight prefix | 4 rows -> ~0.6 s/batch; all 4 GPUs ~96% |
| serial prefix | ~2.5-3.1 s/batch; one GPU at a time |
| 512-sample suffix | 45 min, 64 steps, ~5 s/sample at T≈1420 |
| peak before guards | OOM at 3-layer suffix + T≈2940 |
