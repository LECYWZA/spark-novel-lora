#!/usr/bin/env python3
"""Precompute Engram PLE input rows for all training batches (phase 0 of a Spark window).

Why: the FP8 Engram tables (layers 1 and 14, ~98 GB each) are random-accessed by
row id.  Measured cold NVMe random read: ~101 us/row -> 60k lookups = 6 s per
sample per layer.  This phase loads one table into RAM (the node has 125 GB and
the serving stack is stopped) and computes the rows for every batch, writing bf16 tensors
that the prefix pass feeds straight into the PLE layers.

Design note (2026-12-22 incident fix): the first version forked workers *after*
the parent had imported torch and run torch ops (hasher init); children then
deadlocked on their first torch op (classic fork+OpenMP deadlock).  Now the
parent imports ONLY numpy: it loads the table into RAM, forks workers, and each
child imports torch/transformers itself after the fork.  Workers also have a
join timeout so a stuck child can never hang the phase.

Output: <out>/layer{li}/{idx:06d}.pt  ([1,T,24,256] bf16, one per batch)
Usage:  python3 trainer/precompute_engram.py --config /work/trainer/configs/example_pilot.json
        [--layers 1,14] [--max-batches N] [--workers 8] [--out /work/data/engram_cache]
"""
import argparse
import gc
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np


def read_header(path):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(n).decode("utf-8"))
    return hdr, 8 + n


def load_table_ram(model_dir, weight_map, li):
    """Read the whole FP8 engram table (+ scale) of layer li into RAM (numpy only)."""
    out = {}
    for suffix, name in (("weight", f"layers.{li}.engram.embed.weight"),
                         ("scale", f"layers.{li}.engram.embed.scale")):
        fn = weight_map[name]
        path = os.path.join(model_dir, fn)
        hdr, data_start = read_header(path)
        meta = hdr[name]
        shape = meta["shape"]
        start, end = meta["data_offsets"]
        nbytes = end - start
        t0 = time.time()
        arr = np.empty(shape, dtype=np.uint8)
        mv = memoryview(arr).cast("B")
        pos = 0
        with open(path, "rb") as f:
            f.seek(data_start + start)
            while pos < nbytes:
                n = f.readinto(mv[pos:pos + (64 << 20)])
                if not n:
                    raise IOError(f"short read in {path}")
                pos += n
        del mv
        out[suffix] = arr
        print(f"  loaded {name} into RAM: {tuple(shape)} {nbytes/1e9:.1f} GB in {time.time()-t0:.0f}s", flush=True)
    return out


def _worker(wid, indices, batch_dir, out_dir, model_dir, tok_map_path, li, layer_timeout=0):
    """Runs in a forked child.  Imports torch/transformers HERE (after fork) so the
    parent never has an OpenMP/ATen thread pool to deadlock the child on."""
    torch = None
    try:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch as _torch
        torch = _torch
        torch.set_num_threads(2)
        from transformers import AutoConfig
        from transformers.masking_utils import create_compression_mask
        from transformers.models.deepseek_v41.modeling_deepseek_v41 import DeepseekV41NGramHasher

        tcfg = AutoConfig.from_pretrained(model_dir).text_config
        tcfg._attn_implementation = "eager"
        hasher = DeepseekV41NGramHasher(tcfg)
        tm = torch.load(tok_map_path, map_location="cpu")
        hasher._buffers["token_map"] = tm
        hasher.eval()
        ple_idx = tcfg.ple_layer_ids.index(li + 1)

        w_arr, s_arr = _TABLES["weight"], _TABLES["scale"]
        os.makedirs(out_dir, exist_ok=True)
        done = 0
        t0 = time.time()
        for idx in indices:
            batch = torch.load(os.path.join(batch_dir, f"{idx:06d}.pt"), map_location="cpu", weights_only=False)
            input_ids = batch["input_ids"]
            B, T = input_ids.shape
            dummy = torch.zeros((B, T, tcfg.hidden_size), dtype=torch.bfloat16)
            comp = create_compression_mask(config=tcfg, inputs_embeds=dummy, attention_mask=None,
                                           cache=None, position_ids=None)
            with torch.no_grad():
                ngram = hasher(input_ids, comp, None, None)   # [B,T,n_ple,24]
            ids = ngram[:, :, ple_idx, :].reshape(-1).to(torch.long).numpy()
            rows = w_arr[ids]        # [N,256] uint8
            scales = s_arr[ids]      # [N,8] uint8
            w = torch.from_numpy(np.ascontiguousarray(rows)).view(torch.float8_e4m3fn).to(torch.float32)
            s = torch.from_numpy(np.ascontiguousarray(scales)).to(torch.int32)
            sf = torch.ldexp(torch.ones(s.shape, dtype=torch.float32), s - 127).repeat_interleave(32, 1)
            rows_bf16 = (w * sf).to(torch.bfloat16).reshape(B, T, -1, w.shape[-1])
            outp = os.path.join(out_dir, f"{idx:06d}.pt")
            tmp = outp + ".tmp"
            torch.save(rows_bf16, tmp)
            os.replace(tmp, outp)
            done += 1
            if done % 25 == 0 or done == len(indices):
                el = time.time() - t0
                print(f"  [w{wid}] {done}/{len(indices)} ({el:.0f}s, {done/max(el,1):.2f}/s)", flush=True)
    except Exception as e:
        import traceback
        print(f"  [w{wid}] FAILED: {e!r}", flush=True)
        traceback.print_exc()
        os._exit(1)
    os._exit(0)


# set in the parent right before fork; shared copy-on-write with children
_TABLES = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--layers", default="1,14")
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch-dir", default=None)
    ap.add_argument("--tok-map", default=None)
    ap.add_argument("--layer-timeout", type=int, default=1800, help="max seconds per layer before killing workers")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    out_dir = args.out or cfg.get("engram_cache_dir") or "/work/data/engram_cache"
    batch_dir = args.batch_dir or cfg["batch_dir"]
    tok_map_path = args.tok_map or cfg.get("tok_map_path")
    model_dir = cfg["model_dir"]
    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    indices = sorted(int(f[:-3]) for f in os.listdir(batch_dir) if f.endswith(".pt"))
    if args.max_batches:
        indices = indices[: args.max_batches]
    print(f"precompute_engram: {len(indices)} batches, layers={layers}, workers={args.workers}, out={out_dir}", flush=True)

    # parent: numpy only, read the index json (no torch import!)
    wm = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))["weight_map"]
    os.makedirs(out_dir, exist_ok=True)

    for li in layers:
        print(f"== layer {li}: loading table into RAM", flush=True)
        tables = load_table_ram(model_dir, wm, li)
        ldir = os.path.join(out_dir, f"layer{li}")
        os.makedirs(ldir, exist_ok=True)
        todo = [i for i in indices if not os.path.exists(os.path.join(ldir, f"{i:06d}.pt"))]
        print(f"== layer {li}: {len(todo)}/{len(indices)} batches to compute", flush=True)
        if not todo:
            del tables
            gc.collect()
            continue
        _TABLES.clear()
        _TABLES.update(tables)
        t0 = time.time()
        nw = min(args.workers, len(todo))
        ctx = mp.get_context("fork")
        procs = []
        for wid in range(nw):
            my = todo[wid::nw]
            if not my:
                continue
            p = ctx.Process(target=_worker,
                            args=(wid, my, batch_dir, ldir, model_dir, tok_map_path, li, args.layer_timeout))
            p.start()
            procs.append(p)
        deadline = time.time() + args.layer_timeout
        bad = 0
        for p in procs:
            remain = max(1.0, deadline - time.time())
            p.join(timeout=remain)
            if p.is_alive():
                print(f"  !! worker pid={p.pid} still alive after layer timeout; killing", flush=True)
                p.kill()
                p.join(timeout=10)
                bad += 1
            elif p.exitcode != 0:
                bad += 1
        if bad:
            raise SystemExit(f"layer {li}: {bad} worker(s) failed/timed out")
        print(f"== layer {li} done in {time.time()-t0:.0f}s", flush=True)
        _TABLES.clear()
        del tables
        gc.collect()
    n = sum(1 for f in os.listdir(os.path.join(out_dir, f"layer{layers[0]}")) if f.endswith(".pt"))
    print(f"PRECOMPUTE OK: layer{layers[0]} files={n}", flush=True)


if __name__ == "__main__":
    main()
