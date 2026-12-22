#!/usr/bin/env python3
"""Load ONE real decoder layer (layer 30) from the actual 1214 checkpoint shard
and run a forward pass with a synthetic state.  Validates the real loader,
dequantization and layer forward on real weights without needing 4 Sparks.

Requires modelcfg/ to contain config.json, model.safetensors.index.json,
model-00033-of-00048.safetensors and wo_b_l10_35_1214.safetensors.
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage import Stage

HOME = os.path.expanduser("~")
MODEL_DIR = os.environ.get("REAL_MODEL_DIR", "")
TOK_MAP = os.environ.get("TOK_MAP", "")


def main():
    torch.manual_seed(0)
    torch.set_num_threads(20)
    t0 = time.time()
    st = Stage(model_dir=MODEL_DIR, layers=[30], device="cpu", has_embed=False, has_head=False,
               engram_layers=[1, 14], tok_map_path=TOK_MAP)
    print(f"BUILD layer 30: {time.time()-t0:.1f}s", flush=True)
    tcfg = st.tcfg
    T = 8
    # synthetic state at layer 30 boundary (matches cache layout: selected_entries from layer 28,
    # candidates from layer 20, shared_kv from layer 20 with compress ratio 1)
    g = torch.Generator().manual_seed(1)
    hidden = (torch.randn(1, T, tcfg.hc_mult, tcfg.hidden_size, generator=g) * 0.1).to(torch.bfloat16)
    pre = torch.zeros(1, T, tcfg.hc_mult)
    pre[..., 0] = 1.0
    selected = torch.randint(0, T, (1, T, tcfg.index_topk), generator=g)
    candidates = torch.rand(1, T, T // tcfg.candidate_block_size, generator=g) > 0.5
    shared = {"20": ((torch.randn(1, T, tcfg.head_dim, generator=g) * 0.1).to(torch.bfloat16),
                     (torch.randn(1, T, tcfg.index_head_dim, generator=g) * 0.1).to(torch.bfloat16))}
    state = {"hidden": hidden, "pre": pre, "selected_entries": selected,
             "candidate_entries": candidates, "shared_kv": shared}
    input_ids = torch.randint(0, tcfg.vocab_size, (1, T), generator=g)
    t0 = time.time()
    out, _ = st.run(state, input_ids, grad=False)
    print(f"FORWARD layer 30 ok in {time.time()-t0:.1f}s; hidden {tuple(out['hidden'].shape)} "
          f"finite={bool(torch.isfinite(out['hidden'].float()).all())} "
          f"mean={float(out['hidden'].float().mean()):.4f} std={float(out['hidden'].float().std()):.4f}", flush=True)
    print("out selected:", tuple(out["selected_entries"].shape), "candidates:", None if out["candidate_entries"] is None else tuple(out["candidate_entries"].shape))
    print("REAL LAYER TEST OK")


if __name__ == "__main__":
    main()
