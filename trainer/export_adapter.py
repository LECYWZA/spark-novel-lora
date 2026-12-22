#!/usr/bin/env python3
"""Export the trained LoRA into a TinyERC2-compatible native adapter format
(80-tensor layout, loadable by Spark LoRA slots such as spark-ds41f's).

Upstream references (format/recipe only; see CITATIONS.md):
  - TinyERC training recipe / adapter layout: https://github.com/JordiPosthumus/ExamReflex
  - Spark LoRA slot / loader target:           https://github.com/christopherowen/spark-ds41f
This exporter is an independent implementation for the Spark format.

Input : ckpt_dir/rank{0,1,2,3}/latest.pt  (LoRA state saved by pipeline.py;
        keys like `layers.30.self_attn.q_a_proj.lora_A` / `.lora_B`)
Output: out_dir/adapter_model.safetensors (F32, 80 tensors)
        out_dir/adapter_config.json

Key format (verified against TinyERC2 and an 80-tensor loader):
  blocks.{layer}.attn.linears.{wq_a|wkv|wq_b|wo_b|shexp_w2}.lora_a  [in, r]
  blocks.{layer}.attn.linears.{wq_a|wkv|wq_b|wo_b|shexp_w2}.lora_b  [r, out]
  lora_scale = lora_alpha / r = 2.0
"""
import argparse
import hashlib
import json
import os
import sys

import torch
from safetensors.torch import save_file

# internal module path -> TinyERC2-compatible adapter target name
TARGET_MAP = {
    "self_attn.q_a_proj": "wq_a",
    "self_attn.kv_proj": "wkv",
    "self_attn.q_b_proj": "wq_b",
    "self_attn.o_b_proj": "wo_b",
    "mlp.shared_experts.down_proj": "shexp_w2",
}
# expected shapes (in_features, out_features) for sanity
EXPECTED = {
    "wq_a": (5120, 1280),
    "wkv": (5120, 512),
    "wq_b": (1280, 32768),
    "wo_b": (8192, 5120),
    "shexp_w2": (2304, 5120),
}


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True, help="dir with rank0..rank3/latest.pt")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--source", default="novel-style-sft")
    ap.add_argument("--alpha", type=float, default=64.0,
                    help="LoRA alpha written to adapter_config.json (scale = alpha/32); "
                         "use 8 for adapters trained with the original sum-scaled accumulation")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    tensors = {}
    layers = set()
    step = args.step
    # rank3 owns L38-39 + head and has no LoRA tensors, but still writes a ckpt
    # (empty lora + next_batch) so all four ranks can be checked for consistency.
    required_ranks = (0, 1, 2, 3)
    missing = [os.path.join(args.ckpt_dir, f"rank{r}", "latest.pt")
               for r in required_ranks
               if not os.path.exists(os.path.join(args.ckpt_dir, f"rank{r}", "latest.pt"))]
    if missing:
        raise SystemExit(
            "missing rank checkpoints (collect rank1..3 from their nodes first, e.g. "
            "`bash trainer/collect_ckpts.sh %s`): %s" % (args.ckpt_dir, missing))
    next_batches = []
    for r in required_ranks:
        p = os.path.join(args.ckpt_dir, f"rank{r}", "latest.pt")
        obj = torch.load(p, map_location="cpu", weights_only=False)
        next_batches.append(obj.get("next_batch"))
        if obj.get("next_batch") is not None and step is None:
            step = obj.get("next_batch")
        for name, t in (obj.get("lora") or {}).items():
            # name: layers.{li}.{module_path}.lora_A / .lora_B
            head, side = name.rsplit(".", 1)
            parts = head.split(".")
            li = int(parts[1])
            mod = ".".join(parts[2:])
            tgt = TARGET_MAP.get(mod)
            if tgt is None:
                raise ValueError(f"unexpected LoRA module {mod!r} in {name}")
            layers.add(li)
            if tgt == "shexp_w2":
                key_prefix = f"blocks.{li}.ffn.shared_experts.w2"
            else:
                key_prefix = f"blocks.{li}.attn.linears.{tgt}"
            A = t.float()
            if side == "lora_A":  # [r, in] -> [in, r]
                tensors[f"{key_prefix}.lora_a"] = A.t().contiguous()
            elif side == "lora_B":  # [out, r] -> [r, out]
                tensors[f"{key_prefix}.lora_b"] = A.t().contiguous()
            else:
                raise ValueError(side)
    if len(set(next_batches)) > 1:
        raise SystemExit(f"rank checkpoints disagree on next_batch: {next_batches}; refusing to export a half-saved adapter")
    expected_layers = set(range(30, 38))
    if layers != expected_layers:
        raise SystemExit(f"LoRA layers incomplete: got {sorted(layers)}, expected {sorted(expected_layers)}")
    # verify shapes & completeness
    have = set(tensors)
    for li in sorted(layers):
        for tgt, (inf, outf) in EXPECTED.items():
            kp = f"blocks.{li}.ffn.shared_experts.w2" if tgt == "shexp_w2" else f"blocks.{li}.attn.linears.{tgt}"
            ka = f"{kp}.lora_a"
            kb = f"{kp}.lora_b"
            assert ka in have and kb in have, f"missing {ka} / {kb}"
            assert tuple(tensors[ka].shape) == (inf, 32), (ka, tensors[ka].shape)
            assert tuple(tensors[kb].shape) == (32, outf), (kb, tensors[kb].shape)
    out_st = os.path.join(args.out_dir, "adapter_model.safetensors")
    save_file({k: tensors[k] for k in sorted(tensors)}, out_st)
    sha = file_sha256(out_st)
    cfg = {
        "r": 32,
        "rank": 32,
        "lora_alpha": float(args.alpha),
        "lora_scale": float(args.alpha) / 32.0,
        "fan_in_fan_out": False,
        "hidden_size": 5120,
        "adapter_layers": sorted(layers),
        "target_modules": ["shexp_w2", "wkv", "wo_b", "wq_a", "wq_b"],
        "adapter_sha256": sha,
        "source_export": args.source,
        "training": {"step": step, "source": args.ckpt_dir},
    }
    json.dump(cfg, open(os.path.join(args.out_dir, "adapter_config.json"), "w"), indent=2)
    print(f"exported {len(tensors)} tensors, layers {sorted(layers)}, sha256 {sha[:16]}… -> {args.out_dir}")
    print(f"  total params (bf16-equiv): {sum(t.numel() for t in tensors.values())/1e6:.2f}M")


if __name__ == "__main__":
    main()
