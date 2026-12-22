#!/usr/bin/env python3
"""Tokenize the built SFT/LM dataset into padded training batches for the
4-node pipeline.

Batch format (one file per batch, loadable by trainer/pipeline.py):
  {"input_ids": LongTensor[B, T], "loss_mask": BoolTensor[B, T],
   "attention_mask": None or LongTensor[B, T], "ids": [sample ids]}

  loss_mask[t] = 1  <=>  token input_ids[t] is a training target (predicted
  by position t-1).  For SFT samples the prompt tokens have mask 0 and the
  assistant answer (including the end-of-sentence token) has mask 1.  For LM
  samples every token after BOS is a target.

Run inside the training container:
  python3 /work/tools/make_batches.py --out-dir /work/data/pilot --n-sft 1200 --n-lm 300
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.environ.get("V41_MODEL_DIR", "/models/DeepSeek-V4.1-Flash-1214-Abliterated")
SHORT_SYSTEM = "你是一位网文作者，擅长写出画面感、人物温度和对话张力的网文。直接输出正文，不要写章节标题、总结或后记。"


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def round_robin(rows, n, keyfn, rng):
    """Pick up to n rows spread evenly across keyfn(row) groups."""
    groups = defaultdict(list)
    for r in rows:
        groups[keyfn(r)].append(r)
    for g in groups.values():
        rng.shuffle(g)
    keys = sorted(groups)
    rng.shuffle(keys)
    out = []
    while len(out) < n and any(groups[k] for k in keys):
        for k in keys:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", default="/work/data/train")
    ap.add_argument("--out-dir", default="/work/data/pilot")
    ap.add_argument("--n-sft", type=int, default=1200)
    ap.add_argument("--n-lm", type=int, default=300)
    ap.add_argument("--max-len", type=int, default=3584)
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--system-mode", default="mixed", choices=["mixed", "full", "none"])
    args = ap.parse_args()
    rng = random.Random(args.seed)
    os.makedirs(os.path.join(args.out_dir, "batches"), exist_ok=True)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)

    sft = load_jsonl(os.path.join(args.train_dir, "sft_train.jsonl"))
    lm = load_jsonl(os.path.join(args.train_dir, "lm_train.jsonl"))
    print(f"pool: sft={len(sft)} lm={len(lm)}", flush=True)

    # ---- select SFT (balanced across books; both subtypes) ----
    sft_sel = []
    for subtype in ("continue", "write_next"):
        cand = [r for r in sft if r["subtype"] == subtype]
        n = args.n_sft // 2 if subtype == "continue" else args.n_sft - args.n_sft // 2
        sft_sel += round_robin(cand, n, lambda r: r["book"], rng)
    # ---- select LM (balanced across books; prefer multi-chapter ~1/3) ----
    lm_multi = [r for r in lm if "idx_end" in r]
    lm_single = [r for r in lm if "idx_end" not in r]
    n_multi = min(len(lm_multi), args.n_lm // 3)
    lm_sel = round_robin(lm_multi, n_multi, lambda r: r["book"], rng)
    lm_sel += round_robin(lm_single, args.n_lm - n_multi, lambda r: r["book"], rng)

    items = []
    dropped = defaultdict(int)

    def enc(text):
        return tok(text, add_special_tokens=False).input_ids

    # ---- SFT ----
    for r in sft_sel:
        sys_txt = r["system"]
        mode = args.system_mode
        if mode == "mixed":
            u = rng.random()
            if u < 0.20:
                sys_txt = None
            elif u < 0.40:
                sys_txt = SHORT_SYSTEM
        elif mode == "none":
            sys_txt = None
        msgs = []
        if sys_txt:
            msgs.append({"role": "system", "content": sys_txt})
        msgs.append({"role": "user", "content": r["user"]})
        msgs_full = msgs + [{"role": "assistant", "content": r["assistant"]}]
        try:
            p_txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, thinking_mode="chat")
            f_txt = tok.apply_chat_template(msgs_full, tokenize=False, add_generation_prompt=False, thinking_mode="chat")
        except Exception as e:
            dropped["template_err"] += 1
            continue
        if not f_txt.startswith(p_txt):
            dropped["prefix_mismatch"] += 1
            continue
        pi = enc(p_txt)
        fi = enc(f_txt)
        if fi[: len(pi)] != pi:
            dropped["token_prefix_mismatch"] += 1
            continue
        if len(fi) > args.max_len:
            dropped["too_long"] += 1
            continue
        if len(pi) > args.max_len - 120:
            dropped["prompt_too_long"] += 1
            continue
        loss_mask = [0] * len(pi) + [1] * (len(fi) - len(pi))
        items.append({"kind": "sft", "subtype": r["subtype"], "book": r["book"], "genre": r.get("genre", ""),
                      "ids": r["id"], "input_ids": fi, "loss_mask": loss_mask})
        if len(items) >= args.n_sft + 2000:
            pass

    n_sft_ok = len(items)
    # ---- LM ----
    for r in lm_sel:
        ids = enc(r["text"])
        if len(ids) > args.max_len - 1:
            ids = ids[: args.max_len - 1]
        ids = [tok.bos_token_id or 0] + ids
        loss_mask = [0] + [1] * (len(ids) - 1)
        items.append({"kind": "lm", "subtype": "lm_multi" if "idx_end" in r else "lm",
                      "book": r["book"], "genre": r.get("genre", ""),
                      "ids": r["id"], "input_ids": ids, "loss_mask": loss_mask})
    n_lm_ok = len(items) - n_sft_ok

    rng.shuffle(items)
    # ---- write batches (micro batch = 1) ----
    manifest = []
    total_tokens = 0
    for bi, it in enumerate(items):
        ids_t = torch.tensor(it["input_ids"], dtype=torch.long).unsqueeze(0)
        lm_t = torch.tensor(it["loss_mask"], dtype=torch.bool).unsqueeze(0)
        rec = {"input_ids": ids_t, "loss_mask": lm_t, "attention_mask": None, "ids": [it["ids"]]}
        torch.save(rec, os.path.join(args.out_dir, "batches", f"{bi:06d}.pt"))
        ntok = int(lm_t.sum())
        total_tokens += ntok
        manifest.append({"batch": bi, "kind": it["kind"], "subtype": it["subtype"], "book": it["book"],
                         "genre": it["genre"], "ids": it["ids"], "len": len(it["input_ids"]), "target_tokens": ntok})
    meta = {"n_batches": len(items), "n_sft": n_sft_ok, "n_lm": n_lm_ok,
            "target_tokens": total_tokens, "max_len": args.max_len,
            "seed": args.seed, "dropped": dict(dropped),
            "books": sorted(set(m["book"] for m in manifest)),
            "genres": {g: sum(1 for m in manifest if m["genre"] == g) for g in sorted(set(m["genre"] for m in manifest))},
            "subtypes": {s: sum(1 for m in manifest if m["subtype"] == s) for s in sorted(set(m["subtype"] for m in manifest))}}
    json.dump({"meta": meta, "batches": manifest}, open(os.path.join(args.out_dir, "manifest.json"), "w"), ensure_ascii=False, indent=1)
    print("BATCHES:", json.dumps(meta, ensure_ascii=False)[:1200], flush=True)


if __name__ == "__main__":
    main()
