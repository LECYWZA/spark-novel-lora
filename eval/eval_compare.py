#!/usr/bin/env python3
"""Compare generated outputs (e.g. stock baseline vs LoRA) on style metrics, against human
references and the overlap/memorisation report.

Usage examples:
  python3 scripts/eval_compare.py --prompts data/eval/prompts.jsonl \\
      --tags stock_chat,lora_chat --refs data/eval/refs.jsonl --out data/eval/report_pilot.json
  python3 scripts/eval_compare.py --prompts data/eval/prompts_holdout.jsonl \\
      --tags stock_holdout,lora_holdout --refs data/eval/refs_holdout.jsonl --out data/eval/report_pilot_holdout.json

Outputs a JSON with per-tag aggregate metrics + per-id rows + overlap summary, and prints a
markdown table comparing each tag with the human references.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from style_metrics import metrics  # noqa: E402

FOCUS = ["zh", "dialogue_pct", "sent_mean", "sent_median", "sent_lt10_pct", "sent_over40_pct",
         "para_mean", "para_median", "para_over100_pct", "short_para_pct", "black_per_10k",
         "hai_per_10k", "mei_per_10k", "nohand_per_10k", "neg_per_10k", "simile_per_10k",
         "summary_cue_per_10k", "end_last_para_zh", "end_question_exclaim", "paras"]


def agg(texts):
    rows = []
    for t in texts:
        if t and len(t) >= 50:
            rows.append(metrics(t))
    if not rows:
        return {}, 0
    out = {}
    for k in FOCUS:
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        if vals:
            out[k] = round(sum(vals) / len(vals), 2)
    return out, len(rows)


def load_jsonl(path):
    if not os.path.exists(path):
        return None
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--tags", required=True, help="comma separated output tags under data/eval/out/")
    ap.add_argument("--refs", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    prompts = load_jsonl(args.prompts)
    pids = [p["id"] for p in prompts]
    report = {"prompts": args.prompts, "n_prompts": len(prompts), "tags": args.tags.split(","), "rows": {}}
    human = {}
    if args.refs:
        refs = load_jsonl(args.refs) or []
        htexts = [r.get("human_continuation", "") for r in refs]
        human, hn = agg(htexts)
        report["human_refs"] = {"n": hn, "metrics": human}
    tag_agg = {}
    for tag in args.tags.split(","):
        out_path = os.path.join(ROOT, "data/eval/out", f"{tag}.jsonl")
        rows = load_jsonl(out_path)
        if rows is None:
            print(f"!! missing {out_path}")
            continue
        byid = {r["id"]: r for r in rows}
        texts = [byid.get(pid, {}).get("content", "") for pid in pids]
        ok = sum(1 for t in texts if t and len(t) >= 50)
        empty = [pid for pid, t in zip(pids, texts) if not t or len(t) < 50]
        a, n = agg(texts)
        ov = None
        ov_path = out_path + ".overlap.json"
        if os.path.exists(ov_path):
            ovd = json.load(open(ov_path, encoding="utf-8"))
            ov = {"n": len(ovd), "mean_hit_pct": round(sum(x["hit_pct"] for x in ovd) / max(1, len(ovd)), 2),
                  "max_longest_match": max((x["longest_match"] for x in ovd), default=0),
                  "mean_copied_char_est_pct": round(sum(x["copied_char_est_pct"] for x in ovd) / max(1, len(ovd)), 2)}
        tag_agg[tag] = {"n_ok": ok, "n_empty": len(empty), "empty_ids": empty,
                        "metrics": a, "overlap": ov,
                        "latency_s": round(sum((byid.get(p, {}).get("latency_s") or 0) for p in pids) / max(1, len(pids)), 1)}
        report["rows"][tag] = [{"id": pid, "ok": bool(byid.get(pid, {}).get("content")),
                                "zh": len(byid.get(pid, {}).get("content") or ""),
                                "latency_s": byid.get(pid, {}).get("latency_s"),
                                "finish_reason": byid.get(pid, {}).get("finish_reason"),
                                "error": byid.get(pid, {}).get("error")} for pid in pids]
    report["summary"] = tag_agg
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(report, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # markdown table
    tags = [t for t in report["tags"] if t in tag_agg]
    print(f"\n== {os.path.basename(args.prompts)}: {len(prompts)} prompts | tags={tags}")
    cols = (["human"] if human else []) + tags
    print("| metric | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * len(cols))
    for k in FOCUS:
        cells = []
        if human:
            cells.append(f"{human.get(k, '')}")
        for t in tags:
            cells.append(f"{tag_agg[t]['metrics'].get(k, '')}")
        print(f"| {k} | " + " | ".join(str(c) for c in cells) + " |")
    for t in tags:
        ov = tag_agg[t].get("overlap")
        print(f"-- {t}: ok={tag_agg[t]['n_ok']}/{len(prompts)} empty={tag_agg[t]['n_empty']} "
              f"lat={tag_agg[t]['latency_s']}s overlap={ov}")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
