#!/bin/bash
# 4-process local mock test of the pipeline protocol (prefix -> suffix -> resume) on CPU.
# usage: bash tests/run_mock.sh [workdir]
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3}
WORK=${1:-/tmp/v41mock}
rm -rf "$WORK"; mkdir -p "$WORK/batches"
$PY - "$WORK" <<'PY'
import json, os, sys, torch
w=sys.argv[1]
g=torch.Generator().manual_seed(7)
for i in range(6):
    ids=torch.randint(0, 32, (1, 8), generator=g)
    mask=torch.zeros(1, 8, dtype=torch.bool); mask[:, 4:]=True
    torch.save({"input_ids": ids, "loss_mask": mask, "attention_mask": None, "ids": [f"m{i}"]}, os.path.join(w, "batches", f"{i:06d}.pt"))
cfg={"model_dir": None, "device": "cpu", "batch_dir": w+"/batches", "prefix_tmp_dir": w+"/tmp",
     "h30_cache_dir": w+"/cache", "ckpt_dir": w+"/ckpt", "engram_layers": [],
     "lora": {"layers": [30,31,32,33,34,35,36,37], "rank": 4, "alpha": 8},
     "train": {"lr": 0.01, "accum": 2, "save_every_steps": 1, "max_steps": None, "grad_clip": 1.0},
     "prefix_groups": [[[0,1],[2,3],[4,5],[6,7]], [[8,9],[10,11],[12,13],[]], [[14,15],[16,17],[18,19],[20,21]], [[22,23],[24,25],[26,27],[28,29]]],
     "suffix_layout": [[30,31,32],[33,34,35],[36,37],[38,39]],
     "nodes": [{"rank":r,"bind":"127.0.0.1","listen":16000+r,"peer":["127.0.0.1",16000+(r+1)%4]} for r in range(4)]}
json.dump(cfg, open(w+"/cfg.json","w"))
PY
export V41_MOCK=1 PYTHONPATH="$PWD/trainer"
echo "== prefix"
for r in 0 1 2 3; do $PY trainer/pipeline.py --config "$WORK/cfg.json" --rank $r --mode prefix > "$WORK/prefix_r$r.log" 2>&1 & done
wait
tail -2 "$WORK/prefix_r0.log"
echo "== suffix (max_batches=4, max_steps=1 -> resume test)"
$PY - "$WORK/cfg.json" <<'PY'
import json,sys; p=sys.argv[1]; c=json.load(open(p)); c["max_batches"]=4; c["train"]["max_steps"]=1; json.dump(c,open(p,"w"))
PY
for r in 0 1 2 3; do $PY trainer/pipeline.py --config "$WORK/cfg.json" --rank $r --mode suffix > "$WORK/suffix_r$r.log" 2>&1 & done
wait
grep -h "step \|saved ckpt\|resumed\|loss=" "$WORK/suffix_r0.log" | tail -4
echo "== suffix resume (all 6)"
$PY - "$WORK/cfg.json" <<'PY'
import json,sys; p=sys.argv[1]; c=json.load(open(p)); c.pop("max_batches"); c["train"].pop("max_steps"); json.dump(c,open(p,"w"))
PY
for r in 0 1 2 3; do $PY trainer/pipeline.py --config "$WORK/cfg.json" --rank $r --mode suffix > "$WORK/suffix2_r$r.log" 2>&1 & done
wait
grep -h "suffix:\|step \|resumed\|saved" "$WORK/suffix2_r0.log" | tail -5
ls "$WORK/ckpt"/rank*/latest.pt 2>/dev/null | wc -l
echo "MOCK TEST DONE"
