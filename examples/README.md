# Examples

`tools/make_batches.py` expects two JSONL files (one object per line):

`sft_train.jsonl`:
```json
{"id":"sft-0001","kind":"sft","subtype":"continue","book":"book-a","genre":"fantasy",
 "system":"You are a Chinese web-novel author...",
 "user":"...prompt with the preceding text...",
 "assistant":"...the continuation (target)...",
 "level":"light"}
```
`subtype` should be `continue` (continue the preceding text) or `write_next`
(write the next chapter/opening).  `lm_train.jsonl`:
```json
{"id":"lm-0001","kind":"lm","book":"book-a","genre":"fantasy",
 "text":"...plain prose; BOS is added automatically..."}
```
`examples/sft_sample.jsonl` and `examples/lm_sample.jsonl` are tiny synthetic
samples showing the shape (not from this project's corpus).

Typical flow inside the training container (all paths relative to `/work`):

```bash
# 1. build batches; output: /work/data/batches/000000.pt ...
python3 /work/tools/make_batches.py --train-dir /work/data/train --out-dir /work/data/pilot \
        --n-sft 1200 --n-lm 300 --max-len 3584

# 2. (optional, for Engram layers 1/14) build the n-gram token map once
python3 - <<'PY'
import torch
from transformers import AutoTokenizer
from transformers.models.deepseek_v41.modeling_deepseek_v41 import build_ngram_token_map
tok = AutoTokenizer.from_pretrained("/models/DeepSeek-V4.1-Flash-1214-Abliterated")
torch.save(build_ngram_token_map(tok), "/work/token_map.pt")
PY

# 3. precompute Engram rows for the batches (reads the FP8/FP4 Engram tables; needs ~100 GB RAM)
python3 /work/trainer/precompute_engram.py --config /work/trainer/configs/example_pilot.json --max-batches 1500
```
`/work/data/batches` must be on node 0 only; ranks 1-3 receive batches over TCP.
The `book` / `subtype` fields are used only for balanced selection/statistics;
they are carried into the `.pt` `ids` for logging.
