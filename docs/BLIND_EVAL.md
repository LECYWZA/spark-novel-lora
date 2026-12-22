# Blind evaluation with Gemini (2026-12-22)

This document records the human-style blind comparison of our adapters against
the stock model and (for the holdout calibration set) the original human text.
Labels were hidden and A/B/C order was randomized.  Gemini was asked to rank
"most like a real, human-written webnovel" and to score six dimensions:
restraint/subtext, anti-AI phrasing, dialogue naturalness, sensory imagery,
sentence rhythm, and no-preaching.  Human excerpts are **not** reproduced here.

## Models
- `stock`: base DeepSeek-V4.1-Flash-1214 (no adapter).
- `short512`: first LoRA (512 shortest samples, 64 steps), exported alpha=64.
  It looked good on aggregate style metrics but free generation contained
  corrupted tokens (`¼¾¼¾≡`, `pthread`), 11-character early EOS, and
  placeholder "主角"; Gemini flagged it every time.
- `short1500`: balanced 1500 (continue 784 / write_next 391 / lm 325), alpha=8,
  80-tensor 17.10M adapter; 16/16 + 9/9 + 5/5 outputs finished normally, no
  garbage/empty/placeholder-name cases.

## Results (1 = most human-like)

**Dev continuation / next-chapter prompts (7 groups, stock vs short512 vs short1500):**
- `cont_00_诡秘之主`: stock > short1500 > short512
- `cont_04_牧神记`: stock > short1500 > short512
- `next_01_我的26岁女房客`: stock > short1500 > short512
- `custom_01_末世`: **short1500** > stock > short512
- `custom_02_都市高武`: **short1500** > stock > short512
- `next_00_诡秘之主`: stock > short1500 > short512
- `cont_06_全职高手`: **short1500** > stock > short512
- Tally: short1500 3, stock 4, short512 0 (short512 was last every time).

**Holdout books never trained on (4 groups, human ref vs stock vs short1500):**
- human was ranked #1 in **4/4** groups.
- short1500 was ranked above stock in **3/4** groups; stock above short1500 in 1/4.
- This is a positive generalization signal, but human text remains clearly ahead.

**Fully original prompts (3 groups, stock vs short1500):**
- convenience-store night shift: **short1500** > stock;
- rainy repair shop: stock > short1500 (short1500 had a context/action gap);
- old house power cut: stock > short1500 (short1500 had a spatial jump).

**Overall:** 14 direct short1500-vs-stock comparisons = 7:7.  short1500 is
coherent and much better than short512, but it is **not yet a clear win over
stock**, and it is still "human webnovel style", not Gemini's restrained style.
Aggregate metrics did not predict readability: short512's sentence/paragraph
metrics moved toward human references while its text was corrupted; short1500
alpha=8 is readable but its sentence length stays close to stock and its
`没+动作` / `美` frequency is still above the human reference range.

## Why this happened (and the next iteration)
Pure human webnovel data teaches an "average webnovel voice" (and our prompts
did not contain explicit style conditions).  Gemini's own training advice
(see `GEMINI_TRAINING_ADVICE.md`) is: **70% Gemini-rewritten human scenes +
30% high-quality human originals**, SFT-only, 50/30/20 continuation / outline /
dialogue tasks, minimal and varied system prompts, explicit style conditions,
alpha/r = 1 or 0.5, LR 5e-5–1e-4, 1–1.5 epochs, and a 6-dimension blind rubric.
That is the planned v2.  Raw per-group judgments were captured in the session
log; the summary above is the result record.
