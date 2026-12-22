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


## v2b: corpus highlights + Gemini rewrites (2026-12-22 late)

Data v2b = 58 SFT samples: 19 human highlights from the 17-book corpus and
`kbiquge.cc` (斗破苍穹 ch 319/323 alchemist tournament; 武动乾坤 ch 46; plus
都重生了谁谈恋爱啊, 被迫进入了恋爱状态, 我的26岁女房客, 妖神记, 逆天邪神,
牧神记, 全职高手 etc.), 13 Gemini rewrites of those highlights, and 26 Gemini
originals for genres absent from the corpus (末世/历史/都市高武/西幻/悬疑).
Trained 3 epochs (174 batches, 21 steps), exported alpha=12.

Blind comparison on 5 sweet / payoff / emotion prompts (`prompts_v2b_eval`):

| prompt | ranking | winner |
|---|---|---|
| sweet: rainy umbrella | short1500 > v2b > stock | short1500 |
| payoff: sect arena one move | **v2b** > short1500 > stock | v2b |
| emotion: outside the OR | **v2b** > stock > short1500 | v2b |
| payoff: martial gym dynamometer | **v2b** > stock > short1500 | v2b |
| sweet: bakery milk exchange | short1500 > stock > v2b | short1500 |

**v2b won 3/5 (both payoff prompts + the emotion prompt); short1500 won 2/5
(both sweet prompts); stock won 0/5.**  Gemini's comments: v2b's arena entry
"does the arithmetic of 'one move' vs 'three moves' in the hardest, most
satisfying way"; its OR scene "presses the siblings' grudge into props — the
cigarette pack, the lamp tube reflected in black glass, and 'your handwriting
is still this ugly'"; its gym scene "has barbed lines and a comeback that
actually relieves the reader."  The sweet bakery v2b version was called
"Q&A relay written to force banter"; the sweet umbrella version lost to
short1500's "previous-fever callback".

So: **corpus-highlight + rewrite data decisively improved payoff/emotion
(3/5 firsts, stock 0/5); sweetness still needs more heart-flutter/romance
positives**, and 58 samples/21 steps still leave occasional base-model
templates ("指节泛白").  Next: expand sweet nodes/rewrites, balance styles,
then SFT + DPO preference pairs.


## OpenCode CLI writer: with-skill vs without-skill (2026-12-22 late)

Generation was moved out of DSH entirely: `opencode run --agent writer-*`
calls the Spark API directly.  Two configs:
- **bare**: `instructions: []`, no tools, minimal writer prompt;
- **skill**: loads `novel-gemini-style` and `novel-web-fiction-craft`
  (17-book corpus + Tomato author-course notes); `writer-read` may read the corpus.

Models: stock (`deepseek-v4.1-flash`) vs v2c LoRA (alpha=12).
Blind 4-way on 3 prompts (sweet umbrella, payoff arena, sweet bakery):

| prompt | 1st | 2nd | 3rd | 4th |
|---|---|---|---|---|
| sweet umbrella | **LoRA+skill** | stock+skill | stock-bare | LoRA-bare |
| payoff arena | **LoRA+skill** | stock-bare | stock+skill | LoRA-bare |
| sweet bakery | **stock+skill** | stock-bare | LoRA-bare | LoRA+skill |

**Skill conditions took 1st in 3/3; bare conditions 0/3; LoRA-bare was last
twice.**  Gemini independently tagged the skill outputs as "rule/skill-corrected"
and the bare outputs as "free model improvisation", citing stock AI tells in
LoRA-bare (empty-scene openings, "heart skipped a beat", "corner of the mouth
curled", "like boiling water").  Skill cut `nohand` and simile rates sharply
(e.g. payoff arena LoRA: nohand 17.6→0, simile 70.4→17.4/10k, micro 8.8→0) and
raised dialogue (sweet umbrella 14.7%→63.0%), though dialogue can become too
dense and LoRA+skill once reversed the two roles in the bakery prompt.

Takeaway: at this data scale, **prompt-side skills are a larger lever than the
LoRA**; LoRA+skill wins 2/3, but sweetness is still unstable.  Generation path is
now OpenCode CLI + skill; bare outputs are useful only as DPO negatives.


## Dialogue-heavy failure and v2e/v3 (2026-12-22 late)

A human read of the OpenCode drafts caught what Gemini's previous rubric missed:
the sweet umbrella draft was **63% dialogue**, and the bakery draft **44.5%**
(LoRA+skill) / **59.5%** (stock+skill) — "all talk, little description, dry,
stiff".  The cause was our own prompt ("go straight into lines/dialogue
paragraphs/short sentences") plus user prompts in training; the old rubric never
penalized dialogue ratio or thin description.

Fix:
- stopped v2d mid-training; built **v2e** (69 rows: 28 human, 26 Gemini rewrites,
  15 low-dialogue Gemini originals; romance 38).  Dialogue mean: human 21.4%,
  rewrites 25.3%; every training `user` prompt now says narration >= 60%,
  dialogue <= 40%, emotion in body/objects, no info-exchange dialogue.
- new eval prompts (`prompts_v2`, `prompts_v3`) and a 7-dim rubric adding
  "description/emotion density" and "dialogue-ratio sanity (>50% penalised)".
- **v2e** trained 3 epochs (207 batches, 26 steps, alpha=12).

Results (v2e + skill, OpenCode CLI):
| prompt | v2c dialogue% | v2e dialogue% | v3 prompt dialogue% |
|---|---|---|---|
| sweet umbrella | 63.0 | 21.5 | 27.3 |
| payoff arena | 31.8 | 18.5 | 20.2 |
| sweet bakery | 44.5 | 13.1 | 29.3 |
| emotion OR | 58.6 | 55.4 | 31.6 |

The v3 prompt targets narration 60–70% / dialogue 30–40%; all four then land in
20–32% (stock+skill 26–36%).  The bakery roles were fixed by naming the clerk and
the regular in the prompt; v2e+skill's rain/bakery/emotion drafts now carry
concrete objects and body reactions instead of line-by-line banter.  Remaining:
a human verdict on the new balance, and a 70/30 data mix if we retrain further.


## v2e/v3 checks: overlap 0%, same-prompt style probe, style anchors (2026-12-22)

- **Overlap**: 16 v2e OpenCode outputs vs 48.5M chars of 17-book + kbiquge text;
  30-char windows: 0/16 hit, longest match 0, copied 0%.
- **Same-prompt style probe** (old taxi/letters scene, v3 balanced prompt):
  dialogue% 日常 32.0 / 恋爱 25.4 / 悬疑 15.4 / 修仙 29.8.  Mystery, romance and
  slice-of-life shifted as asked; **修仙 on the bare style label produced no
  cultivation elements** (a plain taxi story), for LoRA and stock alike.  Adding
  explicit anchors (灵气/宗门/储物袋/灵邮驿) produced 灵邮驿/储物袋/修剑 elements,
  at the cost of more prompt engineering.  Style switching therefore needs either
  an explicit genre anchor or stronger genre data, not just "【风格】修仙".
- Dialogue balance: v3 target (narration 60–70%, dialogue 30–40%) gave 20–32%
  dialogue across the four story prompts (stock 26–36%); emotion 58.6→55.4→31.6.
