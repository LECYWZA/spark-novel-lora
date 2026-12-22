# Temperature 0, multi-version / multi-strength comparison (2026-12-23)

## Versions (OpenCode CLI + skills, same prompts, temperature=0)
- stock-skill: no training, only skills (novel-gemini-style + novel-web-fiction-craft).
- v2g data: 51 rows (28 human + 8 interiority rewrites + 15 originals), alpha 8/12/18.
- v2h data: 59 rows (v2g + 8 new rewrites from 被迫进入了恋爱状态 / 我的26岁女房客 /
  都重生了谁谈恋爱啊), alpha 8/12/18.
- 5 prompts (sweet umbrella, payoff arena, emotion outside OR, sweet bakery,
  sweet fever — the last unseen in training).

## Metrics (means over 5 prompts)
| version | dialogue% | inner/10k | emotion/10k | body/10k | sent len | questions | pure-dialogue paras |
|---|---|---|---|---|---|---|---|
| human sweet reference | 21.6 | 61.2 | 87.7 | 165.4 | 36.5 | 2.0 | 3.1 |
| stock-skill | 23.6 | 84.0 | 71.9 | 321.3 | 24.6 | 5.4 | 6.0 |
| v2g a8 | 15.4 | 103.1 | 64.3 | 322.0 | 23.9 | 4.4 | 4.8 |
| v2g a12 | 19.9 | 79.5 | 38.6 | 320.9 | 23.4 | 5.0 | 6.4 |
| v2g a18 | collapsed on payoff prompt (repetition loop) | | | | | | |
| v2h a8 | 16.1 | 105.8 | 70.7 | 314.4 | 23.1 | 4.6 | 7.4 |
| v2h a12 | 15.8 | 84.2 | 86.5 | 336.5 | 25.7 | 3.6 | 3.2 |
| v2h a18 | 18.0 | 119.5 | 90.7 | 297.1 | 27.7 | 3.2 | 3.8 |

Read: skill-only already produces inner thought (84/10k); v2h-a12/a18 add emotion
and reduce Q&A/pure dialogue, but body remains ~2x human and sentences remain
short.  a18 is unstable (v2g-a18 collapsed); v2h-a12 is the balance pick,
v2h-a18 the "more inner thought" pick.

## Temperature 0 is not bit-deterministic here
- Direct **non-streaming** API: stock and LoRA returned identical text on repeat
  (short and long prompts).
- OpenCode **bare**: identical.
- OpenCode **skill**: identical request bodies (proxy sha) can still yield two
  different outputs; stock produced two sets across rounds; LoRA showed
  first-vs-repeat differences and then stabilised.  Likely prefix/KV cache,
  streaming chunks, or 4-node pipeline scheduling; not prompt content.
- A clean repeat on v2h-a18 (same request sha c8069576) gave 3717e77b64da twice; the matrix-first draft was d1e6d21e97 — same request, different phase.  Stock also showed two repeatable sets (Set A / Set B).
- Consequence: do not treat a single temp0 draft as proof of training effect;
  use multi-prompt drafts + metrics + human reading.  Fixing this needs server
  side changes (disable prefix cache / single-node non-stream) before strict
  paired tests.


## v5 prompt trade-off (after the matrix)
On v2h-a18, a v5 prompt (inner 2–4, body <=1/4, sentences 32–45, questions 1–3)
moved body 297→255 and sentence length 27.7→30.4, questions 3.2→1.8, but
**emotion fell 90.7→48.6** and inner thought 119.5→104.3.  Suppressing body
sensation and inner frequency costs emotion; v4 prompt + v2h-a12/a18 remains
the recommendation.


## v2i (human-heavy 69%) — negative result
Added 8 short human highlights from 被迫进入了恋爱状态 / 26 / 都重生 and dropped
originals: 52 rows, 36 human + 16 rewrites.  Outputs were worse: v2i-a12
thought 58.7 / emotion 51.8 / body 354 / sentence 21.7 / pure-dialogue 6.6;
v2i-a18 99.5 / 84.2 / 364 / 25.0 / 5.8.  More human text is not automatically
better: short human nodes + 81% romance overfit toward shorter, dialogue-heavy
output.  v2h remains the best data mix; v2h-a12 is the balance pick and default
mount, v2h-a18 the "more inner thought" pick.
