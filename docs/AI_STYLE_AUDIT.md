# Dialogue / description AI-tics audit and LoRA validation

2026-12-23.  This is the measurement protocol used to (a) review drafts for
"AI-flavoured" dialogue and description, and (b) judge whether a LoRA training
run actually improved style.  Raw metrics, per-chapter baselines and the
8-chapter serial comparison are produced by local scripts (not shipped here);
the numbers below are reproducible from the same definitions.

## 1. Two failure modes

1. **Ledger dialogue** — very short turns traded back and forth:
   `"Your umbrella is crooked." / "It's not." / "Your right shoulder is wet." /
   "I'm hot."`
   Model v2h-a12 (old prompt): 6.5 chars per turn, 76% of turns ≤8 chars,
   only 18% questions, 14 adjacent short turns per 1k chars.

2. **Action-string description** — `didn't answer`, `walked two steps`,
   `pushed the handle`, `his hand sank`, `looked up at him`, `as if the lamp
   was worth studying`, `the key turned in her hand without entering the lock`.
   Model v2h-a12: 27 `没+action` per 10k chars (human 1.1–1.3), 67 `V了V`
   reduplicated actions (human 5.3–14.5), 22 body-part terms (human 4–4.6),
   mean narration sentence 26.3 chars (human 36–45).

## 2. Human per-chapter baseline (whole books)

Measured on two complete human novels: **756 chapters / 2.03M chars** and
**413 chapters / 1.42M chars** (urban romance).  Per-chapter distributions,
not samples:

| per-chapter metric | book A median (p10–p90) | book B median (p10–p90) | over-threshold % |
|---|---|---|---|
| dialogue % | 26.7 (15.8–39.7) | 28.6 (16.1–41.8) | — |
| turn mean length | 17.6 (13.1–23.4) | 15.9 (11.5–21.9) | <10: 0.8% / 4.4% |
| turns ≤8 chars % | 32.3 (19.4–46.3) | 40.8 (28.9–54.7) | — |
| turns containing a question % | 34.6 (23.8–45.5) | 31.9 (22.9–41.4) | — |
| adjacent short turns / 1k | 1.5 (0.4–3.4) | 2.8 (1.2–5.7) | >6: 0.7% / 7.3% |
| narration sentence mean | 35.5 (31.5–41.3) | 44.2 (37.3–52.8) | <30: 3.3% / 0.2% |
| `没+action` / 10k | 0 (0–3.9) | 0 (0–4.0) | >10: 1.3% / 0.5% |
| `V了V` / 10k (all) | 3.8 (0–11.5) | 13.3 (4.9–24.7) | >25: 0.4% / 9.7% |
| body-part terms / 10k | 3.7 (0–11.2) | 2.8 (0–10.0) | >15: 3.7% / 2.7% |

Key points:
- Human dialogue is **not** short-only: 27–29% of text, 16–18 chars per turn,
  32–35% of turns are questions.
- Humans do use `没再/没什么` a lot (22–39/10k); what they avoid is
  `没+concrete action` (1.1–1.3/10k).
- Human turn count is high but short turns are not chained: only 0.7–7.3% of
  chapters exceed 6 adjacent short turns per 1k.
- Model v2h-a12's 5 sample drafts were **5/5 in the human extreme tail** for
  `没+action`, turn length, adjacent short turns and narration sentence length
  — i.e., the tell is systematic, not sampling noise.

## 3. Review calibration

Flag a chapter when any of: `没+action >10/10k`, `V了V >25/10k`,
`turn mean <10`, `adjacent short turns >6/1k`, `narration mean <30`,
`body terms >15/10k`; narration mean >55 is an over-long hint (human p90≈52.8,
a24 53.8, v2j-a18 ch3 68.4).  For a whole book, count over-threshold chapters and
compare with the human rates above (0.2–12.6%).  If most chapters exceed a
metric, it is a writing/training problem, not a one-chapter slip.

Fix order: dialogue first (expand ledger exchanges into turns with information
or attitude), then description (replace action strings with longer narration
carrying setting/detail/thought), finally trim body terms.  Deleting AI words
alone is not enough — the model shifts to another tic (see §5).

## 4. LoRA validation protocol

- Use a **serial of 8+ chapters** with fixed characters, fixed continuity and
  fixed chapter outlines; one draft per chapter per version; same CLI/skills/
  parameters.
- Compute per-chapter metrics and over-threshold counts; compare versions and
  the human baseline.  Do not judge from 5 short samples or one lucky draft.
- Keep full texts for human reading; metrics only filter.
- Caveat: temperature 0 on this 4-node streaming deployment is **not
  bit-deterministic across rounds** (identical request bodies can yield two
  different outputs; see `TEMP0_AND_VERSIONS.md`); an 8-chapter statistic
  reduces single-draft noise, and strict paired tests need server-side
  prefix-cache/single-node changes.

## 5. Results (8-chapter serial, per-chapter means)

| version | dialogue% | turn mean | ≤8 char% | question% | adj short/1k | narration | 没+action | V了V | body |
|---|---|---|---|---|---|---|---|---|---|
| human A | 27.4 | 17.9 | 32.7 | 34.6 | 1.7 | 36.0 | 1.3 | 5.3 | 4.6 |
| human B | 28.8 | 16.2 | 41.7 | 31.9 | 3.2 | 44.9 | 1.1 | 14.5 | 4.0 |
| v2h-a12 · old prompt | 24.9 | 7.7 | 65.2 | 19.6 | 12.3 | 29.3 | 22.3 | 67.3 | 5.4 |
| v2h-a12 · v6 prompt | 34.9 | 12.6 | 42.2 | 27.4 | 4.5 | 42.8 | 9.3 | 47.1 | 4.5 |
| v2j-a12 · v6 | 35.5 | 12.4 | 40.3 | 21.6 | 4.6 | 39.2 | 6.3 | 62.3 | 0.9 |
| **v2j-a18 · v6** | **30.2** | **11.8** | **47.2** | **31.1** | **5.7** | **46.1** | **4.9** | **54.7** | **4.7** |
| v2j-a18 · v6.1 (ban V了V) | 35.4 | 10.4 | 47.8 | 30.2 | 7.5 | 37.9 | 15.4 | 28.3 | 3.5 |
| v2j-a18 · v6.2 (prompt only) | 39.7 | 11.5 | 43.3 | 30.8 | 6.7 | 42.6 | 12.1 | 43.2 | 0.0 |
| v2j-a24 · v6 | 36.4 | 12.1 | 45.1 | 28.0 | 6.4 | 53.8 | 7.6 | 58.4 | 4.5 |
| v2k-a12 · v6 | 35.5 | 11.3 | 44.4 | 26.5 | 5.4 | 47.0 | 7.7 | 57.0 | 1.7 |
| v2k-a18 · v6 | 33.5 | 11.5 | 47.7 | 30.5 | 6.9 | 52.0 | 8.3 | 54.0 | 3.3 |
| v2k-a24 · v6 | 37.0 | 11.5 | 43.1 | 28.1 | 6.9 | 50.7 | 4.2 | 64.5 | 7.9 |
| v2k-a18 · v6.4 | 46.6 | 16.8 | 20.7 | 31.8 | 1.0 | 50.6 | 5.0 | 25.2 | 9.9 |
| **v2k-a18 · v6.5** | 40.8 | **17.9** | 18.4 | **33.6** | **0.9** | 52.2 | 7.1 | **26.8** | **0.0** |
| **v2k-a18 · v6.6** | 37.9 | 14.4 | 29.1 | 31.7 | 2.9 | 46.9 | 5.9 | 38.2 | 3.2 |
| v2j-a18 · v6.6 (old data) | 34.1 | 14.1 | 26.9 | 32.3 | 2.2 | 40.3 | 3.4 | 36.8 | 1.7 |
| **v2l-a12 · v6.6** | 37.0 | **14.5** | **32.2** | **33.1** | 3.0 | **37.9** | 7.5 | 34.2 | 2.8 |
| v2l-a18 · v6.5 | 41.1 | 17.3 | 23.4 | 31.8 | 2.2 | 45.0 | 7.1 | 31.2 | 0.0 |
| v2l-a12 · v6.5 | 38.5 | 17.0 | 21.3 | 29.8 | 1.1 | 39.8 | 5.9 | 36.1 | 2.4 |
| **v2l-a18 · v6.6** | 36.5 | 13.4 | 31.7 | 27.4 | 3.2 | 44.8 | 4.8 | **32.2** | **4.6** |

Over-threshold chapters out of 8 (order: 没+action / V了V / turn<10 / adj short /
narration<30 / body>15): old prompt 7/8/8/8/4/0; v2h-a12-v6 4/7/0/3/1/1;
v2j-a12 2/7/2/3/1/0; **v2j-a18 2/7/2/4/2/0**; v6.1 4/4/4/4/1/0; v6.2 4/6/1/4/1/0;
a24 3/7/2/3/0/1.

Findings:
- A careful prompt fixes **quantity** (dialogue ratio, sentence length,
  `没+action`, body terms) but not **habits** (`V了V`, turn length): those need
  training data.
- Human-only v2j (50 rows: 28 earlier human highlights + 12 + 10 long
  multi-turn dialogue excerpts from the two books; 3 epochs) improves over
  v2h-a12 on every dialogue metric and on `没+action`, and is the best so far
  at alpha 18.
- `V了V` must be counted as **all** single-char reduplicated verbs
  (`([\u4e00-\u9fff])了\1`); an earlier restricted list undercounted humans
  (2–6 vs the real 5.3–14.5).
- Banning all `V了V` in the prompt (v6.1) lowers `V了V` 54.7 → 28.3 (still above
  human) but raises `没+action` 4.9 → 15.3 and shortens turns 11.8 → 10.4 — the
  tic migrates.  v6.2 (cap `V了V` at 2 per draft + long-turn rules, prompt only)
  gives dialogue 39.7%, turns 11.5, `没+action` 12.1, `V了V` 43.2 — prompt alone
  cannot fix these; data/training must.
  Do not ban a token class without replacement phrasing and training data.
- Data alone (v2k: 50 hand-filtered human excerpts, `V了V` 1.6/10k, turn 18.5)
  **did not change `V了V` or turn length** under the old v6 prompt (a18:
  `V了V` 54.0, turn 11.5).
- The prompt was the biggest lever (v2k-a18, prompt-only): v6.4–v6.6 added
  positive dialogue/description examples, banned standalone reply words
  (嗯/哦/好/行/是/对/不是/没有/不知道/随便/可以), required most turns ≥12 chars
  with one 25–45-char turn per 4, and banned `V了V` via replacement phrasing
  (look→stare/scan, think→weigh, stop→stop there, reply→said).
  Result: turn 11.5→14.4–17.9, questions 30→32–34%, adjacent short turns
  6.9→0.9–2.9, `V了V` 54→25–38, `没+action` 8.3→5–7.  Trade-off: dialogue
  share 38–47% (target 25–33%), narration 47–52 chars (slightly long).
- v2l (v2k data + v6.6 prompt + 4 epochs) vs v2j (old data) + v6.6 control:
  v2l-a12-v66 gives turn 14.5, ≤8-char 32.2%, questions 33.1%, adjacent short
  turns 3.0, sentence 37.9; v2l-a18-v66 gives `V了V` 32.2 and body 4.6;
  v2j-a18-v66 control gives dialogue 34.1%, questions 32.3%, adjacent short
  turns 2.2, `没+action` 3.4.  No single version dominates; the prompt remains
  the main driver and further prompt/alpha tuning (e.g. v6.5 with v2l) is next.
- v2l + v6.5 was tested too: v2l-a18-v65 turn 17.3, Q 31.8, VV 31.2, body 0
  but dialogue 41.1%; v2l-a12-v65 turn 17.0, VV 36.1, dialogue 38.5%.
- Pick: **v2l-a12 + v6.6** (best human-like dialogue distribution: turn 14.5,
  ≤8-char 32.2%, questions 33.1%, adjacent short turns 3.0, sentence 37.9;
  VV 34.2, `没+action` 7.5 still open).  Alternatives: v2l-a18+v6.6 (VV 32.2,
  body 4.6), v2k-a18+v6.5 (turn 17.9, VV 26.8, but 40.9% dialogue),
  v2j-a18+v6.6 (dialogue 34.1%, `没+action` 3.4).
- Open: dialogue share 34–41% (human 27–29), `V了V` 26.8–36.8 (human 5.3–14.5),
  turn 13.4–17.9 (human 16–18).  Next: merge v6.5's narration-first with v6.6's
  short-turn ratio; add long-turn, zero-`V了V` human rows and more epochs.


## 6. Beyond tics: "something feels off" — grime density, openings, causality (2026-12-23 11:45)

User feedback on v2k-a18-v6.4 ch04: an opening paragraph packed 7 water/grime/touch
words in 82 chars ("rain stopped after midnight, flagstones still pooled water,
soles sticky, umbrella under the arm, water dripping down the trouser leg,
wiping with the back of the hand, door ajar, voices inside") and read as
"very off, and every chapter feels the same."

Three measurements added to the audit:
- **grime_narr** — tactile/grime words per 1k narration chars (water/mud/oil/
  ash/rust/damp/sticky/mould/drip/flow/seep/wipe/rub/soak). Humans: 2.1 (book A),
  1.9 (book B); p90 4.2–4.3. The quoted paragraph: **85.4**. Old-street model
  drafts: 15–30. City-story + causal prompt: 6.1; old-street + causal prompt: 8.7.
- **opening type** — first paragraph weather vs person/event vs dialogue.
  Humans: 18.3% / 12.6% weather. Old-street drafts: 5–6 of 8 chapters open on
  weather; causal prompt: 2/8; city story: 0/3.
- **clause rhythm** — mean clause length / sd / share of clauses ≤6 chars.
  Humans: 10.0–10.4 / 4.6–5.1 / 24–25%. Models: 7.8 / 3.2 / 38% (short uniform
  clauses).

Root cause: prompts demanded "concrete action, objects, life details" and
"narration 65–75%" without a "every detail must matter" rule; the old-street
rain/bookshop setting pushed the model into literary-film mode; the audit did
not measure detail density, openings or rhythm.

Causal rule added (user: "everything needs cause and effect"):
- Weather/environment must cause a character reaction/action (snow → cold →
  stays in bed → mother pulls him up to clean → dumplings → marriage nagging),
  otherwise delete it; prefer person/event/dialogue openings.
- Objects/details must be used, change a decision, or pay off later; if
  deleting a detail changes nothing, delete it.
- Every paragraph has a "what she wants/fears/waits/calculates" or "what he
  did and what resulted"; paragraphs connect by cause/time/intent.
- Metaphors ≤2, only to clarify a character's situation, never decorative.

Results with v2l-a18 + causal prompt (v7.2): old-street grime 23.7 → 8.7,
sensory 30.4 → 13.0, weather openings 5/8 → 2/8; chapter 1 now runs
leak → move books → can't carry → considers asking neighbour → Zhou Yang
knocks → helps → she yields with a hard word. Trade-off: dialogue turns
16.5 → 11.8, adjacent short turns 3.1 → 5.3, `没+action` 4.4 → 11.6; the
city story moved to 58.4% dialogue. Causality and long-turn dialogue are not
yet achieved together; next step is combining v6.7 dialogue rules with the
causal rules, or a two-pass flow (v6.7 draft → causal edit pass that only
rewrites narration).

Sample rewrite of the quoted opening (same adapter): grime 85.4 → 0,
sensory 97.6 → 8.8, person/event opening; a clean version still needs a pass
to remove `没+action` / `V了V`.


## 7. Chapter endings: summary/感叹 is an AI tell (2026-12-23 11:55)

User liked the city v7.2 chapter but flagged the last sentence:
"陈阳看着这两个女人一唱一和，觉得自己这趟回来，怕是没那么容易清静了。"
The same chapter batch ended ch02 with "觉得这顿饭怕是躲不过去了" and ch03 with
"心想，这清静是躲不成了" — each re-states the chapter's point.

Measured ending types (last sentence):
| ending | human book A (756 ch) | human book B (413 ch) | city v7.2 | city v7.4 | old-street v7.4 |
|---|---|---|---|---|---|
| action / event | 71.8% | 68.3% | 0/3 | 2/3 | 4/8 |
| dialogue line | 24.3% | 27.1% | 0/3 | 1/3 | 4/8 |
| summary / reflection | **3.8%** | **4.6%** | **3/3** | **0/3** | **0/8** |

Rule added (v7.4): no chapter-ending summary, reflection or forecast; do not end
with 觉得/明白/意识到/看来/怕是/注定/终于/原来/心想/心里想; end on a concrete action,
a line of dialogue, or a new event (phone buzzes, door opens, someone enters,
an object is put down, a person walks away); abrupt endings are fine.

v7.4 results (v2l-a18):
- City story: ending summary 0/3, action 2 + dialogue 1; grime 5.0, sens 6.6,
  `V了V` 14.3 (human 5.3–14.5), endings/openings clean; dialogue 41.8%, turn
  12.7, adjacent short turns 5.6, 没+action 11.1.
- Old-street story: ending summary 0/8 (action 4 + dialogue 4); grime 9.4,
  sens 13.4, weather openings 2/8; dialogue 47.4%, turn 12.2, adjacent short
  turns 7.0.
- Status: causality + de-literary description + ending fix are clearly better;
  long-turn dialogue is still unsolved. Next: combine v6.7 dialogue rules with
  v7.4 causal/ending rules, or add human narration-voice rows and retrain.


## 8. Plain speech: "一下" and dramatic verbs (2026-12-23 12:10)

User flagged the v7.4 old-street opening "雨是傍晚六点砸下来的，砸得旧书店后墙那扇木窗直响。"
as exaggerated ("say it like a person") and noted "一下" appears too often.

Measured per 1k chars:
| metric | human A | human B | old-street v7.4 | city v7.4 | quoted opening |
|---|---|---|---|---|---|
| dramatic verbs (砸/灌/劈/泼/猛/狠/直响/一阵/瞬间/抽/拧/扯/甩…) | 1.6 | 1.4 | **3.7** (ch01 **8.3**, ch07 7.6) | 1.5 | 3 tokens / 24 chars ≈ **125** |
| "一下" | 1.5 | 0.7 (book C 1.1) | **3.4** (ch01 **6.6**, ch07 7.6) | 0.7 | ch01: 算了一下/掂了一下/推了一下/晃了一下/顶一下/检查一下 |

Rules added (v7.6):
- Say it plainly: rain is rain; no "砸得木窗直响 / 砸在后颈上 / 雨声一下子灌进来";
  dramatic verbs ≤2–3 per chapter; prefer plain actions (下/落/打/漏/湿/推/拿/放/说/问/看).
- "一下" ≤2–3 per chapter: no 愣了一下/缩了一下/笑了一下/停了一下/掂了一下/推了一下/
  晃了一下/检查一下/响了一下; replace with concrete actions or results (她停在门口 /
  他估这摞有二十斤 / 他推窗框，窗框松了 / 她翻了一遍有没有漏).
- Weather opening at most half a sentence, in plain words ("傍晚下起雨来"), no 砸/灌/劈.
New audit fields: `yixia_per_1k`, `dramatic_per_1k` (threshold 2.5).  The v7.6 prompt is
being evaluated with a new adapter (v2m: 50 earlier human rows + 7 narration-voice
human rows, trained with causal + ending + dialogue prompt, 3 epochs).


## 9. v2m adapter + v7.6 prompt: plain speech, fewer "一下", no dramatic verbs (2026-12-23 12:45)

- v2m data = 50 earlier human rows + 7 narration-voice human rows (events + plans +
  causality, low tactile density); user prompt = v7.4 (dialogue + causality + ending);
  3 epochs / 171 batches.
- v7.6 prompt = v7.4 + plain speech (rain is rain; dramatic verbs ≤2–3; plain actions),
  "一下" ≤2–3 per chapter (replace with concrete actions/results), weather opening at
  most half a sentence in plain words.
- Results (means):
  | metric | human | old street v7.4 | old street v2m+v7.6 | city v7.4 | city v2m+v7.6 |
  |---|---|---|---|---|---|
  | "一下"/1k | 0.7–1.5 | 3.4 | **0.5** | 0.7 | **0.6** |
  | dramatic verbs/1k | 1.4–1.6 | 3.7 | **0.8** | 1.5 | **0.3** |
  | grim/narration | 1.9–2.1 | 9.4 | 10.9 | 5.0 | 8.8 |
  | sensory/narration | 5.0–6.5 | 13.4 | 14.3 | 6.6 | 9.7 |
  | `V了V`/10k | 5.3–14.5 | 28.9 | 37.0 | 14.3 | **11.0** |
  | chapter-end summary | 3.8–4.6% | 0/8 | **0/8** | 0/3 | **0/3** |
  | dialogue % | 27–29 | 47.4 | 44.9 | 41.8 | 53.0 |
  | mean turn | 16–18 | 12.2 | 13.2 | 12.7 | **16.3** |
  | turns/chapter | 15–18/1k | 41.1 | 32.6 | 41.3 | 45.0 |
  | adjacent short turns/1k | 1.7–3.2 | 7.0 | **3.2** | 5.6 | **2.3** |
  | `没+action`/10k | 1.1–1.3 | 15.3 | 8.9 | 11.1 | 7.5 |
- The quoted opening becomes: "傍晚下起雨来，林晚正把门口那箱新到的旧书往里搬。雨下到天黑，后墙那扇木窗开始漏，水顺着窗框往下走……"
- Status: plain speech, causality, ending fix, lower grime/sensory, adjacent short turns
  are now simultaneously met; the open item is **turn count** (32–45/chapter vs human
  15–18/1k) → dialogue share 45–53%; old-street `V了V` 37 and `没+action` 8.9 remain high.
  1221 currently mounts `adapter-v2m-a18` (health 200).
- A follow-up v7.7 test put an entire 12-turn human dialogue excerpt into the prompt
  to anchor turn count.  It did not reduce turns (old street 35.5/chapter, dialogue
  40.7%; city 54.3/chapter) and worsened several old-street measures; five short
  standalone scenes averaged 31.4 turns/chapter, mean turn 9.9, `V了V` 32.6.  Prompt
  rules reliably control causality, endings, plain speech, "一下", dramatic verbs and
  tactile density, but cannot control turn count; that would need training, decoding
  or a post-pass.
- Files: `overnight/V2M_EVAL.md`, `overnight/V76_SAMPLES.md` (in the private training
  workspace; public docs mirror the metrics).


## 10. Outline-only long test (10k chars, temp 0, no skills) — first round: none pass (2026-12-23 14:15)

User set a stricter acceptance protocol: romance only (rebirth / urban / harem all fine);
one fixed outline; the writer receives **only the outline** (no skills, no banned-word or
style rules), temperature 0; each generation must be **≥10,000 Chinese characters**
(the opening of a 1M-word novel).  I judge first (cause/effect, templates, "一", nuanced
thought, dialogue, reading feel, repetition), then the user reads and approves.

Outline: `romance_reborn_v2` — a 2013 college-rebirth campus romance with three female
leads, 8 chapters.  OpenCode bare caps at 3–4k chars per call even with high
`max_tokens`, so the 10k test calls the same 1221 model directly with only the outline
(no system prompt), temp 0, max_tokens 30000; outputs were 10.8–13.7k chars.

| version | 一/1k | turns/1k | dialogue% | mean turn | adj short | 没+action | VV | 一下 | dramatic | 一X | template | max 5-gram | max 8-gram |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| human A / B | 18.9 / 18.6 | 15.4 / 17.7 | 27.4 / 28.8 | 17.9 / 16.2 | 1.7 / 3.2 | 1.3 / 1.1 | 5.3 / 14.5 | 1.5 / 0.7 | 1.6 / 1.4 | 1.9 / 2.0 | 0.8 / 0.7 | 4–5 | 2 |
| stock (base) | 26.9 | 35.7 | 48.0 | 13.4 | 6.8 | 10.2 | 67.3 | 1.7 | 2.4 | 3.8 | 3.4 | 8 | 4 |
| v2h-a12 | 22.3 | 38.9 | 44.9 | 11.5 | 11.2 | 4.6 | **17.6** | 1.6 | 3.2 | 3.4 | **2.4** | 6 | 3 |
| v2l-a18 | 22.6 | 46.3 | 48.2 | 10.4 | 14.4 | 9.3 | 32.2 | 2.6 | 2.1 | 3.6 | 3.1 | 9 | 5 |
| v2m-a18 | 22.8 | 35.4 | 49.3 | 13.9 | 5.5 | **2.5** | 67.1 | **1.1** | **0.9** | **2.2** | 3.0 | 8 | 6 |

Evidence: all four open with the identical sentence "陈默是被一股馊味熏醒的。"; stock,
v2m and v2l all end with a reflection ("心里想 / 心里默默 / 忽然觉得"), only v2h ends on an
action; templates repeat heavily (`愣了一下` ×9 in stock, ×13 in v2l; `陈默看着她` ×8,
`陈默笑了笑` ×7, `看着她的背影` ×6 in v2m; `苏青禾在旁边` ×8 in v2l).  Human 12k windows
top out at 4–5 repeats of a 5-gram and 2 of an 8-gram.

Verdict: **none passes**.  Training has a limited effect (v2h cuts VV 67→17.6 and
templates 3.4→2.4; v2m cuts 没+action 10.2→2.5, 一下 1.7→1.1, dramatic 2.4→0.9, 一X 3.8→2.2,
adjacent short turns 6.8→5.5), but opening, ending, VV, templates and turn count are still
the base model's habits; the v7.x gains were mostly prompt rules rather than learned style.
Next: stop adding prompt rules; retrain with longer (2–4k) template-free/causal/thought-rich
human rows (150–300) or distil the passing v7.6/v7.8 drafts; more epochs/alpha; the
outline-only 10k run becomes the sole acceptance test.


## 11. v3 retrain: outline-only long human chapters (2026-12-23 15:10)

Diagnosis: v2m was trained with long style-rule prompts (v7.4) while the bare test gave
only an outline, so training and test distributions did not match; training windows were
also 500–800-char dialogue-heavy.  v3 fixes this:

- 74 romance rows: 40 whole human chapters (1.2–2.6k chars, 8 each from five romance
  books) + 34 short v2h romance rows; **user prompt = outline only** (book + characters +
  120–180-char chapter outline + "write this chapter, ~X chars"), no style/banned-word
  rules; outlines generated from the text by the base model.
- 1 epoch / 74 batches / max_len 3072 / target 80,842 tokens; ~15.5 min.
- Same 10k outline-only temp-0 test:

| version | 一/1k | turns/1k | dialogue% | mean turn | ≤8-char% | adj short | 没+action | VV | 一下 | dramatic | 一X | template | max 5g | max 8g | ending summary |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| human A/B | 18.9/18.6 | 15.4/17.7 | 27/29 | 17.9/16.2 | 33/42 | 1.7/3.2 | 1.3/1.1 | 5.3/14.5 | 1.5/0.7 | 1.6/1.4 | 1.9/2.0 | 0.8/0.7 | 4–5 | 2 | 3.8–4.6% |
| stock | 26.9 | 35.7 | 48.0 | 13.4 | 44.9 | 6.8 | 10.2 | 67.3 | 1.7 | 2.4 | 3.8 | 3.4 | 8 | 4 | 2/8 |
| v2m-a18 | 22.8 | 35.4 | 49.3 | 13.9 | 41.6 | 5.5 | 2.5 | 67.1 | 1.1 | 0.9 | 2.2 | 3.0 | 8 | 6 | 2/8 |
| v3-a12 | 26.0 | 48.0 | 53.7 | 11.2 | 57.4 | 15.5 | 6.2 | 42.8 | 1.9 | 2.4 | 2.9 | 2.7 | 8 | 4 | 1/8 |
| v3-a18 | 22.9 | 37.6 | 48.8 | 13.0 | 47.0 | 7.9 | 9.2 | 36.3 | 1.3 | 2.6 | 3.0 | 2.6 | 5 | 4 | 3/8 |
| **v3-a24** | 25.0 | 40.2 | 48.8 | 12.1 | 49.1 | 9.3 | 9.2 | **23.1** | **1.4** | **1.5** | 2.8 | **1.2** | 6 | 4 | **1/8** |

v3-a24 is the best raw-style adapter so far: template 1.2/1k (stock 3.4; human 0.7–0.8),
`V了V` 23.1 (stock 67; human 5.3–14.5; v2h-a12 17.6 lowest), dramatic 1.5 and 一下 1.4
inside human range, ending summaries 1/8 (stock/v2m 2–3/8), and the prose contains
concrete old debts ("嘴贱税" 5 mao, three meals owed) and mouth-hard/soft-heart beats.
Still failing: 一/1k 25.0 (human 18.6–18.9), dialogue fragmentation (40.2 turns/1k,
49.1% ≤8-char, 9.3 adjacent short turns, 48.8% dialogue, mean 12.1), sentence mean 58.4
(human 36–45), 没+action 9.2, grime 6.6, and 5/8-gram repetition 6/4 (human 4–5/2:
`忽然想起来上一世` ×6, `苏青禾瞪他` ×5, `陈默嘿嘿一笑` ×4, `抿了抿嘴` ×4).  Alpha trend
24 > 18 > 12; next: alpha 30/36, a second epoch, and targeted fixes for 一 density,
dialogue fragmentation, sentence length, 没+action and repeated lines.  1221 mounts
v3-a24 (health 200).


## 12. v4 (long-turn dialogue data): short Q&A survives; SFT ceiling (2026-12-23 16:15)

v4 data = 40 whole human chapters + 34 long-turn human dialogue windows (dialogue 30.4%,
turn mean 20.0, ≤8-char 24.8%, adjacent short turns 1.0, VV 4.8, template 0.1; v2h short
rows removed), outline-only prompts, 2 epochs/148 batches.

| version | chars | 一/1k | turns/1k | dialogue% | mean turn | ≤8-char% | adj short | 没+action | VV | template | max 5g | max 8g | short Q&A runs (≥3 consecutive ≤10-char turns) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stock | 13663 | 26.9 | 35.7 | 48.0 | 13.4 | 44.9 | 6.8 | 10.2 | 67.3 | 3.4 | 8 | 4 | 35 (longest 9) |
| v3-a24 | 13012 | 25.0 | 40.2 | 48.8 | 12.1 | 49.1 | 9.3 | 9.2 | 23.1 | 1.2 | 6 | 4 | 43 (longest 11) |
| v4-a18 | 12163 | 24.0 | 40.5 | 50.0 | 12.3 | 46.9 | 8.4 | 9.9 | 43.6 | 1.9 | 8 | 4 | 34 (longest 11) |
| v4-a24 | 20257 | ~24 | 40.1 | 56.8 | 14.2 | 42.2 | 6.3 | 3.9 | 27.6 | 3.3 | 12 | 6 | 44 (longest 13) |
| v4-a30 | 15442 | ~24 | 43.6 | 47.4 | 10.9 | 52.1 | 11.3 | 7.8 | 40.2 | 2.4 | 22 | 9 | 61 (longest 10) |

- v4-a24 has the best dialogue stats so far (adj 6.3, mean turn 14.2, ≤8-char 42.2, sentence
  38.7, 没+action 3.9, VV 27.6) but wrote 20.3k chars and repeated more (max 5-gram 12,
  8-gram 6); v4-a18 is shorter and has the best endings (6 action/1 dialogue/1 summary),
  but 34 short-Q&A runs; v4-a30 is worst (22/9 repeats, 61 runs).
- **Short Q&A is not fixed** by more long-turn SFT data: examples remain ("你确定？/确定。/
  那我要吃红烧肉，大份的。/行。/还要吃糖醋排骨。/行。").
- Self-critique demo: with the audit report + draft, v4-a24 as editor copied the draft
  verbatim; stock as editor converted all direct speech to indirect narration (0 turns).
  This base model cannot self-edit on instruction; self-reflection needs a stronger editor
  model or training (DPO/RFT/self-critique traces).
- Conclusion: SFT changes the lexical layer (templates/VV/endings/一X) but not dialogue
  rhythm (short Q&A / turn count).  Next: preference optimization (DPO/RFT), rejection
  sampling (temp>0 multiple candidates → metric+human selection → SFT), or de-prompted
  distillation of the v7.6/v7.8 prompted drafts; each still validated by the outline-only
  10k temp-0 test.  v4-a24 is mounted (health 200).


## 13. Gemini web second-opinion review (2026-12-23 16:52)

The v4-a18 10k outline-only draft was sent to Gemini web (Pro) with a six-part review
brief (causality, templates, dialogue, thought, openings/endings, gap to human books),
asking for ≥12 quoted problems + 1–10 scores + top-3 fixes + verdict.

Scores: human-likeness **3.5**, dialogue **3.0**, description **4.0**, causal coherence
**3.5**, nuanced thought **2.5** — verdict: "draft only, not a finished opening".

Most useful findings (verified by counting):
- **Catchphrases / relationship memes** (a layer our template metric missed):
  `会算账` ×4, `欠一顿饭` ×10, `福星` ×3, `心里默默算了一笔账` ×3, `心里咯噔` ×3,
  `慢走不送` ×2, `联名信` ×4, `营业执照` ×3, `吃醋` ×5, `脸一红` ×4, `瞪了他一眼` ×4,
  `愣了一下` ×5.
- **Causal/motivation gaps**: deal terms jump from 5% to 70/30 without setup; the
  heroine preps licences and a 12-shop joint letter with fingerprints (god's-eye view);
  the protagonist partners with the woman who ruined him last life without hesitation.
- **"Accounting" reads like Excel/customer service**, not lived conflict; the female
  lead talks like a legal intern.
- **Thoughts are labels** (`心里默默…`, `心里咯噔…`); jealousy is a three-piece set
  (step halts / glare / blush); no guilt, testing, fear of exposure.
- Standard "rebirth wake-up + stale smell + ex's breakup text + Nokia date" opening;
  chapter ends mostly land on a summary (`心里默默算账 / 先把外卖做起来`) instead of a hook.

Gemini did not see the outline, so the 5%→70/30 jump is partly outline-driven, but the
missing setup and the invented licences/letter are the model's.  This review motivated
(a) adding 3/4/6-gram catchphrase checks to `long_audit.py`, (b) a v5 distillation run
(de-prompted style-guided drafts + thinking draft + human long chapters), and
(c) preparing catchphrase/relationship-meme negatives for a DPO/rejection-sampling pass.


## 14. Adapter soup, collapse detection, and long-form direction (2026-12-23)

### Collapse ("崩") detection
Exporting the same checkpoint at different LoRA alphas can produce stable prose or
catastrophic repetition. Added to the audit: duplicate paragraphs, longest repeated span
(16-char windows extended), `repeat_spans_40`, `collapse` flag. Examples from one 10k run
batch: v6-a24 `0 dup / 20-char max`, v7-a18 `105 dup / 600-char max`, v7-a24 `3 dup /
87-char`; alpha sweeps are non-monotonic (v7 a12/a16 clean, a18 collapses, a20/a24 mild),
and simple LoRA-B norm thresholds do not explain it (data x alpha x run interaction).

### Adapter soup (LoRA-only, base untouched)
Averaging matched LoRA tensors from two human-corpus SFT runs beat every single run on
the 10k outline-only test:
- `merge5 = 0.5 v6-a24 + 0.5 v3-a24`: 9,441 Chinese chars; short-Q&A runs 26, adjacent
  short pairs 7.3/1k, template 1.8/1k, VV 19.1/10k, 一X 1.8/1k, 一X 1.3/1k,
  5-gram 5, 0–1 duplicate paragraph, 0/8 summary endings. Gemini: 4.5/4.0/4.5/4.0/3.5.
- `merge9 = 0.7 v6-a24 + 0.3 v3-a24`: **12,261 Chinese chars / 15,925 chars**; short-Q&A
  runs 26 (longest 6 turns), adjacent short pairs 6.0, mean turn 14.6, ≤8-char 41.8%,
  template 1.5, 一X 2.9, 一下 1.1, sentence 36.6, 5-gram 6, 0 duplicate paragraphs,
  longest repeat 31 chars, 0/8 summary endings. Gemini: 4.0/4.2/4.5/3.8/3.5 (still
  "draft only": contract reversals, timeline slips, tool-like characters).
- Other blending weights (v6:v3 = 6:4, 4:6, 7:3; v6+v4, v6+v3+v4) were worse; keeping
  the 0.5–0.7 v6 share is the sweet spot.

### Long-form / volume direction
Train data so far is single chapters (1.8–2.6k chars) + dialogue windows (0.4–0.8k), so
one-shot 10k has no explicit cross-chapter supervision. Evidence: merge9 one-shot has
0 repeats, but chapter-by-chapter generation (previous chapter fed back) produced
17,774 chars with worse rhythm (49 short-Q&A runs, duplicate 2, longest repeat 125).
Plan: (a) human-only long-form rows — 30 continuation pairs (previous chapter text →
next human chapter) and 30 two-chapter arcs from the same five romance books;
(b) warm-start from merge9 with low LR, gradient checkpointing for ≤7k-token rows;
(c) a volume pipeline: volume outline → per-chapter brief → previous chapter end +
rolling summary ledger → generate → automatic duplicate/short-Q&A audit + retry →
summary appended to ledger. Volume-level target is 40–80 chapters (100k–300k chars),
with continuity checked separately from prose metrics.

### Issue #1 suggestions (JordiPosthumus) — status
- Verified: per-sample loss gave short dialogue windows ~4.2x per-token gradient weight
  vs full chapters (386 vs 1,613 target tokens in v6). Token-normalized loss (v7) improved
  adj/turn/sentence but was less stable and did not fix short Q&A (a18 collapsed).
- Cosine + weight_decay 0.02 (v8) did not prevent collapse (a24 36 dup, a20 27 dup).
- Chat/think mismatch did not affect our 10k eval: it passes `thinking=false` and reports
  `reasoning_tokens=0`; the old `gen_outputs.py` default was changed to `chat`.
- Gradient-checkpoint and attention-impl switches were added to `trainer/stage.py`
  (`train.grad_checkpoint`, `train.attn_impl`); warm-start and negative-weight support
  were added, and a fixed LoRA-init seed was introduced.
- On-policy DPO + KL (the main suggestion) is not implemented yet; v9/v10 negative-row
  experiments (model-generated rejects) failed and are not used for the current adapter.


## 15. Stock baseline, blind A/B, and the "account-book dialogue" failure (2026-12-24)

### What the LoRA actually changes vs. the untuned base
Same fixed outline, outline-only prompt, temperature 0, no style rules; only the LoRA adapter differs.
The base (`stock`) already produces the "算账/协议/抽成" motif: in one 10k sample, `算账` 9.5/10k chars,
`账` 28.5/10k, `协议` 18.3/10k; `merge9` gives 9.0 / 29.4 / 17.1 — essentially unchanged.
What the LoRA *does* move is surface rhythm: template 3.4 -> 1.5 per 1k, VV 67.3 -> 28.5 per 10k,
short-Q&A runs 35 -> 26, duplicate paragraphs 2 -> 0, summary endings 1 -> 0. But dialogue share rises
48.0% -> 51.3% (human ~27%), and psych/sensory word rates do not improve (4.2/4.9 -> 3.7/4.4 per 1k).

### Blind A/B rather than labelled reviews
A tagged fair review (telling the reviewer which sample was base vs LoRA) scored stock higher
(5.0/5.5/5.0/6.0/4.5) than merge9 (4.5/5.0/4.0/5.0/3.5). Repeating it **blind** (A = stock, B = merge9,
same outline) reversed the result: merge9 6.5/6.5/6.0/6.0/6.0 vs stock 5.5/5.5/6.0/5.0/5.0; reviewer
picked merge9 ("B has the drive of a web-novel opening; A reads like an outline handed in").
Lesson: identify/expectation bias is large; use blind A/B against stock for acceptance.

### The remaining failure is domain/data, not only SFT mechanics
Blind review's common criticism: "the whole rebirth/revenge/romance tension is reduced to public
price-haggling plus mechanical triangle jealousy; 10k chars read like one scene restaged eight times".
User feedback matches: short question -> short answer "account-book" exchanges
("还没，在算账。" / "算什么账？" / "算你请我吃的那顿饭值多少钱。").
The fixed outline is a business/rebate/contract revenge plot, while the five romance books used for
training contain almost no business negotiation scenes (`算账` ~0/10k in 40 human chapters).
The model therefore invents business dialogue from the outline itself, in short Q&A form.

### Next experiment (v16)
Mine **human business/negotiation** material from three of the 17 corpus books
(`都重生了谁谈恋爱啊`, `亏成首富从游戏开始`, `我的26岁女房客`): selected 26 chapters and
36 long-turn dialogue windows with business-keyword density 80–325/10k, short-Q&A pairs
0–8/10k, mean turn 22–34, template ~0, VV 0–23. Train on these plus the narration/psychology
rows (v14) and v6/merge9 surface stability, then evaluate by **blind A/B vs stock** and
user-experience metrics (shortQ->A pairs, `算账/账/协议/抽成`, psych/sensory, dialogue share).
If this still produces the account-book rhythm, the next step is preference optimisation
(DPO/SimPO with human business dialogue as chosen and current account-book outputs as rejected).


## 16. Blind A/B against stock and against each other; business-domain rows (2026-12-24)

Blind A/B (outline included, identities hidden):
- **stock vs merge9**: merge9 6.5/6.5/6.0/6.0/6.0; stock 5.5/5.5/6.0/5.0/5.0; reviewer chose merge9
  ("B has the drive of a web-novel opening; A reads like an outline handed in"). So the LoRA does
  help human-likeness/dialogue/causality/thought by about one point; the labelled reviews were biased.
- Common problem: "rebirth/revenge tension flattened into low-dimensional arithmetic plus a
  repetition machine"; `算账` = public price-haggling / contract edits; "8 chapters feel like the same
  scene under three lighting changes".

First business-domain run (v16): 26 business chapters + 36 business dialogue windows from
`都重生了谁谈恋爱啊`, `亏成首富从游戏开始`, `我的26岁女房客`, mixed with the v13 narration/psychology
rows. It reduced the motif (`账` 29.4 -> 16.1/10k, `协议` 17.1 -> 14.5, `红烧肉` 8.2 -> 0.8),
raised sensory words (4.4 -> 6.2/1k) and beat merge9 in blind A/B (6.0/6.0/6.0/5.5/5.5 vs
5.5/5.5/5.0/4.5/4.5), but short Q->A pairs exploded (38.3 -> 71.5/10k) and dialogue share/template
rose (50.3%, 3.9/1k). Hypothesis: the 36 Q&A-dense business dialogue windows over-taught
question-answer rhythm. v17 therefore keeps the 26 business chapters + narration/psychology rows,
drops the business windows, and warm-starts from merge9.


## 17. The short-Q&A trade-off and warm-start fragility (2026-12-24)

The v16 business run beat merge9 in blind A/B (6.0/6.0/6.0/5.5/5.5 vs 5.5/5.5/5.0/4.5/4.5) and cut the
business motifs, but short Q->A pairs rose to 71.5/10k. Follow-ups:
- v17 (business chapters only, no business windows, warm-start from merge9) collapsed: 28 duplicate
  paragraphs, 600-char repeat, 18,750 chars, short Q->A 57.1/10k.
- merge17 (0.5 merge9 + 0.5 v16) collapsed: 40 duplicate paragraphs, 600-char repeat, short Q->A 42.8.
- merge18 (0.3 merge9 + 0.7 v16): stable but short Q->A 77.9/10k, adj 16.8.
- v16-a20: 10,858 chars, short Q->A 68.2, template 3.6, 2 summary endings.
Short Q->A is stubborn: stock 47.6, merge9 38.3, v14 41.9; business data pushes it to 68-78/10k.
Warm-starting from merge9 and continuing training (v13, v17, merge17) collapses easily; v16's
balanced blend did not collapse but inherited the Q&A problem.
Next: a from-scratch run (v18) on 73 narration chapters + 16 psychology windows + 10 dialogue windows
+ 26 business chapters (no business windows), 2 epochs, lr 1.5e-4; if short Q->A stays high, the
next step is preference optimisation (SimPO/DPO with human business/narration as chosen and current
short-Q&A outputs as rejected), since SFT alone trades description/psychology against Q&A rhythm.


## 18. Trade-off map and from-scratch runs (2026-12-24)

Short-Q&A pairs per 10k (human 12.8; stock 47.6; merge9 38.3; v14 41.9; v16 71.5; v18 from scratch,
no business windows, 2 epochs: see below). Blind A/B:
- merge9 vs stock: 6.5/6.5/6.0/6.0/6.0 vs 5.5/5.5/6.0/5.0/5.0 (merge9).
- v16 vs merge9: 6.0/6.0/6.0/5.5/5.5 vs 5.5/5.5/5.0/4.5/4.5 (v16; "more like a serial that can be saved").
- Common critique of all: rebirth/revenge tension reduced to public price-haggling and mechanical
  triangle jealousy; "10k chars read like one scene restaged eight times".
Warm-start fragility: v13 (44 dup/600), v17 (28/600), merge17 (40/600) collapsed; v16's balanced
0.5 v14 + 0.35 v6 + 0.15 v3 blend did not, but inherited Q&A-heavy rhythm. From-scratch v14 was
mildly stable (3/85); v18 (73 chapters + 16 psychology + 10 dialogue + 26 business chapters, no
business windows, 2 epochs, lr 1.5e-4, seed 20261224) is the current test of the "no warm-start"
route; v19 (v16 data incl. business windows, from scratch) and v20 (business chapters as
continuation prompts instead of event briefs) are queued. If short Q&A remains high, the next lever
is preference optimisation (SimPO/DPO) rather than more SFT.


## 19. SFT bottleneck on short Q&A (2026-12-24)

Short Q->A pairs per 10k chars across the same fixed outline: human 12.8, stock 47.6, merge9 38.3,
v14 41.9; every business-domain variant is much higher: v16 71.5, v17 57.1 (collapsed 28 dup/600),
v18 90.4 (from scratch, 26 business chapters, no windows; later chapters shrink to 600-1,400 chars),
merge18 77.9, v16-a20 68.2, v20 82.4 (business chapters as continuation prompts, no event briefs).
Removing event briefs (v20) or warm-starting (v18) did not lower short Q&A, while business data
reliably lowers `账`/`协议`/`红烧肉` and raises sensory detail and blind-review scores (v16 beat
merge9 6.0/6.0/6.0/5.5/5.5 vs 5.5/5.5/5.0/4.5/4.5). Conclusion: SFT on the available human data
cannot simultaneously achieve low short-Q&A and strong description/psychology; the remaining lever
is preference optimisation (SimPO/DPO with human business/narration as chosen and current
short-Q&A outputs as rejected), or accepting the trade-off (merge9 for rhythm, v16 for description/
psychology) with a volume pipeline that detects and regenerates Q&A-heavy chapters. Extra business
rows (20 chapters + 24 windows, prepared as v21) remain a fallback.


## 20. Negative human short-Q&A rows (v22) and the fallback set

v22 adds 24 human dialogue windows with high short-Q&A density (41-82 pairs/10k) to the 125-row
positive mix, with loss weight -0.15 (unlikelihood-style negative CE, not model-generated text),
trained from scratch for 2 epochs (298 batches, lr 1.5e-4). The aim is to push down the
"account-book" Q&A rhythm without giving up the description/psychology gains of v16. A v21 set of
20 extra business chapters + 24 business windows is also prepared as the "more business data"
fallback. If unlikelihood does not move short Q&A, the fallback is preference optimisation
(SimPO/DPO) or accepting the merge9 (rhythm) vs v16 (description/psychology) trade-off.


## 21. Negative-weight experiment fails; repair pass as practical fallback

v22 (125 positives + 24 human high-short-Q&A windows at loss weight -0.15, from scratch, 2 epochs)
came out worse: 15,221 chars, 105.8 short-Q&A pairs/10k (the worst of all runs), 20 duplicate
paragraphs/224-char repeat, 75 short-answer runs, adj 17.4, psych 5.7. Negative CE did not suppress
short Q&A; all SFT variants (warm start, from scratch, business windows on/off, continuation
prompts, negative human rows) have now been tried. The remaining options are preference optimisation
(SimPO/DPO) or a practical pipeline: merge9 (best blind score, 38.3 short Q&A) or v16 (better
description/psychology) followed by a one-pass repair that expands short Q&A exchanges and adds
action/psychology while preserving plot, plus the volume writer's short-Q&A retry.


## 22. Per-chapter repair as a practical pipeline (blind wins) and offline DPO attempt

A per-chapter rewrite pass (keep chapter titles/plot/figures/amounts/timeline; expand short Q&A into
long turns; add action/object/sensory/psychology; rewrite each chapter separately; no whole-text
pass because that dropped chapter 8 and copied the original) was tested on merge9 and v16:
- merge9 + repair: 16,166 chars; short Q&A 38.3 -> 26.0/10k; adj 6.0 -> 3.8; dialogue 51.3 -> 37.7%;
  psych 3.7 -> 4.1; sensory 4.4 -> 7.9; template 1.7; VV 28.5 -> 37.1; 0 duplicates/0 summary.
  Blind A/B vs merge9: 5.5/5.5/6.0/4.5/5.0 vs 5.0/5.5/4.5/4.5/4.0, chose repaired B.
- v16 + repair: 18,034 chars; short Q&A 71.5 -> 51.6; dialogue 50.3 -> 35.7%; sensory 6.2 -> 10.1;
  business motifs lighter (账 14.4/协议 11.6/红烧肉 1.7); blind vs v16: 6.0/5.5/6.0/4.5/5.5 vs
  5.5/5.5/5.0/4.5/5.0, chose B.
- repair_v2 (forced rewrite/length cap) was shorter (13,710; VV 29.2) but still copied chapters
  1/5/7/8 verbatim and lost narrowly to repair_ch (5.0/5.0/4.5/4.0/4.0 vs 5.5/5.0/5.5/4.0/4.5);
  repair_v3 added amount/timeline fixes (14,799; short Q&A 27.7; VV 32.4).
- Common critique remains "outline as a shot list": 算账/送汤/吃醋/协议 loops; money/timeline
  contradictions; antagonists and heroine give in too fast. Repair is a two-pass pipeline, not a
  single LoRA generation; single-shot acceptance still needs preference optimisation.
- Offline DPO attempt: 29 pairs (human chosen vs merge9 rejected) were scored via the server's
  `/v1/completions` echo logprobs under adapter and stock. Raw logp gives human -2.6..-3.0 vs
  merge9 -0.4..-0.8 (s<0.3, no gradient); reference-centred Delta_ref=(aw-aw_s)-(al-al_s) ~ +0.05
  gives s~0.51 and weights chosen 1.25 / rejected -0.25. A warm-started v16 run using these fixed
  weights (217 rows, lr 1e-5, 1 epoch) is the offline DPO approximation; true pair-loss SimPO/DPO
  with a reference model remains the principled single-shot route.


## 23. True pair-loss DPO/SimPO implementation (2026-12-24)

The ring pipeline was extended with a preference mode (`train.pref`): each pair runs chosen (w) then
rejected (l); rank 3 computes average log-probs, s = sigmoid(beta * ((avglogp_w - ref_w) -
(avglogp_l - ref_l))), loss = -log s + lambda * CE_w; gradients are (lambda + s*beta)/accum on
chosen and -s*beta/accum on rejected. Reference log-probs come from the stock model via
`/v1/completions` echo and are stored per batch (`ref_avglogp`). The run warm-starts from v16 with
gradient checkpointing; 29 human-chosen vs merge9-rejected pairs (6 overly long pairs dropped),
2 epochs = 54 pairs, 4 pairs/accum = 14 steps, lr 1e-5, beta 0.5, lambda 1.0. A 4-pair smoke test
passed (loss 3.39/3.21). This is the first real pair-loss preference run; earlier fixed-weight
offline DPO failed (11,323 chars, short Q&A 70.7, 5 duplicate paragraphs/93-char repeat, 5 summary
endings). Results will be compared against v16/merge9 blind.
