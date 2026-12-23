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
   Model v2h-a12: 27 `没+action` per 10k chars (human 1.1–1.3), 22 `V了V`
   reduplicated actions (human 2–6), 22 body-part terms (human 4–4.6),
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
| `V了V` / 10k | 0 (0–7.2) | 5.2 (0–13.4) | >12: 1.5% / 12.6% |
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

Flag a chapter when any of: `没+action >10/10k`, `V了V >12/10k`,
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
| human A | 27.4 | 17.9 | 32.7 | 34.6 | 1.7 | 36.0 | 1.3 | 2.0 | 4.6 |
| human B | 28.8 | 16.2 | 41.7 | 31.9 | 3.2 | 44.9 | 1.1 | 5.9 | 4.0 |
| v2h-a12 · old prompt | 24.9 | 7.7 | 65.2 | 19.6 | 12.3 | 29.3 | 22.3 | 33.9 | 5.4 |
| v2h-a12 · v6 prompt | 34.9 | 12.6 | 42.2 | 27.4 | 4.5 | 42.8 | 9.3 | 19.7 | 4.5 |
| v2j-a12 · v6 | 35.5 | 12.4 | 40.3 | 21.6 | 4.6 | 39.2 | 6.3 | 29.7 | 0.9 |
| **v2j-a18 · v6** | **30.2** | **11.8** | **47.2** | **31.1** | **5.7** | **46.1** | **4.9** | **17.8** | **4.7** |
| v2j-a18 · v6.1 (ban V了V) | 35.4 | 10.4 | 47.8 | 30.2 | 7.5 | 37.9 | 15.4 | 13.1 | 3.5 |
| v2j-a24 · v6 | 36.4 | 12.1 | 45.1 | 28.0 | 6.4 | 53.8 | 7.6 | 26.6 | 4.5 |

Over-threshold chapters out of 8 (order: 没+action / V了V / turn<10 / adj short /
narration<30 / body>15): old prompt 7/6/8/8/4/0; v2h-a12-v6 4/6/0/3/1/1;
v2j-a12 2/5/2/3/1/0; **v2j-a18 2/6/2/4/2/0**; v6.1 4/3/4/4/1/0; a24 3/5/2/3/0/1.

Findings:
- A careful prompt fixes **quantity** (dialogue ratio, sentence length,
  `没+action`, body terms) but not **habits** (`V了V`, turn length): those need
  training data.
- Human-only v2j (50 rows: 28 earlier human highlights + 12 + 10 long
  multi-turn dialogue excerpts from the two books; 3 epochs) improves over
  v2h-a12 on every dialogue metric and on `没+action`, and is the best so far
  at alpha 18.
- Banning all `V了V` in the prompt (v6.1) lowers `V了V` 17.8 → 13.1 but raises
  `没+action` 4.9 → 15.4 and shortens turns 11.8 → 10.4 — the tic migrates.
  Do not ban a token class without replacement phrasing and training data.
- Still open: `V了V` 17.8 (human 2–6), turn mean 11.8 (human 16–18), ≤8-char
  turns 47.2% (human 33–41), adjacent short turns 5.7 (human 1.7–3.2).
  Next: add more long 20–40-char dialogue turns from human text, filter
  high-`V了V` human excerpts, and rerun the 8-chapter serial.
