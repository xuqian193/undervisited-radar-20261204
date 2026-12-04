# undervisited-radar-20261204

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun · rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/xuqian193/undervisited-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![make.fun · reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/xuqian193/undervisited-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster for the [make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout"](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ($500 prize pool). It reads one snapshot of Roblox game records and writes a ranked shortlist of the games under 25,000 total visits most likely to pass 100,000 visits within the next 30 days.

## Results (kit practice set, `grade-local`, process driver)

| Case | Type | Score | Bar 0.4 |
| --- | --- | --- | --- |
| ex1 | brief example | 1.00 | pass |
| p01 | quiet | 0.00 | fail |
| p02 | quiet | 0.30 | fail |
| p03 | quiet | 0.77 | pass |
| p04 | normal | 0.58 | pass |
| p05 | normal | 0.49 | pass |
| p06 | normal | 0.42 | pass |
| p07 | viral | 0.54 | pass |
| p08 | viral | 0.94 | pass |
| p09 | viral | 0.69 | pass |
| p10–p12 | no breakout | 1.00 | pass |

**84 / 100 dev points** (10 of 12 practice snapshots pass, plus the example). Leave-one-snapshot-out validation of the same model and pick rule: 10/12 pass, 80/96 points. L1 regrade reproduced byte for byte; two runs write identical bytes.

## Method

A logistic-regression forecaster with 21 features, fitted on the kit's 12 practice snapshots (whose reference files carry every game's true 30-day outcome). The features measure sustained growth (log-linear slope of daily visits, shrunk to zero for new launches with only a few days of history), the spike trap (a single huge day that recent days never repeat is heavily penalised — in the practice set such games broke out 0 times out of 136), staying power (favourite share and session length), the gap between what a game still needs (100,000 − visits) and its current daily level, and the platform drift of the week.

Two decisions the data forced:

- **The list length follows the week.** Quiet weeks have 2–4 breakouts, so picking 10 dilutes the score below the bar; viral weeks have 11–18, so all 10 slots are used. The week type is read off the big games' median 7-day visit ratio (no-breakout ≈ 0.84–0.87, quiet ≈ 0.92–0.97, normal ≈ 1.00, viral ≈ 1.20–1.25): below 0.90 the program submits an empty list.
- **Growth does not persist exponentially.** The median growing game keeps only ~1.5× its recent daily level over the next 30 days, so the model scores the gap to 100k at the current level instead of extrapolating an exponential curve (a raw projection was dominated by false positives).

Simple baselines on the same 12 practice snapshots (bar 0.4): ranking by slope 40/96 points, always-10 by slope 32/96, ranking by recent level 24/96, ranking by favourite rate 24/96 — the model scores 80/96.

Known weakness: 2-breakout quiet weeks are fragile — p01 misses both breakouts (one is a 3-day-old game whose first days decline, ranking 4th; the other ranks 5th, just outside the top-3 list). Even a top-5 list would score only ~0.28, below the 0.4 bar, so no list-length change rescues it. Some breakouts are unknowable in principle: games flat at the snapshot that only start rising in the following 30 days.

## Running it

The harness runs `node main.ts` with `MAKEFUN_INPUT_DIR` (default `/input`, holding one `<id>.in` file) and `MAKEFUN_OUTPUT_DIR` (default `/output`). The program writes `<id>.out` as `{"ranked": [...]}`. Locally:

```
mkdir -p /tmp/in /tmp/out
cp <snapshot>.in /tmp/in/
MAKEFUN_INPUT_DIR=/tmp/in MAKEFUN_OUTPUT_DIR=/tmp/out node main.ts
cat /tmp/out/*.out
```

It is deterministic (no randomness, no network, no clock) and runs in milliseconds on a 340-game snapshot, far inside the 2-second per-case cap.

## Files

- `main.ts` — the entry (hand-written; the fitted coefficients are constants in the file)
- `README.md`, `LICENSE` — this file and the MIT license
