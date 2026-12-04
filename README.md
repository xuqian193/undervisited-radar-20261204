# Undervisited Radar: Rank the Next Roblox Breakout

A forecaster for the make.fun bounty
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4` ($500).
It reads one snapshot of Roblox game records and writes a ranked shortlist
of the games under 25,000 visits most likely to pass 100,000 visits within
the following 30 days.

## Running it

Node 22, no dependencies, no network, deterministic. The harness mounts one
snapshot per run:

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output node main.ts
```

Every `*.in` file in the input directory gets a matching `*.out` file with
`{"ranked": ["g123", ...]}` — at most 10 ids, or an empty list when the week
looks like one where nothing breaks out. A single case runs in well under
0.1 s (the cap is 2 s).

## How it works

The hidden snapshots are simulated weeks of four kinds — quiet (2–4
breakouts), normal (4–8), viral (11–18) and none — and the kind of week is
visible in the data before any game is ranked.

**Week type from platform drift.** For the big games (25,000+ visits, which
can never be picked), take the median of second-half / first-half daily
visits. On the kit's 12 practice snapshots this separates the week kinds
cleanly: no-breakout weeks 0.84–0.87, quiet 0.92–0.97, normal ~1.00, viral
1.20–1.25. The list length follows the drift: under 0.90 the answer is an
empty list (in a week where nothing breaks out, any pick scores 0); under
0.985 the top 3; under 1.10 the top 6; otherwise the top 10. Short lists in
quiet weeks matter — with only 2–4 breakouts, extra picks dilute the score
faster than they add hits.

**Ranking: a 21-feature logistic regression**, fitted on all 12 practice
snapshots (2,300 eligible games, 71 breakouts; fitting code in `fit.py`).
The features are the game's current level (mean of its active days only,
so a new launch is not diluted by pre-release zeros), a clipped log-linear
growth slope shrunk toward zero for short histories, the last-7-day slope,
favourite share, session length, log days since release, a new-launch flag,
rise consistency, last-day and max-day shares, a burst term, the platform
drift, the gap between what is still needed (100,000 − visits) and 30 days
at the current level, log visits, recent momentum (last-3 / last-7 days),
and interactions of slope with favourites, session length, history length
and level. Two things the practice data taught us:

- Growth does not compound. A raw exponential projection explodes and is
  dominated by false positives, so the model scores the gap to 100k at the
  current level instead of extrapolating the slope.
- Single-day spikes are a trap. An established game whose slope is high
  only because of one spike day that already faded never broke out
  (0 of 223 such games in the practice set). Those games are excluded
  outright: slope ≥ 0.08 with the last day under half the max day, or a max
  day ≥ 1.5× the second-biggest day with the last day under 0.9× the max.
  Genuine growers repeat their best day or are still sitting on it.

Some breakouts are unknowable — games flat at the snapshot that only start
rising in the 30 days after it. The model does not chase them.

## Validation (measured on this code)

- `makefun grade-local` (process driver) on the kit's 13 public examples:
  **84/100, 11 of 13 cases pass**, L1 regrade reproduced byte for byte.
  Per case: ex1 1.00, p03 0.77, p04 0.49, p05 0.49, p06 0.54, p07 0.57,
  p08 0.86, p09 0.69, p10–p12 1.00 (empty lists); p01 0.00 and p02 0.23
  fail. Both failures are 2-breakout quiet weeks, where one miss costs the
  case — the same known weakness as the model's leave-one-out run.
- Leave-one-snapshot-out (refit on 11 snapshots, tested on the held-out
  one, same pick rule; per-case table in `loso.json`, produced by running
  `fit.py`): **10 of 12 pass, 80/96 points** (p01 0.00, p02 0.23, p03 0.77,
  p04 0.60, p05 0.49, p06 0.54, p07 0.54, p08 0.85, p09 0.65, p10–p12 1.00).
- Simple baselines on the same 12 snapshots pass far fewer cases (recent
  level 3/12, favourite rate 3/12 — see `baselines.out`).
- Two runs over the same inputs write byte-identical outputs.

## Files

- `main.ts` — the entry, hand-written; the fitted constants are embedded.
- `fit.py` — the fitting and leave-one-out evaluation code that produced
  those constants (development only, not part of the entry). Running it
  regenerates `weights.json` (the fitted MU/SD/W/intercept) and `loso.json`
  (the leave-one-out per-case scores).
- `MODEL-NOTES.md` — research notes: what the practice data showed.
  (Records the previous round's fit; see its addendum.)
- `LICENSE`, `.gitignore` — as supplied.
