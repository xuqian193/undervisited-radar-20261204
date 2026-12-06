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
looks like one where nothing breaks out. A single case runs in about
0.2–0.8 s wall-clock including interpreter start (the cap is 2 s).

## How it works

The hidden snapshots are simulated weeks of four kinds — quiet (2–4
breakouts), normal (4–8), viral (11–18) and none — and the kind of week is
visible in the data before any game is ranked.

**Week type from platform drift.** For the big games (25,000+ visits, which
can never be picked), take the median of second-half / first-half daily
visits; do the same over all games. The combined drift (the mean of the two
medians) separates the week kinds on the kit's 12 practice snapshots:
no-breakout weeks 0.85–0.88, quiet 0.93–0.98, normal 1.02–1.03, viral
1.21–1.27. The list length follows the combined drift: the answer is an
empty list only when both signals agree the week has no breakouts (big-game
median under 0.90 and all-game median under 0.92); under 0.997 the top 3;
under 1.122 the top 6; otherwise the top 10. Short lists in quiet weeks
matter — with only 2–4 breakouts, extra picks dilute the score faster than
they add hits. The ranking model itself still uses the big-game median as
its drift feature (feature 13); only the pick rule uses the combined drift,
because the combined statistic has a wider quiet/normal gap (0.042 vs
0.026) and classifies all 12 practice weeks correctly.

**Ranking: a 21-feature logistic regression blended with a ridge
regression**, both fitted on all 12 practice snapshots (2,325 eligible
games, 68 breakouts; fitting code in `fit.py`; the ridge refit is a
development script — closed-form solution, λ_rg = 1.0, target
log10(future30+1), same 21 features and standardization; see
MODEL-NOTES). The ridge model predicts log10(future30 + 1) on
the same 21 features and the same standardization, and its prediction is
turned into a breakout probability with the residual sigma (0.2712):
p_rg = Phi((pred − log10(max(100000 − visits, 1))) / 0.2712). The final
score is p = 0.67 · p_lr + 0.33 · p_rg. The two models are complementary:
the logistic weights spread over consistency, drift, gap, last-day share
and burst, while the ridge weights concentrate on gap (−0.68) and slope
(+0.42). The features are the game's current level (mean of its active
days only, so a new launch is not diluted by pre-release zeros), a clipped
log-linear growth slope shrunk toward zero for short histories, the
last-7-day slope, favourite share, session length, log days since release,
a new-launch flag, rise consistency, last-day and max-day shares, a burst
term, the platform drift, the gap between what is still needed (100,000 −
visits) and 30 days at the current level, log visits, recent momentum
(last-3 / last-7 days), and interactions of slope with favourites, session
length, history length and level. Two things the practice data taught us:

- Growth does not compound. A raw exponential projection explodes and is
  dominated by false positives, so the model scores the gap to 100k at the
  current level instead of extrapolating the slope.
- Single-day spikes are a trap. An established game (at least 5 active
  days) whose slope is high only because of one spike day that already
  faded never broke out (0 of 374 such games in the practice set). Those
  games are excluded outright (rule R6′): the last day under 0.6× the max
  day with raw slope ≥ 0.08; or a max day ≥ 1.3× the second-biggest day
  with the last day under 0.9× the max; or a max day ≥ 2.0× the
  second-biggest day regardless of the last day. Genuine growers repeat
  their best day or are still sitting on it.
- Very low-level games almost never break out: games averaging under 100
  visits/day over their active window broke out 2 of 979 times (0.2%) in
  the practice set, so they are excluded outright as well. This costs two
  practice breakouts (p04 g11256, level 72; p07 g75162, level 85) that
  were never in a picked top-k anyway.

Some breakouts are unknowable — games flat at the snapshot that only start
rising in the 30 days after it. The model does not chase them.

## Validation (measured on this code)

- `makefun grade-local` (process driver) on the kit's 13 public examples:
  **84/100, 11 of 13 cases pass**, L1 regrade reproduced byte for byte.
  Per case (checker scores): ex1 1.00, p01 0.30, p02 0.30, p03 0.77,
  p04 0.60, p05 0.49, p06 0.53, p07 0.70, p08 1.00, p09 0.84, p10–p12 1.00
  (empty lists); p01 and p02 still fail the 0.4 bar. Both failures are
  2-breakout quiet weeks, where one miss costs the case — the same known
  weakness as the model's leave-one-out run.
- Leave-one-snapshot-out (refit on 11 snapshots, tested on the held-out
  one, same pick rule; per-case table below is the ensemble LOSO):
  **10 of 12 pass, 80/96 points**, raw score sum 8.45 (p01 0.30, p02 0.30,
  p03 0.77, p04 0.60, p05 0.49, p06 0.53, p07 0.63, p08 1.00, p09 0.84,
  p10–p12 1.00), up from 7.67 for the logistic-only baseline.
  (`loso.json` is the `fit.py` logistic-regression single-model baseline
  LOSO — p07 0.54, p08 0.85, p09 0.65 — for comparison, not the ensemble
  LOSO.) Treat the
  LOSO 80/96 as an optimistic upper bound, not an honest generalization
  estimate: the drift thresholds, spike rule, strong shrinkage, 21-feature
  set and lambda 0.05 were all fixed after looking at the same 12
  snapshots, and the model was selected as the best of ~70 configurations
  on those cases. Excluding the 3 no-breakout weeks that are won for free,
  breakout-week LOSO is actually 7 of 9 (56/72).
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
