// Undervisited Radar — Rank the Next Roblox Breakout
//
// Rebuilt 2026-12-06 (optimization round). Hand-written from the text spec;
// no code was copied from any earlier version.
//
// Method: a 21-feature logistic regression blended with a ridge regression
// on log10(future30 + 1) (same 21 features, same standardization), a
// level < 100 hard filter, an R6' single-day-spike hard exclusion, and a
// combined-drift pick rule that sets the shortlist length by week type.
//
//   p_lr = sigmoid(sum(W[i] * (x[i] - MU[i]) / SD[i]) + B)
//   pred = sum(RW[i] * (x[i] - MU[i]) / SD[i]) + RB
//   p_rg = Phi((pred - log10(max(100000 - visits, 1))) / SIGMA)
//   p    = 0.67 * p_lr + 0.33 * p_rg
//
// Node 22, no dependencies, no network, deterministic (no randomness, no
// clock). Reads MAKEFUN_INPUT_DIR (default /input), writes
// MAKEFUN_OUTPUT_DIR (default /output): one {"ranked": [...]} per *.in.

import * as fs from "node:fs";
import * as path from "node:path";

// ---------------------------------------------------------------------------
// Fitted constants (full fit on all 12 practice snapshots, 2,325 eligible
// games, 68 breakouts). Logistic regression: L2 lambda 0.05, gradient
// descent. Ridge regression: lambda 1.0, closed form, target
// log10(future30 + 1); residual sigma 0.2712487916. MU/SD are identical
// for both models (same design matrix).
// ---------------------------------------------------------------------------

const MU: number[] = [
  277.99686490331703, 0.016195680346368306, 0.005371926940609119,
  0.020328142808423284, 0.052467210006016916, 13.879956989247326,
  3.5727746340272803, 0.12731182795698925, 0.4691846838943612,
  0.6773331513959756, 0.20590270507484632, 0.06321782365477845,
  1.005453228244956, 0.0008665247140528873, 0.240967287758735,
  3.3487041053026716, 8.059431624644303, 1.022647256328446,
  0.8659328541281369, 0.06056940782198211, 0.08414783605279717,
];

const SD: number[] = [
  387.5526441705708, 0.0714816541409569, 0.010278664309577426,
  0.12397027166471226, 0.029846974926636672, 7.675151527226806,
  1.5817431155028097, 0.33332195610135823, 0.13054428625106212,
  0.26952860714124977, 0.18319944135857952, 0.09215313350727652,
  0.13813253373011086, 0.004236304782780686, 1.1458458121963222,
  1.5889869841851751, 1.3163214084674832, 0.2863489756986394,
  0.833773561198714, 0.2601214922184722, 0.39201836213936925,
];

// Logistic-regression weights (standardized units) and intercept.
const LR_W: number[] = [
  0.13427220457091646, 0.11352535045184267, 0.11534079393137553,
  -0.031089677828296216, 0.12804077008284445, 0.08272027214109678,
  -0.16375097126695304, 0.1164978354553298, 0.2145405262095405,
  0.20777035596749827, 0.03128770952813666, -0.20255565777447443,
  0.22057565281497016, 0.15432043918964067, 0.10579366924575495,
  -0.21416737476780795, 0.09326547292890602, -0.011992759375000404,
  0.08008761481911371, 0.101771978337547, 0.17842571659404655,
];
const LR_B = -4.2488984694957175;

// Ridge-regression weights (standardized units), intercept, residual sigma.
const RG_W: number[] = [
  -0.058554989320596634, 0.4230901870289226, -0.02389765571600816,
  -0.1498872180054384, 0.04354392834534719, 0.03978875751044151,
  -0.04947103804561737, 0.03346815906262052, 0.05923495100648088,
  -0.010409648860376456, -0.04985664186264393, -0.20172854089040468,
  0.044203018572937555, 0.051120399718032256, 0.022435035398678655,
  -0.6805027713653444, -0.023888233664539234, 0.06730608195710003,
  -0.031981129930713295, -0.12306948903782397, -0.05460734752716027,
];
const RG_B = 3.478468505;
const RG_SIGMA = 0.2712487916;

const W_LR = 0.67;
const W_RG = 0.33;

// ---------------------------------------------------------------------------
// Small numeric helpers
// ---------------------------------------------------------------------------

function clip(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

// Standard normal CDF via Abramowitz & Stegun 7.1.26 erf approximation
// (absolute error < 1.5e-7; far below anything that could change a ranking).
function erfApprox(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const poly =
    t *
    (0.254829592 +
      t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  return sign * (1 - poly * Math.exp(-ax * ax));
}

function normalCdf(x: number): number {
  return 0.5 * (1 + erfApprox(x / Math.SQRT2));
}

function median(values: number[]): number {
  if (values.length === 0) return 1.0;
  const v = values.slice().sort((a, b) => a - b);
  const m = v.length;
  return m % 2 === 1 ? v[(m - 1) / 2] : 0.5 * (v[m / 2 - 1] + v[m / 2]);
}

// OLS slope of log1p(series) against day index 0..n-1; 0 when n < 2.
function olsSlope(series: number[]): number {
  const n = series.length;
  if (n < 2) return 0;
  let sumY = 0;
  for (const v of series) sumY += Math.log1p(v);
  const meanY = sumY / n;
  const meanX = (n - 1) / 2;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    const dx = i - meanX;
    num += dx * (Math.log1p(series[i]) - meanY);
    den += dx * dx;
  }
  return den === 0 ? 0 : num / den;
}

// ---------------------------------------------------------------------------
// Snapshot types
// ---------------------------------------------------------------------------

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface Snapshot {
  games: Game[];
}

// The active window: the last min(days_since_release, 14) daily counts.
// A game released fewer than 14 days ago has zeros before its release,
// which must not dilute its level.
function activeWindow(g: Game): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const age = Math.max(g.days_since_release, 1);
  const active = Math.min(age, n);
  return d.slice(n - active);
}

// ---------------------------------------------------------------------------
// Drift: median second-half / first-half daily sum.
// bigMed = games with visits >= 25,000 only; allMed = every game.
// The drift *feature* (feature 13) uses bigMed only; the pick rule uses
// the combined (bigMed + allMed) / 2.
// ---------------------------------------------------------------------------

function driftMedian(games: Game[], bigOnly: boolean): number {
  const ratios: number[] = [];
  for (const g of games) {
    if (bigOnly && g.visits < 25000) continue;
    const d = g.daily_visits;
    const h = Math.floor(d.length / 2);
    let first = 0;
    let second = 0;
    for (let i = 0; i < h; i++) first += d[i];
    for (let i = h; i < d.length; i++) second += d[i];
    if (first > 0) ratios.push(second / first);
  }
  return median(ratios);
}

// ---------------------------------------------------------------------------
// Spike hard exclusion R6' (act >= 5 required throughout).
//   (a) last day < 0.6 * max day and raw (unshrunk) slope >= 0.08
//   (b) max / second-max >= 1.3 and last day < 0.9 * max day
//   (c) max / second-max >= 2.0 regardless of the last day
// A one-day spike that already faded (or never repeated) never broke out
// in the practice set (0 of 374 excluded games).
// ---------------------------------------------------------------------------

function isSpikeTrap(act: number[]): boolean {
  if (act.length < 5) return false;
  let mx = 0;
  for (const v of act) if (v > mx) mx = v;
  if (mx <= 0) return false;
  let first = -1;
  let second = -1;
  for (const v of act) {
    if (v > first) {
      second = first;
      first = v;
    } else if (v > second) {
      second = v;
    }
  }
  const iso = second > 0 ? mx / second : Infinity;
  const last = act[act.length - 1];
  const rawSlope = clip(olsSlope(act), -0.2, 0.6);
  if (last < 0.6 * mx && rawSlope >= 0.08) return true;
  if (iso >= 1.3 && last < 0.9 * mx) return true;
  if (iso >= 2.0) return true;
  return false;
}

// ---------------------------------------------------------------------------
// 21 features (same definitions as the fitting code).
// Order: level, slope, slope2, slope7, fav, sess, logAge, isNew, cons,
// lastShare, maxShare, burst, drift, slopeFav, slopeSess, gap, logV,
// momentum, favSess, slopeSqrtAct, levelSlope.
// ---------------------------------------------------------------------------

function features(g: Game, driftBig: number): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const visits = Math.max(g.visits, 1);
  const age = Math.max(g.days_since_release, 1);
  const active = Math.min(age, n);
  const act = d.slice(n - active);
  let asum = 0;
  for (const v of act) asum += v;
  const level = asum / Math.max(active, 1);

  const rawSlope = clip(olsSlope(act), -0.2, 0.6);
  // Strong shrinkage: short histories are pulled hard toward zero slope.
  const slope = rawSlope * (active / 14);
  const slope2 = slope * slope;

  const tail7 = act.slice(-Math.min(7, active));
  const rawSlope7 = clip(olsSlope(tail7), -0.2, 0.6);
  const slope7 = rawSlope7 * (tail7.length / 7);

  const fav = g.favorites / visits;
  const sess = Math.min(g.avg_session_min, 40);
  const logAge = Math.log(age);
  const isNew = age <= 4 ? 1 : 0;

  let cons: number;
  if (active >= 2) {
    let up = 0;
    for (let i = 1; i < active; i++) if (act[i] > act[i - 1]) up++;
    cons = up / (active - 1);
  } else {
    cons = 0.5;
  }
  cons = 0.5 + (cons - 0.5) * (active / 14);

  let mx = 0;
  for (const v of act) if (v > mx) mx = v;
  const lastShare = mx > 0 ? act[act.length - 1] / mx : 0;
  const maxShare = asum > 0 ? mx / asum : 0;
  const burst = maxShare * (1 - lastShare);

  const gap = Math.log(Math.max(100000 - visits, 1) / Math.max(30 * level, 1));
  const logV = Math.log(visits);

  const last3 = act.slice(-3);
  let sum3 = 0;
  for (const v of last3) sum3 += v;
  const m3 = last3.length > 0 ? sum3 / last3.length : 0;
  let sum7 = 0;
  for (const v of tail7) sum7 += v;
  const m7 = tail7.length > 0 ? sum7 / tail7.length : 0;
  const momentum = m7 > 0 ? m3 / m7 : 1;

  const favSess = fav * sess;
  const slopeSqrtAct = slope * Math.sqrt(active);
  const levelSlope = Math.log1p(level) * slope;

  return [
    level, slope, slope2, slope7, fav, sess, logAge, isNew, cons, lastShare,
    maxShare, burst, driftBig, slope * fav, slope * sess, gap, logV,
    momentum, favSess, slopeSqrtAct, levelSlope,
  ];
}

// ---------------------------------------------------------------------------
// Ranking one snapshot
// ---------------------------------------------------------------------------

function rankSnapshot(snap: Snapshot): string[] {
  const games = snap.games ?? [];
  const driftBig = driftMedian(games, true);
  const driftAll = driftMedian(games, false);
  const driftC = (driftBig + driftAll) / 2;

  interface Scored {
    id: string;
    num: number;
    p: number;
  }
  const scored: Scored[] = [];
  for (const g of games) {
    if (g.visits >= 25000) continue; // not eligible
    const act = activeWindow(g);
    if (isSpikeTrap(act)) continue; // R6' spike trap: never pick
    let asum = 0;
    for (const v of act) asum += v;
    const level = asum / Math.max(act.length, 1);
    if (level < 100) continue; // level < 100 hard filter: 0.2% breakout rate

    const x = features(g, driftBig);
    let z = LR_B;
    let pred = RG_B;
    for (let i = 0; i < 21; i++) {
      const xs = (x[i] - MU[i]) / SD[i];
      z += LR_W[i] * xs;
      pred += RG_W[i] * xs;
    }
    const pLr = 1 / (1 + Math.exp(-clip(z, -30, 30)));
    const need = Math.log10(Math.max(100000 - g.visits, 1));
    const pRg = normalCdf((pred - need) / RG_SIGMA);
    const p = W_LR * pLr + W_RG * pRg;
    const num = Number.parseInt(g.id.slice(1), 10);
    scored.push({ id: g.id, num: Number.isFinite(num) ? num : 0, p });
  }

  // Highest blended probability first; numeric id breaks ties (deterministic).
  scored.sort((a, b) => (b.p - a.p !== 0 ? b.p - a.p : a.num - b.num));
  const ranked = scored.map((s) => s.id);

  // Pick rule on the combined drift. Empty only when both signals agree
  // the week has no breakouts; 3 / 6 / 10 by week type otherwise.
  if (driftBig < 0.9 && driftAll < 0.92) return [];
  if (driftC < 0.997) return ranked.slice(0, 3);
  if (driftC < 1.122) return ranked.slice(0, 6);
  return ranked.slice(0, 10);
}

// ---------------------------------------------------------------------------
// Driver: one *.in -> one *.out
// ---------------------------------------------------------------------------

function main(): void {
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  fs.mkdirSync(outDir, { recursive: true });
  let names: string[];
  try {
    names = fs.readdirSync(inDir).filter((f) => f.endsWith(".in")).sort();
  } catch {
    return;
  }
  for (const name of names) {
    const outName = name.slice(0, -3) + ".out";
    try {
      const snap = JSON.parse(
        fs.readFileSync(path.join(inDir, name), "utf8"),
      ) as Snapshot;
      const ranked = rankSnapshot(snap);
      fs.writeFileSync(
        path.join(outDir, outName),
        JSON.stringify({ ranked }) + "\n",
        "utf8",
      );
    } catch {
      // A malformed snapshot still gets a well-formed empty answer.
      fs.writeFileSync(
        path.join(outDir, outName),
        JSON.stringify({ ranked: [] }) + "\n",
        "utf8",
      );
    }
  }
}

main();
