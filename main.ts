// Undervisited Radar: rank the next Roblox breakout.
//
// Reads every *.in snapshot in $MAKEFUN_INPUT_DIR (default /input) and writes
// {"ranked": [...]} to the matching *.out in $MAKEFUN_OUTPUT_DIR (default
// /output). Node 22, no dependencies, deterministic, well under 2 s a case.
//
// Method (fitted by me on the kit's 12 practice snapshots, 2,300 eligible
// games, 71 breakouts; see fit.py in this directory for the fitting code):
// a 21-feature logistic regression over each eligible game (< 25,000 visits),
// plus two hard rules that the practice data supports with zero exceptions:
//
//  1. Week type from platform drift: the median, over the big (>= 25k visits)
//     games, of second-half / first-half daily visits. No-breakout weeks sit
//     near 0.84-0.87, quiet weeks 0.92-0.97, normal weeks ~1.00, viral weeks
//     1.20-1.25. Drift < 0.90 -> an empty list (nothing broke out in any such
//     week); < 0.985 -> top 3; < 1.10 -> top 6; else top 10. A short list in a
//     quiet week matters: with only 2-4 breakouts, extra picks dilute the
//     score faster than they add hits.
//  2. Spike trap: a game whose daily visits had one isolated spike that
//     already faded never broke out in the practice set (0 of 223 excluded).
//     Excluded when it has >= 5 active days and either (a) its log-linear
//     slope is >= 0.08 while its last day is under half its max day, or
//     (b) its max day is >= 1.5x its second-biggest day while its last day
//     is under 0.9x its max. Genuine growers repeat their best day or are
//     still sitting on it, so they pass this filter.
//
// Features: the current level is the mean of the game's active days only
// (pre-release zeros excluded). Slopes are log-linear (log1p) fits, clipped
// to [-0.2, 0.6] and shrunk toward zero for short histories (a 2-day-old
// game's slope is mostly noise, so it is scaled by active/14). Growth does
// not compound: the model scores the gap between what is still needed
// (100,000 - visits) and 30 days at the current level, it does not
// extrapolate the slope. Staying power enters through favourite share and
// session length; youth through log days-since-release and a new-launch flag.
// The fitted constants below (MU/SD/W/INTERCEPT) come from my own fit
// (logistic regression, L2 lambda 0.05, standardized features) on all 12
// practice snapshots.

import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";

// Feature order: level, slope, slope2, slope7, fav, sess, logAge, isNew,
// cons, lastShare, maxShare, burst, drift, slopeFav, slopeSess, gap, logV,
// momentum, favSess, slopeSqrtAct, levelSlope.
const MU = [
  277.996865, 0.016196, 0.005372, 0.020328, 0.052467, 13.879957, 3.572775,
  0.127312, 0.469185, 0.677333, 0.205903, 0.063218, 1.005453, 0.000867,
  0.240967, 3.348704, 8.059432, 1.022647, 0.865933, 0.060569, 0.084148,
];
const SD = [
  387.552644, 0.071482, 0.010279, 0.12397, 0.029847, 7.675152, 1.581743,
  0.333322, 0.130544, 0.269529, 0.183199, 0.092153, 0.138133, 0.004236,
  1.145846, 1.588987, 1.316321, 0.286349, 0.833774, 0.260121, 0.392018,
];
const W = [
  0.134272, 0.113525, 0.115341, -0.03109, 0.128041, 0.08272, -0.163751,
  0.116498, 0.214541, 0.20777, 0.031288, -0.202556, 0.220576, 0.15432,
  0.105794, -0.214167, 0.093265, -0.011993, 0.080088, 0.101772, 0.178426,
];
const INTERCEPT = -4.248898;

function clip(x, lo, hi) {
  return x < lo ? lo : x > hi ? hi : x;
}

function mean(xs) {
  return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0;
}

// OLS slope of log1p(daily) against day index. Returns 0 for < 2 points.
function logSlope(xs) {
  const n = xs.length;
  if (n < 2) return 0;
  const ys = xs.map((v) => Math.log1p(v));
  const mx = (n - 1) / 2;
  const my = mean(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (i - mx) * (ys[i] - my);
    den += (i - mx) * (i - mx);
  }
  return den === 0 ? 0 : num / den;
}

// Median second-half / first-half daily-visits ratio over the big games.
function platformDrift(games) {
  const ratios = [];
  for (const g of games) {
    if ((g.visits ?? 0) < 25000) continue;
    const d = g.daily_visits ?? [];
    const h = Math.floor(d.length / 2);
    if (h === 0) continue;
    const first = d.slice(0, h).reduce((a, b) => a + b, 0);
    const second = d.slice(h).reduce((a, b) => a + b, 0);
    if (first > 0) ratios.push(second / first);
  }
  if (!ratios.length) return 1;
  ratios.sort((a, b) => a - b);
  const m = ratios.length;
  return m % 2 ? ratios[(m - 1) / 2] : (ratios[m / 2 - 1] + ratios[m / 2]) / 2;
}

// True when the game is a faded one-day spike: never a breakout in practice.
function isSpikeTrap(act, rawSlope) {
  if (act.length < 5) return false;
  const mx = Math.max(...act);
  if (mx <= 0) return false;
  const second = [...act].sort((a, b) => b - a)[1] ?? 0;
  const iso = second > 0 ? mx / second : Infinity;
  const last = act[act.length - 1];
  const faded = rawSlope >= 0.08 && last < 0.5 * mx;
  const isolated = iso >= 1.5 && last < 0.9 * mx;
  return faded || isolated;
}

function features(g, drift) {
  const d = g.daily_visits ?? [];
  const n = d.length;
  const visits = Math.max(g.visits ?? 0, 1);
  const age = Math.max(g.days_since_release ?? 1, 1);
  const active = Math.min(age, n);
  const act = d.slice(n - active);
  const total = act.reduce((a, b) => a + b, 0);
  const level = active > 0 ? total / active : 0;

  const rawSlope = clip(logSlope(act), -0.2, 0.6);
  const slope = rawSlope * (active / 14);
  const tail7 = act.slice(-Math.min(7, active));
  const slope7 = clip(logSlope(tail7), -0.2, 0.6) * (tail7.length / 7);

  const fav = (g.favorites ?? 0) / visits;
  const sess = Math.min(g.avg_session_min ?? 0, 40);
  const logAge = Math.log(age);
  const isNew = age <= 4 ? 1 : 0;

  let cons = 0.5;
  if (active >= 2) {
    let up = 0;
    for (let i = 1; i < active; i++) if (act[i] > act[i - 1]) up++;
    cons = up / (active - 1);
  }
  cons = 0.5 + (cons - 0.5) * (active / 14);

  const mx = act.length ? Math.max(...act) : 0;
  const lastShare = mx > 0 ? act[act.length - 1] / mx : 0;
  const maxShare = total > 0 ? mx / total : 0;
  const burst = maxShare * (1 - lastShare);

  const gap = Math.log(
    Math.max(100000 - visits, 1) / Math.max(30 * level, 1),
  );
  const logV = Math.log(visits);
  const m3 = mean(act.slice(-3));
  const m7 = mean(tail7);
  const momentum = m7 > 0 ? m3 / m7 : 1;

  return {
    x: [
      level, slope, slope * slope, slope7, fav, sess, logAge, isNew,
      cons, lastShare, maxShare, burst, drift, slope * fav,
      slope * sess, gap, logV, momentum, fav * sess,
      slope * Math.sqrt(active), Math.log1p(level) * slope,
    ],
    trap: isSpikeTrap(act, rawSlope),
  };
}

function scoreGame(g, drift) {
  const { x, trap } = features(g, drift);
  if (trap) return -1;
  let z = INTERCEPT;
  for (let i = 0; i < W.length; i++) z += W[i] * ((x[i] - MU[i]) / SD[i]);
  z = clip(z, -30, 30);
  return 1 / (1 + Math.exp(-z));
}

function rankSnapshot(snap) {
  const games = Array.isArray(snap?.games) ? snap.games : [];
  const drift = platformDrift(games);
  const scored = [];
  for (const g of games) {
    if ((g.visits ?? 0) >= 25000) continue;
    const p = scoreGame(g, drift);
    if (p >= 0) scored.push([p, String(g.id)]);
  }
  scored.sort((a, b) => b[0] - a[0]);
  const ranked = scored.map((s) => s[1]);
  if (drift < 0.9) return [];
  if (drift < 0.985) return ranked.slice(0, 3);
  if (drift < 1.1) return ranked.slice(0, 6);
  return ranked.slice(0, 10);
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  mkdirSync(outputDir, { recursive: true });
  for (const name of readdirSync(inputDir)) {
    if (!name.endsWith(".in")) continue;
    const snap = JSON.parse(readFileSync(join(inputDir, name), "utf8"));
    const ranked = rankSnapshot(snap);
    writeFileSync(
      join(outputDir, `${name.slice(0, -3)}.out`),
      `${JSON.stringify({ ranked })}\n`,
    );
  }
}

main();
