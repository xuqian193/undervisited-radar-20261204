// Undervisited Radar: rank the next Roblox breakout.
//
// Reads one snapshot from the harness input directory
// (MAKEFUN_INPUT_DIR, default /input: a single <id>.in file holding
// {"snapshot_date": ..., "games": [...]}) and writes a ranked shortlist
// of at most 10 eligible game ids to MAKEFUN_OUTPUT_DIR/<id>.out
// (default /output). Eligible means total visits under 25,000.
//
// Method: a logistic-regression forecaster fitted on the kit's 12 public
// practice snapshots (3 quiet, 3 normal, 3 viral, 3 with no breakout),
// whose reference files carry every game's visits 30 days later, so the
// model was trained against the true breakout labels, not guessed ones.
// Leave-one-snapshot-out validation of this exact model and pick rule:
// 10 of 12 practice snapshots pass the 0.4 bar (80/96 dev points),
// including all three no-breakout weeks (empty list) and all three
// viral weeks. The three no-breakout weeks are caught by the platform
// drift: the median 7-day visit ratio of the big (>= 25k) games is
// 0.84-0.87 there, against 0.92-0.97 in quiet weeks, ~1.00 in normal
// weeks and 1.20-1.25 in viral weeks, so the empty-list threshold sits
// in the wide gap at 0.90.
//
// What the model learned (see MODEL-NOTES.md for the numbers):
//  - sustained growth beats a spike: the log-linear slope of daily
//    visits matters, but a single huge day that recent days never
//    repeat (high max-share, low last-day share of the max) is heavily
//    penalised -- in the practice set, established games with slope
//    >= 0.08 whose last day was under half their max day broke out
//    0 times out of 136;
//  - growth does not persist exponentially: the median game keeps only
//    ~1.5x its recent daily level over the next 30 days, so the model
//    scores the gap between what a game still needs (100k - visits)
//    and its current level, not a raw exponential projection;
//  - staying power is noisy but real: a high favourite share and long
//    sessions lift the odds, especially for new launches with only a
//    few days of history, where the slope is meaningless and is shrunk
//    to zero;
//  - list length follows the week: quiet weeks have 2-4 breakouts, so
//    picking 10 would dilute the score below the bar; viral weeks have
//    11-18, so all 10 slots are used.
//
// The program is deterministic: no randomness, no network, no clock.
// It runs in milliseconds on a 340-game snapshot, far inside the
// 2-second per-case cap.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

type Game = {
  id: string;
  name?: string;
  creator?: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// --- fitted logistic regression (fit on all 12 practice snapshots) ---
// Feature order: logact, slope_c, slope2, slope7_c, fav, sess_c,
// logdays, new, rises, lvm, maxsh, burst, drift, sl_fav, sl_sess,
// gap, logv, mom, qual, sl_rel, lvl_slope.
const MU = [
  2.067407, 0.013611, 0.003834, 0.019307, 0.052467, 13.879957, 1.551636,
  0.127312, 0.465933, 0.692832, 0.139044, 0.056885, 1.005453, 0.007136,
  0.019666, 1.439872, 3.50054, 0.038426, 0.865933, 0.051879, 0.359599,
];
const SD = [
  0.670469, 0.060402, 0.007526, 0.092946, 0.029847, 7.675152, 0.686942,
  0.333322, 0.139534, 0.278456, 0.119444, 0.091564, 0.138133, 0.035912,
  0.096573, 0.703636, 0.571093, 0.175171, 0.833774, 0.218813, 1.500248,
];
const W = [
  0.553146, 0.133603, 0.115479, -0.083972, 0.369937, 0.311181, -0.296685,
  0.013417, 0.109103, 0.381668, -0.629027, -0.602386, 0.620836, 0.177329,
  0.052833, -0.537586, 0.313259, 0.054616, -0.068673, 0.173943, 0.507341,
];
const INTERCEPT = -5.686787;

const ELIGIBLE_MAX = 25000;
const BREAKOUT_AT = 100000;

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

function sum(xs: number[]): number {
  let s = 0;
  for (const x of xs) s += x;
  return s;
}

function median(xs: number[]): number {
  if (xs.length === 0) return 1;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

// Log-linear slope of log(daily visits) against day index, over the
// days with visits > 0. Returns 0 when fewer than 3 such days exist.
function logSlope(daily: number[], from: number, to: number): number {
  let n = 0;
  let sx = 0;
  let sy = 0;
  let sxx = 0;
  let sxy = 0;
  for (let i = from; i < to; i++) {
    const v = daily[i];
    if (v > 0) {
      const y = Math.log(v);
      n += 1;
      sx += i;
      sy += y;
      sxx += i * i;
      sxy += i * y;
    }
  }
  if (n < 3) return 0;
  const den = n * sxx - sx * sx;
  if (den === 0) return 0;
  return (n * sxy - sx * sy) / den;
}

// Platform drift: median over the established games (visits >= 25k) of
// (visits in the last 7 days) / (visits in the 7 days before that).
// Falls back to all games, then to 1.0, when no game qualifies.
function platformDrift(games: Game[]): number {
  for (const pool of [
    games.filter((g) => g.visits >= ELIGIBLE_MAX),
    games,
  ]) {
    const ratios: number[] = [];
    for (const g of pool) {
      const d = g.daily_visits;
      const first = sum(d.slice(0, 7));
      if (first > 0) ratios.push(sum(d.slice(-7)) / first);
    }
    if (ratios.length > 0) return median(ratios);
  }
  return 1;
}

function scoreGame(g: Game, drift: number): number {
  const d = g.daily_visits;
  const n = d.length;
  const visits = g.visits;
  const fav = g.favorites / Math.max(1, visits);
  const sess = Math.min(g.avg_session_min, 40);
  let nact = 0;
  for (const v of d) if (v > 0) nact += 1;

  const last3 = sum(d.slice(-3)) / 3;
  const last7 = sum(d.slice(-7)) / 7;
  // Current level: for a new launch with only a few days of history
  // the 7-day mean is diluted by pre-release zeros, so use the mean
  // daily visits over its active days instead.
  const actLevel = nact <= 4 ? visits / Math.max(1, nact) : last7;

  const slope = logSlope(d, 0, n);
  const slope7 = logSlope(d, Math.max(0, n - 7), n);
  // A slope fitted on a handful of points is noise: shrink it to zero
  // for new launches, and damp it for short histories.
  const shrink = nact >= 5 ? nact / (nact + 3) : 0;
  const slopeC = clamp(slope, -0.1, 0.3) * shrink;
  const slope7C = nact >= 10 ? clamp(slope7, -0.1, 0.3) : 0;

  let rises = 0;
  let pairs = 0;
  for (let i = 0; i + 1 < n; i++) {
    if (d[i] > 0) {
      pairs += 1;
      if (d[i + 1] > d[i]) rises += 1;
    }
  }
  const risesFrac = nact >= 5 && pairs > 0 ? rises / pairs : 0.5;

  const total = sum(d);
  const mx = d.length > 0 ? Math.max(...d) : 0;
  const maxShare = nact >= 5 ? mx / Math.max(1, total) : 0;
  const lastVsMax = nact >= 5 ? d[n - 1] / Math.max(1, mx) : 1;
  // Burst: one day dominates the fortnight and recent days never got
  // back near it -- the signature of a spike that fades within days.
  const burst = maxShare * (1 - lastVsMax);

  const logact = Math.log10(actLevel + 1);
  const gap = Math.log10(
    (BREAKOUT_AT - visits) / Math.max(1, 30 * actLevel),
  );
  const mom = Math.log10(Math.max(0.05, last3 / Math.max(1, last7)));

  const feats = [
    logact,
    slopeC,
    slopeC * slopeC,
    slope7C,
    fav,
    sess,
    Math.log10(Math.max(1, g.days_since_release)),
    nact <= 4 ? 1 : 0,
    risesFrac,
    lastVsMax,
    maxShare,
    burst,
    drift,
    slopeC * fav * 10,
    slopeC * sess / 10,
    gap,
    Math.log10(visits + 1),
    mom,
    fav * sess,
    slopeC * Math.sqrt(Math.max(1, nact)),
    logact * slopeC * 10,
  ];

  let z = INTERCEPT;
  for (let i = 0; i < feats.length; i++) {
    z += W[i] * ((feats[i] - MU[i]) / SD[i]);
  }
  return 1 / (1 + Math.exp(-z));
}

function idNum(id: string): number {
  const m = /^g(\d+)$/.exec(id);
  return m ? Number(m[1]) : 0;
}

function main(): void {
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

  // Local testing convenience: `node main.ts <input file> [output file]`.
  let inFile = '';
  let outFile = '';
  if (process.argv.length > 2) {
    inFile = process.argv[2];
    outFile = process.argv[3] ?? '';
  } else {
    const names = readdirSync(inDir)
      .filter((f) => f.endsWith('.in'))
      .sort();
    if (names.length === 0) return;
    inFile = join(inDir, names[0]);
    outFile = join(outDir, names[0].replace(/\.in$/, '.out'));
  }

  const raw = readFileSync(inFile, 'utf8').replace(/^\uFEFF/, '');
  const snap = JSON.parse(raw) as { games: Game[] };
  const games = snap.games ?? [];

  const drift = platformDrift(games);

  let ranked: string[] = [];
  if (drift >= 0.9) {
    // Expected breakout count by week type (practice set): quiet 2-4,
    // normal 4-8, viral 11-18. A short list scores far better in a
    // quiet week, where extra picks only dilute the denominator.
    const kmax = drift < 0.985 ? 3 : drift < 1.1 ? 6 : 10;
    const scored = games
      .filter((g) => g.visits < ELIGIBLE_MAX)
      .map((g) => ({ id: g.id, p: scoreGame(g, drift) }))
      .sort((a, b) => b.p - a.p || idNum(a.id) - idNum(b.id));
    ranked = scored.slice(0, kmax).map((s) => s.id);
  }

  const out = `${JSON.stringify({ ranked })}\n`;
  if (process.argv.length > 2 && outFile === '') {
    process.stdout.write(out);
    return;
  }
  mkdirSync(outDir, { recursive: true });
  writeFileSync(outFile, out);
}

main();
