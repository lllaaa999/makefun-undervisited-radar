import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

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

interface GameStats {
  id: string;
  visits: number;
  dsr: number;
  L: number;
  n: number;
  minDv: number;
  slope: number;
  pLast: number;
  rstd: number;
  sxx: number;
  meanY: number;
  firstV: number;
  isSpike: boolean;
  pre14Ratio: number;
  dvFrac: number;
  lfav: number;
  lses: number;
}

const LOG30 = Math.log(30);
const LOG1200 = Math.log(1200);

// Regime Gaussian parameters: [platS, top5, top10] for [none, quiet, normal, viral]
const REG_MEAN = [
  [-0.0246, 0.0538, 0.0465],
  [-0.0099, 0.1082, 0.0983],
  [0, 0.1609, 0.1469],
  [0.0248, 0.2338, 0.2174],
];
const REG_STD = [0.005, 0.015, 0.015];
const REG_RANGE = [
  [0, 0],
  [2, 4],
  [4, 8],
  [11, 18],
];

// Staying-power standardization [mFav, sFav, mSes, sSes]
const SP = [-3.1171, 0.6364, 2.4599, 0.6201];

// v2 calibrated weights: standardized Ridge + Soft-EM MoE (12-fold LOSO-CV validated)
const GROW_BETA = [-0.4499, 0.9291, 0.7514, 0.8865, 0.1614, 0.0979, 0.1809, 0.0401, 0.046, 0.2155];
const NL_CLS = [1.2378, -0.2013, -2.7511, 0.579, 0.8872, 8.4503, -3.6128, 1.1058, -0.2615, -0.1595];
const NL_G_BETA = [0.7712, -0.0758, 0.1202, 0.8398, 0.2291, 2.4029, 31.8183, -0.0453];
const NL_G_SIG = 0.7459;
const NL_F_BETA = [0.3918, -0.133, -0.0269, -0.2332, 0.0579, 2.5435, 1.5008, -0.0224];
const NL_F_SIG = 0.4443;
const FLAT_BETA = [-0.0256, 5.5687, 6.2781, 0.0539, 0.0033, -0.0542, -0.223, 0.0298, -0.1098, 0.123];
const FLAT_SIG = 0.3653;
const SURP_RATE = [0, 0.01337, 0.03107, 0.0669];
const SURP_MEAN = 2.5924;
const SURP_STD = 0.9199;

const DISC = Array.from({ length: 10 }, (_, i) => 1 / Math.log2(i + 2));
const IDEAL = Array.from({ length: 11 }, (_, k) => {
  let s = 0;
  for (let i = 0; i < k; i++) s += DISC[i];
  return s;
});

function erf(x: number): number {
  const s = x < 0 ? -1 : 1;
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * Math.exp(-a * a);
  return s * y;
}

function normCdf(x: number): number {
  return 0.5 * (1 + erf(x / Math.SQRT2));
}

function sigmoid(x: number): number {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}

function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function median(arr: number[]): number {
  if (arr.length === 0) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length & 1 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

function growthIntegral(bEx: number, platS: number, dG: number, dP: number): number {
  const terms = new Float64Array(30);
  let maxT = -Infinity;
  let gCur = bEx;
  let pCur = platS;
  let cum = 0;
  for (let t = 0; t < 30; t++) {
    gCur *= dG;
    pCur *= dP;
    cum += gCur + pCur;
    terms[t] = cum;
    if (cum > maxT) maxT = cum;
  }
  let sumExp = 0;
  for (let t = 0; t < 30; t++) sumExp += Math.exp(terms[t] - maxT);
  return maxT + Math.log(sumExp / 30);
}

function analyzeGame(g: Game): GameStats {
  const dv = g.daily_visits;
  const L = dv.length;
  const xs: number[] = [];
  const ys: number[] = [];
  let sumDv = 0;
  let minDv = Infinity;
  for (let i = 0; i < L; i++) {
    const v = dv[i];
    sumDv += v;
    if (v < minDv) minDv = v;
    if (v > 0) {
      xs.push(i);
      ys.push(Math.log(v));
    }
  }
  const n = xs.length;
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < n; i++) {
    sx += xs[i];
    sy += ys[i];
  }
  const mx = n ? sx / n : 0;
  const my = n ? sy / n : 0;
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    sxx += dx * dx;
    sxy += dx * (ys[i] - my);
  }
  const slope = sxx > 0 ? sxy / sxx : 0;
  const intercept = my - slope * mx;
  const pLast = n ? intercept + slope * (L - 1) : 0;
  let rss = 0;
  for (let i = 0; i < n; i++) {
    const e = ys[i] - (intercept + slope * xs[i]);
    rss += e * e;
  }
  const rstd = n > 2 ? Math.sqrt(rss / (n - 2)) : 0;
  let maxUp = 0;
  for (let i = 1; i < n; i++) {
    const d = ys[i] - ys[i - 1];
    if (d > maxUp) maxUp = d;
  }
  const isSpike = g.days_since_release > 5 && (maxUp > 1.25 || (rstd > 0.45 && maxUp > 0.95));
  const pre14Ratio =
    g.days_since_release > L && dv[0] > 0
      ? Math.log(dv[0] / Math.max(1, (g.visits - sumDv) / (g.days_since_release - L)))
      : 0;
  return {
    id: g.id,
    visits: g.visits,
    dsr: g.days_since_release,
    L,
    n,
    minDv: minDv === Infinity ? 0 : minDv,
    slope,
    pLast,
    rstd,
    sxx,
    meanY: my,
    firstV: n ? dv[xs[0]] : 1,
    isSpike,
    pre14Ratio,
    dvFrac: sumDv / Math.max(1, g.visits),
    lfav: Math.log(Math.max(1e-6, g.favorites / Math.max(1, g.visits))),
    lses: Math.log(Math.max(0.1, g.avg_session_min)),
  };
}

function classifyRegime(platS: number, top5: number, top10: number): number[] {
  const feats = [platS, top5, top10];
  const lls = [0, 0, 0, 0];
  let maxLL = -Infinity;
  for (let r = 0; r < 4; r++) {
    let ll = 0;
    for (let j = 0; j < 3; j++) {
      const z = (feats[j] - REG_MEAN[r][j]) / REG_STD[j];
      ll -= 0.5 * z * z;
    }
    lls[r] = ll;
    if (ll > maxLL) maxLL = ll;
  }
  let sum = 0;
  const probs = lls.map((ll) => {
    const p = Math.exp(ll - maxLL);
    sum += p;
    return p;
  });
  return probs.map((p) => p / sum);
}

function poissonBinomial(ps: number[]): Float64Array {
  let dp = new Float64Array([1]);
  for (let i = 0; i < ps.length; i++) {
    const p = ps[i];
    if (p < 1e-6) continue;
    const next = new Float64Array(dp.length + 1);
    const q = 1 - p;
    for (let j = 0; j < dp.length; j++) {
      next[j] += dp[j] * q;
      next[j + 1] += dp[j] * p;
    }
    dp = next;
  }
  return dp;
}

function chooseOptimalList(scored: { id: string; p: number }[], regProbs: number[]): string[] {
  const top = scored.slice(0, 10);
  const M = top.length;
  if (M === 0) return [];
  const restDPs: Float64Array[] = new Array(M + 1);
  restDPs[M] = poissonBinomial(scored.slice(10).map((x) => x.p));
  for (let k = M - 1; k >= 1; k--) {
    const p = top[k].p;
    const q = 1 - p;
    const prev = restDPs[k + 1];
    const cur = new Float64Array(prev.length + 1);
    for (let j = 0; j < prev.length; j++) {
      cur[j] += prev[j] * q;
      cur[j + 1] += prev[j] * p;
    }
    restDPs[k] = cur;
  }

  let bestK = 0;
  let bestVal = 5 * regProbs[0];
  for (let k = 1; k <= M; k++) {
    const rdp = restDPs[k];
    const nMasks = 1 << k;
    const maskProb = new Float64Array(nMasks);
    const maskGain = new Float64Array(nMasks);
    const maskCnt = new Uint8Array(nMasks);
    maskProb[0] = 1;
    for (let i = 0; i < k; i++) {
      const p = top[i].p;
      const q = 1 - p;
      const d = DISC[i];
      const bit = 1 << i;
      for (let m = 0; m < bit; m++) {
        const bp = maskProb[m];
        maskProb[m | bit] = bp * p;
        maskProb[m] = bp * q;
        maskGain[m | bit] = maskGain[m] + d;
        maskCnt[m | bit] = maskCnt[m] + 1;
      }
    }

    let expVal = 0;
    for (let r = 1; r <= 3; r++) {
      const pr = regProbs[r];
      if (pr < 1e-9) continue;
      const [lo, hi] = REG_RANGE[r];
      let normZ = 0;
      let regPts = 0;
      for (let m = 0; m < nMasks; m++) {
        const mp = maskProb[m];
        if (mp < 1e-12) continue;
        const c = maskCnt[m];
        const g = maskGain[m];
        const jMin = Math.max(0, lo - c);
        const jMax = Math.min(rdp.length - 1, hi - c);
        for (let j = jMin; j <= jMax; j++) {
          const jp = mp * rdp[j];
          if (jp <= 0) continue;
          normZ += jp;
          const sc = g / IDEAL[Math.max(k, Math.min(c + j, 10))];
          let pts = 0.25 * sc;
          if (sc >= 0.2 - 1e-9) pts += 2;
          if (sc >= 0.4 - 1e-9) pts += 2;
          if (sc >= 0.6 - 1e-9) pts += 2;
          regPts += jp * pts;
        }
      }
      if (normZ > 1e-12) {
        expVal += pr * (regPts / normZ);
      } else {
        const denom = IDEAL[Math.max(k, Math.min(10, Math.round(0.5 * (lo + hi))))];
        let fp = 0;
        for (let m = 0; m < nMasks; m++) {
          const sc = maskGain[m] / denom;
          let pts = 0.25 * sc;
          if (sc >= 0.2 - 1e-9) pts += 2;
          if (sc >= 0.4 - 1e-9) pts += 2;
          if (sc >= 0.6 - 1e-9) pts += 2;
          fp += maskProb[m] * pts;
        }
        expVal += pr * fp;
      }
    }
    if (expVal > bestVal) {
      bestVal = expVal;
      bestK = k;
    }
  }
  return top.slice(0, bestK).map((x) => x.id);
}

function rankSnapshot(snap: Snapshot): string[] {
  if (!snap || !Array.isArray(snap.games) || snap.games.length === 0) return [];
  const games = snap.games.map(analyzeGame);
  const elig = games.filter((g) => g.visits < 25000);
  if (elig.length === 0) return [];

  const cleanMature: number[] = [];
  const cleanEstab: number[] = [];
  const cleanElig: number[] = [];
  for (const g of games) {
    if (g.dsr >= g.L && g.minDv > 0 && g.rstd < 0.35) {
      cleanMature.push(g.slope);
      if (g.visits >= 25000) cleanEstab.push(g.slope);
      else cleanElig.push(g.slope);
    }
  }

  const tiny = games.length < 20 || cleanEstab.length < 3;
  let platS = 0;
  let regProbs = [0, 0, 1, 0];
  if (!tiny) {
    const medEst = median(cleanEstab);
    const near = cleanMature.filter((s) => Math.abs(s - medEst) <= 0.03);
    platS = near.length ? near.reduce((a, b) => a + b, 0) / near.length : medEst;
    cleanElig.sort((a, b) => b - a);
    const top5 = cleanElig.length ? cleanElig.slice(0, 5).reduce((a, b) => a + b, 0) / Math.min(5, cleanElig.length) : 0;
    const top10 = cleanElig.length ? cleanElig.slice(0, 10).reduce((a, b) => a + b, 0) / Math.min(10, cleanElig.length) : 0;
    regProbs = classifyRegime(platS, top5, top10);
  }

  let pSurpReg = 0;
  for (let r = 0; r < 4; r++) pSurpReg += regProbs[r] * SURP_RATE[r];

  const scored = elig.map((g) => {
    const target = Math.log(Math.max(1, 100000 - g.visits));
    const stayZ = 0.5 * ((g.lfav - SP[0]) / SP[1] + (g.lses - SP[2]) / SP[3]);
    const staySat = sigmoid(1.6 * (stayZ + 0.3));
    const stayNeg = Math.min(0, stayZ);
    let p = 1e-4;
    if (g.n === 0 || g.isSpike) {
      p = 1e-4;
    } else if (g.dsr <= 5) {
      const lfv = Math.log(Math.max(1, g.firstV));
      const sh = g.slope * (g.sxx / (g.sxx + 2));
      const cx = [1, lfv, Math.max(0, lfv - LOG1200), stayZ, stayNeg, sh, platS, g.dsr === 1 ? 1 : 0, g.dsr === 2 ? 1 : 0, g.dsr >= 4 ? 1 : 0];
      const rx = [1, lfv, stayZ, staySat, stayNeg, sh, platS, g.dsr];
      const pg = sigmoid(dot(NL_CLS, cx));
      p = pg * normCdf((g.meanY + LOG30 + dot(NL_G_BETA, rx) - target) / NL_G_SIG)
        + (1 - pg) * normCdf((g.meanY + LOG30 + dot(NL_F_BETA, rx) - target) / NL_F_SIG);
    } else if (g.slope - platS > 0.03) {
      const bEx = (g.slope - platS) * (g.sxx / (g.sxx + 12));
      const i78 = growthIntegral(bEx, platS, 0.78, 0.88);
      const i94 = growthIntegral(bEx, platS, 0.94, 0.88);
      const gx = [1, (1 - staySat) * i78 + staySat * i94, i78, bEx * stayNeg, staySat, stayNeg, platS, g.dvFrac, g.pre14Ratio, g.dsr <= 45 ? 1 : 0];
      const mu = g.pLast + LOG30 + dot(GROW_BETA, gx);
      const sig = 1.08 * Math.sqrt(0.36 * 0.36 + (1.8 * Math.max(0, bEx)) ** 2 + (1.6 / Math.sqrt(Math.max(1, g.sxx))) ** 2);
      p = normCdf((mu - target) / sig);
    } else {
      const fx = [1, g.slope - platS, platS, stayZ, staySat, stayNeg, g.dvFrac, g.pre14Ratio, g.dsr <= 13 ? 1 : 0, g.dsr <= 60 ? 1 : 0];
      const mu = g.pLast + LOG30 + dot(FLAT_BETA, fx);
      const pBase = normCdf((mu - target) / FLAT_SIG);
      const canSurp = g.dsr <= 120 && pSurpReg > 0;
      const pSurp = canSurp ? pSurpReg * normCdf((g.pLast + LOG30 + SURP_MEAN - target) / SURP_STD) : 0;
      p = (1 - (canSurp ? pSurpReg : 0)) * pBase + pSurp;
    }
    return { id: g.id, p: Number.isFinite(p) ? Math.min(1 - 1e-6, Math.max(1e-6, p)) : 1e-6 };
  });

  scored.sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  if (tiny) return scored.filter((x) => x.p >= 0.3).slice(0, 10).map((x) => x.id);
  return chooseOptimalList(scored, regProbs);
}

const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
mkdirSync(outputDir, { recursive: true });

for (const file of readdirSync(inputDir).filter((f) => f.endsWith('.in')).sort()) {
  const snap = JSON.parse(readFileSync(join(inputDir, file), 'utf8')) as Snapshot;
  const ranked = rankSnapshot(snap);
  writeFileSync(join(outputDir, `${file.slice(0, -3)}.out`), `${JSON.stringify({ ranked })}\n`, { mode: 0o644 });
}
