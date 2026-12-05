import fs from 'node:fs';

const { abs, exp, log, log2, max, min, sqrt } = Math;

const REG = [
  [-0.025, 0.049, 0, 0, 0.063, 0],
  [-0.01, 0.102, 2, 4, 0.086, 0.049],
  [0, 0.152, 4, 8, 0.11, 0.156],
  [0.025, 0.223, 11, 18, 0.139, 0.256],
];
const W0 = [0.701, -0.547, -3.44, 3.25, 16.8, 1.55, 1.8];
const W1 = [3.13, -0.531, -2.84, -0.28, 5.9, -17.9, 0.97];
const BG = [0.752, -0.087, 1.13, -0.62, 39.4];

const IDEAL = [0];
for (let i = 0; i < 10; i++) IDEAL.push(IDEAL[i] + 1 / log2(i + 2));

const sig = (x) => 1 / (1 + exp(-x));
const cdf = (x) => sig(x * (1.6 + 0.071 * x * x));
const dot = (w, x) => w.reduce((s, v, i) => s + v * x[i], 0);
const avg = (a) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : 0);

function growthInt(b, p, dG) {
  let cum = 0, acc = 0;
  for (let t = 0; t < 30; t++) {
    cum += (b *= dG) + (p *= 0.86);
    acc += exp(min(50, cum));
  }
  return log(acc / 30);
}

function ols(dv) {
  let n = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
  let first = 1, prev = 0, maxUp = 0;
  for (let i = 0; i < dv.length; i++) {
    const v = dv[i];
    if (v > 0) {
      const y = log(v);
      if (n) maxUp = max(maxUp, y - prev);
      else first = v;
      prev = y;
      n++;
      sx += i; sy += y;
      sxx += i * i; sxy += i * y; syy += y * y;
    }
  }
  if (!n) return [0];
  const mx = sx / n;
  const my = sy / n;
  const vx = max(0, sxx - sx * mx);
  const cxy = sxy - sx * my;
  const slope = vx > 0 ? cxy / vx : 0;
  const rstd = n > 2 ? sqrt(max(0, syy - sy * my - slope * cxy) / (n - 2)) : 0;
  return [n, my, dv.length - 1 - mx, vx, slope, rstd, first, maxUp, dv.length];
}

function pickOptimal(scored, probs) {
  const M = min(10, scored.length);
  const restDp = [];
  const dp = [1];
  for (let i = scored.length - 1; i >= 1; i--) {
    const p = scored[i][1];
    for (let j = min(dp.length - 1, 18); j >= 0; j--) {
      dp[j + 1] = (dp[j + 1] || 0) + dp[j] * p;
      dp[j] *= 1 - p;
    }
    if (i <= M) restDp[i] = [...dp];
  }

  const mp = [1], mg = [0], mc = [0];
  let bestK = 0, bestVal = 5 * probs[0];
  for (let k = 1; k <= M; k++) {
    const p = scored[k - 1][1];
    const d = IDEAL[k] - IDEAL[k - 1];
    for (let m = 0, h = mp.length; m < h; m++) {
      mp.push(mp[m] * p);
      mp[m] *= 1 - p;
      mg.push(mg[m] + d);
      mc.push(mc[m] + 1);
    }
    const rdp = restDp[k] || [1];
    let val = 0;
    for (let r = 1; r < 4; r++) {
      const lo = min(REG[r][2], scored.length);
      const hi = REG[r][3];
      let z = 0, rp = 0;
      for (let m = 0; m < mp.length; m++) {
        for (let j = max(0, lo - mc[m]); j <= min(rdp.length - 1, hi - mc[m]); j++) {
          const jp = mp[m] * rdp[j];
          const s = mg[m] / IDEAL[max(k, min(mc[m] + j, 10))];
          z += jp;
          rp += jp * (0.25 * s + 2 * min(3, (s * 5 + 1e-8) | 0));
        }
      }
      if (z > 0) val += probs[r] * (rp / z);
    }
    if (val > bestVal) {
      bestVal = val;
      bestK = k;
    }
  }
  return scored.slice(0, bestK).map((x) => x[0]);
}

function rankSnapshot(snap) {
  const games = snap?.games || [];
  const rows = games.map((g) => [g, ols(g.daily_visits || [])]);
  const clean = [], est = [], elg = [];
  for (const [g, [n, , , , slope, rstd, , , len]] of rows) {
    if (n > 0 && n === len && (g.days_since_release || 0) >= len && rstd < 0.35) {
      clean.push(slope);
      (g.visits >= 25000 ? est : elg).push(slope);
    }
  }

  const tiny = games.length < 20 || est.length < 3;
  let plat = 0;
  let probs = [0, 0, 1, 0];
  if (!tiny) {
    est.sort((a, b) => a - b);
    elg.sort((a, b) => b - a);
    const med = est[est.length >> 1];
    plat = avg(clean.filter((v) => abs(v - med) <= 0.03)) || med;
    const top8 = avg(elg.slice(0, 8));
    const lls = REG.map((r) => -2e4 * (plat - r[0]) ** 2 - 3472 * (top8 - r[1]) ** 2);
    const ex = lls.map((v) => exp(v - max(...lls)));
    const z = avg(ex) * 4;
    probs = ex.map((e) => e / z);
  }

  let pSurp = 0, muB = 0;
  for (let r = 0; r < 4; r++) {
    pSurp += probs[r] * REG[r][5];
    muB += probs[r] * REG[r][4];
  }
  const surpLogit = pSurp > 1e-6 ? log(pSurp / (1 - pSurp)) : 0;
  const scored = [];

  for (const [g, [n, my, tail, sxx, slope, rstd, firstV, maxUp]] of rows) {
    const vis = g.visits || 0;
    if (vis >= 25000) continue;
    const dsr = g.days_since_release || 0;
    let p = 0;
    if (n > 0 && !(dsr > 5 && (maxUp > 1.25 || (rstd > 0.45 && maxUp > 0.95)))) {
      const tgt = log(max(1, 100000 - vis) / 30);
      const stay = 0.849 * log((max(0, g.favorites || 0) + 0.5) / (vis + 10)) + 0.806 * log(max(0.1, g.avg_session_min || 0.1)) + 0.656;
      const ssat = sig(2 * (stay + 0.2));
      const bEx = slope - plat;
      if (dsr <= 5) {
        const lfv = log(max(1, firstV));
        const sh = bEx * sxx / (sxx + 2);
        const lvl = my + (sh + plat) * tail;
        const xc = [1, lfv, max(0, lfv - 7.09), ssat, sh, plat, +(dsr === 1)];
        const l0 = dot(W0, xc), l1 = dot(W1, xc), lm = max(l0, l1, 0);
        const e0 = exp(l0 - lm), e1 = exp(l1 - lm);
        p = (e0 * cdf((lvl + dot(BG, [1, lfv, ssat, sh, plat]) - tgt) / 0.73) + e1 * cdf((lvl + 6 * plat - tgt) / 0.396)) / (e0 + e1 + exp(-lm));
      } else {
        const lvl = my + (abs(bEx) <= 0.04 ? plat : slope) * tail;
        p = cdf((lvl - 0.087 + 2.89 * bEx + 0.95 * plat - (dsr <= 13 ? 0.326 : 0) - tgt) / 0.375);
        if (dsr <= 120 && bEx >= -0.04 && lvl >= 3.5 && !(dsr <= 13 && firstV >= 600) && pSurp > 1e-6) {
          const pSp = sig(surpLogit - 0.235 + 0.395 * ssat);
          p = (1 - pSp) * p + pSp * cdf((lvl + 2.01 + 7.33 * plat - tgt) / 0.91);
        }
        if (bEx > 0 && dsr <= 48) {
          const bPos = bEx * sxx / (sxx + 6);
          const dG = 0.785 + 0.174 * sig(2.39 * (stay + 0.8));
          const invS = 1 / max(1, sxx);
          const pGrow = cdf((my + slope * tail - 0.169 + 5.31 * plat + growthInt(bPos, plat, dG) - tgt) / sqrt(0.154 + (1.95 * bPos) ** 2 + 2.56 * invS));
          const vObs = 0.036 * invS, vg = 0.0016 + vObs, vfl = 0.0001 + vObs;
          const wg = sig(-1.099 + 0.5 * (log(vfl / vg) + bEx * bEx / vfl - (bEx - muB) ** 2 / vg));
          p = wg * pGrow + (1 - wg) * p;
        }
      }
    }
    scored.push([String(g.id), min(1 - 1e-6, max(1e-6, p || 0))]);
  }

  scored.sort((a, b) => b[1] - a[1] || +(a[0] > b[0]) - +(a[0] < b[0]));
  return tiny ? scored.filter((x) => x[1] >= 0.3).slice(0, 10).map((x) => x[0]) : pickOptimal(scored, probs);
}

const { MAKEFUN_INPUT_DIR: inDir = '/input', MAKEFUN_OUTPUT_DIR: outDir = '/output' } = process.env;
fs.mkdirSync(outDir, { recursive: true });
for (const file of fs.readdirSync(inDir)) {
  if (!file.endsWith('.in')) continue;
  const ranked = rankSnapshot(JSON.parse(fs.readFileSync(`${inDir}/${file}`, 'utf8')));
  fs.writeFileSync(`${outDir}/${file.slice(0, -3)}.out`, `${JSON.stringify(ranked)}\n`);
}
