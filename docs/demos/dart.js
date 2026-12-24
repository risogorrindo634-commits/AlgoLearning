/** TimeDART 动图共用：随机周期正弦的贝叶斯最优还原。 */
(() => {
  const P = 8, LIB = [], S0 = .1;
  for (let i = 0; i < 40; i++) for (let j = 0; j < 48; j++) { const T = 10 + 14 * (i + .5) / 40, f = 6.2832 * j / 48; LIB.push(Float64Array.from({ length: 48 }, (_, t) => Math.sin(6.2832 * t / T + f))); }
  const abar = s => Math.cos(s / 100 * Math.PI / 2) ** 2;
  const make = r => { const T = 10 + 14 * r.u(), f = 6.2832 * r.u(); return Array.from({ length: 48 }, (_, t) => Math.sin(6.2832 * t / T + f) + S0 * r.n()); };
  /** 过去各块的对数似然；ctx 为可用的过去块数 */
  const past = (x, j, ctx = j) => LIB.map(l => { let e = 0; for (let t = (j - ctx) * P; t < j * P; t++) e -= (x[t] - l[t]) ** 2 / (2 * S0 * S0); return e; });
  /** 已知过去与加噪后的当前块，求当前块的后验均值 */
  const denoise = (lp, noisy, j, a) => {
    const v = a * S0 * S0 + 1 - a, sa = Math.sqrt(a), w = lp.map((q, i) => { let e = q; if (a > 1e-9) for (let t = 0; t < P; t++) e -= (noisy[t] - sa * LIB[i][j * P + t]) ** 2 / (2 * v); return e; }), m = Math.max(...w), out = new Float64Array(P); let s = 0;
    w.forEach((q, i) => { const p = Math.exp(q - m); if (p < 1e-7) return; s += p; for (let t = 0; t < P; t++) { const l = LIB[i][j * P + t]; out[t] += p * (l + sa * S0 * S0 / v * (noisy[t] - sa * l)); } });
    return Array.from(out, q => q / s);
  };
  window.Dart = { P, abar, make, past, denoise };
})();
