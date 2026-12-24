/** Sample Age 动图共用：流行度随时间变化的点击率，最小二乘拟合。 */
(() => {
  const curve = { rise: d => .1 + .5 / (1 + Math.exp(-(d - 45) / 5)), fall: d => .12 + .5 * Math.exp(-Math.max(0, d - 15) / 14) * Math.min(1, d / 15), wave: d => .35 + .22 * Math.sin(d / 7), flat: () => .35 };
  const solve = (A, b) => { const n = b.length, M = A.map((r, i) => [...r, b[i]]); for (let i = 0; i < n; i++) { let p = i; for (let k = i; k < n; k++) if (Math.abs(M[k][i]) > Math.abs(M[p][i])) p = k; [M[i], M[p]] = [M[p], M[i]]; for (let k = 0; k < n; k++) if (k !== i) { const f = M[k][i] / M[i][i]; for (let j = i; j <= n; j++) M[k][j] -= f * M[i][j]; } } return M.map((r, i) => r[n] / r[i]); };
  /** 60 天，每天 n 次曝光；返回每天的点击率 */
  const sample = (kind, n, r) => Array.from({ length: 60 }, (_, d) => { const p = curve[kind](d + .5); return Math.max(0, Math.min(1, p + Math.sqrt(p * (1 - p) / n) * r.n())); });
  /** 以样本年龄为输入、节点均匀分布的分段线性拟合；k 为段数，k=0 表示不用年龄 */
  const fit = (y, k, w = () => 1) => { const B = d => { const a = (60 - d) / 60; if (!k) return [1]; const o = Array(k + 1).fill(0), u = Math.max(0, Math.min(k - 1e-9, a * k)), i = Math.floor(u); o[i] = 1 - (u - i); o[i + 1] = u - i; return o; }, n = k + 1, A = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => i === j ? .02 : 0)), b = Array(n).fill(0); const m = y.reduce((s, v) => s + v, 0) / 60; y.forEach((v, d) => { const f = B(d + .5), q = w(60 - d - .5); f.forEach((a, i) => { b[i] += q * a * (v - m); f.forEach((c, j) => A[i][j] += q * a * c); }); }); const c = solve(A, b); return d => m + B(d).reduce((s, a, i) => s + a * c[i], 0); };
  window.Age = { curve, sample, fit };
})();
