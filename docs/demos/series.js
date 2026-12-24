/* 时间序列动图共用的小工具：岭回归（在浏览器里直接求解）和常用绘图。 */
(() => {
  /** 高斯消元解 A·W = B，A 为 n×n，B 为 n×m。 */
  function solve(A, B) {
    const n = A.length, m = B[0].length; A = A.map(r => Float64Array.from(r)); B = B.map(r => Float64Array.from(r));
    for (let i = 0; i < n; i++) { let p = i; for (let k = i + 1; k < n; k++) if (Math.abs(A[k][i]) > Math.abs(A[p][i])) p = k; [A[i], A[p]] = [A[p], A[i]]; [B[i], B[p]] = [B[p], B[i]]; for (let k = i + 1; k < n; k++) { const f = A[k][i] / A[i][i]; if (f) { for (let j = i; j < n; j++) A[k][j] -= f * A[i][j]; for (let j = 0; j < m; j++) B[k][j] -= f * B[i][j]; } } }
    for (let i = n - 1; i >= 0; i--) for (let j = 0; j < m; j++) { let s = B[i][j]; for (let k = i + 1; k < n; k++) s -= A[i][k] * B[k][j]; B[i][j] = s / A[i][i]; }
    return B;
  }
  /** 岭回归：X 为 样本×特征，Y 为 样本×输出。返回 特征×输出 的权重。 */
  function ridge(X, Y, lam = 1e-3) {
    const d = X[0].length, m = Y[0].length, A = Array.from({ length: d }, (_, i) => { const r = new Float64Array(d); r[i] = lam; return r; }), B = Array.from({ length: d }, () => new Float64Array(m));
    X.forEach((x, s) => { for (let i = 0; i < d; i++) { const v = x[i]; if (!v) continue; for (let j = 0; j < d; j++) A[i][j] += v * x[j]; for (let j = 0; j < m; j++) B[i][j] += v * Y[s][j]; } });
    return solve(A, B);
  }
  const apply = (W, x) => { const o = new Array(W[0].length).fill(0); x.forEach((v, i) => { if (v) for (let j = 0; j < o.length; j++) o[j] += v * W[i][j]; }); return o; };
  const mse = (P, Y) => P.reduce((s, p, i) => s + p.reduce((q, v, j) => q + (v - Y[i][j]) ** 2, 0) / p.length, 0) / P.length;
  /** 横向对比条。rows: [[名称, 数值, 颜色, 文字]]。 */
  function bars(g, { x, y, w, title, rows, max, row = 30, label = 92 }) { g.text(title, x, y, { bold: true }); rows.forEach(([n, v, c, t], i) => { const Y = y + 24 + i * row, L = Math.max(2, (w - label - 64) * Math.min(1, v / max)); g.text(n, x, Y, { size: 12 }); g.rect(x + label, Y - 8, L, 16, c, 1, 3); g.text(t ?? Demo.fmt(v, 3), x + label + L + 7, Y, { size: 12, bold: true }); }); }
  window.Series = { solve, ridge, apply, mse, bars };
})();
