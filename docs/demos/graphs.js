/* 图网络动图的共用工具：生成图、布局、归一化传播、画点和边。边统一写成 [i, j]，默认无向。 */
(() => {
  const adj = (n, E) => { const L = Array.from({ length: n }, () => []); for (const [i, j] of E) { L[i].push(j); L[j].push(i); } return L; };
  /** 分块随机图：n 个点轮流分到 c 个圈子，圈内每人平均 din 条边，圈外平均 dout 条。 */
  const sbm = (n, c, din, dout, seed) => { const r = Demo.rng(seed), y = Array.from({ length: n }, (_, i) => i % c), E = []; for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (r.u() < (y[i] === y[j] ? din * c / n : dout * c / (n * (c - 1)))) E.push([i, j]); return { n, y, E }; };
  /** 弹簧布局，返回 0 到 1 之间的坐标。 */
  const layout = (n, E, seed = 1, steps = 260) => {
    const r = Demo.rng(seed), P = Array.from({ length: n }, () => [r.u(), r.u()]), k = Math.sqrt(1 / n);
    for (let s = 0; s < steps; s++) {
      const D = P.map(() => [0, 0]), T = .1 * (1 - s / steps) + .002;
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const x = P[i][0] - P[j][0], y = P[i][1] - P[j][1], d = Math.hypot(x, y) + 1e-6, f = k * k / d / d; D[i][0] += x * f; D[i][1] += y * f; D[j][0] -= x * f; D[j][1] -= y * f; }
      for (const [i, j] of E) { const x = P[i][0] - P[j][0], y = P[i][1] - P[j][1], f = Math.hypot(x, y) / k; D[i][0] -= x * f; D[i][1] -= y * f; D[j][0] += x * f; D[j][1] += y * f; }
      P.forEach((p, i) => { const dx = D[i][0] - (p[0] - .5) * .6, dy = D[i][1] - (p[1] - .5) * .6, d = Math.hypot(dx, dy) + 1e-9, m = Math.min(d, T); p[0] += dx / d * m; p[1] += dy / d * m; });
    }
    const lo = [0, 1].map(a => Math.min(...P.map(p => p[a]))), hi = [0, 1].map(a => Math.max(...P.map(p => p[a]))); return P.map(p => p.map((v, a) => (v - lo[a]) / (hi[a] - lo[a] || 1)));
  };
  /** GCN 的传播矩阵，loop=false 时不加自环。 */
  const norm = (n, E, loop = true) => { const A = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => +(loop && i === j))); for (const [i, j] of E) A[i][j] = A[j][i] = 1; const d = A.map(r => r.reduce((a, b) => a + b, 0) || 1); return A.map((r, i) => r.map((v, j) => v / Math.sqrt(d[i] * d[j]))); };
  const mul = (P, H) => P.map(r => H[0].map((_, k) => r.reduce((s, v, j) => v ? s + v * H[j][k] : s, 0)));
  const place = (P, x, y, w, h) => P.map(p => [x + p[0] * w, y + p[1] * h]);
  const edges = (g, Q, E, c = "line", w = 1.5, alpha = 1) => { for (const [i, j] of E) g.line([Q[i], Q[j]], c, w, [], alpha); };
  /** 圆点里写字；v 有值时按大小着色，正蓝负橙。 */
  const node = (g, p, { r = 15, c = "shade", v, max = 1, label = "", ring, size = 12, alpha = 1 } = {}) => { const x = g.x; g.dot(p[0], p[1], v === undefined ? c : "shade", r, alpha); if (v !== undefined) g.dot(p[0], p[1], v >= 0 ? "a" : "b", r, Math.min(1, Math.abs(v) / max) * .75); if (ring) { x.save(); x.strokeStyle = g.color(ring); x.lineWidth = 2.5; x.beginPath(); x.arc(p[0], p[1], r + 2, 0, 7); x.stroke(); x.restore(); } if (label !== "") g.text(String(label), p[0], p[1], { align: "center", size }); };
  /** 从 p 到 q 的箭头，两端各留出半径 r。 */
  const link = (g, p, q, c = "soft", w = 1.5, r = 17, alpha = 1) => { const d = Math.hypot(q[0] - p[0], q[1] - p[1]) || 1, u = [(q[0] - p[0]) / d, (q[1] - p[1]) / d]; g.arrow(p[0] + u[0] * r, p[1] + u[1] * r, q[0] - u[0] * r, q[1] - u[1] * r, c, w, alpha); };
  /** 小型 softmax 回归，返回预测函数。用来在动图里现场训练。 */
  const softreg = (X, y, c, { steps = 150, lr = .5, wd = .002 } = {}) => { const d = X[0].length, W = Array.from({ length: c }, () => new Float64Array(d + 1)), out = x => { const z = W.map(w => x.reduce((s, v, i) => s + v * w[i], w[d])), m = Math.max(...z), e = z.map(v => Math.exp(v - m)), t = e.reduce((a, b) => a + b); return e.map(v => v / t); }; for (let s = 0; s < steps; s++) { const G = W.map(() => new Float64Array(d + 1)); X.forEach((x, i) => out(x).forEach((p, k) => { const g = (p - (y[i] === k)) / X.length; x.forEach((v, j) => G[k][j] += g * v); G[k][d] += g; })); W.forEach((w, k) => w.forEach((_, j) => w[j] -= lr * (G[k][j] + (j < d ? wd * w[j] : 0)))); } return x => { const p = out(x); return p.indexOf(Math.max(...p)); }; };
  window.Graphs = { adj, sbm, layout, norm, mul, place, edges, node, link, softreg };
})();
