/** 可塑性动图共用：两层隐藏层 ReLU 小网络，在一串随机标签任务上连续训练（Adam）。 */
(() => {
  const D = 8, H = 24, C = 4, N = 48, B = 24;
  const size = [[D, H], [H, H], [H, C]], P = size.reduce((s, [a, b]) => s + (a + 1) * b, 0);
  const init = r => { const p = new Float64Array(P); let o = 0; for (const [a, b] of size) { const k = Math.sqrt(1.6 / a); for (let i = 0; i < a * b; i++) p[o++] = k * r.n(); o += b; } return p; };
  const task = s => { const r = Demo.rng(s), m = Array.from({ length: D }, () => r.n()), c = Array.from({ length: D }, () => .5 + 1.5 * r.u()); return { X: Array.from({ length: N }, () => m.map((v, i) => v + c[i] * r.n())), y: Array.from({ length: N }, () => Math.floor(C * r.u())) }; };
  /** 前向与反向。返回准确率、损失、梯度、死神经元比例 */
  const pass = (p, X, y, needG = true) => {
    const g = needG ? new Float64Array(P) : null, act = [new Uint8Array(H), new Uint8Array(H)]; let L = 0, ok = 0;
    X.forEach((x, n) => {
      const A = [x], off = []; let o = 0;
      size.forEach(([a, b], l) => { const z = new Float64Array(b), i = A[l]; off.push(o); for (let j = 0; j < b; j++) { let s = p[o + a * b + j]; for (let k = 0; k < a; k++) s += p[o + j * a + k] * i[k]; z[j] = l < 2 ? (s > 0 ? (act[l][j] = 1, s) : 0) : s; } o += (a + 1) * b; A.push(z); });
      const z = A[3], m = Math.max(...z), e = Array.from(z, v => Math.exp(v - m)), S = e.reduce((a, b) => a + b); L -= Math.log(e[y[n]] / S + 1e-12) / X.length; if (z.indexOf(m) === y[n]) ok++;
      if (!needG) return;
      let d = e.map((v, k) => (v / S - (k === y[n] ? 1 : 0)) / X.length);
      for (let l = 2; l >= 0; l--) { const [a, b] = size[l], i = A[l], q = new Float64Array(a); for (let j = 0; j < b; j++) { if (!d[j]) continue; g[off[l] + a * b + j] += d[j]; for (let k = 0; k < a; k++) { g[off[l] + j * a + k] += d[j] * i[k]; q[k] += d[j] * p[off[l] + j * a + k]; } } if (l) for (let k = 0; k < a; k++) if (i[k] <= 0) q[k] = 0; d = q; }
    });
    return { L, acc: ok / X.length, g, dead: [...act[0], ...act[1]].filter(v => !v).length / 2 / H };
  };
  const adam = lr => { const m = new Float64Array(P), v = new Float64Array(P); let t = 0; return (p, g) => { t++; const a = 1 - .9 ** t, b = 1 - .999 ** t; for (let i = 0; i < P; i++) { m[i] = .9 * m[i] + .1 * g[i]; v[i] = .999 * v[i] + .001 * g[i] * g[i]; p[i] -= lr * m[i] / a / (Math.sqrt(v[i] / b) + 1e-8); } }; };
  const norm = p => Math.sqrt(p.reduce((s, v) => s + v * v, 0));
  /** 在一个任务上训练 n 步；l2 为惩罚系数 */
  const fit = (p, T, n, o, l2 = 0, r = Demo.rng(1)) => { for (let t = 0; t < n; t++) { const i = Array.from({ length: B }, () => Math.floor(N * r.u())), q = pass(p, i.map(k => T.X[k]), i.map(k => T.y[k])); if (l2) for (let k = 0; k < P; k++) q.g[k] += 2 * l2 * p[k]; o(p, q.g); } return pass(p, T.X, T.y, false); };
  window.Plastic = { init, task, pass, adam, norm, fit, P };
})();
