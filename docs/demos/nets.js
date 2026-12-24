/* 在浏览器里训练小网络的共用工具：多层感知机（ReLU，手写反向传播，Adam），以及 TabM 式的共享权重集成。 */
(() => {
  const sig = z => 1 / (1 + Math.exp(-z));
  const adam = (n, { lr = .003, b1 = .9, b2 = .999, wd = 0 } = {}) => { const m = new Float64Array(n), v = new Float64Array(n); let t = 0; return (p, g, k = 1) => { t++; const a = lr * k * Math.sqrt(1 - b2 ** t) / (1 - b1 ** t); for (let i = 0; i < n; i++) { m[i] += (1 - b1) * (g[i] - m[i]); v[i] += (1 - b2) * (g[i] * g[i] - v[i]); p[i] -= a * m[i] / (Math.sqrt(v[i]) + 1e-8) + lr * k * wd * p[i]; } }; };

  /**
   * sizes 如 [2,32,32,1]。k>1 时共享权重，每个成员在每层输入处有缩放 r（第一层随机 ±1，其余为 1），并有独立的输出头。
   * loss: "sq" 或 "log"；mean=true 表示先平均成员再算损失。step 返回损失对每个输入样本的梯度。
   */
  function mlp(sizes, { k = 1, seed = 1, lr = .003, wd = 0, loss = "sq", mean = false, b2 = .999 } = {}) {
    const r = Demo.rng(seed), L = sizes.length - 1, W = [], B = [], R = [];
    for (let l = 0; l < L; l++) { const [a, b] = [sizes[l], sizes[l + 1]], heads = l === L - 1 ? k : 1; W.push(Float64Array.from({ length: heads * a * b }, () => r.n() * Math.sqrt((l < L - 1 ? 2 : 1) / a))); B.push(Float64Array.from({ length: k * b }, () => l < L - 1 ? r.n() * .3 : 0)); R.push(Float64Array.from({ length: k * a }, () => k > 1 && l === 0 ? r.u() < .5 ? -1 : 1 : 1)); }
    const P = [...W, ...B, ...(k > 1 ? R : [])], G = P.map(p => new Float64Array(p.length)), O = P.map(p => adam(p.length, { lr, wd, b2 }));
    const fwd = (x, e) => { const H = [x]; for (let l = 0; l < L; l++) { const a = sizes[l], b = sizes[l + 1], h = H[l], o = new Float64Array(b), off = l === L - 1 ? e * a * b : 0; for (let j = 0; j < b; j++) { let s = B[l][e * b + j]; for (let i = 0; i < a; i++) s += W[l][off + j * a + i] * h[i] * R[l][e * a + i]; o[j] = l < L - 1 ? Math.max(0, s) : s; } H.push(o); } return H; };
    const back = (H, e, d) => { let D = Float64Array.of(d); for (let l = L - 1; l >= 0; l--) { const a = sizes[l], b = sizes[l + 1], h = H[l], off = l === L - 1 ? e * a * b : 0, N = new Float64Array(a); for (let j = 0; j < b; j++) { const q = D[j]; if (!q) continue; G[L + l][e * b + j] += q; for (let i = 0; i < a; i++) { const w = W[l][off + j * a + i], c = R[l][e * a + i]; G[l][off + j * a + i] += q * h[i] * c; if (k > 1) G[2 * L + l][e * a + i] += q * w * h[i]; N[i] += q * w * c; } } if (l) for (let i = 0; i < a; i++) if (h[i] <= 0) N[i] = 0; D = N; } return D; };
    const all = x => Array.from({ length: k }, (_, e) => fwd(x, e)[L][0]);
    return {
      all, params: P.reduce((s, p) => s + p.length, 0), W, R,
      predict: x => { const z = all(x); return (loss === "log" ? z.map(sig) : z).reduce((a, b) => a + b, 0) / k; },
      step(X, Y, scale = 1) { const I = X.map(() => new Float64Array(sizes[0])); G.forEach(g => g.fill(0)); X.forEach((x, i) => { const H = Array.from({ length: k }, (_, e) => fwd(x, e)), z = H.map(h => h[L][0]), g = v => loss === "log" ? sig(v) - Y[i] : 2 * (v - Y[i]), m = mean ? g(z.reduce((a, b) => a + b, 0) / k) : 0; H.forEach((h, e) => back(h, e, (mean ? m : g(z[e])) / k / X.length).forEach((v, j) => I[i][j] += v)); }); P.forEach((p, i) => O[i](p, G[i], scale)); return I; }
    };
  }
  /** SIGReg：把 Z（N 行 d 列）投影到各方向，用 Epps–Pulley 统计量与标准高斯比较。返回平均值与对 Z 的梯度。 */
  function sigreg(Z, dirs, K = 17) {
    const N = Z.length, d = Z[0].length, G = Z.map(() => new Float64Array(d)), h = 10 / (K - 1); let val = 0;
    for (const a of dirs) {
      const x = Z.map(z => z.reduce((s, v, i) => s + v * a[i], 0)), gx = new Float64Array(N);
      for (let k = 0; k < K; k++) { const t = -5 + k * h, g = Math.exp(-t * t / 2), w = g * h * (k && k < K - 1 ? 1 : .5); let C = 0, S = 0; for (const v of x) { C += Math.cos(t * v) / N; S += Math.sin(t * v) / N; } val += w * ((C - g) ** 2 + S * S) * N; for (let n = 0; n < N; n++) gx[n] += 2 * w * t * (S * Math.cos(t * x[n]) - (C - g) * Math.sin(t * x[n])); }
      for (let n = 0; n < N; n++) for (let i = 0; i < d; i++) G[n][i] += gx[n] * a[i] / dirs.length;
    }
    return { val: val / dirs.length, G };
  }
  window.Nets = { mlp, adam, sig, sigreg };
})();
