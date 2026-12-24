/* 提升树动图共用的引擎：二阶目标 + 直方图找切点，支持按层、按叶、对称三种生长方式。Trees.lab 用它对照同一参数的三个取值。 */
(() => {
  const sig = z => 1 / (1 + Math.exp(-z)), median = (a, q = .5) => { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(q * s.length))]; };

  /** 按样本数等分的箱边界。 */
  const edges = (col, B) => { const s = [...col].sort((a, b) => a - b), e = []; for (let i = 1; i < B; i++) { const k = Math.floor(i * s.length / B); if (k && s[k] > s[k - 1]) { const v = (s[k] + s[k - 1]) / 2; if (!e.length || v > e.at(-1)) e.push(v); } } return e; };
  const toBin = (v, e) => { let lo = 0, hi = e.length; while (lo < hi) { const m = lo + hi >> 1; if (v > e[m]) lo = m + 1; else hi = m; } return lo; };
  const toBins = (X, E) => X.map(r => r.map((v, j) => toBin(v, E[j])));

  /** 各损失的一、二阶导数，以及需要重新求叶子值时的做法（传入叶内残差）。 */
  const losses = {
    sq: { init: y => y.reduce((a, b) => a + b, 0) / y.length, g: (y, F) => F - y, h: () => 1, loss: (y, F) => (y - F) ** 2 },
    log: { init: () => 0, g: (y, F) => sig(F) - y, h: (y, F) => Math.max(1e-6, sig(F) * (1 - sig(F))), loss: (y, F) => Math.log1p(Math.exp(-(2 * y - 1) * F)) },
    abs: { init: y => median(y), g: (y, F) => Math.sign(F - y), h: () => 1, leaf: r => median(r), loss: (y, F) => Math.abs(y - F) },
    huber: { init: y => median(y), g: (y, F) => Math.max(-1, Math.min(1, F - y)), h: () => 1, leaf: r => { let m = median(r); for (let k = 0; k < 8; k++) m += r.reduce((s, v) => s + Math.max(-1, Math.min(1, v - m)), 0) / r.length; return m; }, loss: (y, F) => { const d = Math.abs(y - F); return d < 1 ? d * d / 2 : d - .5; } },
    q90: { init: y => median(y, .9), g: (y, F) => F > y ? .1 : -.9, h: () => 1, leaf: r => median(r, .9), loss: (y, F) => Math.max(.9 * (y - F), .1 * (F - y)) }
  };

  function grow(bX, g, h, idx, E, o, cols) {
    const D = E.length, sum = id => { let G = 0, H = 0; for (const i of id) { G += g[i]; H += h[i]; } return [G, H]; };
    const gains = nd => {
      const base = nd.idx.length ? nd.G ** 2 / (nd.H + o.lambda) : 0;
      return cols.map(j => {
        const B = E[j].length + 1, G = new Float64Array(B), H = new Float64Array(B), N = new Int32Array(B), out = new Float64Array(B - 1).fill(-Infinity);
        for (const i of nd.idx) { const b = bX[i][j]; G[b] += g[i]; H[b] += h[i]; N[b]++; }
        if (nd.idx.length) for (let b = 0, a = 0, c = 0, n = 0; b < B - 1; b++) { a += G[b]; c += H[b]; n += N[b]; const m = nd.idx.length - n; if (!n || !m || n < o.minLeaf || m < o.minLeaf || c < o.mcw || nd.H - c < o.mcw) continue; out[b] = .5 * (a * a / (c + o.lambda) + (nd.G - a) ** 2 / (nd.H - c + o.lambda) - base) - o.gamma; }
        return out;
      });
    };
    const make = (id, d) => { const [G, H] = sum(id); return { idx: id, G, H, d, w: id.length ? -G / (H + o.lambda) : 0 }; };
    const pick = nd => { let best = { gain: 1e-9 }; gains(nd).forEach((v, k) => v.forEach((x, b) => { if (x > best.gain) best = { gain: x, j: cols[k], b }; })); return nd.best = best; };
    const split = (nd, { j, b }) => { nd.j = j; nd.b = b; nd.cut = E[j][b]; nd.L = make(nd.idx.filter(i => bX[i][j] <= b), nd.d + 1); nd.R = make(nd.idx.filter(i => bX[i][j] > b), nd.d + 1); return [nd.L, nd.R]; };
    const root = make(idx, 0); let L = [root];
    if (o.grow === "leaf") { pick(root); while (L.length < o.leaves) { const k = L.reduce((m, q, i) => q.best.gain > L[m].best.gain ? i : m, 0); if (L[k].best.j === undefined) break; const c = split(L[k], L[k].best); c.forEach(q => q.d < (o.leafDepth ?? o.depth) ? pick(q) : q.best = { gain: 0 }); L.splice(k, 1, ...c); } }
    else for (let d = 0; d < o.depth; d++) {
      if (o.grow === "sym") {
        const A = L.map(gains); let best = { gain: 1e-9 };
        cols.forEach((j, k) => { for (let b = 0; b < E[j].length; b++) { let s = 0; for (const a of A) { const v = a[k][b]; if (v > 0) s += v; } if (s > best.gain) best = { gain: s, j, b }; } });
        if (best.j === undefined) break; L = L.flatMap(q => split(q, best));
      } else { const next = L.flatMap(q => { const b = pick(q); return b.j === undefined ? [] : split(q, b); }); if (!next.length) break; L = next; }
    }
    root.D = D; return root;
  }
  const leafOf = (nd, r) => { while (nd.L) nd = r[nd.j] <= nd.b ? nd.L : nd.R; return nd; };
  const leaves = nd => nd.L ? [...leaves(nd.L), ...leaves(nd.R)] : [nd];

  /** 训练 rounds 棵树。evals 是若干 [X, y]，返回每组数据逐轮的平均损失；keep(k, F 列表) 可取中间预测。 */
  function boost(X, y, opt, evals = [], keep) {
    const o = { loss: "sq", rounds: 50, eta: .1, depth: 3, leaves: 1e9, grow: "level", lambda: 0, gamma: 0, mcw: 0, minLeaf: 1, subsample: 1, colsample: 1, bins: 64, seed: 1, ...opt }, f = losses[o.loss], r = Demo.rng(o.seed), n = y.length, D = X[0].length;
    const E = X[0].map((_, j) => edges(X.map(q => q[j]), o.bins)), bX = toBins(X, E), ev = [[X, y], ...evals].map(([Z, t]) => ({ b: Z === X ? bX : toBins(Z, E), t, F: Z.map(() => f.init(y)), hist: [] })), trees = [];
    const log = k => { ev.forEach(e => { if (e.t) e.hist.push(e.t.reduce((s, v, i) => s + f.loss(v, e.F[i]), 0) / e.t.length); }); keep?.(k, ev.map(e => e.F)); };
    log(0);
    for (let k = 1; k <= o.rounds; k++) {
      const F = ev[0].F, g = y.map((v, i) => f.g(v, F[i])), h = y.map((v, i) => f.h(v, F[i]));
      let idx = y.map((_, i) => i), cols = X[0].map((_, j) => j); if (o.subsample < 1) idx = idx.filter(() => r.u() < o.subsample); if (o.colsample < 1) { cols = cols.map(j => [r.u(), j]).sort((a, b) => a[0] - b[0]).slice(0, Math.max(1, Math.round(D * o.colsample))).map(q => q[1]); }
      const t = grow(bX, g, h, idx, E, o, cols); if (f.leaf) for (const q of leaves(t)) q.w = f.leaf(q.idx.map(i => y[i] - F[i]));
      trees.push(t); ev.forEach(e => { for (let i = 0; i < e.F.length; i++) e.F[i] += o.eta * leafOf(t, e.b[i]).w; }); log(k);
    }
    return { trees, hist: ev.map(e => e.hist), E, F: ev.map(e => e.F), predict: r => trees.reduce((s, t) => s + o.eta * leafOf(t, toBins([r], E)[0]).w, f.init(y)) };
  }

  const cache = {};
  /**
   * 参数对照：选一个参数，三个取值同时训练，看每个取值学出的函数和训练、验证误差。
   * params: {id: {label, values:[三个], names?, why}}；data: {dim, f(x), noise, n, extra}，分类时 f 返回对数几率。
   */
  function lab({ title, lead, params, base, data, tasks, first }) {
    const hues = ["a", "b", "c"], ids = Object.keys(params), S = 5, G = 22;
    const make = (d, n, seed) => { const r = Demo.rng(seed), X = Array.from({ length: n }, () => Array.from({ length: d.dim + (d.extra || 0) }, () => r.u())); return [X, X.map(x => base.loss === "log" ? +(r.u() < sig(d.f(x))) : d.f(x) + d.noise * r.n())]; };
    const grid = d => d.dim === 1 ? Array.from({ length: 100 }, (_, i) => [(i + .5) / 100]) : Array.from({ length: G * G }, (_, i) => [(i % G + .5) / G, 1 - (Math.floor(i / G) + .5) / G, ...Array(d.extra || 0).fill(.5)]);
    function run(p, task) {
      return cache[p + task] ??= (() => {
        const d = tasks ? tasks[task] : data, val = make(d, 1200, 999), Z = grid(d), R = base.rounds, marks = [0, 1, 2, 3, 5, 8, 12, 18, 25, 35, 50, 70, 100, 140, 200, 280, 400].filter(k => k < R).concat(R);
        const runs = params[p].values.map(v => {
          const tr = Array(R + 1).fill(0), va = Array(R + 1).fill(0), snap = {}; let leafN = 0;
          for (let s = 0; s < S; s++) { const [X, y] = make(d, d.n, 11 + s), o = { ...base, ...params[p].fix, [p]: v, seed: s + 1 }, m = boost(X, y, o, s ? [val] : [val, [Z]], (k, F) => { if (!s && marks.includes(k)) snap[k] = [...F[2]]; }); m.hist[0].forEach((q, k) => tr[k] += q / S); m.hist[1].forEach((q, k) => va[k] += q / S); if (!s) leafN = m.trees.reduce((q, t) => q + leaves(t).length, 0) / R; }
          const best = va.indexOf(Math.min(...va)); return { v, tr, va, snap, best, min: va[best], leafN };
        });
        return { d, runs, marks, Z, pts: make(d, d.n, 11), name: i => params[p].names?.[i] ?? String(params[p].values[i]) };
      })();
    }
    const controls = [...(ids.length > 1 ? [{ id: "p", label: "比较哪个参数", value: first || ids[0], options: ids.map(k => [k, params[k].label]) }] : []), ...(tasks ? [{ id: "task", label: "真实规律", value: Object.keys(tasks)[0], options: Object.entries(tasks).map(([k, t]) => [k, t.label]) }] : [])];
    const panel = W => Math.min((W - 24) / 3, 200);
    Demo.mount({
      title, lead, controls, height: W => panel(W) + 250, tween: 200, hold: 420, legend: tasks ? [] : [data.dim === 1 ? ["ink", "真实规律"] : ["ink", "正类训练点（另一种颜色的点为负类）"]],
      frames({ p = ids[0], task = "" }) {
        const q = run(p, task), P = params[p];
        return q.marks.map((k, i) => {
          const win = q.runs.reduce((m, r, j) => r.min < q.runs[m].min ? j : m, 0), end = i === q.marks.length - 1;
          return { q, p, k, hold: end ? 4000 : undefined, say: !i ? `三个模型只有“${P.label}”不同，其余参数一样，训练数据也一样。实线是验证误差，虚线是训练误差，均为 ${S} 份训练集的平均。` : !end ? `第 ${k} 轮。验证误差：${q.runs.map((r, j) => `${q.name(j)} 为 ${Demo.fmt(r.va[k], 3)}`).join("，")}。` : `最低验证误差：${q.runs.map((r, j) => `${j === win ? "<b>" : ""}${q.name(j)} 在第 ${r.best} 轮为 ${Demo.fmt(r.min, 3)}${j === win ? "</b>" : ""}`).join("；")}。${typeof P.why === "function" ? P.why(task) : P.why}` };
        });
      },
      draw(g, s) {
        const { d, runs, Z, pts, name } = s.q, w = panel(g.W), M = base.loss === "log" ? 4 : 1.8, hs = hues;
        runs.forEach((r, i) => {
          const x = i * (w + 12), P = r.snap[s.k]; g.dot(x + 6, 10, hs[i], 5); g.text(name(i), x + 16, 10, { bold: true, size: 12 });
          if (d.dim === 1) { const Y = v => 24 + w * (.5 - v / (2 * M)), X = v => x + v * w; g.box(x, 24, w, w); pts[0].forEach((u, j) => { const v = Y(pts[1][j]); if (v > 26 && v < 22 + w) g.dot(X(u[0]), v, "soft", 2.5, .55); }); g.line(Z.map(z => [X(z[0]), Y(d.f(z))]), "ink", 1.2, [4, 3]); g.line(P.flatMap((v, j) => [[X(j / 100), Y(v)], [X((j + 1) / 100), Y(v)]]), hs[i], 2.4); }
          else { const e = k => Math.round(k * w / G); P.forEach((v, j) => { const c = j % G, q = Math.floor(j / G); g.rect(Math.round(x) + e(c), 24 + e(q), e(c + 1) - e(c), e(q + 1) - e(q), v >= 0 ? "a" : "b", Math.min(1, Math.abs(v) / M) * .75); }); if (!tasks) pts[0].slice(0, 120).forEach((u, j) => g.dot(x + u[0] * w, 24 + (1 - u[1]) * w, pts[1][j] ? "ink" : "bg", 2.6)); g.box(x, 24, w, w); }
        });
        const R = runs[0].va.length - 1, all = runs.flatMap(r => r.va), lo = 0, hi = all.reduce((a, b) => Math.max(a, b), 0), top = Math.min(hi, runs[0].va[0] * 1.35), sq = k => Math.sqrt(k / R);
        const A = g.axes({ x: 40, y: 24 + w + 38, w: g.W - 52, h: 150, xd: [0, 1], yd: [lo, top], yt: [0, +(top / 2).toPrecision(1), +top.toPrecision(1)].filter((v, i, a) => v <= top && a.indexOf(v) === i), title: "误差随棵数的变化（横轴按平方根压缩）" });
        for (const k of [1, 10, 50, 100, 200, 400].filter(k => k <= R)) g.text(k, A.X(sq(k)), A.y + A.h + 12, { size: 11, c: "soft", align: "center" });
        const L = (h, c, ww, dash, al) => g.line(h.slice(0, s.k + 1).map((v, k) => [A.X(sq(k)), A.Y(Math.min(top, v))]), c, ww, dash, al);
        runs.forEach((r, i) => { L(r.tr, hs[i], 1.5, [4, 4], .8); L(r.va, hs[i], 2.6); g.dot(A.X(sq(s.k)), A.Y(Math.min(top, r.va[s.k])), hs[i], 4); if (s.k === R) g.dot(A.X(sq(r.best)), A.Y(r.min), hs[i], 7); });
      }
    });
  }
  window.Trees = { boost, lab, grow, leaves, leafOf, toBins, edges, losses, sig };
})();
