/* 动图共用框架。每个动图提供 frames(参数) 生成逐步状态，draw(画笔, 当前步, 上一步, 进度) 负责绘制。 */
(() => {
  const root = document.documentElement, query = new URLSearchParams(location.search);
  const setTheme = t => { if (t === "light" || t === "dark") root.dataset.theme = t; };
  setTheme(query.get("theme"));

  const lerp = (a, b, t) => a + (b - a) * t, ease = t => t * t * (3 - 2 * t);
  /** 可复现的随机数。 */
  const rng = seed => {
    const u = () => { seed = seed + 0x6d2b79f5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    return { u, n: () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u()) };
  };
  const fmt = (v, d = 2) => (Math.abs(v) < .5 * 10 ** -d ? 0 : v).toFixed(d).replace("-", "−");

  class Pen {
    constructor(canvas) { this.canvas = canvas; this.x = canvas.getContext("2d"); this.probe = document.createElement("i"); document.body.append(this.probe); this.cache = {}; }
    resize(h) {
      const r = window.devicePixelRatio || 1; this.W = this.canvas.clientWidth; this.H = h;
      this.canvas.style.height = h + "px"; this.canvas.width = this.W * r; this.canvas.height = h * r; this.x.setTransform(r, 0, 0, r, 0, 0); this.cache = {};
    }
    clear() { this.x.clearRect(0, 0, this.W, this.H); }
    color(name) { return this.cache[name] ??= (this.probe.style.color = `var(--${name})`, getComputedStyle(this.probe).color); }
    line(pts, c = "ink", w = 2, dash = [], alpha = 1) { const x = this.x; x.save(); x.globalAlpha = alpha; x.strokeStyle = this.color(c); x.lineWidth = w; x.lineJoin = "round"; x.setLineDash(dash); x.beginPath(); pts.forEach((p, i) => i ? x.lineTo(...p) : x.moveTo(...p)); x.stroke(); x.restore(); }
    dot(px, py, c = "a", r = 5, alpha = 1) { const x = this.x; x.save(); x.globalAlpha = alpha; x.beginPath(); x.arc(px, py, r, 0, 7); x.fillStyle = this.color(c); x.fill(); x.lineWidth = 1.5; x.strokeStyle = this.color("bg"); x.stroke(); x.restore(); }
    rect(px, py, w, h, c = "a", alpha = 1, r = 0) { if (h < 0) { py += h; h = -h; } if (w < 0) { px += w; w = -w; } const x = this.x; x.save(); x.globalAlpha = alpha; x.fillStyle = this.color(c); x.beginPath(); x.roundRect(px, py, w, h, Math.min(r, w / 2, h / 2)); x.fill(); x.restore(); }
    box(px, py, w, h, c = "line", lw = 1, r = 0) { const x = this.x; x.save(); x.strokeStyle = this.color(c); x.lineWidth = lw; x.beginPath(); x.roundRect(px, py, w, h, r); x.stroke(); x.restore(); }
    text(s, px, py, { c = "ink", size = 13, align = "left", base = "middle", bold = false, alpha = 1 } = {}) { const x = this.x; x.save(); x.globalAlpha = alpha; x.fillStyle = this.color(c); x.font = `${bold ? 600 : 400} ${size}px system-ui, "PingFang SC", "Noto Sans SC", "Microsoft YaHei", sans-serif`; x.textAlign = align; x.textBaseline = base; x.fillText(s, px, py); x.restore(); }
    arrow(x1, y1, x2, y2, c = "soft", w = 1.5, alpha = 1) { const t = Math.atan2(y2 - y1, x2 - x1), s = 6; this.line([[x1, y1], [x2, y2]], c, w, [], alpha); this.line([[x2 - s * Math.cos(t - .5), y2 - s * Math.sin(t - .5)], [x2, y2], [x2 - s * Math.cos(t + .5), y2 - s * Math.sin(t + .5)]], c, w, [], alpha); }
    /** 数值着色的单元格：正值蓝，负值橙，深浅表示大小。 */
    cell(px, py, w, h, v, max, label = fmt(v, 1), size = 12) { this.rect(px, py, w - 2, h - 2, "shade", 1, 3); this.rect(px, py, w - 2, h - 2, v >= 0 ? "a" : "b", Math.min(1, Math.abs(v) / max) * .5, 3); if (label !== "") this.text(label, px + w / 2 - 1, py + h / 2, { align: "center", size }); }
    /** 建立坐标系，返回 数据 → 像素 的换算。 */
    axes({ x, y, w, h, xd, yd, title, xt = [], yt = [], xl }) {
      const X = v => x + (v - xd[0]) / (xd[1] - xd[0]) * w, Y = v => y + h - (v - yd[0]) / (yd[1] - yd[0]) * h;
      for (const v of yt) { this.line([[x, Y(v)], [x + w, Y(v)]], "line", 1); this.text(String(typeof v === "number" ? Number(v.toPrecision(3)) : v).replace("-", "−"), x - 6, Y(v), { c: "soft", size: 11, align: "right" }); }
      this.line([[x, y + h], [x + w, y + h]], "soft", 1);
      for (const v of xt) this.text(String(v).replace("-", "−"), X(v), y + h + 12, { c: "soft", size: 11, align: "center" });
      if (title) this.text(title, x, y - 12, { size: 13, bold: true }); if (xl) this.text(xl, x + w, y + h + 12, { c: "soft", size: 11, align: "right" });
      return { X, Y, x, y, w, h };
    }
  }

  function mount({ title, lead, controls = [], legend = [], height = 360, frames, draw, tween = 550, hold = 1000 }) {
    document.title = title;
    const main = document.createElement("main"); document.body.append(main);
    main.innerHTML = `<h1></h1><p class="lead"></p><div class="bar opts"></div><canvas role="img"></canvas><div class="key"></div><p class="say" aria-live="polite"></p>
      <div class="bar"><button class="main">播放</button><button class="prev" aria-label="上一步">上一步</button><button class="next" aria-label="下一步">下一步</button><input class="time" type="range" min="0" step="1" aria-label="进度"><span class="count"></span></div>`;
    const $ = s => main.querySelector(s), params = {};
    $("h1").textContent = title; $(".lead").textContent = lead;
    $(".key").innerHTML = legend.map(([c, t]) => `<span><i style="background:var(--${c})"></i>${t}</span>`).join("");
    const pen = new Pen($("canvas")); $("canvas").setAttribute("aria-label", title);
    let list = [], at = 0, from = 0, start = 0, playing = false, raf = 0, timer = 0;

    for (const c of controls) {
      params[c.id] = c.value; const label = document.createElement("label"); let input;
      if (c.options) { input = document.createElement("select"); input.innerHTML = c.options.map(([v, t]) => `<option value="${v}">${t}</option>`).join(""); input.value = c.value; label.append(c.label, input); }
      else if (typeof c.value === "boolean") { input = document.createElement("input"); input.type = "checkbox"; input.checked = c.value; label.append(input, c.label); }
      else { input = document.createElement("input"); input.type = "range"; Object.assign(input, { min: c.min, max: c.max, step: c.step }); input.value = c.value; const out = document.createElement("output"); out.textContent = c.value; label.append(c.label, input, out); input.addEventListener("input", () => out.textContent = input.value); }
      input.addEventListener("input", () => { params[c.id] = c.options ? input.value : typeof c.value === "boolean" ? input.checked : +input.value; rebuild(c.keep !== false); });
      $(".opts").append(label);
    }
    if (!controls.length) $(".opts").remove();

    const paint = t => { pen.clear(); draw(pen, list[at], list[from], t, { params, list, at }); };
    const loop = now => { const t = Math.min(1, (now - start) / tween); paint(ease(t)); if (t < 1) raf = requestAnimationFrame(loop); else if (playing) timer = setTimeout(() => at < list.length - 1 ? go(at + 1) : stop(), list[at].hold ?? hold); };
    const sync = () => { $(".say").innerHTML = list[at].say; $(".time").max = list.length - 1; $(".time").value = at; $(".count").textContent = `${at + 1} / ${list.length}`; $(".prev").disabled = at === 0; $(".next").disabled = at === list.length - 1; report(); };
    function go(i, animate = true) { cancelAnimationFrame(raf); clearTimeout(timer); from = animate ? at : i; at = i; sync(); if (animate && !matchMedia("(prefers-reduced-motion: reduce)").matches) { start = performance.now(); raf = requestAnimationFrame(loop); } else { paint(1); if (playing) timer = setTimeout(() => at < list.length - 1 ? go(at + 1) : stop(), hold + tween); } }
    function stop() { playing = false; clearTimeout(timer); $(".main").textContent = at === list.length - 1 ? "重播" : "播放"; }
    function rebuild(keep) { list = frames(params); stop(); resize(); go(keep ? Math.min(at, list.length - 1) : 0, false); stop(); }
    function resize() { pen.resize(typeof height === "function" ? height($("canvas").clientWidth, params) : height); }
    let last = 0; const report = () => { const h = Math.ceil(main.getBoundingClientRect().height); if (h !== last && parent !== window) parent.postMessage({ type: "demo-height", height: last = h }, "*"); };

    $("button.main").onclick = () => { if (playing) return stop(); playing = true; $("button.main").textContent = "暂停"; go(at === list.length - 1 ? 0 : at + 1); };
    $(".prev").onclick = () => { stop(); go(at - 1); stop(); }; $(".next").onclick = () => { stop(); go(at + 1); stop(); };
    $(".time").oninput = e => { stop(); go(+e.target.value, false); stop(); };
    const redraw = () => { resize(); paint(1); report(); };
    new ResizeObserver(() => { if ($("canvas").clientWidth !== pen.W) redraw(); report(); }).observe(main);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);
    addEventListener("message", e => { if (e.source === parent && e.data?.type === "demo-theme") { setTheme(e.data.theme); redraw(); } });
    rebuild(false);
    window.__demo = { go, get count() { return list.length; } };
  }
  window.Demo = { mount, rng, lerp, fmt };
})();
