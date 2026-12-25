# Time-MoE 与 Sundial：更大的底座，会生成未来

> **一句话**：Time-MoE 用混合专家把时间序列底座做到 24 亿参数，每次只动用其中一小部分。Sundial 用流匹配一次生成一整段未来，因此能给出“要么回来、要么离开”这种多种可能。

- 家族：时间序列
- 时间：Time-MoE 2024；Sundial 2025
- 原文：[Time-MoE](https://arxiv.org/abs/2409.16040) · [Sundial](https://arxiv.org/abs/2502.00816)

## 要解决什么问题

[Chronos](chronos.md)、[TimesFM](timesfm.md)、[Moirai](moirai.md) 证明了时间序列底座可以零样本预测。接下来有两个问题：

- **做大之后算不起**。参数翻倍，每次预测的计算也翻倍。而不同序列的规律差别很大，未必每次都需要全部参数。
- **输出太死板**。用均方误差训练，只会给出平均值；用高斯或 t 分布，形状是人为规定的；把数值切成 Token，又损失精度。

Time-MoE 处理第一个问题，Sundial 处理第二个。

## 推导：Time-MoE

### 第一步：每个时刻一个 Token

不切片段，每个数值直接变成一个向量，输入只能向前看的 Transformer。训练时每个位置都预测后面的值，损失用 Huber，减小异常值的影响。

### 第二步：前馈层换成一组专家

路由器给 $N=8$ 位专家打分，只用前 $K=2$ 名，再加一位始终参与的共享专家：

```math
r=\mathrm{softmax}(W_rx),\qquad y=\sum_{i\in\mathrm{Top}_K}r_i\,E_i(x)+\sigma(W_sx)\,E_{\text{共享}}(x)
```

$E_i$ 是一个小前馈网络， $\sigma$ 是 sigmoid。参数量随 $N$ 增长，每次的计算量只随 $K$ 增长。论文最大的模型有 24 亿参数，每次用到 11 亿。

### 第三步：不让少数专家包揽一切

被选中的专家得到训练，变得更好，下次更容易被选中。放任不管，多数专家会闲置。于是增加一项损失：

```math
\mathcal L_{\text{均衡}}=N\sum_{i=1}^N f_i\,\bar r_i
```

$f_i$ 是专家 $i$ 实际分到的比例， $\bar r_i$ 是平均得分。越忙的专家，得分越被压低。论文中这一项的系数是 0.02。

[▶ 动图：路由器分派任务：每次只叫醒两位专家](../../demos/moe-route.html)

1. 播放。四类片段依次到来，专家逐渐有了分工。结束时最忙的专家承担 21%，平均应是 13%，有一位几乎没有干活。
2. 均衡力度调到 0，最忙的承担 49%，4 位几乎没有干活。**一半参数白白占着空间**。
3. 调到 1，最忙的只承担 14%。
4. 每次叫醒 8 位，等于没有路由，每次都用全部参数。

动图用简单的规则模拟“熟练之后更容易被选中”，不是训练出来的网络。

### 第四步：四个输出头

输出头分别预测未来 1、8、32、64 步。要预测 100 步，就依次选最合适的头拼起来，比一步一步走快得多。

## 推导：Sundial

### 第一步：平均值可能不是任何一种未来

假设沉默的用户有一半会恢复，一半会离开。均方误差的最优解是两者的平均，**那个位置从来没有人**。

[▶ 动图：两种未来，平均出来的是第三种](../../demos/flow-fork.html)

1. 播放第一帧：平均值是一条中间的线，离最近的真实未来还差 1.92。
2. 第二帧：每一步各给一个均值和方差。范围是对的，但各步独立抽样，路径在两种未来之间乱跳，平均差 2.42。
3. 第三帧：一次生成整条路径，每一条都像真实的某种未来，平均差 0.27。
4. 把两种未来的差距调到 0，平均值也很好。**只有存在多种可能时，才需要生成模型**。

### 第二步：流匹配，学会从噪声走到数据

需要一个办法，从复杂的分布里抽样。流匹配的想法是：从容易抽样的噪声出发，**沿着学到的速度走**，终点就落在数据分布里。

训练时取一段真实未来 $y$ 和一份噪声 $\varepsilon$，在两者之间连一条直线：

```math
y_t=t\,y+(1-t)\,\varepsilon,\qquad t\in[0,1]
```

$t=0$ 是噪声， $t=1$ 是数据。沿直线走的速度是 $y-\varepsilon$。让网络根据当前位置、时间和历史 $h$ 猜这个速度：

```math
\mathcal L=\mathbb E_{t,\varepsilon,y}\big\|v_\theta(y_t,t,h)-(y-\varepsilon)\big\|^2
```

同一个位置 $y_t$ 可能来自许多对不同的 $(y,\varepsilon)$。均方误差的最优解是它们速度的平均：

```math
v^*(y_t,t,h)=\mathbb E\big[\,y-\varepsilon\mid y_t,t,h\,\big]
```

可以证明，沿这个平均速度流动，每个时刻点的分布与训练时直线上的分布完全一致，所以 $t=1$ 时恰好是数据分布。**这里也用了均方误差，但平均的是速度，不是未来**。

预测时从噪声出发，分 $K$ 步走完：

```math
y\leftarrow y+\frac1K\,v_\theta\!\left(y,\tfrac kK,h\right),\qquad k=0,\dots,K-1
```

换一份噪声，就得到另一条未来。

[▶ 动图：从噪声走到数据：流匹配](../../demos/flow-path.html)

1. 播放。120 个随机点从左边出发，先一起移动，再逐渐分成两群。终点只有 2% 落在两群中间。
2. 只走 1 步，所有点都落在中间。**第一步的速度指向平均值**，与均方误差一样。
3. 走 3 步，9% 落在中间；走 30 步，1%。
4. 把回来的概率调到 0.1，终点有 11% 落在右边。比例也学到了，不只是位置。

直线路径不代表走法是直的。训练时每一对都连直线，许多直线交叉之后，平均速度的方向会变，所以仍要走几步。

### 第三步：接到时间序列上

- 历史按 16 个点一片切成 Token，用只能向前看的 Transformer 编码，得到 $h$。
- 一个小网络充当 $v_\theta$，一次生成一整段未来。
- 走 50 步，抽 20 条路径，再取平均、中位数或任意分位数。

## 图解

```mermaid
flowchart TB
    X["历史"] --> TM["Time-MoE<br/>每个时刻一个 Token"]
    X --> SD["Sundial<br/>16 个点一片"]
    TM --> R["路由器"] -->|"8 选 2"| E["专家"] --> O["1 / 8 / 32 / 64 步的输出头"] --> P1["一条预测"]
    TM --> SH["共享专家"] --> O
    SD --> H["历史表示 h"] --> V["速度网络"]
    N["随机噪声"] --> V -->|"走 K 步"| P2["一条可能的未来"]
    P2 -->|"换噪声，重复 20 次"| Q["分位数、概率"]
```

## 手算例子

**均衡损失**。4 位专家。

- 完全均匀： $f_i=\bar r_i=0.25$，损失 $4\times4\times0.0625=1$。
- 一位包揽： $f=(1,0,0,0)$， $\bar r=(0.7,0.1,0.1,0.1)$，损失 $4\times0.7=2.8$。

**流匹配走两步**。数据只有一个值 3，此时速度是 $v=(3-y)/(1-t)$。从噪声 $y=-1$ 出发：

- $t=0$： $v=4$，走半步，到 $-1+0.5\times4=1$。
- $t=0.5$： $v=(3-1)/0.5=4$，再走半步，到 $1+2=3$。

只有一个终点时路径是直线，一步也能走对。有两个终点时，第一步的速度是两边的平均，才需要多走几步。

## 从零实现

```python
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
# ---------- a. 混合专家：每个时刻只让两个专家干活 ----------
L = 64
def mixed(n, g):
    """8 种完全不同的走法混在一起，考下一步。"""
    k = torch.randint(0, 8, (n,), generator=g); t = torch.arange(L + 1).float()[None]; p = 6.28 * torch.rand(n, 1, generator=g); a = .5 + torch.rand(n, 1, generator=g); e = torch.randn(n, L + 1, generator=g)
    X = [torch.sin(6.28 * t / 8 + p), torch.sin(6.28 * t / 24 + p), torch.sign(torch.sin(6.28 * t / 12 + p)), ((t / 16 + p) % 1) * 2 - 1, (torch.sin(6.28 * t / 10 + p) > .8).float() * 2, torch.sin(6.28 * t / 8 + p) * torch.sin(6.28 * t / 40 + p), torch.abs(torch.sin(6.28 * t / 20 + p)), torch.sin(6.28 * t / 6 + p) + torch.sin(6.28 * t / 15 + p)]
    return (torch.stack(X)[k, torch.arange(n)] * a + .1 * e), k
class MoE(nn.Module):
    """路由器给每个专家打分，只用前两名；另有一个始终参与的共享专家。"""
    def __init__(s, d, w, N=8, K=2): super().__init__(); s.N, s.K = N, K; s.r = nn.Linear(d, N); s.a = nn.Parameter(torch.randn(N, d, w) / d ** .5); s.b = nn.Parameter(torch.randn(N, w, d) / w ** .5 * .5); s.sh = nn.Sequential(nn.Linear(d, w), nn.GELU(), nn.Linear(w, d)); s.g = nn.Linear(d, 1)
    def forward(s, x):
        q = s.r(x).softmax(-1); v, i = q.topk(s.K, -1); m = torch.zeros_like(q).scatter(-1, i, 1.); h = torch.einsum("btd,ndw->btnw", x, s.a); o = torch.einsum("btnw,nwd->btnd", F.gelu(h), s.b); s.use = m.mean((0, 1)) / s.K; s.aux = s.N * (s.use.detach() * q.mean((0, 1))).sum(); s.pick = i[..., 0]       # 教学写法：全部算完再乘 0；真正省算力要按专家分组
        return (o * (q * m)[..., None]).sum(-2) + torch.sigmoid(s.g(x)) * s.sh(x)
class Dec(nn.Module):
    def __init__(s, ff, d=32): super().__init__(); s.i, s.p = nn.Linear(1, d), nn.Embedding(L, d); s.a = nn.ModuleList([nn.MultiheadAttention(d, 4, batch_first=True) for _ in range(2)]); s.f = nn.ModuleList([ff(d) for _ in range(2)]); s.n = nn.ModuleList([nn.LayerNorm(d) for _ in range(4)]); s.o = nn.Linear(d, 1); s.register_buffer("m", torch.triu(torch.ones(L, L, dtype=torch.bool), 1))
    def forward(s, x):
        h = s.i(x[..., None]) + s.p.weight
        for j in range(2): u = s.n[2 * j](h); h = h + s.a[j](u, u, u, attn_mask=s.m, need_weights=False)[0]; h = h + s.f[j](s.n[2 * j + 1](h))
        return s.o(h)[..., 0]
dense = lambda w: lambda d: nn.Sequential(nn.Linear(d, w), nn.GELU(), nn.Linear(w, d))
def part_a(steps=2500):
    for nm, ff, al in (("普通前馈，宽 48", dense(48), 0), ("8 专家选 2，有均衡损失", lambda d: MoE(d, 16), .02), ("8 专家选 2，无均衡损失", lambda d: MoE(d, 16), 0.), ("普通前馈，宽 144", dense(144), 0)):
        R = []
        for sd in range(3):
            torch.manual_seed(sd); m = Dec(ff); g = torch.Generator().manual_seed(sd); opt = torch.optim.AdamW(m.parameters(), 2e-3)
            for i in range(steps):
                for q in opt.param_groups: q["lr"] = 2e-3 * min(1, i / 100, 1.02 - i / steps)
                x, _ = mixed(64, g); l = F.huber_loss(m(x[:, :-1]), x[:, 1:]) + (al * sum(f.aux for f in m.f) if al else 0); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
            with torch.no_grad(): x, k = mixed(2000, torch.Generator().manual_seed(99)); e = ((m(x[:, :-1]) - x[:, 1:]) ** 2)[:, 24:].mean().item()
            moe = isinstance(m.f[0], MoE); R.append([e, m.f[1].use.max().item() if moe else 0]); pk = m.f[1].pick if moe else None
        n = sum(p.numel() for f in m.f for p in f.parameters()); act = n if not moe else sum(sum(p.numel() for q, p in f.named_parameters() if q not in "ab") + (f.a.numel() + f.b.numel()) * 2 // 8 for f in m.f); R = np.array(R)
        print(f"{nm:14s} 前馈参数 {n:5d}  每次用到 {act:5d}  均方误差 {R[:, 0].mean():.4f} ± {R[:, 0].std():.4f}" + (f"  最忙的专家承担 {R[:, 1].mean():.2f}" if moe else ""), flush=True)
        if al: print("   第二层里，每种走法最常用的专家占比：", " ".join(f"{(lambda c: f'{c.argmax()}号{c.max() / c.sum():.2f}')(torch.bincount(pk[k == j].flatten(), minlength=8))}" for j in range(8)))
# ---------- b. 流匹配：不预测平均，而是学会“生成未来” ----------
C, H = 24, 12
def fork(n, seed):
    """历史末尾的状态决定大方向；未来一半的可能向上、一半向下，步调也不同。"""
    r = np.random.default_rng(seed); lv, am = r.normal(size=(n, 1)), r.uniform(.5, 1.5, (n, 1)); t = np.arange(C + H); base = lv + am * np.sin(2 * np.pi * t / 12)[None]; pu = 1 / (1 + np.exp(-2 * lv)); d = np.where(r.random((n, 1)) < pu, 1, -1); sp = r.uniform(.8, 1.2, (n, 1)); y = base + np.where(t >= C, d * sp * am * 2 * (1 - np.exp(-(t - C + 1) / 4)), 0) + .1 * r.normal(size=base.shape); f = lambda v: torch.tensor(v, dtype=torch.float32); return f(y[:, :C]), f(y[:, C:]), f(d[:, 0]), f(pu[:, 0])
class Head(nn.Module):
    def __init__(s, kind, w=128): super().__init__(); s.k = kind; s.e = nn.Sequential(nn.Linear(C, w), nn.GELU(), nn.Linear(w, w), nn.GELU()); s.n = nn.Sequential(nn.Linear(w + (H + 16 if kind in ("流匹配", "扩散") else 0), w), nn.GELU(), nn.Linear(w, w), nn.GELU(), nn.Linear(w, {"高斯": 2 * H, "分位数": 9 * H}.get(kind, H))); s.register_buffer("q", torch.arange(1, 10) / 10)
    def net(s, h, y, t): f = t[:, None] * 2 ** torch.arange(8) * 1.57; return s.n(torch.cat([h, y, f.sin(), f.cos()], 1))
    def loss(s, x, y):
        h = s.e(x); e = torch.randn_like(y); t = torch.rand(len(y))
        if s.k == "均方误差": return F.mse_loss(s.n(h), y)
        if s.k == "高斯": m, v = s.n(h).chunk(2, 1); return (v + (y - m) ** 2 * torch.exp(-2 * v) / 2).mean()
        if s.k == "分位数": d = y[:, None] - s.n(h).view(-1, 9, H); q = s.q[:, None]; return torch.maximum(q * d, (q - 1) * d).mean()
        if s.k == "流匹配": return F.mse_loss(s.net(h, t[:, None] * y + (1 - t[:, None]) * e, t), y - e)          # 从噪声到数据走直线，学每一点的速度
        a = torch.cos(t * 1.57)[:, None]; b = torch.sin(t * 1.57)[:, None]; return F.mse_loss(s.net(h, a * y + b * e, t), e)
    @torch.no_grad()
    def sample(s, x, S, K=20):
        h = s.e(x); n = len(x)
        if s.k == "均方误差": return s.n(h)[:, None].expand(-1, S, -1)
        if s.k == "高斯": m, v = s.n(h).chunk(2, 1); return m[:, None] + v.exp()[:, None] * torch.randn(n, S, H)
        if s.k == "分位数": q = s.n(h).view(-1, 9, H).sort(1).values; i = torch.randint(0, 9, (n, S, H)); return q.gather(1, i)
        h = h.repeat_interleave(S, 0); y = torch.randn(n * S, H); one = torch.ones(n * S)
        if s.k == "流匹配":
            for k in range(K): y = y + s.net(h, y, one * k / K) / K
        else:
            for k in range(K, 0, -1): t, u = min(k / K, .98) * 1.57, (k - 1) / K * 1.57; e = s.net(h, y, one * min(k / K, .98)); y0 = ((y - np.sin(t) * e) / np.cos(t)).clamp(-6, 6); y = np.cos(u) * y0 + np.sin(u) * e
        return y.view(n, S, H)
def crps(S, y): return ((S - y[:, None]).abs().mean(1) - (S[:, :, None] - S[:, None]).abs().mean((1, 2)) / 2).mean().item()
def energy(S, y): return ((S - y[:, None]).norm(dim=-1).mean(1) - (S[:, :, None] - S[:, None]).norm(dim=-1).mean((1, 2)) / 2).mean().item()     # 整条路径的得分
def middle(end, x): return ((end - x.mean(1, keepdim=True)).abs() / ((x.max(1).values - x.min(1).values)[:, None] / 2) < .9).float().mean().item()
def judge(S, D): x, y = D[:2]; return crps(S, y), energy(S, y), F.mse_loss(S.mean(1), y).item(), middle(S[..., -4:].mean(-1), x)
def part_b(steps=4000):
    X, E = fork(20000, 0), fork(1000, 1); print(f"真实未来落在“两条路中间”的比例 {middle(E[1][:, None, -4:].mean(-1), E[0]):.3f}")
    M = {}
    for k in ("均方误差", "高斯", "分位数", "扩散", "流匹配"):
        torch.manual_seed(0); m = M[k] = Head(k); opt = torch.optim.Adam(m.parameters(), 1e-3)
        for i in range(steps):
            for q in opt.param_groups: q["lr"] = 1e-3 * (1.02 - i / steps)
            b = torch.randint(0, len(X[0]), (256,)); l = m.loss(X[0][b], X[1][b]); opt.zero_grad(); l.backward(); opt.step()
        a = judge(m.sample(E[0], 40, 50), E); print(f"{k:6s} 单点得分 CRPS {a[0]:.3f}  整条路径得分 {a[1]:.3f}  均值的均方误差 {a[2]:.3f}  落在中间的比例 {a[3]:.3f}", flush=True)
    for K in (1, 2, 4, 10, 50): print(f"走 {K:2d} 步：" + "  ".join("%s CRPS %.3f 路径 %.3f 中间 %.3f" % (k, *(lambda a: (a[0], a[1], a[3]))(judge(M[k].sample(E[0], 40, K), E))) for k in ("流匹配", "扩散")), flush=True)
if __name__ == "__main__": [f() for k, f in (("a", part_a), ("b", part_b)) if k in (sys.argv[1:] or "ab")]
```

**混合专家**（单线程 CPU 约 50 分钟，与其他任务同时运行）。8 种走法完全不同的序列混在一起，预测下一步，3 个随机种子：

| 前馈层 | 前馈参数 | 每次用到 | 均方误差 | 最忙的专家承担 |
| --- | --- | --- | --- | --- |
| 普通，宽 48 | 6304 | 6304 | 0.0478 ± 0.0031 | 不适用 |
| 8 位专家选 2，有均衡损失 | 19122 | 6834 | **0.0359** ± 0.0016 | 13% |
| 8 位专家选 2，无均衡损失 | 19122 | 6834 | 0.0367 ± 0.0015 | 24% |
| 普通，宽 144 | 18784 | 18784 | 0.0379 ± 0.0023 | 不适用 |

- **每次只用 6834 个参数，效果与 18784 个参数的普通网络相当**，明显好于参数同样多的小网络。这就是混合专家的意义。
- **均衡损失让负担变均匀**，最忙的专家从 24% 降到 13%，正好接近平均的 12.5%。误差只有很小的改善，在波动范围内。
- **专家没有按走法明确分工**。查看每种走法最常用的专家，占比只有 16% 到 26%。“一位专家负责一种规律”是方便理解的说法，实际分工要模糊得多。

**流匹配**（约 10 分钟）。历史末尾的水平决定恢复的概率，之后要么上升、要么下降。历史 24 步，未来 12 步，抽 40 条、走 50 步。得分越低越好，“落在中间”是指结尾停在两条路之间的比例，真实数据是 0.208：

| 输出方式 | 单点得分 CRPS | 整条路径得分 | 均值的均方误差 | 落在中间的比例 |
| --- | --- | --- | --- | --- |
| 均方误差 | 0.901 | 3.295 | **1.559** | 0.492 |
| 每步一个高斯 | 0.629 | 2.603 | 1.593 | 0.417 |
| 每步 9 个分位数 | 0.545 | 2.431 | 1.593 | 0.386 |
| 扩散（预测噪声） | 0.666 | 2.437 | 2.021 | 0.293 |
| 流匹配 | **0.537** | **1.977** | 1.597 | **0.204** |

- **流匹配还原了真实的比例**，0.204 对 0.208。均方误差有近一半的预测停在没有人的位置。
- **只看单点，分位数几乎一样好**（0.545 对 0.537）。差别在整条路径：分位数各步独立抽样，得分 2.431，流匹配是 1.977。
- **只要平均值，均方误差最好**。生成模型在这个指标上没有优势。

步数的影响：

| 步数 | 流匹配 CRPS | 流匹配 路径 | 扩散 CRPS | 扩散 路径 |
| --- | --- | --- | --- | --- |
| 1 | 0.774 | 2.830 | 1.748 | 6.128 |
| 2 | 0.619 | 2.273 | 1.183 | 4.269 |
| 4 | 0.561 | 2.065 | 0.884 | 3.215 |
| 10 | 0.539 | 1.983 | 0.663 | 2.426 |
| 50 | 0.542 | 1.996 | 0.667 | 2.441 |

流匹配走 10 步已经足够。这里的扩散是最简单的写法：预测噪声、余弦日程、确定性采样，起点附近要除以很小的数，误差被放大。换成更好的参数化或采样器会改善，**不能据此说扩散一定更差**。

## 实验结论

- **Time-MoE 的规模**：训练数据约 3090 亿个点，其中 90.5% 是自然类数据。三种大小，每次用到的参数是 0.5、2、11 亿，总参数是 1.13、4.53、24 亿。
- **零样本**：平均均方误差，最大的模型 0.322，最小的 0.336；对照 Moirai 0.359，TimesFM 0.396，Chronos 0.416。微调一轮后降到 0.301。
- **消融**：完整 0.262，去掉混合专家 0.272，去掉均衡损失 0.275，去掉 Huber 0.267。**混合专家带来的精度提升约 4%，主要好处是省计算**：与同等精度的普通模型比，训练成本低 78%，推理低 39%。
- **选几位专家**：1、2、4、6、8 位的误差是 0.264、0.262、0.262、0.265、0.269，差别很小。
- **Sundial**：训练数据约 1 万亿个点，零样本均方误差比 Time-MoE 低 7.57%。在 GIFT-Eval 榜单上，MASE 0.727，是论文列出的最低值。
- **换掉输出方式**：流匹配 0.290，均方误差 0.296，扩散 0.314。注意这比较的是点预测，差别只有 2%；生成的价值要看概率指标。
- 论文承认的不足：预测偏保守，只能处理单变量，多段接续时会过于平滑。

## 用在流失预测时

1. 用户沉默之后的走向正是“两种未来”。需要整条活跃曲线时，用生成式输出；只要流失概率，一个二分类头更直接。
2. 从 Sundial 抽 20 条路径，概率只能精确到 5%。要估计 1% 的小概率，需要抽更多。
3. 两个底座的训练数据以自然、能源、交通等为主，用户行为很少。先与 [重复上周](ts-classification.md) 一类简单基线比较。
4. 需要用上促销等外部信息时，它们都不合适，看 [TimeXer](timexer.md) 或 [TFT](deepar-tft.md)。

## 注意

1. 混合专家省的是计算，不省内存，全部专家都要装进显存。
2. 教学代码把所有专家都算了一遍再乘 0，只说明原理，不会更快。
3. 抽样结果有随机性。同一位用户两次预测会不同，上线时要固定随机种子或抽足够多条。
4. 两篇论文的零样本对比由作者各自完成，测试数据是否在别人的训练集里很难完全排除。

## 在谱系中的位置

Time-MoE 接在 [TimesFM](timesfm.md) 之后，方向是规模与稀疏；[Toto](toto.md)、[TiRex](tirex.md) 走的是小而专的路线。Sundial 接在 [Moirai](moirai.md) 的混合分布之后，去掉了对分布形状的假设。逐步抽样的老办法见 [DeepAR](deepar-tft.md)。混合专家在多任务里的用法见 [MMoE 与 PLE](../60-optimization-transfer/multi-task-experts.md)，那里的专家全部参与，不做选择。

## 自测

1. 流匹配也用均方误差训练，为什么不会得到平均的未来？
2. 只走一步时，流匹配的结果等于什么？
3. 去掉均衡损失，精度只差一点，为什么仍然需要它？

<details>
<summary>参考答案</summary>

1. 均方误差平均的是当前位置上的速度，不是终点。离数据越近，当前位置越能说明它属于哪一群，平均的对象就只剩那一群。
2. $t=0$ 时位置里没有任何数据信息，速度是 $\mathbb E[y]-\varepsilon$，走一步正好到达平均值。
3. 没有它，专家可能闲置，参数占着显存却不起作用，模型的实际容量缩小，规模越大越浪费。

</details>

## 参考资料

- Time-MoE：[arXiv:2409.16040](https://arxiv.org/pdf/2409.16040)
- Sundial：[arXiv:2502.00816](https://arxiv.org/pdf/2502.00816)

---

上一篇：[TiRex](tirex.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[智能体做时序预测](agentic-forecasting.md)
