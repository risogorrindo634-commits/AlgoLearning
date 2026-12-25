# DeepAR 与 TFT：给出范围，用上已知的未来

> **一句话**：DeepAR 用一个循环网络学所有序列，每一步输出一个分布，再抽样走出许多条未来。TFT 一次给出全部分位数，并把“未来已经知道的事”和“哪些列有用”放进结构里。

- 家族：时间序列
- 时间：DeepAR 2017；TFT 2019
- 原文：[DeepAR](https://arxiv.org/abs/1704.04110) · [TFT](https://arxiv.org/abs/1912.09363)

## 要解决什么问题

预测每位用户未来 14 天的购买次数，会碰到四件麻烦事：

1. **量级悬殊**。有人每天几十次，有人一个月一次。
2. **次数是非负整数**，而且多数日子是 0。
3. **只给一个数不够用**。备货、发券、预警都需要知道“最多可能多少”。
4. **有些未来是已知的**：星期几、节日、已经排好的促销。

传统方法为每条序列单独拟合一个模型，历史短的序列学不出规律。这两个模型都用**一个网络学习全部序列**，它们对上面四件事的处理方式不同。

## 推导：DeepAR

### 第一步：每一步输出一个分布

LSTM 读入上一步的真实值 $z_{t-1}$ 和这一步的已知信息 $x_t$，得到状态 $h_t$，再由 $h_t$ 算出分布的参数。训练目标是让真实值的概率尽量大：

```math
h_t=\mathrm{LSTM}(h_{t-1},\,z_{t-1},\,x_t),\qquad \mathcal L=-\sum_t\log p\big(z_t\mid\theta(h_t)\big)
```

次数类数据用负二项分布，有均值 $\mu$ 和离散程度 $\alpha$ 两个参数：

```math
\mathrm{Var}[z]=\mu+\alpha\mu^2
```

泊松分布的方差只能等于均值；多出来的 $\alpha\mu^2$ 表示人与人、天与天的差别。

[▶ 动图：次数不是连续的量：负二项与高斯](../../demos/dar-count.html)

1. 播放。平均 2 次、 $\alpha=0.8$ 时，方差是 $2+0.8\times4=5.2$，一天都不买的概率约 30%。
2. 最后一帧换成均值、方差相同的高斯，有 13% 的概率给出负的次数。
3. 把离散程度调到 2，这个比例升到 21%。
4. 把平均次数调到 10、离散程度调到 0.05，两种分布几乎一样。**量大而稳定的序列用高斯没有问题**。

### 第二步：按量级缩放

网络内部的数值范围有限，直接输入几十和零点几，很难同时学好。DeepAR 给每条序列一个缩放系数：

```math
\nu_i=1+\frac1{t_0}\sum_{t=1}^{t_0}z_{i,t}
```

输入除以 $\nu_i$，输出的均值再乘回去。负二项的离散程度则除以 $\sqrt{\nu_i}$。这样网络只需学习“相对自己平时是高还是低”。

量大的序列很少，却占了大部分业务量。论文训练时按 $\nu_i$ 的比例抽样，让它们多出现。

### 第三步：抽样，喂回去，再抽样

预测时没有 $z_{t-1}$ 的真实值，于是从分布里**抽一个数**，当作真实值喂进下一步。走完 14 步得到一条可能的未来，重复 200 次得到 200 条。

任何问题都可以在这些路径上统计：某一天的 90% 分位数、14 天的总量、连续 7 天为 0 的概率。

[▶ 动图：抽出一步，喂回去，再抽下一步](../../demos/dar-sample.html)

1. 播放。先看一条条路径怎样出现，再看它们的总量怎样堆成分布。
2. 最后一帧比较两种算法。按路径相加，14 天总量的 80% 区间是 96 到 214；把各天当作互相独立，只有 128 到 179，实际只覆盖 41%。
3. 把“热度延续的程度”调到 0，两者基本一致。
4. 调到 0.95，独立假设只能覆盖 32%。**每天的范围都对，加起来仍然可能严重低估风险**。

## 推导：TFT

### 第一步：区分三种输入

| 类型 | 例子 | 什么时候可见 |
| --- | --- | --- |
| 静态属性 | 注册渠道、城市 | 一直可见 |
| 只有过去 | 实际购买次数、登录次数 | 到今天为止 |
| 未来已知 | 星期、节日、已排好的促销 | 过去和未来都可见 |

编码器读过去，解码器读未来已知的部分。静态属性用来决定初始状态和选哪些列。

### 第二步：门控，不需要就关掉

TFT 反复使用同一个小模块，门控残差网络：

```math
\mathrm{GRN}(a)=\mathrm{LayerNorm}\Big(a+\mathrm{GLU}\big(W_1\,\mathrm{ELU}(W_2a+W_3c)\big)\Big),\qquad \mathrm{GLU}(u)=\sigma(W_4u)\odot(W_5u)
```

$\sigma(\cdot)$ 是门。接近 0 时整块非线性被关掉，输入原样通过。数据少、关系简单时，网络可以退化得更简单。

### 第三步：变量选择

每一列先变成一个向量 $\xi_j$，再由全部列和静态属性共同算出权重：

```math
v=\mathrm{softmax}\big(\mathrm{GRN}([\xi_1,\dots,\xi_m],\,c)\big),\qquad \tilde\xi=\sum_j v_j\,\mathrm{GRN}_j(\xi_j)
```

权重**每个时刻都重新计算**，所以同一列在促销日可以重要、平日不重要。

[▶ 动图：变量选择：每一天，各列各占多少](../../demos/tft-select.html)

1. 播放。住宅区店铺平日主要看近期销量，周末“星期”的份量变大，促销日“促销”的份量最大。
2. 最后两列噪声平均共占 9%。它们没有被删除，只是份量变小。
3. 锐利程度调到 0，六列平均分配，两列噪声占 33%；调到 4，只剩 2%。
4. 店铺类型换成“车站”，每天都一样，“星期”随之失去份量。**静态属性决定了该看哪些列**。

动图里的权重是按规则设定的，用来说明机制。真实网络学出来的权重没有这么干净，见下面的实验。

### 第四步：可以读的注意力，一次输出全部分位数

普通多头注意力中，每个头有自己的值，权重没法合在一起看。TFT 让各头**共用同一组值**，再对权重求平均，于是得到一张“预测第几天时看了历史哪几天”的图。

输出是每一天的 10%、50%、90% 分位数，一次给出，不逐步抽样。训练用分位数损失：

```math
\ell_q(y,\hat y)=\max\big(q\,(y-\hat y),\ (q-1)(y-\hat y)\big)
```

$q=0.9$ 时，低估的代价是高估的 9 倍，最优解正好是 90% 分位数。

## 图解

```mermaid
flowchart TB
    subgraph D["DeepAR"]
      Z["上一步的值"] --> L["LSTM"] --> P["这一步的分布"] -->|"抽一个样本"| Z2["喂回下一步"]
      Z2 --> L
    end
    subgraph T["TFT"]
      S["静态属性"] --> V["变量选择"]
      H["过去的数据"] --> V
      F["未来已知：促销、星期"] --> V
      V --> E["LSTM 编解码"] --> A["共享值的注意力"] --> Q["各天的 P10 / P50 / P90"]
    end
```

## 手算例子

**DeepAR 的缩放**。用户过去 28 天平均 9 次， $\nu=10$。网络看到昨天的 12 次，读到的是 1.2。它输出 0.8，还原成均值 $\mu=8$；离散程度的原始输出 0.95，除以 $\sqrt{10}$ 得 $\alpha=0.3$。方差是 $8+0.3\times64=27.2$，标准差约 5.2。

**分位数损失**， $q=0.9$，真实值 10。

- 预测 8，低估 2：损失 $0.9\times2=1.8$。
- 预测 12，高估 2：损失 $0.1\times2=0.2$。

## 从零实现

```python
import sys, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1); L, H = 28, 14; Q = torch.tensor([.1, .5, .9])      # 看 28 天，预测 14 天

def sales(n, seed):
    """每日购买次数：量级相差上百倍，有周规律、促销（未来已知）和持续的热度波动。noise 列与销量无关。"""
    r = np.random.default_rng(seed); T = L + H; sc = np.exp(r.normal(0, 1.6, (n, 1))) * 3; ty = r.integers(0, 3, n); dow = np.arange(T) % 7; wk = np.array([[1, 1, 1, 1, 1.2, 1.8, 1.6], [1.4, 1.3, 1.2, 1.2, 1, .5, .4], [1] * 7])[ty][:, dow]; pr = (r.random((n, T)) < .12).astype(float); lift = np.array([1.2, .3, .6])[ty][:, None]
    h = np.zeros((n, T)); 
    for t in range(1, T): h[:, t] = .9 * h[:, t - 1] + .16 * r.normal(size=n)
    mu = sc * wk * np.exp(lift * pr + h); a = .3; z = r.poisson(mu * r.gamma(1 / a, a, (n, T))); W = np.eye(7)[dow]; f = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32)
    return f(z), f(pr), f(np.repeat(W[None], n, 0)), torch.tensor(ty), f(r.normal(size=(n, T, 6)))                                     # 销量、促销、星期、店铺类型、6 列噪声
def nb_ll(z, m, a): k = 1 / a; return torch.lgamma(z + k) - torch.lgamma(k) - torch.lgamma(z + 1) - k * torch.log1p(a * m) + z * (torch.log(a * m + 1e-9) - torch.log1p(a * m))

class DeepAR(nn.Module):
    """自回归 LSTM：输入上一步的销量，输出这一步的分布参数。预测时把抽出的样本再喂回去。"""
    def __init__(s, lik, scale=True, d=40): super().__init__(); s.lik, s.sc = lik, scale; s.e = nn.Embedding(3, 4); s.r = nn.LSTM(1 + 1 + 7 + 4, d, 2, batch_first=True); s.o = nn.Linear(d, 2)
    def par(s, h, v): m, a = s.o(h).unbind(-1); return (F.softplus(m) * v + 1e-4, F.softplus(a) / v.sqrt() + 1e-3) if s.lik == "负二项" else (m * v, F.softplus(a) * v + 1e-3)
    def ll(s, z, m, a): return nb_ll(z, m, a) if s.lik == "负二项" else -torch.log(a) - .919 - (z - m) ** 2 / (2 * a ** 2)
    def nu(s, z): return 1 + z[:, :L].mean(1, keepdim=True) if s.sc else torch.ones(len(z), 1)
    def forward(s, D): z, pr, W, ty, _ = D; v = s.nu(z); prev = torch.cat([torch.zeros(len(z), 1), z[:, :-1]], 1) / v; h, _ = s.r(torch.cat([prev[..., None], pr[..., None], W, s.e(ty)[:, None].expand(-1, z.shape[1], -1)], -1)); return -s.ll(z, *s.par(h, v)).mean()
    @torch.no_grad()
    def sample(s, D, S=100):
        z, pr, W, ty, _ = D; v = s.nu(z); e = s.e(ty); prev = torch.cat([torch.zeros(len(z), 1), z[:, :L - 1]], 1) / v; _, st = s.r(torch.cat([prev[..., None], pr[:, :L, None], W[:, :L], e[:, None].expand(-1, L, -1)], -1)); R = lambda x: x.repeat_interleave(S, 0); st = tuple(x.repeat_interleave(S, 1) for x in st); cur, v, e = R(z[:, L - 1:L]), R(v), R(e); out = []
        for t in range(L, L + H):
            h, st = s.r(torch.cat([cur / v, R(pr[:, t:t + 1]), R(W[:, t]), e], -1)[:, None], st); m, a = s.par(h[:, 0], v[:, 0])
            cur = torch.poisson(torch.distributions.Gamma(1 / a, 1 / (a * m)).sample()) if s.lik == "负二项" else m + a * torch.randn_like(m); cur = cur[:, None]; out.append(cur)
        return torch.cat(out, 1).view(len(z), S, H)
class GRN(nn.Module):
    """门控残差：需要非线性时才打开门，否则原样通过。"""
    def __init__(s, i, d, o=None): super().__init__(); o = o or d; s.a, s.b, s.g, s.k, s.n = nn.Linear(i, d), nn.Linear(d, d), nn.Linear(d, 2 * o), nn.Linear(i, o) if i != o else nn.Identity(), nn.LayerNorm(o)
    def forward(s, x): return s.n(s.k(x) + F.glu(s.g(s.b(F.elu(s.a(x)))), -1))
class TFT(nn.Module):
    """精简版 TFT：变量选择 → LSTM 编解码 → 共享值的多头注意力 → 一次给出全部分位数。"""
    def __init__(s, known=True, select=True, noise=True, d=32): super().__init__(); s.kn, s.sel, s.nz = known, select, noise; s.e = nn.Embedding(3, d); s.nv = 3 + 6 * noise; s.v = nn.ModuleList([GRN(7 if j == 2 else 1, d) for j in range(s.nv)]); s.w = GRN((9 + 6 * noise) + d, d, s.nv); s.flat = nn.Linear(9 + 6 * noise, d); s.enc, s.dec = nn.LSTM(d, d, batch_first=True), nn.LSTM(d, d, batch_first=True); s.q, s.k, s.val = nn.Linear(d, 4 * d), nn.Linear(d, 4 * d), nn.Linear(d, d); s.f, s.o = GRN(d, d), nn.Linear(d, 3)
    def mix(s, z, pr, W, nz, c):
        X = [z[..., None], pr[..., None], W] + [nz[..., j:j + 1] for j in range(6)] * s.nz; raw = torch.cat(X, -1)
        if not s.sel: return s.flat(raw), None
        w = s.w(torch.cat([raw, c[:, None].expand(-1, raw.shape[1], -1)], -1)).softmax(-1); return (torch.stack([g(x) for g, x in zip(s.v, X)], -2) * w[..., None]).sum(-2), w
    def forward(s, D, full=False):
        z, pr, W, ty, nz = D; v = 1 + z[:, :L].mean(1, keepdim=True); y = z / v; y = torch.cat([y[:, :L], torch.zeros(len(z), H)], 1); pr = pr if s.kn else torch.cat([pr[:, :L], torch.zeros(len(z), H)], 1); c = s.e(ty); x, w = s.mix(y, pr, W, nz, c); a, st = s.enc(x[:, :L], (c[None].contiguous(), torch.zeros_like(c)[None])); b, _ = s.dec(x[:, L:], st); h = torch.cat([a, b], 1); B, T, d = h.shape
        A = torch.einsum("bqhd,bkhd->bhqk", s.q(h[:, L:]).view(B, H, 4, d), s.k(h).view(B, T, 4, d)) / d ** .5; A = A.masked_fill(torch.arange(T)[None] > torch.arange(L, T)[:, None], -1e9).softmax(-1).mean(1); u = h[:, L:] + A @ s.val(h); q = s.o(s.f(u)); q = torch.cat([q[..., :1], q[..., :1] + F.softplus(q[..., 1:]).cumsum(-1)], -1) * v[..., None]; return (q, w, A, v) if full else (q, v)
def pin(q, y): e = y[..., None] - q; return torch.maximum(Q * e, (Q - 1) * e)
def batches(n, D, steps, seed, weighted):
    g = np.random.default_rng(seed); p = (1 + D[0][:, :L].mean(1)).numpy(); p = p / p.sum() if weighted else None
    for _ in range(steps): b = torch.as_tensor(g.choice(n, 128, p=p)); yield tuple(x[b] for x in D)
def train(m, D, V, seed, steps=1500, weighted=False):
    opt = torch.optim.Adam(m.parameters(), 2e-3); best = (9e9, None); loss = (lambda B: m(B)) if isinstance(m, DeepAR) else (lambda B: (lambda q, v: (pin(q, B[0][:, L:]) / v[..., None]).mean())(*m(B)))
    for i, B in enumerate(batches(len(D[0]), D, steps, seed, weighted)):
        l = loss(B); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
        if i % 100 == 99:
            with torch.no_grad(): v = loss(V).item()
            if v < best[0]: best = (v, {k: a.clone() for k, a in m.state_dict().items()})
    m.load_state_dict(best[1]); return m
def risk(q, y): return (2 * pin(q, y).sum((0, 1)) / y.sum()).numpy()
def show(nm, q, y, extra=""): r = risk(q, y); print(f"   {nm:20s} P50 损失 {r[1]:.3f}  P90 损失 {r[2]:.3f}  落在 P10–P90 之间 {((y >= q[..., 0]) & (y <= q[..., 2])).float().mean():.2f}{extra}", flush=True)
if __name__ == "__main__":
    D, V, E = sales(4000, 0), sales(600, 1), sales(1500, 2); y = E[0][:, L:]; wk = E[0][:, L - 14:L]
    if "a" in (sys.argv[1:] or "ab"):
        print("[DeepAR]"); print(f"   重复上周 P50 损失 {(torch.cat([wk[:, 7:]] * 2, 1) - y).abs().sum() / y.sum():.3f}")
        for nm, lik, sc, w in (("负二项 + 缩放", "负二项", True, False), ("负二项 + 缩放 + 按量抽样", "负二项", True, True), ("负二项，不缩放", "负二项", False, False), ("高斯 + 缩放", "高斯", True, False)):
            torch.manual_seed(0); S = train(DeepAR(lik, sc), D, V, 0, weighted=w).sample(E); tot = S.sum(2); sh = torch.stack([S[:, torch.randperm(100), t] for t in range(H)], -1).sum(2); T = y.sum(1); cov = lambda s: ((T >= s.quantile(.1, 1)) & (T <= s.quantile(.9, 1))).float().mean()
            show(nm, S.quantile(Q, 1).permute(1, 2, 0), y, f"  小于 0 的样本 {(S < 0).float().mean():.2f}  14 天总量的 80% 区间覆盖 {cov(tot):.2f}（各天打乱后 {cov(sh):.2f}）")
    if "b" in (sys.argv[1:] or "ab"):
        print("[TFT]")
        for nm, kw, n in (("完整", {}, 4000), ("看不到未来促销", dict(known=False), 4000), ("不做变量选择", dict(select=False), 4000), ("完整", {}, 400), ("不做变量选择", dict(select=False), 400), ("没有噪声列", dict(noise=False), 400)):
            torch.manual_seed(0); d = tuple(x[:n] for x in D); m = train(TFT(**kw), d, V, 0)
            with torch.no_grad(): q, w, A, _ = (lambda o: o if len(o) == 4 else (*o[:1], None, None, None))(m(E, True))
            ex = "" if w is None else f"  未来段权重：促销 {w[:, L:, 1].mean():.2f} 星期 {w[:, L:, 2].mean():.2f}" + (f" 六列噪声合计 {w[:, L:, 3:].sum(-1).mean():.2f}" if m.nz else ""); show(f"{nm}（{n} 条）", q, y, ex)
```

数据是模拟的每日购买次数：量级相差上百倍，有星期规律、促销和会延续的热度，另加 6 列无关噪声。看 28 天，预测 14 天。4000 条序列训练，1500 条测试，一个随机种子，单线程 CPU 约 20 分钟。P50、P90 损失按总量归一，越低越好。

**DeepAR**（“重复上周”的 P50 损失是 0.839）：

| 做法 | P50 损失 | P90 损失 | P10–P90 覆盖 | 负数样本 | 14 天总量 80% 区间的覆盖 | 各天打乱后 |
| --- | --- | --- | --- | --- | --- | --- |
| 负二项 + 缩放 | **0.560** | 0.399 | 0.88 | 0 | 0.78 | 0.60 |
| 负二项 + 缩放 + 按量抽样 | 0.563 | 0.398 | 0.92 | 0 | **0.79** | 0.63 |
| 负二项，不缩放 | 0.748 | 0.811 | 0.86 | 0 | 0.73 | 0.57 |
| 高斯 + 缩放 | 0.561 | **0.368** | 0.87 | 15% | **0.79** | 0.58 |

- **缩放的作用最大**。去掉之后，P50 损失从 0.560 升到 0.748，P90 损失翻倍。
- **路径里的先后关系很重要**。同一批样本，把每一天的数字在路径之间打乱，单日分布丝毫不变，总量区间的覆盖却从 0.78 掉到 0.60。
- **负二项在损失上并没有赢过高斯**。高斯的 P90 损失反而更低。原因是损失按总量归一，由量大的序列主导，那里高斯够用。它的问题在别处：15% 的样本是负数。
- 按量抽样在这里没有明显收益。

**TFT**：

| 做法 | 训练序列 | P50 损失 | P90 损失 | P10–P90 覆盖 | 未来段的权重：促销 / 星期 / 六列噪声合计 |
| --- | --- | --- | --- | --- | --- |
| 完整 | 4000 | **0.553** | **0.356** | 0.81 | 0.19 / 0.13 / 0.43 |
| 看不到未来的促销 | 4000 | 0.596 | 0.460 | 0.81 | 0.13 / 0.15 / 0.45 |
| 不做变量选择 | 4000 | 0.559 | 0.357 | 0.79 | 不适用 |
| 完整 | 400 | 0.579 | 0.378 | 0.77 | 0.18 / 0.11 / 0.50 |
| 不做变量选择 | 400 | 0.597 | 0.428 | 0.78 | 不适用 |
| 去掉 6 列噪声 | 400 | 0.564 | 0.363 | 0.77 | 0.27 / 0.16 / 无 |

- **已知的未来最值钱**。看不到促销计划，P90 损失从 0.356 升到 0.460，比去掉任何结构的影响都大。
- **变量选择在数据少时才有明显作用**。4000 条时几乎没有差别；400 条时 P90 损失 0.378 对 0.428。
- **权重不能当成重要性来读**。六列纯噪声合计分到了 0.43 到 0.50 的权重。网络可以给噪声列权重，同时让这一列的向量接近 0，对预测没有影响。真要知道一列有没有用，应该去掉它再比较，就像最后一行那样。
- 两个模型在 P50 上接近（0.560 与 0.553），P90 上 TFT 更好（0.356 对 0.399）。这是缩小版在一份模拟数据上的结果，只说明机制。

## 实验结论

- **DeepAR 的准确度**：论文在汽车零件、电商、电力、交通等数据上，比当时最好的方法平均改进约 15%。例如电商数据 ec-sub 的归一化风险是 0.77，对照为 1.00；电力 0.07 对矩阵分解的 0.16。
- **先后关系**：论文做过同样的打乱实验，90% 分位数的风险上升约 10%。
- **TFT 的准确度**：P50 损失比第二名平均低 7%，P90 低 9%。对 DeepAR 的优势更大，四个数据集上 DeepAR 的 P50 损失高出 28% 到 69%。
- **TFT 的消融**（P90 损失的平均上升幅度）：去掉时间处理部分超过 6%，去掉变量选择 4.1%，去掉静态属性 2.6%，去掉门控 1.9%。
- 门控在数据少、噪声大的波动率数据上作用最大，为 4.1%。

## 用在流失预测时

1. 先预测未来 30 天的活跃次数分布，再统计“次数为 0 的路径占多少”，就得到流失概率，还能随时改变流失的定义。
2. 要回答“未来 30 天总共”这类问题，用能给出整条路径的模型。TFT 的各天分位数**不能相加**。
3. 已排好的活动和节日一定要作为未来已知输入。还没有定下来的计划不能放进去，否则线下分数虚高。
4. 量级悬殊时先检查有没有缩放。金额类目标还可以看 [零膨胀对数正态](../30-user-behavior/ziln.md)。

## 注意

1. DeepAR 训练时看真实值，预测时看自己抽的样本，误差会逐步累积。论文试过在训练中混入样本，没有收益。
2. 损失按总量归一时，小用户几乎不影响分数。关心小用户，要分组评估。
3. 变量选择的权重不等于因果关系，也不等于“删掉它会损失多少”。相关的列会互相分走权重。
4. TFT 的结构复杂、超参数多。先用 [DLinear](dlinear.md) 或 [TimeXer](timexer.md) 做对照。

## 在谱系中的位置

DeepAR 是“一个网络学所有序列”加“输出分布”的起点。[Chronos](chronos.md) 沿用了逐步抽样，把数值变成 Token；[Toto](toto.md) 换成混合 t 分布；[Sundial](time-moe-sundial.md) 则一次生成整段未来。TFT 对未来已知信息的处理，在 [TimeXer](timexer.md) 中有更简洁的写法。同一时期的点预测路线是 [N-BEATS](nbeats.md)。

## 自测

1. 每一天的 80% 区间都准确，把上下界分别相加，得到的总量区间准确吗？
2. 为什么 DeepAR 的均值要乘回 $\nu$，离散程度却要除以 $\sqrt\nu$？
3. TFT 为什么要让所有注意力头共用一组值？

<details>
<summary>参考答案</summary>

1. 不准确。所有天同时取到上界的概率取决于各天的相关程度。完全相关时才相等；相关较弱时，直接相加会过宽。反过来，假设独立又会过窄。要用整条路径来算。
2. 均值与量级成正比。量大的序列相对波动通常更小， $\alpha$ 应当随量级下降，除以 $\sqrt\nu$ 给了一个合理的起点，网络再学习修正。
3. 每个头的值不同时，同样的权重代表不同的内容，无法平均。共用之后，平均权重就是真正作用在输出上的权重，可以直接解读。

</details>

## 参考资料

- DeepAR：[arXiv:1704.04110](https://arxiv.org/pdf/1704.04110)
- Temporal Fusion Transformer：[arXiv:1912.09363](https://arxiv.org/pdf/1912.09363)

---

上一篇：[N-BEATS](nbeats.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[DLinear](dlinear.md)
