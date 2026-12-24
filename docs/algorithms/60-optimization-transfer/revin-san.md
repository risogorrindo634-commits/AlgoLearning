# RevIN 与 SAN：先归一化，再还原

> **一句话**：把每条序列自己的均值和波动先拿走，让模型只学形状，最后再加回来。

- 家族：优化、漂移与迁移
- 时间：ICLR 2022；NeurIPS 2023
- 原文：[RevIN（OpenReview）](https://openreview.net/forum?id=cGDAkQo1C0p) · [SAN 论文](https://papers.neurips.cc/paper_files/paper/2023/file/2e19dab94882bc95ed094c4399cfda02-Paper-Conference.pdf)

## 要解决什么问题

训练时平均值是 100，上线后变成 200，模型就会失灵。这种分布漂移在时间序列里非常普遍。

## 图解

```mermaid
flowchart LR
    subgraph A["RevIN"]
        X["历史"] --> S["计算该序列的均值、标准差"]
        X --> N["归一化"]
        S --> N
        N --> M["预测模型"]
        M --> D["反归一化"]
        S -->|"原样使用"| D
        D --> Y["预测"]
    end
    subgraph B["SAN 的改动"]
        X2["历史切成多段"] --> S2["每段各自的统计量"]
        S2 --> SP["小网络预测<br/>未来各段的统计量"]
        SP --> D2["用预测的统计量还原"]
    end
```

## 归一化与还原，逐步推导

### 1. RevIN 的三步

对每条序列、每个通道单独计算历史窗口的均值与标准差：

```math
\mu=\frac1L\sum_{t=1}^Lx_t,\qquad \sigma=\sqrt{\frac1L\sum_{t=1}^L(x_t-\mu)^2+\epsilon}
```

归一化后送进模型，输出再还原：

```math
\tilde x_t=a\,\frac{x_t-\mu}{\sigma}+b,\qquad \hat y=\sigma\cdot\frac{\tilde y-b}{a}+\mu
```

$a,b$ 是每个通道可学习的仿射参数，训练和还原时用同一组。

### 2. 为什么它能抵抗漂移

设模型主体为 $f$，整体函数为 $F(x)=\sigma f\big(\frac{x-\mu}{\sigma}\big)+\mu$（省略 $a,b$）。把输入平移 $c$、放大 $k>0$ 倍，均值变成 $k\mu+c$，标准差变成 $k\sigma$，归一化后的输入完全不变，于是

```math
F(kx+c)=k\sigma f(\cdot)+k\mu+c=kF(x)+c
```

这个性质称为**平移与尺度等变**。它是由结构保证的，不需要模型从数据中学。普通网络没有这个保证，遇到没见过的水平只能外推。

[▶ 动图：训练时没见过的水平和幅度](../../demos/opt-shift.html)

1. 播放默认设置。水平从 0 升到 12，不归一化的相对误差从 0.09 升到 0.90，RevIN 始终是 0.09。
2. 把上线后的水平调到 30，不归一化的误差升到 2.35，RevIN 不变。
3. 把放大倍数调到 5，RevIN 的相对误差仍是 0.09，与上面的等式一致。

### 3. RevIN 的隐含假设

还原时用的是**历史**的 $\mu,\sigma$，等于假设未来的水平和波动与历史相同。设真实的未来均值为 $\mu'$，那么即使形状预测完全正确，仍有误差 $(\mu'-\mu)^2$。趋势越强、预测越远，这一项越大。

### 4. SAN 的改动

SAN 把归一化从整段改成切片，并**预测**未来的统计量：

1. 历史切成长为 $S$ 的片，每片单独归一化，得到 $\mu_i,\sigma_i$。
2. 两个小网络预测未来各片的统计量。以整段均值 $\rho$ 为基准，只学偏离量：

```math
\hat\mu=W_1\odot\mathrm{MLP}(\mu-\rho,\ \bar x-\rho)+W_2\odot\rho,\qquad \hat\sigma=\mathrm{MLP}(\sigma,\bar x)
```

3. 每片预测结果用对应的 $\hat\mu_j,\hat\sigma_j$ 还原。

训练分两个阶段：先只训练统计量网络，再冻结它，训练预测主体。原因是一起训练时，主体会去弥补统计量的误差，两者的分工变得模糊。

[▶ 动图：拿走水平和波动，预测形状，再加回来](../../demos/opt-revin.html)

1. 播放默认设置，序列有趋势。RevIN 的预测回到历史中心，200 条序列的平均误差 1.39；SAN 沿着趋势外推，误差 0.10。
2. 把趋势强度调到 0，RevIN 0.08，SAN 0.10。没有漂移时多预测一次统计量反而略差。
3. 把随机起伏调到 1，RevIN 5.78，SAN 7.13。水平像随机游走一样变化时，统计量本身不可预测，外推会放大误差。

## 手算例子

历史为 $2,4,6,8$，未来真值为 $10,12$。

| 步骤 | RevIN | SAN（每片 2 点） |
| --- | --- | --- |
| 统计量 | $\mu=5$， $\sigma=2.236$ | 片均值 3、7，片标准差 1、1 |
| 归一化 | $-1.34,-0.45,0.45,1.34$ | $-1,1$ 和 $-1,1$ |
| 设形状预测为 | $-1.34,-0.45$ | $-1,1$ |
| 未来统计量 | 仍用 5、2.236 | 外推均值 11，标准差 1 |
| 还原 | $2,4$ | $10,12$ |

RevIN 也可能预测正确，只要模型主体输出 $2.24,3.13$。但这要求主体自己学会趋势，归一化没有帮上忙。

## 从零实现

```python
import torch, torch.nn as nn

def data(n, L=96, H=48, seed=0, drift=1.):
    """正弦 + 每条序列不同的水平和趋势，波动幅度也随时间变化。"""
    g = torch.Generator().manual_seed(seed); r = lambda *s: torch.rand(*s, generator=g); t = torch.arange(L+H).float()
    level, slope, amp = drift*(10*r(n, 1) - 5), drift*(.06*r(n, 1) - .03), 1 + drift*(r(n, 1) - .5)*t/96
    x = level + slope*t + amp*(6.283*t/24 + 6.283*r(n, 1)).sin() + .1*torch.randn(n, L+H, generator=g)
    return x[:, :L], x[:, L:]

class Net(nn.Module):
    def __init__(self, kind, L=96, H=48, S=24):
        super().__init__(); self.kind, self.S = kind, S; self.f = nn.Sequential(nn.Linear(L, 128), nn.ReLU(), nn.Linear(128, H)); m, k = L//S, H//S
        self.pm, self.ps = nn.Sequential(nn.Linear(m, 32), nn.ReLU(), nn.Linear(32, k)), nn.Sequential(nn.Linear(m, 32), nn.ReLU(), nn.Linear(32, k))
        self.w = nn.Parameter(torch.ones(2))
    def stats(self, x): s = x.view(len(x), -1, self.S); return s.mean(-1), s.std(-1) + 1e-5
    def future(self, x):                                             # SAN：由过去各片的统计量预测未来各片
        m, s = self.stats(x); r = x.mean(1, keepdim=True); c = x.std(1, keepdim=True)
        return self.w[0]*self.pm((m - r)/c)*c + self.w[1]*r, (nn.functional.softplus(self.ps(s/c) + .5))*c
    def forward(self, x):
        if self.kind == "无": return self.f(x)
        if self.kind == "RevIN": m, s = x.mean(1, keepdim=True), x.std(1, keepdim=True) + 1e-5; return self.f((x - m)/s)*s + m
        m, s = self.stats(x); z = ((x.view(len(x), -1, self.S) - m[..., None])/s[..., None]).flatten(1); fm, fs = self.future(x)
        return (self.f(z).view(len(x), -1, self.S)*fs[..., None] + fm[..., None]).flatten(1)

def fit(params, loss, n=1500, lr=3e-3):
    o = torch.optim.Adam(params, lr)
    for _ in range(n): i = torch.randint(0, 2000, (256,)); l = loss(i); o.zero_grad(); l.backward(); o.step()

x, y = data(2000); xt, yt = data(2000, seed=1); xs, ys = xt + 20, yt + 20; xd, yd = data(2000, seed=2, drift=2.)      # 两种新环境：整体上移 20；漂移幅度加倍
for kind in ("无", "RevIN", "SAN"):
    torch.manual_seed(0); m = Net(kind)
    if kind == "SAN":                                                # 第一阶段：只学统计量
        tm, ts = m.stats(y); st = [*m.pm.parameters(), *m.ps.parameters(), m.w]
        def l1(i): a, b = m.future(x[i]); return (a - tm[i]).pow(2).mean() + (b - ts[i]).pow(2).mean()
        fit(st, l1)
        for p in st: p.requires_grad_(False)
    fit([p for p in m.parameters() if p.requires_grad], lambda i: (m(x[i]) - y[i]).pow(2).mean())
    with torch.no_grad(): print(f"{kind:6s} 同分布 {(m(xt) - yt).pow(2).mean():.3f}   整体上移 20 {(m(xs) - ys).pow(2).mean():.3f}   漂移加倍 {(m(xd) - yd).pow(2).mean():.3f}")
```

| 做法 | 同分布 | 整体上移 20 | 漂移幅度加倍 |
| --- | --- | --- | --- |
| 不归一化 | 0.015 | 0.086 | 0.020 |
| RevIN | 0.014 | 0.014 | 0.016 |
| SAN | 0.014 | 0.014 | 0.029 |

RevIN 与 SAN 都不受整体平移影响。在这个小任务里，SAN **没有**胜过 RevIN，漂移加倍时还更差：预测主体已经能从归一化后的形状里看出趋势，而统计量网络在训练范围之外外推得不好。SAN 是否有用，取决于统计量的变化是否有稳定规律，必须在自己的数据上对照。

## 实验结论

SAN 论文以 FEDformer 为主体，与 RevIN 对比（均方误差，各预测长度平均）：

| 数据 | RevIN | SAN |
| --- | --- | --- |
| Exchange | 0.474 | 0.298 |
| ILI | 2.962 | 2.467 |
| Traffic | 0.647 | 0.572 |
| Weather | 0.268 | 0.279 |

汇率这类持续漂移的数据收益最大，Weather 上 RevIN 更好。

## 用在用户数据上

1. **水平本身可能就是信号**。一位用户的消费从 200 降到 20，归一化后形状可能与稳定用户相似。应把 $\mu,\sigma$ 或它们的变化作为额外特征交还给模型。
2. **全零窗口**的标准差为 0，除以 $\epsilon$ 会把微小噪声放大。应给标准差设下限，或对全零窗口单独处理。
3. **只能用历史窗口计算统计量**。把未来也算进去就是泄漏。

## 注意

归一化会抹掉绝对水平。如果任务依赖“是否超过 20 次”这类阈值，要把绝对值另外保留一路输入。

## 在谱系中的位置

被许多时序模型采用，见 [PatchTST](../10-time-series/patchtst.md)、[TimesFM](../10-time-series/timesfm.md)；与 [PLE 与 PLR](../20-tabular/numerical-embeddings.md) 处理的是不同问题。

## 自测

1. 两位用户的曲线形状相同，但一位的数值是另一位的 100 倍，RevIN 之后模型还能区分吗？
2. 为什么 RevIN 按每条序列计算统计量，而不是用训练集的全局均值？
3. 预测流失时加了 RevIN，效果反而下降，最可能的原因是什么？

<details>
<summary>参考答案</summary>

1. 不能，归一化后两条曲线完全相同。需要把均值和标准差或原始水平作为额外特征输入。
2. 全局均值无法跟随单条序列的水平。上线后水平整体变化时，全局统计量仍是旧的，输入照样会落到没见过的范围。
3. 水平和波动本身就是流失信号，归一化把它们拿掉了。应把均值、标准差或它们的变化作为额外特征还给模型，再对比一次。

</details>

## 参考资料

- RevIN（ICLR 2022）：[OpenReview](https://openreview.net/forum?id=cGDAkQo1C0p)
- RevIN 官方代码：[ts-kim/RevIN](https://github.com/ts-kim/RevIN)
- SAN（NeurIPS 2023）：[论文 PDF](https://papers.neurips.cc/paper_files/paper/2023/file/2e19dab94882bc95ed094c4399cfda02-Paper-Conference.pdf)

---

上一篇：[LeWorldModel](../50-world-models/leworldmodel.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[LP-FT](lp-ft.md)
