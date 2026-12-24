# HEPA：预训练一个“往前看”的模型，再预测事件何时发生

> **一句话**：先用无标签数据学会“过了 Δt 之后表示会变成什么”，再把这个预测器微调成一条不会倒退的事件概率曲线。

- 家族：自监督学习
- 时间：2026
- 原文：[arXiv:2605.11130](https://arxiv.org/abs/2605.11130)

它同时用到了三个家族的思想：[JEPA](../00-foundations/ssl-paradigms.md) 的潜空间预测、[LeJEPA](lejepa.md) 的防坍缩正则、[DeepHit](../60-optimization-transfer/deephit.md) 一类的生存分析。

## 要解决什么问题

设备故障、病情恶化、用户流失都有相同的难处：**数据很多，事件很少**。每分钟都有读数，真正的故障一年只有几次。

另外，业务很少只问“会不会发生”，而是问“7 天内、30 天内、90 天内各有多大可能”。若给每个期限训练一个分类器，会出现“7 天内概率 40%，30 天内 35%”的矛盾。

HEPA 的回答分两步：用大量无标签序列预训练，再用一个统一的输出头保证各期限一致。

## 推导

### 第一步：预测未来的表示

因果 Transformer 读历史，得到 $h_t$。同一个编码器以双向方式读未来的一段 $(t,t+\Delta t]$，注意力池化得到目标 $h^*$。预测器根据 $h_t$ 和 $\Delta t$ 猜它：

```math
\hat h=g(h_t,\Delta t),\qquad \mathcal L=(1-\alpha)\lVert\hat h-h^*\rVert_1+\alpha\,\mathcal R_{\mathrm{SIG}}
```

$\alpha=0.1$。目标编码器与主编码器**共用权重，也不停止梯度**。只有第一项时，最省事的解是让所有表示都变成同一个常数，这就是坍缩。

$\mathcal R_{\mathrm{SIG}}$ 是 [LeJEPA](lejepa.md) 的正则：把表示投影到许多随机方向，要求每个方向上的分布都像标准高斯。常数不是高斯，于是坍缩被直接惩罚，不再需要动量编码器。

### 第二步：Δt 用对数均匀抽样

预训练时每步随机抽一个“往前看多远”。均匀抽样会把绝大多数题出在远处。但未来 1 步和 2 步的差别很大，101 步和 102 步几乎一样。

[▶ 动图：对数均匀采样：每个量级都练到](../../demos/hepa-horizon.html)

1. 最远 200 步时，5 步以内的短期题目，均匀抽取只占约 2%，对数均匀占约 33%。
2. 把最远步数调小，两种方法的差别随之缩小。

### 第三步：从风险到累计概率

微调时，预测器对未来每一步 $j$ 输出一个风险，即“此前都没发生，这一步发生”的概率：

```math
\lambda_j=\sigma(w^\top\hat h_j+b),\qquad p(\text{到第 }k\text{ 步为止已发生})=1-\prod_{j=1}^k(1-\lambda_j)
```

每个 $1-\lambda_j$ 都不超过 1，乘得越多越小，所以 $p$ **必然随 $k$ 不降**。这是由公式保证的，不需要额外约束。

[▶ 动图：把风险连乘起来，概率就不会往回掉](../../demos/hepa-cdf.html)

1. 播放，默认参数下第 20 步的累计概率为 0.838，橙线一路上升。
2. 虚线是各期限独立预测，出现了 4 处“时间更长、概率反而更低”的矛盾。
3. 把“独立预测的误差”调大，矛盾更多，橙线不受影响。

### 第四步：只微调预测器

编码器冻结，只训练预测器（约 20 万参数）和一个线性头。标签少，能动的参数也要少，这与[先训练头再微调](../60-optimization-transfer/lp-ft.md)的考虑一致。

训练目标是对每个期限的累计概率做二元交叉熵，并给正样本加权。加权使概率**系统性偏高**，论文报告的校准误差在 0.03 到 0.31 之间。若要当概率使用，必须再校准。

### 输出是一张概率面

[▶ 动图：越接近事件，概率面越早变亮](../../demos/hepa-surface.html)

1. 横轴是当前时刻，纵轴是往前看多远。默认事件在第 54 步。
2. 播放，“12 步内”的概率在第 42 步首次过半，正好提前 12 步。
3. 加快衰退，事件提前到第 37 步，预警提前量变为 11 步。图中用一个简单规则代替了神经网络，只示意输出的形状。

## 图解

```mermaid
flowchart LR
    subgraph A["预训练：不用标签"]
        P["历史"] --> E["因果编码器"] --> G["预测器<br/>输入 Δt"]
        F["未来一段"] --> E2["同一个编码器<br/>双向 + 池化"]
        G --> L["潜空间误差<br/>+ 防坍缩正则"]
        E2 --> L
    end
    subgraph B["微调：少量标签"]
        E3["编码器（冻结）"] --> G2["预测器（微调）"] --> H["每步风险"] --> C["连乘成<br/>累计概率"]
    end
    G -.->|"沿用权重"| G2
    E -.->|"沿用权重"| E3
```

## 手算例子

三步的风险是 0.1、0.2、0.3：

| 到第几步 | 仍未发生 | 已经发生 |
| --- | --- | --- |
| 1 | 0.9 | 0.100 |
| 2 | $0.9\times0.8=0.72$ | 0.280 |
| 3 | $0.72\times0.7=0.504$ | 0.496 |

注意 0.496 小于 $0.1+0.2+0.3=0.6$。风险不能直接相加，因为后面的风险只对“还没发生”的人成立。

## 从零实现

模拟 1500 个个体，从某天起缓慢衰退，指标跌破阈值即事件。先用全部无标签数据预训练，再用 15、60、1500 个有标签个体微调。

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
P, H, d = 4, 24, 48                                                      # 每个 Patch 4 步，最远预测 24 步

def lives(n, seed, length=96):                                          # 设备/用户生命周期：某天开始缓慢衰退，跌破阈值时事件发生
    r = np.random.default_rng(seed); X = np.zeros((n, length + H, 4), np.float32); T = np.full(n, 10**6)
    for i in range(n):
        s, rate = r.uniform(5, 110), r.uniform(.015, .05); t = np.arange(length + H); h = np.clip((t - s) * rate, 0, None); k = np.nonzero(h > 1)[0]; T[i] = k[0] if len(k) else 10**6
        X[i] = np.stack([-h * 1.0 + np.sin(t / 3 + r.uniform(0, 6)), h * .7 + .3 * np.sin(t / 7), r.normal(size=len(t)).cumsum() * .08, np.zeros(len(t))], 1) + r.normal(size=(len(t), 4)) * .7
    return torch.tensor(X), torch.tensor(T)

class Encoder(nn.Module):
    def __init__(self): super().__init__(); self.e = nn.Linear(4 * P, d); self.p = nn.Parameter(torch.randn(64, d) * .02); self.net = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 96, 0., batch_first=True, norm_first=True), 2, enable_nested_tensor=False); self.q = nn.Linear(d, 1); self.ln = nn.LayerNorm(d, elementwise_affine=False)
    def forward(self, x, causal=True):
        z = self.e(x.reshape(len(x), -1, 4 * P)); n = z.shape[1]; h = self.net(z + self.p[:n], mask=nn.Transformer.generate_square_subsequent_mask(n) if causal else None)
        return h[:, -1] if causal else (h * self.q(h).softmax(1)).sum(1)                                                   # 历史取最后一个，未来做注意力池化

class Predictor(nn.Module):
    def __init__(self): super().__init__(); self.f = nn.Sequential(nn.Linear(d + 9, 96), nn.GELU(), nn.Linear(96, d)); self.head = nn.Linear(d, 1); nn.init.constant_(self.head.bias, -4.)
    def forward(self, h, k): u = k[..., None] / H; w = torch.cat([u, *[f(np.pi * j * u) for j in range(1, 5) for f in (torch.sin, torch.cos)]], -1); return self.f(torch.cat([h, w], -1))
    def cdf(self, h): k = torch.arange(1., H + 1).expand(len(h), H); lam = torch.sigmoid(self.head(self(h[:, None].expand(-1, H, -1), k)))[..., 0]; return 1 - (1 - lam).cumprod(1)      # 逐步风险 → 累计概率

def sigreg(Z, dirs=64):                                                  # LeJEPA 的正则：随机一维投影要像标准高斯
    a = F.normalize(torch.randn(Z.shape[1], dirs), dim=0); t = torch.linspace(-5, 5, 17); g = torch.exp(-t**2 / 2); x = (Z @ a)[..., None] * t; return (((x.cos().mean(0) - g)**2 + x.sin().mean(0)**2) * g).sum(-1).mean() * 10 / 16 * len(Z)

def crop(X, T, n):                                                      # 随机取一个观察时刻，此时事件还没发生
    i = torch.randint(0, len(X), (n,)); t = torch.randint(8, 24, (n,)) * P; ok = T[i] > t; i, t = i[ok], t[ok]; L = 32; past = torch.stack([X[a, b - L:b] for a, b in zip(i, t)]); return i, t, past

def pretrain(X, T, steps=700, reg=True):
    torch.manual_seed(0); E, G = Encoder(), Predictor(); opt = torch.optim.AdamW([*E.parameters(), *G.parameters()], 1e-3, weight_decay=1e-2)
    for _ in range(steps):
        i, t, past = crop(X, T, 128); k = int(np.exp(np.random.uniform(0, np.log(H / P))) + .5) * P; fut = torch.stack([X[a, b:b + k] for a, b in zip(i, t)])
        z, target = G(E(past), torch.full((len(i),), float(k))), E(fut, causal=False); l = .9 * (z - target).abs().mean() + (.1 * (sigreg(z) + sigreg(target)) / 2 if reg else 0); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad(): return E, G, target.std(0).mean().item()

def finetune(E, G, X, T, freeze=True, steps=300):
    torch.manual_seed(1); ps = [*G.parameters()] + ([] if freeze else [*E.parameters()]); opt = torch.optim.AdamW(ps, 1e-3, weight_decay=1e-2)
    for _ in range(steps):
        i, t, past = crop(X, T, 128); y = (T[i][:, None] <= t[:, None] + torch.arange(1, H + 1)).float(); p = G.cdf(E(past)).clamp(1e-5, 1 - 1e-5); w = ((1 - y).sum() / y.sum().clamp(min=1)).clamp(max=20)
        l = F.binary_cross_entropy(p, y, weight=1 + (w - 1) * y); opt.zero_grad(); l.backward(); opt.step()
    return score(E, G)

def score(E, G):                                                        # h-AUROC：每个期限各算一次 AUROC 再平均
    torch.manual_seed(9); i, t, past = crop(*test, 4000); y = (T_[i][:, None] <= t[:, None] + torch.arange(1, H + 1))
    with torch.no_grad(): p = G.cdf(E(past))
    assert (p.diff(dim=1) >= 0).all(); return np.mean([roc_auc_score(y[:, k], p[:, k]) for k in range(H)])

if __name__ == "__main__":
    import copy; np.random.seed(0); pool = lives(1500, 0); test = lives(800, 1); T_ = test[1]
    E, G, s = pretrain(*pool); print("预训练后目标表示的标准差", round(s, 3)); print("去掉 SIGReg 的标准差     ", round(pretrain(*pool, reg=False)[2], 4))
    for n in (15, 60, 1500):
        lab = tuple(v[:n] for v in pool); a = finetune(copy.deepcopy(E), copy.deepcopy(G), *lab); torch.manual_seed(5); b = finetune(Encoder(), Predictor(), *lab, freeze=False); torch.manual_seed(5); c = finetune(Encoder(), Predictor(), *lab)
        print(f"有标签的个体 {n:4d}  预训练+冻结编码器 {a:.3f}  从零端到端 {b:.3f}  随机编码器冻结 {c:.3f}")
```

单线程 CPU 上约 2 分钟。先看防坍缩：

| | 目标表示的标准差 |
| --- | --- |
| 有 SIGReg | 0.722 |
| 去掉 SIGReg | 0.0068 |

去掉之后表示几乎变成常数，损失看起来很低，却什么也没学到。

再看下游的 h-AUROC（各期限的 AUROC 取平均）：

| 有标签的个体 | 预训练 + 冻结编码器 | 从零端到端训练 | 随机编码器 + 冻结 |
| --- | --- | --- | --- |
| 15 | 0.761 | **0.820** | 0.784 |
| 60 | 0.791 | **0.826** | 0.826 |
| 1500 | 0.850 | **0.908** | 0.873 |

**在这个小实验里，预训练没有帮上忙**，甚至不如随机初始化的编码器。延长预训练到 3000 步也没有改变结论。可能的原因是：

- 信号很简单，读最近几步的水平就能预测，不需要学到复杂的表示。
- 潜空间预测会保留“容易预测”的成分，例如与事件无关的周期波动，它们挤占了有限的维度。
- 冻结编码器后，丢掉的信息无法找回，标签再多也补不上（0.850 对 0.908）。

这个结果只说明本例，不否定原论文。但它提醒我们：**随机编码器和从零训练是必须跑的两条对照**，没有它们就无法知道预训练究竟贡献了多少。

## 实验结论

- 论文在 14 个数据集上比较，全部标签时 10 个最好。发动机数据 C-MAPSS-1 的 h-AUROC 是 0.81，PatchTST 0.80，Chronos-2 是 0.66。
- 在 BATADAL、MBA、SMAP、ETTm1 上不如最强基线。只用 10% 标签时，14 个里赢 6 个。
- C-MAPSS-1 上只用 2% 的标签，仍保留 92% 的效果。
- 论文自己的消融显示，**沿用预训练的预测器**相对重新初始化，最多只提升 0.003，这部分预训练的贡献很小。

论文较新，尚无独立复现；正文不同位置对预测器层数的描述也不一致，复现时应以代码为准。

## 用在流失预测时

- 最值得直接拿来用的是**输出头**：每周一个风险，连乘得到任意期限的流失概率。它可以接在任何骨干上，不需要预训练。
- 预训练值不值得，取决于标签有多少。流失的标签通常随时间自动产生，并不稀缺，此时应先跑“从零端到端”。
- 观察期未满的用户，只对已观察到的步计算损失，不要把“还没流失”当成“不会流失”。

## 注意

1. 正样本加权之后的概率要重新校准。
2. 各期限平均的 AUROC 会掩盖短期的弱点，应当同时按期限报告。
3. 风险连乘假设事件只发生一次。反复流失又回来的用户，需要重新定义起点。

## 在谱系中的位置

预训练部分与 [LeJEPA](lejepa.md)、[MTS-JEPA](mts-jepa.md) 同源，输出部分可与 [DeepHit](../60-optimization-transfer/deephit.md) 对照：DeepHit 直接输出各时间段的概率分布，HEPA 输出逐步风险。以动作或时间为条件预测下一个表示，也是[世界模型](../50-world-models/leworldmodel.md)的核心。

## 自测

1. 目标编码器不停止梯度，为什么仍没有坍缩？
2. 风险 $\lambda_j$ 可以比前一步更低吗？累计概率呢？
3. 小实验里随机编码器冻结后也有 0.873，说明什么？

<details>
<summary>参考答案</summary>

1. SIGReg 要求表示在随机方向上的分布像标准高斯，常数会受到很大惩罚。小实验去掉它之后，标准差降到 0.0068。
2. 风险可以上下波动；累计概率只会上升或持平。
3. 随机投影已保留了大部分简单信号，微调的预测器足以把它读出来。所以“预训练 + 冻结”的成绩不能全部归功于预训练。

</details>

## 参考资料

- 论文：[arXiv:2605.11130](https://arxiv.org/html/2605.11130)
- 防坍缩正则的来源 LeJEPA：[arXiv:2511.08544](https://arxiv.org/abs/2511.08544)

---

上一篇：[MTS-JEPA](mts-jepa.md) ｜ [返回目录](../../../README.md)
