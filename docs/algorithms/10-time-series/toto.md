# Toto 2.0：连续块掩码加分位数头

> **一句话**：训练时遮住连续的一整块，让模型学会一次性补全整段未来。

- 家族：时间序列
- 时间：2026-05
- 原文：[arXiv:2605.20119](https://arxiv.org/html/2605.20119v1)

## 要解决什么问题

自回归解码慢且累积误差。前代使用的混合分布输出在扩大规模时也不够稳定。

## 图解

```mermaid
flowchart TB
    X["历史序列"] --> S["因果稳健缩放<br/>arcsinh 压缩大值"]
    S --> P["Patch（32 点）"]
    P --> M["连续块掩码 CPM<br/>随机遮住一段连续 Patch"]
    M --> T["时间轴注意力（因果）"]
    T --> V["变量轴注意力（全连接）"]
    V --> T
    V --> Q["9 个分位数<br/>Pinball 损失"]
    Q --> Y["整段未来一次输出"]
```

## 五个设计，逐个讲清

### 1. 因果稳健缩放

监控指标可能从 0 突然跳到几百万。Toto 2.0 使用

```math
\mathrm{arcsinh}(x)=\ln\big(x+\sqrt{x^2+1}\big)
```

小值附近约等于 $x$，大值附近约等于 $\ln(2x)$，还能处理负数。统计量只用过去的数据计算，避免把未来的尺度泄漏给历史位置。

**arcsinh 压缩的是什么**。它的导数是 $\frac{1}{\sqrt{x^2+1}}$： $x$ 接近 0 时为 1，完全不压缩； $x$ 很大时约为 $1/x$，即每增加一定**比例**才增加一个单位。对数也有后一种性质，但在 0 处没有定义，对负数也没有。

[▶ 动图：一个尖峰怎样毁掉归一化](../../demos/ts-arcsinh.html)

1. 尖峰高 10000 时，用整段统计量做标准化，平时波动只剩 0.0019，模型什么都看不见。
2. 只用过去的统计量，平时波动恢复到 1.05，但尖峰变成 4226。
3. 再取 arcsinh，尖峰压到 9.0，平时波动仍有 0.86。
4. 把尖峰从 $10^1$ 拖到 $10^6$，平时波动始终是 0.86，尖峰只从 1.4 升到 13.6，这就是稳健。

### 2. 分轴注意力

时间轴注意力是因果的，变量轴注意力是全连接的。多个时间层配一个变量层，论文搜索发现变量层放在每组最后最好。完全缺失的 Patch 会被排除在注意力之外。

### 3. CPM：训练时就模拟推理场景

- **自回归的问题**：训练时看到的历史总是真实值，推理时却要看自己的预测，这种落差叫暴露偏差。
- **CPM 的做法**：随机遮住若干连续 Patch（最长 16 个，最大比例 0.4），要求补全。推理时把未来视为被遮住的一块，与训练情形一致。
- **为什么要连续**：只遮单个 Patch，靠左右插值就能完成；连续遮一大段，中间部分没有邻居可抄。

预测特别长时，还可以分块解码：先出一块，取中位数写回，再出下一块。

[▶ 动图：连续块掩码](../../demos/ts-cpm.html)

动图假设模型已完全掌握规律，直接算出理论上的最优误差，因此只反映**题目本身的难度**：

1. 最长块为 1 时，训练题的最优误差是 0.25 左右，而考试（最后 40% 全空）是 0.676。模型在训练中从没遇到这么难的情形。
2. 把最长块调到 16，训练题的难度明显接近考试。
3. 下方曲线在块长 8 之后趋于平坦：序列的短期相关只有几步，超过之后再长也不会更难。**块长至少要超过短期相关的范围。**

### 4. 从混合分布到分位数

1.0 用学生 t 混合分布，似然损失对方差很敏感，模型变大后训练不稳。2.0 改为 9 个分位数的 Pinball 损失，梯度有界。独立预测的分位数可能交叉（0.9 分位数小于 0.8 分位数），推理时排序即可消除。

**为什么似然不稳而分位数稳**。以正态为例，负对数似然 $\ln\sigma+\frac{(y-\mu)^2}{2\sigma^2}$ 对 $\mu$ 的梯度是 $-(y-\mu)/\sigma^2$。模型越自信， $\sigma$ 越小，一次意外带来的梯度就越大。学生 t 在误差很大时会回落，但 $\sigma$ 很小时同样陡峭。Pinball 损失对预测值的梯度只有 $-q$ 或 $1-q$，绝对值永远不超过 1。

### 5. μP：超参只调一次

普通参数化下，最优学习率随模型宽度变化，大模型要重新搜索。μP 按宽度缩放初始化和各层学习率，让最优超参基本不变。Toto 2.0 在 1000 万参数的代理模型上搜索，然后直接用于 400 万到 25 亿的全部规模。论文也提醒，权重衰减并不保证可以这样迁移。

**为什么宽度会改变最优学习率**。看一个隐藏层 $h=Wx$，宽度为 $n$， $x$ 的每个分量大小为 $O(1)$。Adam 每一步把每个权重移动约 $\eta$，方向由梯度的符号决定，与 $x$ 的符号对齐，于是：

```math
\Delta h_i=\sum_{j=1}^{n}\Delta W_{ij}x_j\approx\eta\sum_{j=1}^n|x_j|=O(\eta n)
```

初始化时 $h_i$ 是 $n$ 个随机项之和，正负抵消后是 $O(1)$；更新量却同号相加，是 $O(\eta n)$。**宽度翻倍，同一个学习率的实际步幅也翻倍**，所以普通参数化下最优学习率约按 $1/n$ 下降。μP 直接把这个因子写进规则里（Adam 情形）：

| 层 | 初始化方差 | 学习率 |
| --- | --- | --- |
| 输入层、偏置 | 不变 | $\eta$ |
| 隐藏层 | $1/n$ | $\eta/n$ |
| 输出层 | $1/n^2$（普通做法是 $1/n$） | $\eta/n$ |

[▶ 动图：μP 下的一步更新](../../demos/ts-mup.html)

1. 学习率固定 0.01：宽度从 16 加到 512，普通参数化一步对输出的改变从 0.15 涨到 13.76，放大 91 倍；μP 只从 0.15 变到 0.19。
2. 换成 0.003 或 0.03，蓝线整体上移或下移，但始终接近水平。这就是“小模型上选好的学习率可以直接用”的含义。

## 手算例子

arcsinh 的压缩效果：

| 原值 | 0 | 1 | 10 | 1000 | 1000000 |
| --- | --- | --- | --- | --- | --- |
| arcsinh | 0 | 0.88 | 3.00 | 7.60 | 14.51 |

百万级的尖峰不会淹没个位数的正常波动。

## 从零实现

```python
import torch, torch.nn as nn

print([round(torch.asinh(torch.tensor(float(v))).item(), 2) for v in (0, 1, 10, 1000, 1_000_000)])
QS = torch.arange(1, 10) / 10

def cpm_mask(B, N, c_max, p_max):
    """为每条序列随机遮住若干连续 Patch，直到达到随机抽取的比例。"""
    m = torch.zeros(B, N, dtype=torch.bool)
    for b in range(B):
        goal = int(torch.rand(1) * p_max * N)
        while m[b].sum() < goal:
            c = int(torch.randint(1, c_max + 1, (1,))); s = int(torch.randint(1, N, (1,)))
            m[b, s:s + c] = True
    return m

class TinyToto(nn.Module):
    def __init__(self, P=8, d=64, layers=2, N=32):
        super().__init__()
        self.P, self.inp = P, nn.Linear(P + 1, d)
        self.pos = nn.Embedding(N, d)
        layer = nn.TransformerEncoderLayer(d, 4, 2*d, 0.0, "gelu", batch_first=True, norm_first=True)
        self.net, self.out = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False), nn.Linear(d, P*9)
    def forward(self, x, m):                        # x: B, N, P   m: 被遮的 Patch
        z = torch.cat([x * ~m[..., None], m[..., None].float()], -1); n = z.shape[1]
        h = self.net(self.inp(z) + self.pos(torch.arange(n)), mask=nn.Transformer.generate_square_subsequent_mask(n))
        return self.out(h).view(*x.shape, 9)        # 第 i 位输出第 i 段本身

def data(n, L=160):
    t = torch.arange(L).float(); per = torch.randint(8, 25, (n, 1))
    return (torch.sin(2*torch.pi*(t/per + torch.rand(n, 1))) + 0.1*torch.randn(n, L)).view(n, -1, 8)

def run(c_max):
    torch.manual_seed(0); net = TinyToto(); opt = torch.optim.Adam(net.parameters(), 2e-3)
    for _ in range(500):
        x = data(96); m = cpm_mask(96, 20, c_max, 0.5); e = x[..., None] - net(x, m)
        loss = torch.maximum(QS*e, (QS-1)*e)[m].mean()
        opt.zero_grad(); loss.backward(); opt.step()
    x = data(300); m = torch.zeros(300, 20, dtype=torch.bool); m[:, 14:] = True    # 一次补全最后 6 段
    p = net(x, m).sort(-1).values.detach()
    cover = ((x >= p[..., 0]) & (x <= p[..., 8]))[:, 14:].float().mean().item()
    return round((p[..., 4] - x)[:, 14:].pow(2).mean().item(), 3), round(cover, 2)

print("只遮单个 Patch   (误差, 80%区间覆盖率)", run(1))
print("遮连续块（最长8）(误差, 80%区间覆盖率)", run(8))
```

两种训练方式的唯一区别是遮蔽是否连续。用连续块训练的模型，在补全整段未来时误差更低。

## 关键参数实验

**一、最优学习率会不会随宽度移动**。三层网络拟合一个非线性函数，扫描 4 种宽度与 9 种学习率。

```python
import torch, torch.nn as nn, math
torch.set_num_threads(2)
torch.manual_seed(0); X = torch.randn(1500, 16); Y = torch.sin(2*X[:, :1]*X[:, 1:2]) + X[:, 2:3].abs()
def run(w, lr, mup, seed=0, base=32):
    torch.manual_seed(seed); a = [nn.Linear(16, w), nn.Linear(w, w), nn.Linear(w, 1)]; r = w / base
    for l in a: nn.init.normal_(l.weight, std=1/math.sqrt(l.in_features)); nn.init.zeros_(l.bias)
    if mup: a[2].weight.data /= math.sqrt(r)                      # 输出层初始化再缩小
    k = (1, 1/r, 1/r) if mup else (1, 1, 1)                       # 隐藏层与输出层的学习率按 1/宽度 缩小
    opt = torch.optim.Adam([{"params": [l.weight], "lr": lr*c} for l, c in zip(a, k)] + [{"params": [l.bias], "lr": lr} for l in a])
    f = lambda x: a[2](torch.relu(a[1](torch.relu(a[0](x)))))
    for _ in range(300):
        i = torch.randint(0, 1500, (64,)); loss = (f(X[i]) - Y[i]).pow(2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return (f(X) - Y).pow(2).mean().item()
LR = [2.0**-k for k in range(11, 2, -1)]
for mup in (False, True):
    for w in (32, 128, 512):
        e = [run(w, lr, mup) for lr in LR]; b = min(range(9), key=e.__getitem__)
        print("μP  " if mup else "普通", w, "最优学习率", round(LR[b], 4), "误差", round(e[b], 3))
```

三个种子平均，训练 300 步后的误差（上面的代码只跑一个种子，数值会略有出入）：

| 宽度 | 普通：最优学习率 | 普通：用小模型的 0.0156 | μP：最优学习率 | μP：误差 |
| --- | --- | --- | --- | --- |
| 32 | 0.0156 | 0.231 | 0.0156 | 0.231 |
| 128 | 0.0039 | 0.249 | 0.0156 | 0.102 |
| 512 | 0.0010 | 0.484 | 0.0156 | 0.084 |
| 1024 | 0.0005 | 0.347 | 0.0156 | 0.079 |

普通参数化的最优学习率随宽度从 0.0156 掉到 0.0005，把小模型的学习率直接搬过去，误差从 0.231 升到 0.347 甚至 0.484，模型变大反而变差。μP 四种宽度的最优值完全相同。Toto 2.0 正是靠这一点，只在 1000 万参数的代理模型上搜索，就定下了 400 万到 25 亿参数的全部超参。

**二、连续块该遮多长**。沿用上面的小模型（20 段，每段 8 点），改变最长块 $c_{\max}$，分别补全最后 1、4、8 段：

| $c_{\max}$ | 1 | 2 | 4 | 8 | 16 |
| --- | --- | --- | --- | --- | --- |
| 补 1 段的 CRPS | **0.211** | 0.217 | 0.253 | 0.293 | 0.467 |
| 补 4 段 | 0.450 | 0.364 | **0.337** | 0.356 | 0.479 |
| 补 8 段 | 0.520 | 0.496 | 0.468 | **0.461** | 0.517 |

每个长度都在 $c_{\max}$ 与它相近时最好。**遮得长不是免费的**：短跨度会变差，超过实际预测长度之后全都变差，因为大多数训练题变成了几乎没有线索的难题。所以 $c_{\max}$ 应当按业务最关心的预测长度来定。论文搜到的最优值是 16 段、最大比例 0.4，而 TiRex 用的是 5 段、0.25，差别也来自两者的规模与目标不同。（这张表每格只跑了一个种子，0.02 以内的差别不必当真。）

## 实验结论

预测排名（CRPS 名次，越低越好，论文自报）：

| 模型 | 参数 | BOOM | GIFT-Eval |
| --- | --- | --- | --- |
| Toto 2.0 | 25 亿 | **3.88** | **20.3** |
| Toto 2.0 | 10 亿 | 3.96 | 21.1 |
| Toto 2.0 | 3.13 亿 | 4.26 | 21.4 |
| Toto 2.0 | 2200 万 | 5.53 | 26.8 |
| Chronos-2 | 1.2 亿 | 7.39 | 23.5 |
| Toto 1.0 | 1.51 亿 | 6.94 | 35.1 |

- BOOM 是作者自家领域的监控数据，优势自然更大；GIFT-Eval 更中立。
- 从 3 亿扩大到 25 亿，GIFT-Eval 名次只从 21.4 变为 20.3，收益递减明显。
- 搜索发现最好的预训练配比**不含公开数据**，由 42.5% 内部监控数据和 57.5% 合成数据组成。

**更中立的 TIME 基准**（98 个任务，50 个新数据集）：Toto 2.0 的 25 亿版 CRPS 名次 3.43 排第一，Chronos-2 为 4.03 排第四。唯一不随规模单调的地方也在这里：按 MASE 看，最好的是 3.13 亿参数的版本，不是 25 亿。

**速度与长跨度**：

- 一次输出 1024 步时，2.0 的每个规模都比 1.0 快，因为 1.0 需要最多 16 次自回归。
- 单次前向在 768 步以内最稳。更长时建议分块解码，每块取中位数写回，块数越多，代价越高。
- 超出 4096 步的训练历史后，小模型先崩溃：400 万参数版在很长的预测上失去结构，大模型仍能保持多尺度的形状。

**微调与集成**：在 GIFT-Eval 上名次最高的两项是微调后的 25 亿版和一个十模型的集成。集成中 Toto 2.0 家族平均只占 39% 的权重，Chronos-2 占 32%。不同来源的模型互补，**集成比换一个更大的模型更划算**。

## 优化器也按层区分

矩阵参数用 NorMuon，它先把更新方向正交化，再走一步；输入输出投影、偏置和归一化层用 AdamW。两者的最优学习率差 50 倍以上（0.65 对 0.012），因为正交化后的更新幅度是固定的，含义不同，不能互相套用。偏置和归一化层不加权重衰减。

## 对用户行为建模的启发

1. 若下游关心未来 4 周，预训练就遮连续 4 周，不要随机遮单格。
2. 计数类数据零值多、长尾重，arcsinh 加分位数比高斯似然稳定。
3. 合成数据可以占一半以上，前提是生成过程覆盖了真实数据中的突变和非平稳。

## 注意

预训练数据约 42.5% 来自可观测性指标，57.5% 是合成数据，换领域时要重新评估。PyPI 上的 `toto-ts` 0.2.0 仍是 1.0 的结构（学生 t 混合分布输出），不要拿它的源码对照 2.0 的论文。

## 在谱系中的位置

连续块掩码也出现在 [TiRex](tirex.md)。目标设计思路可与 [TAPES](../30-user-behavior/tapes.md)、[PinnerFormer](../30-user-behavior/pinnerformer.md) 的“预测一段未来”对照。

## 自测

1. 随机遮单点和遮连续块，哪一个更容易靠左右插值蒙混过关？
2. 为什么缩放统计量只能用过去的数据？
3. 0.8 分位数的预测大于 0.9 分位数，怎样处理？

<details>
<summary>参考答案</summary>

1. 单点更容易。左右邻居都可见，插值就很接近。连续块的中间没有邻居，必须理解规律。
2. 用到未来就把未来的水平泄漏给了历史位置。训练时误差偏低，上线后没有未来可用，效果骤降。
3. 直接排序即可，排序不会让分位数损失变差。也可以在结构上保证单调，例如预测相邻分位数的非负差值。

</details>

## 参考资料

- 论文：[arXiv:2605.20119](https://arxiv.org/html/2605.20119v1)
- 代码：[DataDog/toto](https://github.com/DataDog/toto)
- μP 原理：[arXiv:2203.03466](https://arxiv.org/abs/2203.03466)

---

上一篇：[Chronos 系列](chronos.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TiRex](tirex.md)
