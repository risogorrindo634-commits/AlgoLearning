# Moirai：任意变量数的通用预测

> **一句话**：把“多少个变量、什么频率”都变成可变输入，一个模型吃下所有数据集。

- 家族：时间序列
- 时间：ICML 2024
- 原文：[arXiv:2402.02592](https://arxiv.org/abs/2402.02592)

## 要解决什么问题

不同数据集变量数不同、采样频率不同、数值范围不同，传统模型每换一个数据集就要重训。

## 图解

```mermaid
flowchart TB
    X["任意频率、任意变量数"] --> MP["按频率挑选 Patch 大小<br/>每种大小有自己的投影"]
    MP --> FL["所有变量的 Patch 展平成一条长序列"]
    FL --> AV["Any-variate 注意力"]
    B["同变量 / 异变量偏置"] -.-> AV
    R["RoPE 时间位置"] -.-> AV
    AV --> MIX["混合分布输出头<br/>多种参数分布加权"]
    MIX --> Y["未来的概率分布"]
```

## 逐步拆解

### 1. 按频率选择 Patch

模型备有 5 套输入输出投影，对应 Patch 长度 8、16、32、64、128。小时级数据用 32 或 64，分钟级用 32 到 128。目的是让每个 Token 覆盖大致相当的“信息量”。骨干共享，只有投影层不同。

### 2. Any-variate 注意力

把 $M$ 个变量各自的 $N$ 个 Patch 排成一条长 $MN$ 的序列。变量 $m$ 第 $i$ 段与变量 $n$ 第 $j$ 段之间的分数是：

```math
E_{ij,mn} = (W^Qx_{i,m})^\top R_{i-j}\,(W^Kx_{j,n}) + u^{(1)}\mathbb 1[m=n] + u^{(2)}\mathbb 1[m\ne n]
```

- $R_{i-j}$ 是 RoPE，只看时间差，与变量无关。
- $u^{(1)},u^{(2)}$ 是每层每头各一对的可学习标量，只区分“自己”和“别人”。
- 因此变量数、变量顺序都可以任意改变，结果保持一致。

[▶ 动图：多变量注意力的三种做法](../../demos/ts-anyvariate.html)

1. 切换三种做法，看哪些格子能亮。全部展平一步到位，分轴交替要两步，通道独立永远看不到别的变量。
2. 在“全部展平”下拖动偏置差。为 0 时同变量只占 33% 的权重；为 3 时占约 91%，接近通道独立。模型用两个标量就能在两种极端之间连续选择。

### 3. 混合分布输出

真实数据的分布形状差别很大，模型输出四种分布的加权混合：

| 分量 | 适合 |
| --- | --- |
| 学生 t | 一般情况，厚尾，抗异常值 |
| 负二项 | 非负计数 |
| 对数正态 | 右偏的正数，如销售额 |
| 极小方差正态 | 几乎确定的值 |

训练目标是未来窗口的负对数似然。

**混合分布的梯度在做什么**。设密度 $p(y)=\sum_kw_kp_k(y)$，负对数似然对分量 $k$ 的参数求导：

```math
-\nabla_{\theta_k}\log p(y)=-\underbrace{\frac{w_kp_k(y)}{\sum_jw_jp_j(y)}}_{\text{责任 }r_k}\nabla_{\theta_k}\log p_k(y)
```

每个观测的梯度按“责任”分给各分量：谁最能解释这个值，谁就为它负责。训练久了，分量自动分工，例如一个管零值、一个管常态、一个管长尾。

[▶ 动图：混合分布输出](../../demos/ts-mixture.html)

1. 分量数为 1 时，正态把最多的概率放在 2 附近，而那里几乎没有数据，平均负对数似然是 2.232。
2. 分量数调到 2，降到 1.304，一个很窄的分量专门负责零值。
3. 切到“右偏的金额”，几个正态拼起来也贴不住尾部，这就是 Moirai 直接提供对数正态与负二项的原因。
4. 注意零值分量越来越窄。如果不设宽度下限，密度会趋于无穷大，似然训练随之崩溃。[Toto 2.0](toto.md) 放弃混合分布，正与这类不稳定有关。

### 4. 训练技巧

- 用可学习的 `[mask]` 向量占住未来的位置，一次性预测，不做自回归。
- 随机改变历史和预测长度，让模型适应不同设置。
- 序列打包：把多条短序列拼进同一行，填充比例从 61.08% 降到 0.38%。

[▶ 动图：序列打包](../../demos/ts-packing.html)

1. 播放：24 条长短不一的序列，不打包要占 24 行，74% 是填充。逐条塞进第一个放得下的行，最后只用 7 行，填充降到 11.6%。
2. 把“短序列占比”调到 0，长序列彼此拼不进去，打包几乎没有收益。收益完全来自长短悬殊。
3. 勾选“先按长度排序”，再看行数有没有减少。论文在消融里关掉打包，误差从 0.655 升到 0.785：同样的训练步数，少看了大量真实数据。

打包后同一行里有多条互不相干的序列，注意力必须再加一层掩码。官方实现给每个 Token 附带四个编号：`sample_id`（属于哪条样本）、`time_id`（时间）、`variate_id`（变量）、`prediction_mask`（是否待预测）。注意力只在 `sample_id` 相同时打开，均值和标准差也按 `sample_id` 与 `variate_id` 分别统计。**模型不需要知道批次的形状，一切关系都写在编号里**，这也是它能处理任意变量数的工程基础。

## 手算例子

2 个变量、每个 3 段，共 6 个 Token，顺序是 A1 A2 A3 B1 B2 B3。偏置矩阵为：

```math
\begin{bmatrix} u^{(1)}J_3 & u^{(2)}J_3\\ u^{(2)}J_3 & u^{(1)}J_3\end{bmatrix}
```

$J_3$ 是 $3\times3$ 的全 1 矩阵。如果 $u^{(2)}\to-\infty$，跨变量注意力完全关闭，模型退化为通道独立；如果两者相等，模型完全不区分变量。通道独立只是它能学到的一个特例。

## 从零实现

```python
import torch, torch.nn as nn, math

def rope(x, pos):                                       # x: ..., n, d（d 为偶数）
    d = x.shape[-1]; f = pos[:, None] / 10000 ** (torch.arange(0, d, 2) / d)
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack([a*f.cos() - b*f.sin(), a*f.sin() + b*f.cos()], -1).flatten(-2)

class AnyVariateAttention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.qkv, self.out = h, nn.Linear(d, 3*d), nn.Linear(d, d)
        self.u = nn.Parameter(torch.randn(2, h))        # u[1]：同变量，u[0]：异变量
    def forward(self, x, t, var):                       # x: B,n,d  t: 时间编号  var: 变量编号
        B, n, d = x.shape
        q, k, v = self.qkv(x).view(B, n, 3, self.h, d//self.h).permute(2, 0, 3, 1, 4)
        s = rope(q, t) @ rope(k, t).transpose(-1, -2) / math.sqrt(d // self.h)
        s = s + self.u[(var[:, None] == var).long()].permute(2, 0, 1)
        return self.out((s.softmax(-1) @ v).transpose(1, 2).reshape(B, n, d))

torch.manual_seed(0)
att = AnyVariateAttention(32, 4); M, N = 3, 5
t, var = torch.arange(N).repeat(M).float(), torch.arange(M).repeat_interleave(N)
x = torch.randn(2, M*N, 32); y = att(x, t, var)

relabel = torch.tensor([7, 2, 9])[var]                  # 换一套变量编号
print(torch.allclose(att(x, t, relabel), y, atol=1e-5))  # True：编号本身没有意义
print(torch.allclose(att(x, t + 100, var), y, atol=1e-3))  # True：只看相对时间
```

## 关键参数实验

两种采样频率的数据混在一起训练：低频的周期是 7 步，高频的周期是 96 步。骨干共享，历史 256 步，预测 64 步。比较所有数据用同一种 Patch，还是按频率挑选。

```python
import torch, torch.nn as nn
torch.set_num_threads(2)
L, H, d = 256, 64, 48
def batch(n, f):                                              # f=0：周期 7；f=1：周期 96
    t = torch.arange(L + H).float(); w = 2*torch.pi*(t/(7, 96)[f] + torch.rand(n, 1))
    return torch.tanh(4*torch.sin(w)) + 0.5*torch.sin(3*w + 1) + (0.3, 0.6)[f]*torch.randn(n, L + H)
class Net(nn.Module):
    def __init__(s, sizes):                                   # sizes：两种频率各用多长的 Patch
        super().__init__(); s.sizes = sizes; S = set(sizes)
        s.i = nn.ModuleDict({str(p): nn.Linear(p, d) for p in S}); s.o = nn.ModuleDict({str(p): nn.Linear(d, p) for p in S})
        s.pos, s.mask = nn.Parameter(torch.randn((L + H)//4, d)*.02), nn.Parameter(torch.zeros(d))
        lay = nn.TransformerEncoderLayer(d, 4, 2*d, 0., "gelu", batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(lay, 2, enable_nested_tensor=False)      # 骨干共享
    def forward(s, x, f):
        p = s.sizes[f]; z = s.i[str(p)](x[:, :L].unfold(1, p, p)); m = H // p
        z = torch.cat([z, s.mask.expand(len(x), m, d)], 1) + s.pos[:L//p + m]  # 未来用 [mask] 占位
        return s.o[str(p)](s.enc(z)[:, -m:]).flatten(1)
def run(sizes):
    torch.manual_seed(0); net = Net(sizes); opt = torch.optim.Adam(net.parameters(), 1e-3)
    for i in range(600): x = batch(32, i % 2); l = (net(x, i % 2) - x[:, L:]).pow(2).mean(); opt.zero_grad(); l.backward(); opt.step()
    torch.manual_seed(9); out = []
    with torch.no_grad():
        for f in (0, 1): x = batch(1000, f); out.append(round((net(x, f) - x[:, L:]).pow(2).mean().item() - (0.09, 0.36)[f], 3))
    return out
for s in ((32, 32), (64, 64), (8, 32)): print("周期 7、96 分别用 Patch", s, "超出噪声的误差", run(s))
```

两个种子平均，已减去噪声本身的方差：

| 周期 7 的 Patch | 周期 96 的 Patch | 周期 7 的误差 | 周期 96 的误差 |
| --- | --- | --- | --- |
| 8 | 8 | 0.044 | 0.102 |
| 32 | 32 | 0.021 | 0.025 |
| 64 | 64 | **0.014** | 0.027 |
| 8 | 32 | 0.021 | **0.017** |

- 高频数据用 8 点的 Patch，一个周期被切成 12 段，每段都太短，误差是合适长度的 4 到 6 倍，而且连累了同一个骨干上的低频数据（0.044）。
- 按频率挑选，高频数据的误差最低。
- 但周期 7 的数据用 64 点的 Patch 反而更好。我们的历史够长，长 Patch 恰好装下 9 个周期。真实的低频数据往往只有几十个点，64 点的 Patch 只剩一两个 Token，这才是论文给低频数据分配小 Patch 的原因。**Patch 长度受两头约束：下限是一个 Token 要有内容，上限是 Token 个数要够用。**

## 实验结论

- 训练集 LOTSA 有 276 亿个观测值，但 59% 来自能源，18% 来自交通，领域并不均衡。
- 三个规模：Small 1400 万、Base 9100 万、Large 3.11 亿参数。Large 并不总是好于 Base。
- 消融（Monash 归一化 MAE，越低越好）：

| 版本 | MAE |
| --- | --- |
| 完整（Small） | **0.655** |
| 不加 Patch 大小约束 | 0.720 |
| 不用混合分布 | 0.740 |
| 不用序列打包 | 0.785 |
| 不用 LOTSA 数据 | 0.809 |
| 不用 Any-variate | 0.904 |
| 只用一种 Patch | 1.156 |

影响最大的是多种 Patch 大小。频率不匹配对通用模型的伤害，比变量关系处理不当更大。

## 三种处理多变量的办法

设 $M$ 个变量、 $N$ 个时间段：

| 方法 | 注意力代价 | 能否直接看“别的变量、别的时间” |
| --- | --- | --- |
| Moirai 全部展平 | $(MN)^2$ | 能，一步到位 |
| [Toto](toto.md)、[Chronos-2](chronos.md) 分轴交替 | $MN^2+NM^2$ | 要经过两层 |
| [PatchTST](patchtst.md) 通道独立 | $MN^2$ | 不能 |

$M=346$、 $N=12$ 时，三者约为 1724 万、149 万、5 万。

## Moirai 2.0：把论文的设计换掉了大半

官方代码库 `uni2ts` 2.0 里同时有 `moirai`、`moirai_moe`、`moirai2` 三个目录。直接对照源码，第二代的变化很能说明问题：

| 设计 | 1.0（论文） | 2.0（源码） |
| --- | --- | --- |
| Patch | 5 种长度，各有投影 | **只有一种长度** |
| 输入投影 | 线性层，只含数值 | 残差块，数值加缺失标记 |
| 注意力 | 双向 | **因果**（`packed_causal_attention_mask`） |
| 输出 | 四种分布的混合，似然损失 | **9 个分位数** |
| Any-variate 偏置与 RoPE | 有 | 保留 |

1.0 消融里贡献最大的多种 Patch，以及混合分布，在 2.0 里都被拿掉了。这并不矛盾：消融说的是“在当时的数据和规模下，去掉它会变差”，而缺失标记、残差投影和更多数据可以用别的方式补上同样的能力。保留下来的恰好是最简单的那两个标量偏置。

中间的 Moirai-MoE 走的是另一条路：同样只用一种 Patch，把“不同频率要区别对待”交给混合专家按 Token 自动分流。

## 注意

展平后的长度是变量数乘时间段数，变量很多时开销大。频率到 Patch 长度的映射是人工定的，论文把这一点和很少调参都列为局限。

## 在谱系中的位置

处理多变量的另一条路是 [Chronos 系列](chronos.md) 2 的分组注意力和 [Toto 2.0](toto.md) 的分轴交替注意力。

## 自测

1. 为什么用“是否同变量”的偏置，而不是给每个变量一个可学习编号？
2. 346 个变量、12 周的面板，全部展平有多少个分数？分轴交替呢？
3. 为什么要按频率选 Patch 大小？

<details>
<summary>参考答案</summary>

1. 编号只对训练过的数据集有意义，换一个数据集变量就全变了。是否同变量在任何数据集上都成立。
2. 展平约 $4152^2\approx1724$ 万；分轴为 $346\times12^2+12\times346^2\approx149$ 万，相差约 12 倍。
3. 32 个分钟点只有半小时，32 个小时点超过一天。用同一种长度，每个 Token 含的信息量相差悬殊，共享的骨干很难同时适应。

</details>

## 参考资料

- 论文：[arXiv:2402.02592](https://arxiv.org/pdf/2402.02592)。注意力公式见 3.1.2 节，消融见表 7。
- 官方代码与模型：[SalesforceAIResearch/uni2ts](https://github.com/SalesforceAIResearch/uni2ts)
- 后续 Moirai-MoE：[arXiv:2410.10469](https://arxiv.org/abs/2410.10469)

---

上一篇：[TTM](ttm.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TimesFM](timesfm.md)
