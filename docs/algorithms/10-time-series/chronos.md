# Chronos 系列：从“数值当词”到分组注意力

> **一句话**：第一代把数值离散成词表交给语言模型，第二代改成 Patch，并用分组注意力统一单变量、多变量和协变量。

- 家族：时间序列
- 时间：2024 – 2026
- 原文：[Chronos arXiv:2403.07815](https://arxiv.org/abs/2403.07815) · [Chronos-2 arXiv:2610.41956](https://arxiv.org/html/2610.41956v1) · [代码](https://github.com/amazon-science/chronos-forecasting)

## 要解决什么问题

实际预测既有单条序列，也有多条相关序列，还可能带节假日这类已知的未来信息。为每种情况单独做模型很麻烦。

## 图解

```mermaid
flowchart TB
    subgraph IN["同一组的多条序列"]
        T["目标序列"]
        C["协变量<br/>未来已知则填入，未知则遮住"]
    end
    IN --> N["标准化 + arcsinh"]
    N --> P["切 Patch（16 点）<br/>历史段 + REG + 未来段"]
    P --> TA["时间注意力<br/>同一序列内部"]
    TA --> GA["分组注意力<br/>同组序列、同一时间段"]
    GA --> TA
    GA --> Q["分位数头<br/>21 个分位数，一次输出多步"]
```

## 从第一代到第二代

### 1. 第一代：把预测当成语言建模

1. **缩放**：除以历史绝对值的均值， $\tilde x = x/s$。零仍然是零，适合有大量零值的数据。
2. **量化**：把 $[-15,15]$ 均匀切成约 4094 个箱，每个箱是一个词。
3. **建模**：直接使用现成的 T5，用交叉熵预测下一个词。
4. **生成**：逐词采样多条未来路径，再映射回数值，天然得到概率预测。

优点是几乎不用改语言模型就能工作。论文也发现，用语言模型权重初始化并不比随机初始化好，说明“语言知识”没有帮上忙，起作用的是架构和训练方式。

[▶ 动图：数值怎样变成词](../../demos/ts-tokens.html)

1. 每个销量对应一个箱号，周末的 0 总落进同一个箱。橙线是还原后的值，与柱顶的差就是量化误差。
2. 箱数从 60 调到 400，平均误差从 0.44 降到 0.07。
3. 把突发倍数拉到 60：尖峰是均值的 29.5 倍，超出 15 倍上限而被截断，误差无法靠增加箱数消除。

第一代的几处硬伤，正好是第二代改动的出发点：

| 第一代的问题 | Chronos-2 的做法 |
| --- | --- |
| 一个点一个词，序列长、推理慢 | 16 点一段 |
| 逐词采样，误差累积 | 未来段占位，一次前向输出全部 |
| 超过 $\pm15$ 倍均值就溢出 | 标准化加 arcsinh，不设边界 |
| 交叉熵不知道词之间的远近 | 分位数损失 |
| 只支持单变量 | 分组注意力 |

### 2. 分组注意力

时间注意力在**同一序列**的不同时间段之间进行，带 RoPE。分组注意力在**同一时间段**、同一组的不同序列之间进行，不带位置编码，因为序列之间没有先后。

组的设定方式决定了任务类型，模型本身不变：

| 场景 | 分组方式 |
| --- | --- |
| 单变量 | 每条序列独自一组 |
| 多变量 | 相关序列放同一组 |
| 带协变量 | 目标与协变量同组，只对目标算损失 |
| 冷启动，借鉴相似用户 | 把相似用户的序列放同一组 |

[▶ 动图：分组注意力](../../demos/ts-group.html)

依次切换四种分组方式，追踪“销量 A 的第 7 段”能利用的信息：单变量时只有自己的 5 段历史；把价格和促销放进同组后扩大到 18 段，其中包括未来的促销计划。模型权重完全相同，改变的只有组号。

### 3. 已知的未来怎样输入

每个 Patch 除了数值，还带一份“是否已知”的标记。节假日、促销计划这类未来已知的协变量，直接填进未来段；目标的未来填 0 并标成未知。

### 4. 训练数据

真实数据主要用于单变量。多变量关系主要靠合成：一类是同一时刻线性或非线性混合，另一类是带滞后的因果关系。原因是公开的高质量多变量数据太少。

### 5. 分位数损失为什么会给出分位数

设预测为 $c$，真实值 $Y$ 的分布函数为 $F$。期望损失对 $c$ 求导：

```math
\frac{d}{dc}\mathbb E[L_q(Y,c)]=-q\,P(Y>c)+(1-q)\,P(Y\le c)=F(c)-q
```

令它为 0，得到 $F(c)=q$， $c$ 正是 $q$ 分位数。过程中没有假设 $Y$ 服从什么分布，所以它对厚尾、多峰、大量零值都适用。把所有 $q$ 的损失积分起来，等于 CRPS 的一半，这也是用多个分位数训练、用 CRPS 评测的依据。

[▶ 动图：分位数损失](../../demos/ts-quantile.html)

1. 每个更大的观测以力 $q$ 向右拉 $c$，每个更小的以力 $1-q$ 向左推。 $q=0.9$ 时， $c$ 停在约 90% 的观测之上。
2. 把 $q$ 调到 0.5，停在中位数。因为数据右偏，它明显小于均值。
3. 看绿色曲线的底部： $q=0.9$ 的谷底很平，说明高分位数更难估准，需要更多数据。

## 手算例子

分位数损失，真实值 10：

| 预测 | $q=0.5$ | $q=0.9$ | $q=0.1$ |
| --- | --- | --- | --- |
| 8（低估 2） | 1.0 | **1.8** | 0.2 |
| 12（高估 2） | 1.0 | 0.2 | **1.8** |

$q=0.9$ 时低估很贵，模型会把预测抬高，直到只有 10% 的真实值超过它。这就是 0.9 分位数的定义。

## 从零实现

```python
import torch, torch.nn as nn

def pinball(pred, y, qs):                                   # pred: ..., Q
    e = y[..., None] - pred
    return torch.maximum(qs * e, (qs - 1) * e).mean()

qs = torch.tensor([0.5, 0.9, 0.1])
for p in (8., 12.):
    e = 10. - p; print(p, torch.maximum(qs*e, (qs-1)*e).tolist())

# 验证：最小化分位数损失，得到的就是分位数
torch.manual_seed(0); y = torch.randn(20000).exp(); q = torch.tensor([0.1, 0.5, 0.9])
c = nn.Parameter(torch.ones(3)); opt = torch.optim.Adam([c], 0.02)
for _ in range(800): opt.zero_grad(); pinball(c.expand(20000, 3), y, q).backward(); opt.step()
print("学到", c.data.round(decimals=2).tolist(), "真实", y.quantile(q).round(decimals=2).tolist())

class GroupBlock(nn.Module):
    """时间注意力 + 分组注意力。x: 序列数 S, 段数 N, 宽度 d"""
    def __init__(self, d=32, h=4):
        super().__init__()
        self.t, self.g = (nn.MultiheadAttention(d, h, batch_first=True) for _ in range(2))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
    def forward(self, x, group):
        z = self.n1(x); x = x + self.t(z, z, z, need_weights=False)[0]
        z = self.n2(x).transpose(0, 1)                      # N, S, d：同一时间段的各条序列
        block = group[:, None] != group                     # 不同组互相不可见
        return x + self.g(z, z, z, attn_mask=block, need_weights=False)[0].transpose(0, 1)

net = GroupBlock().eval(); x = torch.randn(4, 6, 32); g = torch.tensor([0, 0, 1, 1])
y = net(x, g); x2 = x.clone(); x2[0] = torch.randn(6, 32)                   # 只改动第 0 条
d = (net(x2, g) - y).abs().amax((1, 2))
print("各序列变化", [round(v, 3) for v in d.tolist()])       # 第 2、3 条为 0
```

## 实验结论

- Chronos-2 有 1.2 亿参数，在 fev-bench 的 100 个任务上，技能分比最强的其他基础模型（TimesFM-2.5、TiRex）高 5.2 分。
- 打开分组注意力后，相对单变量模式的胜率提高约 10.7 个百分点，说明跨序列信息确实有用。
- Chronos-3 的模型卡报告 large 版在 fev-bench 上为 53.5，Chronos-2 为 47.3，最小的 2500 万参数版也有 49.9。这些是厂商自报数字，尚无论文可查。

## 局限

- 组内没有顺序也没有名称，模型不知道哪一条是价格、哪一条是销量，只能从数值形态推断。
- 分位数是逐点给出的。要得到“未来四周总量”的分位数，不能把每周的分位数相加。Chronos-3 因此加入了直接预测区间汇总值的能力。

## 注意

Chronos-3 于 2026 年 12 月发布，最大 15 亿参数，支持用文字描述事件来调整预测。撰写本文时没有找到它的论文，只有官方博客和模型卡，所以这里只图解 Chronos-2 的结构。

## 在谱系中的位置

对照 [Moirai](moirai.md) 的“全部展平”。分位数损失也用于 [Toto 2.0](toto.md) 2.0 和 [TiRex](tirex.md)。

## 自测

1. q=0.9 时，低估和高估哪个惩罚更重？
2. 四周总销量的 0.9 分位数，能否用每周 0.9 分位数相加？
3. 第一代用交叉熵训练，预测错到相邻箱与错到很远的箱，惩罚有区别吗？

<details>
<summary>参考答案</summary>

1. 低估更重。低估时惩罚是 0.9 倍误差，高估时只有 0.1 倍，因此模型会把预测推到偏高的位置。
2. 不能。只有四周总是同时偏高时才成立，否则相加会高估。需要联合分布的样本，或直接把总量当作目标训练。
3. 损失本身没有区别，它只看正确箱的概率。模型要靠大量数据自己学出箱之间的远近，分位数损失则直接按距离惩罚。

</details>

## 参考资料

- 第一代：[arXiv:2403.07815](https://arxiv.org/pdf/2403.07815)
- Chronos-2：[arXiv:2610.41956](https://arxiv.org/html/2610.41956v1)
- 代码：[amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting)
- Chronos-3：[官方博客](https://www.amazon.science/blog/introducing-chronos-3-steering-forecasts-with-natural-language)、[模型卡](https://huggingface.co/amazon/chronos-3-large)

---

上一篇：[TimesFM](timesfm.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[Toto 2.0](toto.md)
