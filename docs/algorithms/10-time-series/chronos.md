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

### 6. 分位数为什么不能相加

业务常问的是“未来 8 周总共要备多少货”，模型给的却是每周的分位数。设每周误差的标准差都是 $s$，相邻两周的相关系数是 $\rho$，则：

```math
\mathrm{Var}\Big(\sum_{t=1}^h y_t\Big)=s^2\Big(h+2\sum_{k=1}^{h-1}(h-k)\rho^k\Big)
```

正态情形下，总量的 90% 分位数比均值高 $1.28\sqrt{\mathrm{Var}}$，而把各周的 90% 分位数相加，等于高出 $1.28\,hs$。只有 $\rho=1$，即每周总是同时偏高或偏低时，两者才相等。各周独立时，真实值只有相加结果的 $1/\sqrt h$，8 周就差 2.8 倍。

[▶ 动图：分位数不能相加](../../demos/ts-sum.html)

1. 默认 $\rho=0.2$，8 周合计：分位数之和 190.8，真正的 90% 分位数是 172.5。按前者备货，不缺货的把握其实是 99.9%，多压了 18.3 件库存。
2. 把 $\rho$ 拖到 1，两条竖线重合。
3. 把 $\rho$ 拖到 0，差距最大。周数越多，差距越大。

Chronos-2 只输出逐点分位数，论文把“没有联合分布、不能生成一致的路径”列为局限。Chronos-3 的解法见下文。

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

## 关键参数实验

分组注意力到底有没有用上协变量？构造一个目标序列，受促销影响，促销的未来计划已知；另加一条无关的序列。比较三种用法：同组且知道未来促销、同组但不知道未来促销、各自一组。

```python
import torch, torch.nn as nn
torch.set_num_threads(2)
P, N, F, D = 8, 8, 2, 48; Q = torch.arange(1, 10)/10                    # 8 段历史，2 段未来
class Net(nn.Module):
    def __init__(s, use_group, layers=2):
        super().__init__(); s.use = use_group; many = lambda f: nn.ModuleList(f() for _ in range(layers))
        s.i, s.pos, s.o = nn.Linear(2*P, D), nn.Embedding(N + F, D), nn.Linear(D, 9*P)
        att = lambda: nn.MultiheadAttention(D, 4, batch_first=True); s.t, s.g = many(att), many(att)
        s.n1, s.n2, s.n3 = (many(lambda: nn.LayerNorm(D)) for _ in range(3))
        s.ff = many(lambda: nn.Sequential(nn.Linear(D, 2*D), nn.GELU(), nn.Linear(2*D, D)))
    def forward(s, x, known, group):                                     # x: 序列数, N+F, P
        z = s.i(torch.cat([x*known, known], -1)) + s.pos.weight; hide = group[:, None] != group
        for i in range(len(s.t)):
            h = s.n1[i](z); z = z + s.t[i](h, h, h, need_weights=False)[0]
            if s.use: h = s.n2[i](z).transpose(0, 1); z = z + s.g[i](h, h, h, attn_mask=hide, need_weights=False)[0].transpose(0, 1)
            z = z + s.ff[i](s.n3[i](z))
        return s.o(z).view(*x.shape, 9)
def batch(b, beta, future=True):                                         # 每组 3 条：目标、促销、无关序列
    T = (N + F)*P; t = torch.arange(T).float(); w = beta*(torch.randn(b, 1)*.3 + 1)
    promo = (torch.rand(b, N + F, 2) < .3).float().repeat_interleave(P//2, -1).flatten(1)
    y = torch.sin(2*torch.pi*(t/16 + torch.rand(b, 1))) + w*promo + .3*torch.randn(b, T)
    x = torch.stack([y, promo, torch.randn(b, T).cumsum(1)*.2], 1).view(3*b, N + F, P)
    known = torch.ones_like(x); known[0::3, N:] = 0; known[2::3, N:] = 0
    if not future: known[1::3, N:] = 0
    return x, known, torch.arange(b).repeat_interleave(3)
def loss(net, x, k, g):                                                  # 只对目标序列的未来算损失
    e = (x[..., None] - net(x, k, g))[0::3, N:]; return torch.maximum(Q*e, (Q - 1)*e).mean()*2
for use in (True, False):
    torch.manual_seed(0); net = Net(use); opt = torch.optim.Adam(net.parameters(), 1e-3)
    for i in range(500): l = loss(net, *batch(32, 2*torch.rand(1), future=i % 2 == 0)); opt.zero_grad(); l.backward(); opt.step()
    torch.manual_seed(9)
    with torch.no_grad():
        for b in (0., 1., 2.):
            x, k, g = batch(200, b); k2 = k.clone(); k2[1::3, N:] = 0; alone = torch.arange(len(g))
            print("分组注意力", use, "促销强度", b, [round(loss(net, *a).item(), 3) for a in ((x, k, g), (x, k2, g), (x, k, alone))])
```

目标序列未来两段的 CRPS（越低越好）：

| 促销强度 | 同组，已知未来促销 | 同组，不知未来促销 | 各自一组 | 从不使用分组注意力的模型 |
| --- | --- | --- | --- | --- |
| 0 | 0.217 | 0.206 | 0.236 | **0.197** |
| 1 | **0.213** | 0.357 | 0.401 | 0.356 |
| 2 | **0.271** | 0.612 | 0.675 | 0.613 |

- 促销越强，知道未来计划的价值越大：强度 2 时误差降低一半以上。
- **收益全部来自“已知的未来”**。只把促销的历史放进同组，与不用几乎一样，因为历史促销不能预告未来促销。加协变量之前先问：预测时点能不能拿到它的未来值。
- 促销无关时，带分组注意力的模型反而略差（0.217 对 0.197）。通用性有代价，小模型上尤其明显。

## 实验结论

- Chronos-2 有 1.2 亿参数，在 fev-bench 的 100 个任务上，技能分比最强的其他基础模型（TimesFM-2.5、TiRex）高 5.2 分。
- 打开分组注意力后，相对单变量模式的胜率提高约 10.7 个百分点，说明跨序列信息确实有用。
- Chronos-3 的模型卡报告 large 版在 fev-bench 上为 53.5，Chronos-2 为 47.3，最小的 2500 万参数版也有 49.9。这些是厂商自报数字，尚无论文可查。

**Chronos-2 的消融**（技能分，越高越好；论文表 1）：

| 版本 | fev-bench（SQL） | GIFT-Eval（WQL） |
| --- | --- | --- |
| 完整（含长历史训练） | **0.473** | **0.514** |
| 只做第一阶段训练（历史 2048） | 0.469 | 0.501 |
| 去掉分组注意力 | 0.436 | 0.490 |
| 只用真实数据 | 0.419 | 0.484 |
| 只用合成数据 | 0.449 | 0.491 |

表中后三行都以第一阶段为基准。两点值得注意：

- **只用合成数据，比只用真实数据更好**。多变量关系在公开数据里太稀缺，合成数据恰好补上了这一块。
- 去掉分组注意力，在单变量为主的 GIFT-Eval 上也变差了（0.501 降到 0.490），说明多变量训练对单变量预测也有帮助。

Patch 长度的扫描同样没有一致的赢家：Patch 8 在 Chronos-Bench-II 上最好（0.474 对 16 点的 0.458），在 GIFT-Eval 上却最差（0.428 对 0.501）；32 和 64 在三个基准上都不如 16。

## Chronos-3：没有论文，从源码看改了什么

以下内容来自官方包 `chronos-forecasting` 3.0.0 的 `chronos3` 目录。训练数据、消融与动机没有公开，“为什么”是我们的解读。

**1. 分位数不再可能交叉**。第二代独立输出各个分位数，可能出现 0.9 分位数低于 0.8 分位数。第三代先输出中位数 $m$，再向两侧累加非负的增量：

```math
\hat q_{j}=m+\sum_{i=\text{中位数}+1}^{j}\mathrm{softplus}(a_i)\cdot\frac{z_i-z_{i-1}}{\ln2}
```

$z_i$ 是标准正态在第 $i$ 个分位点的取值。网络输出 $a_i=0$ 时， $\mathrm{softplus}(0)=\ln2$，增量恰好等于标准正态的分位数间距。也就是说，**训练开始时模型给出的就是一个标准正态分布**，然后再学着变形。

**2. 直接预测汇总值**。新增的汇总头对任意一段未来输出总和、最大值、最小值的分位数，正面解决“分位数不能相加”。它从逐点分位数的汇总出发，加上学到的修正，再乘以 $1-\frac1k$（ $k$ 是步数）。 $k=1$ 时修正恒为 0，与逐点预测严格一致。

**3. 注意力分数随长度缩放**。历史从 256 段变成 4096 段时，无关的键变多，相关键的权重被稀释：

```math
w=\frac{e^s}{e^s+(n-1)}\quad\longrightarrow\quad w=\frac{e^{s\log n/\log n_0}}{e^{s\log n/\log n_0}+(n-1)}
```

把 $e^{s\log n/\log n_0}$ 写成 $n^{s/\log n_0}$，它按 $n$ 的幂增长，可以抵消分母里的 $n$。每个注意力头还有一个可学习的增益。

[▶ 动图：注意力的长度稀释](../../demos/ts-logn.html)

1. 得分 $s=6$，参考长度 256：普通 softmax 给相关键的权重从 $n=1024$ 的 28.3% 掉到 $n=16384$ 的 2.4%，缩放后反而保持在 60% 以上。
2. 把 $s$ 降到 4，指数 $s/\log n_0$ 小于 1，缩放只能减缓稀释，不能阻止。

**4. 序列之间有了相位**。第二代的分组注意力不知道谁领先谁。第三代从每条序列的隐藏状态算出一个角度，用它旋转查询和键，两条序列的分数因此取决于角度之差。Chronos-2 论文把“超过约 30 步的领先滞后关系学得不好”列为局限，这一改动看起来正是针对它。

**5. 文字作为前缀 Token**。事件描述先转成向量，作为额外的 Token 拼在序列前面。文字里若出现“日销量约 5000”这类数值提示，还会用来调整归一化的尺度。

## 局限

- Chronos-2 组内没有顺序也没有名称，模型不知道哪一条是价格、哪一条是销量，只能从数值形态推断。
- 分位数是逐点给出的。要得到“未来四周总量”的分位数，不能把每周的分位数相加。Chronos-3 因此加入了直接预测区间汇总值的能力。

- Chronos-2 论文列出的使用边界：历史最多 8192 步，少于约 10 个观测时明显变差；同组超过约 256 条序列不再有收益；不支持静态协变量；类别变量只能当协变量，不能当目标；月度以上的短序列上，统计模型可能不相上下。

## 注意

Chronos-3 于 2026 年 12 月发布，最大 15 亿参数，支持用文字描述事件来调整预测。撰写本文时没有找到它的论文，只有官方博客、模型卡和源码，所以图解部分画的是 Chronos-2。Chronos-2 本身有两个 arXiv 版本：2025 年 10 月的 2510.15821，以及 2026 年 11 月扩充了科学应用的 2610.41956，本文以后者为准。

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
