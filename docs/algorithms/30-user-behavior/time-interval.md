# 时间间隔编码与目标解耦（TIN / TdPE）

> **一句话**：用“距今多久”而不只是“倒数第几个”来衡量旧行为的影响，并让每类目标有自己的衰减曲线。

- 家族：用户行为
- 时间：2025-10
- 原文：[arXiv:2510.21714](https://arxiv.org/html/2510.21714)

## 要解决什么问题

倒数第 3 个行为可能是 3 分钟前，也可能是 3 个月前。不同目标的时效也不同，例如下载和付费。

## 图解

```mermaid
flowchart LR
    B["历史行为<br/>语义嵌入"] --> SUM(("相加"))
    P["相对位置编码<br/>倒数第几个"] --> SUM
    DT["时间间隔编码<br/>距目标多久"] --> SUM
    T["目标嵌入"] --> TS(("相加"))
    C["目标类别的专属偏移<br/>位置偏移 + 间隔偏移"] --> TS
    SUM --> A["目标注意力"]
    TS --> A
    A --> Y["转化率"]
```

## 时间怎样进入注意力

### 1. TIN 的注意力

```math
\begin{aligned}
\tilde e_i &= e_i+PE_{pos}(i\mid t)+PE_{\Delta}(\Delta t_i)\\
\alpha_i &= \mathrm{softmax}_i\big((\tilde v_tW_Q)(\tilde e_iW_K)^\top/\sqrt d\big)\\
u &= \sum_i\alpha_i\,(\tilde v_tW_U\odot\tilde e_iW_V)
\end{aligned}
```

最后一行值得注意：取回的不是单纯的行为内容，而是行为与目标的逐元素乘积。目标因此参与两次，一次决定权重，一次决定内容。

### 2. 时间间隔怎样变成向量

行为时间跨度从几秒到几年，直接均匀分桶会让近期分辨率不足。通用做法是按对数分桶：1 分钟、5 分钟、1 小时、1 天、1 周……每桶一个可学习向量。桶越靠近现在越细，这与人的记忆规律相符。

[▶ 动图：时间间隔与位置编号](../../demos/ub-interval.html)

1. 第 2 步显示位置编号：甲（连续三天）和乙（每月一次）的输入完全相同。
2. 第 3 步换成对数时间桶，三个人立刻分开。
3. 最后比较强度：按位置衰减，已停用的丙最高（2.53）；按 5 天半衰期的时间衰减，甲 2.29，乙 0.02，丙 0.01。
4. 拖动“再过几天没有新行为”，位置编号始终不变。只用位置编码的模型**看不见沉默**。

### 3. 目标解耦

下载类广告看重最近几小时，付费类看重几个月的习惯。共用一套时间嵌入会互相拉扯。TdPE 为每个目标类别 $c$ 学两个偏移 $q_c^{pos},q_c^{\Delta}$，加在**目标**一侧。注意力分数中就会出现 $q_c\cdot PE_\Delta(\Delta t)$ 这一项，等于每类目标有自己的衰减曲线，而行为一侧的嵌入仍然共享。

把分数里的时间项单独写出来，设目标类别为 $c$：

```math
\text{score}\ni (v_t+q_c)^\top M\,PE_\Delta(\Delta t)=\underbrace{v_t^\top M\,PE_\Delta(\Delta t)}_{\text{该目标自己的部分}}+\underbrace{q_c^\top M\,PE_\Delta(\Delta t)}_{\text{该类目标的衰减曲线}}
```

$M=W_QW_K^\top$。第二项对每个 $c$ 是一条关于 $\Delta t$ 的曲线，由少量参数控制，因此样本不多的类别也能学好。

[▶ 动图：每类目标自己的衰减曲线](../../demos/ub-decouple.html)

1. 两类目标半衰期为 2 天和 25 天。共用一条曲线时，额外误差是 2.438 和 2.686；各学一条后降到 0.005 和 0.007。
2. 把目标一的半衰期调到 20 天，共用的误差只剩 0.023 和 0.035。时效接近时，解耦可有可无。
3. 每类只有 20 个样本时，各学一条的误差升到 0.155 和 0.242，仍好于共用，但优势缩小。

### 4. 系统里的其他部分

这篇论文是完整的工业方案，时间编码只是一环：

- **检索**：先按类目逐级放宽查找相关行为，再用独立的嵌入表做软检索，避免注意力和表示两种用途抢同一张表。
- **排序**：多个 TIN 各用一部分附加信息计算注意力，再堆 4 层。
- **召回**：SASRec 为约 50 个广告类别各设一个输出头。

**检索：从很长的历史里挑出 K 条**。论文把条件从严到宽依次放宽：同三级类目，不够再放宽到二级、一级，再不够看行为类型或场景，最后用最近的行为补齐。

[▶ 动图：逐级放宽的检索](../../demos/ub-hier-search.html)

1. 150 条历史，同三级类目只有 8 条，要取 20 条。逐级放宽取到 8 条同三级、12 条同二级，按假设的相关程度计分，平均价值 0.76。
2. 换成“只找同一级类目”，同类虽多，但混进了许多只是大类相同的行为，平均价值 0.55。
3. 只取最近 20 条，平均价值 0.25。取回的好行为里，有 16 条早于最近 20 条。
4. $K$ 减到 5，价值为 1.00；加到 40，降到 0.62。 $K$ 不是越大越好。

**为什么注意力和表示要用两张表**。同一个嵌入要同时回答“和谁相似”与“它意味着什么”。前者希望同类聚成一团，后者希望保留差异，两边的梯度方向常常冲突。DARE 的做法是给注意力单独一张较小的嵌入表。

**分层抽样**。训练样本里大多数请求来自时间跨度很短的历史。按历史跨度分层、提高长跨度样本的比例，模型才有机会学到几个月前的行为该给多少权重。

## 手算例子：位置编码看不到的差别

| 用户 | 最近三次活跃 | 位置编号 | 距今天数 |
| --- | --- | --- | --- |
| 甲 | 昨天、前天、大前天 | 1, 2, 3 | 1, 2, 3 |
| 乙 | 30、60、90 天前 | 1, 2, 3 | 30, 60, 90 |

若只看内容和位置，两人完全一样。若按 $e^{-\Delta t/7}$ 衰减，权重之和分别为 $0.867+0.751+0.651=2.27$ 和 $0.014+0.0002+\dots\approx0.014$，差别极大。

## 从零实现

```python
import math, torch, torch.nn as nn, torch.nn.functional as F

for name, d in (("甲", (1, 2, 3)), ("乙", (30, 60, 90))): print(name, round(sum(math.exp(-x/7) for x in d), 3))

class TIN(nn.Module):
    def __init__(self, C=6, d=32, L=16, use_dt=True, decouple=True):
        super().__init__(); self.d, self.ud, self.dc = d, use_dt, decouple
        self.e, self.v, self.pos, self.dt = nn.Embedding(8, d), nn.Embedding(C, d), nn.Embedding(L, d), nn.Embedding(12, d)
        self.off = nn.Embedding(C, d); self.Q, self.K, self.U, self.V = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.o = nn.Linear(d, 1)
    def forward(self, seq, dt, tgt):                    # dt: 每个行为距今多久
        n = seq.shape[1]; x = self.e(seq) + self.pos(torch.arange(n))
        if self.ud: x = x + self.dt(torch.log2(dt + 1).long().clamp_max(11))      # 对数分桶
        v = self.v(tgt)
        if self.dc: v = v + self.off(tgt)               # 每类目标自己的时间偏移（论文按类别共享给该类下的所有目标）
        a = ((self.K(x) @ self.Q(v)[..., None])[..., 0]/self.d**.5).softmax(1)
        return self.o((a[..., None]*self.U(v)[:, None]*self.V(x)).sum(1))[:, 0]

def data(b, n=16):
    """目标 0-2 只看 3 天内的同类行为，目标 3-5 看 30 天内的。"""
    seq = torch.randint(0, 3, (b, n)); gap = torch.exp(torch.randn(b, n) + torch.randn(b, 1))*1.0
    dt = gap.flip(1).cumsum(1).flip(1); tgt = torch.randint(0, 6, (b,))
    near = dt < torch.where(tgt < 3, 3., 30.)[:, None]
    return seq, dt, tgt, ((seq == (tgt % 3)[:, None]) & near).any(1).float()

def run(**k):
    torch.manual_seed(0); m = TIN(**k); opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(800):
        s, d, t, y = data(256); l = F.binary_cross_entropy_with_logits(m(s, d, t), y); opt.zero_grad(); l.backward(); opt.step()
    s, d, t, y = data(10000); return round(((m(s, d, t) > 0) == y).float().mean().item(), 3)
print("只有位置", run(use_dt=False), "  位置 + 时间间隔", run())
```

## 关键参数实验

每位用户 40 个行为，间隔长短因人而异。标签取决于与候选同类的行为，权重主要随**过去了多久**衰减，也略受**隔了几次**影响。

```python
import torch, torch.nn as nn, torch.nn.functional as F
def data(n, L=40, C=12):                                     # 标签 = 同类行为的加权和；权重随“隔了多久”和“隔了几次”一起衰减
    gap = torch.exp(torch.randn(n, L)*1.2 + torch.randn(n, 1)*1.0); t = gap.flip(1).cumsum(1).flip(1); pos = torch.arange(L, 0, -1).float()[None].expand(n, L); it, c = torch.randint(0, C, (n, L)), torch.randint(0, C, (n,)); it = torch.where(torch.rand(n, L) < .25, c[:, None], it)
    w = torch.exp(-t/25)*(pos + 1)**-.3; s = ((it == c[:, None])*w).sum(1); y = (torch.rand(n) < torch.sigmoid(2.2*(s - .9) + .6*(c % 3 - 1).float())).float(); return it, pos.long(), t, c, y
class TIN(nn.Module):
    def __init__(s, pos=True, itv=True, quad=True, split=False, d=16, C=12):
        super().__init__(); s.p, s.i, s.quad = pos, itv, quad; s.ea, s.er = nn.Embedding(C, d), nn.Embedding(C, d) if split else None; s.pe, s.ie = nn.Embedding(41, d), nn.Embedding(16, d); nn.init.normal_(s.pe.weight, 0, .1); nn.init.normal_(s.ie.weight, 0, .1); s.out = nn.Sequential(nn.Linear(2*d, 64), nn.GELU(), nn.Linear(64, 1))
    def forward(s, it, pos, t, c):
        b = (torch.log2(t + 1)*2).long().clamp(0, 15); q, e = s.ea(c), s.ea(it); k = e + s.p*s.pe(pos) + s.i*s.ie(b); q0 = q + s.p*s.pe.weight[0] + s.i*s.ie.weight[0]; a = (k*q0[:, None]).sum(-1)/4
        r = s.er or s.ea; v, u = r(it) + s.p*s.pe(pos) + s.i*s.ie(b), r(c); v = v*u[:, None] if s.quad else v                    # quad：取出的向量再与候选逐元素相乘
        return s.out(torch.cat([(a.sigmoid()[..., None]*v).sum(1)/4, u], 1))[:, 0]
def auc(p, y): r = p.argsort().argsort().float() + 1; n1 = y.sum(); return ((r[y > 0].sum() - n1*(n1 + 1)/2)/(n1*(len(y) - n1))).item()
def run(seed, steps=1200, **o):
    torch.manual_seed(seed); m = TIN(**o); opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(steps): *x, y = data(512); l = F.binary_cross_entropy_with_logits(m(*x), y); opt.zero_grad(); l.backward(); opt.step()
    torch.manual_seed(77); *x, y = data(20000)
    with torch.no_grad(): return auc(m(*x), y)
for name, o in {"位置与间隔都用": {}, "只用位置": dict(itv=False), "只用间隔": dict(pos=False)}.items(): print(name, round(run(0, steps=600, **o), 3))
```

训练 1200 步，3 个随机种子平均的 AUC：

| 设置 | AUC |
| --- | --- |
| **位置与间隔都用** | 0.9009 |
| 只用间隔 | 0.8884 |
| 只用位置 | 0.6382 |
| 都不用 | 0.6292 |
| 都用，取出时不与候选相乘 | 0.9020 |
| 都用，注意力与表示用两张表 | **0.9050** |

怎么读：

- **只用位置，几乎等于什么都不用**。规律由真实时间决定时，“倒数第几个”帮不上忙，因为有人一天几次，有人一月一次。
- **两者并用最好**，位置补充了间隔里没有的信息，与 TIN 的设计一致。
- **取出时再乘一次候选，在这里没有好处**。论文认为这一步很重要；这里的标签只需要“同类行为有多少”，注意力权重已经包含了候选的信息。候选本身会改变行为含义的场景才需要它。
- 两张表略好，方向与论文一致，差别不大。

## 实验结论

论文区分两种做法，公开数据上相对 TIN 的变化：

| 版本 | Alipay AUC | Taobao AUC |
| --- | --- | --- |
| +dPE（按类别解耦） | +0.48% | +0.23% |
| +TdPE（在目标侧解耦） | +0.41% | +0.16% |

- 学到的时间间隔嵌入有清晰的衰减，位置嵌入的规律弱得多。这是论文支持“时间间隔优先”的主要证据。
- 朋友圈广告的转化率模型上线后，GMV +0.79%。
- 作为旁证，[GTS-LUM](gts-lum.md) 去掉时间戳处理后 R@5 从 4.94 降到 2.02。

### 系统各部分的贡献

论文分别报告了每个部件的线上收益（GMV），可以用来判断先做哪一个：

| 部件 | 场景 | GMV |
| --- | --- | --- |
| TIN 本身 | 朋友圈 | +1.96% |
| 逐级放宽的硬检索 | – | +1.73% |
| 分层抽样 | 视频号 / 朋友圈 | +1.5% / +0.8% |
| 软检索，独立嵌入表 | – | +1.47% |
| 堆叠到 4 层 | – | +1.01% |
| 召回按类别解耦 | – | +0.70% |

- **补时间和补检索的收益，都高于继续加深**。各项来自不同场景和不同时期的实验，只能看大致量级，不能相加。
- 堆叠层数在公开数据和线上结论不同。Amazon 上，1、2、3 层的 AUC 为 0.8736、0.8767、0.8778，4 层开始过拟合；线上数据多，4 层仍有收益。
- 注意力和取出两处都引入附加信息时，拼接（+1.10% / +0.50%）明显好于相加（+0.37% / +0.23%）。
- 长历史缓存与算子优化让训练时间减少 54.7%，推理时间减少 62.5%。

## 在周期面板中的对应做法

周面板每一步间隔固定，但用户会整周缺席。如果把缺席周删掉、把剩余行为紧挨着排列，时间信息就丢了。应保留物理时间轴，或显式输入“距上次在场几周”。两种做法等价于这里的时间间隔编码。

## 注意

论文报告的线上 +0.79% 是转化率模型带来的 GMV 提升，不是转化率指标本身的提升。

## 在谱系中的位置

与 [Huawei GTS-LUM](gts-lum.md) 的时间片结论一致；连续时间的另一种用法见 [DeepHit](../60-optimization-transfer/deephit.md)。

## 自测

1. 行为非常均匀，例如每天恰好一次时，两种编码还有区别吗？
2. 训练时把 $\Delta t$ 定义为“距序列最后一个行为多久”，线上却用“距请求时刻多久”，会怎样？
3. 桶的边界为什么适合按对数取？

<details>
<summary>参考答案</summary>

1. 基本没有。间隔与位置成正比，两者携带的信息相同。只有间隔不均匀时时间编码才有额外价值。
2. 训练中最近一次的间隔永远是 0，模型从未见过长时间沉默；线上沉默用户会出现未见过的取值。两边都应相对同一个参照点，即预测时刻。
3. 相同的相对变化有相近的影响：1 天到 2 天，与 30 天到 60 天，信息量相当。对数桶让近期分得细，远期合并，每桶样本也更均衡。

</details>

## 参考资料

- 论文：[arXiv:2510.21714](https://arxiv.org/html/2510.21714)
- TIN 原论文：[arXiv:2308.08487](https://arxiv.org/abs/2308.08487)
- 时间间隔自注意力 TiSASRec：[论文与代码](https://github.com/JiachengLi1995/TiSASRec)

---

上一篇：[LAIN](lain.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[OneRec 与 PinRec](generative-rec.md)
