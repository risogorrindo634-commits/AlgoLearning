# TabICL：先压成行，再看上下文

> **一句话**：把每行先压成一个固定长度的向量，再在行与行之间做上下文学习，规模因此能上到 50 万行。

- 家族：表格学习
- 时间：ICML 2025
- 原文：[arXiv:2502.05564](https://arxiv.org/html/2502.05564)

## 要解决什么问题

TabPFN v2 在单元格级别做双轴注意力，表一大就吃不消。

## 图解

```mermaid
flowchart TB
    T["表格"] --> C["按列嵌入<br/>Set Transformer<br/>感知该列分布"]
    C --> R["行内交互<br/>4 个 CLS 汇总各列"]
    R --> E["每行一个 512 维向量"]
    LB["训练行标签"] --> A
    E --> A["跨行上下文注意力<br/>测试行只看训练行"]
    A --> Y["类别概率"]
    A -.-> H["超过 10 类时<br/>分层分类"]
```

## 三个阶段与两处瓶颈

### 1. 三个阶段

设 $n$ 行、 $m$ 列。

**阶段一：按列嵌入。** 每列看成 $n$ 个数的集合，用 Set Transformer 提炼出这一列的分布特征，再据此为每个单元格生成 128 维向量。数字 50 在“年龄”列与在“消费额”列的含义不同，靠的就是这一步，不需要列名。为避免 $n^2$，它用少量诱导点做中转，复杂度对 $n$ 是线性的。

**阶段二：行内交互。** 每行前面加 4 个 `[CLS]`，与 $m$ 个单元格一起过 3 层 Transformer，取出 4 个 `[CLS]` 拼成 512 维的行向量。这里用 RoPE 区分列，因此结果与列顺序有关，预测时对几种列排列取平均来弥补。

**阶段三：跨行上下文学习。** 训练行的向量加上标签嵌入，12 层 Transformer 处理所有行，测试行只看训练行。

[▶ 动图：TabICL 的三个阶段](../../demos/tab-icl-stages.html)

1. 前三步逐列处理。测试行的消费额 900 与登录次数 21 量纲不同，经过列分布的对照后，变成可比较的 −0.23 与 0.05。
2. 行内交互后，每行只剩一个向量。
3. 测试行对 4 个训练行的注意力为 12%、11%、26%、51%，加权得到正类概率 62%。
4. 拖动测试行的年龄到 70，概率升到 92%，降到 20 则为 6%。改变输入就会改变注意力，权重始终没有更新。

动图用标准分和距离代替了学到的部分，因此只说明骨架。真实模型的列嵌入能表达比均值和标准差丰富得多的分布信息。

**诱导点怎样省下 $n^2$**。直接让一列里的 $n$ 个单元格互相看，要算 $n^2$ 对。TabICL 准备 $k=128$ 个可学习的向量，分两步完成：

```math
M=\mathrm{Attn}(\underbrace{I}_{k},\;\underbrace{X_{\text{train}}}_{n}),\qquad X'=\mathrm{Attn}(\underbrace{X}_{n},\;\underbrace{M}_{k})
```

第一步，128 个诱导点各自从这一列收集信息，可以理解为“最小值大约是多少”“中间密不密”这类问题的答案。第二步，每个单元格对照这份摘要，确定自己的位置。代价从 $n^2$ 降到 $2nk$。 $n=10$ 万时，是 100 亿对变成 2560 万对。这样的块共有 3 个。

摘要只由训练行生成，测试行只读取它，因此测试数据不会影响彼此。

### 2. 复杂度差在哪里

| | 行间注意力的对象 | 代价 |
| --- | --- | --- |
| TabPFN v2 | 每一列都做一次 $n\times n$ | $n^2m$ |
| TabICL | 只有一条行向量序列 | $n^2$ |

$m=100$ 列时，最贵的部分差 100 倍。

### 3. 超过 10 类怎么办

预训练只见过最多 10 类。分类数更多时建一棵类别树，每个节点最多 10 个分支，概率沿路径相乘。所有节点共用同一份行向量，不必重复前两个阶段。

**数据量与类别数的课程**。预训练分三段：先在 1024 行的小表上训练 10 万步，再用 1 千到 4 万行的表训练 2 千步，最后只更新第三阶段的参数，在 4 万到 6 万行的表上训练 50 步。直接从大表开始会非常慢，先学会“怎样参考其他行”，再学“行很多时怎样参考”，便宜得多。

### 4. TabICLv2 的改进

- **尽早加入标签**：第一阶段就让训练单元格带上标签信息，避免压缩时丢掉与目标有关的内容。
- **QASSMax**：训练行很多时，Softmax 权重被摊薄，关键的几行得不到关注。它让每个查询按 $\log n$ 自适应放大分数。
- **支持回归**：直接预测 999 个分位数。
- **三列一组、三种规模的预训练**，见第 5 节。优化器从 AdamW 换成 Muon。模型约 2800 万参数，论文称不调参就超过 RealTabPFN-2.5，并能在 50 GB 显存内处理百万行。

[▶ 动图：行数增加时的注意力摊薄与计算量](../../demos/tab-icl-scale.html)

1. 关键行得分为 5，行数从 100 增加到 30 万，普通 Softmax 的权重从 60% 降到 0.049%，按 $\log n$ 放大后反而有 74.7%。
2. 关键行得分降到 2，放大也不能完全抵消，只剩 0.1%。原因见下面的推导。
3. 100 列时，30 万行的单元格级配对数是 9 万亿，先压成行后是 900 亿。

**放大为什么有效，何时无效**。关键行得分 $s$，放大系数 $c=\log n/\log n_0$，则关键行的未归一化权重是

```math
e^{sc}=n^{\,s/\log n_0}
```

其余行合计约为 $n$。当 $s>\log n_0$ 时，关键行随 $n$ 增长得更快，权重不会被摊薄； $s<\log n_0$ 时仍会趋于 0。取 $n_0=100$，分界线是 $\log100\approx4.6$，与动图中得分 5 和 2 的差别一致。这是简化版的分析，QASSMax 的放大系数由模型按查询学习得到。

QASSMax 的完整形式是对查询向量逐维缩放：

```math
\tilde q=q\odot\mathrm{MLP}_1(\log n)\odot\big(1+\tanh(\mathrm{MLP}_2(q))\big)
```

第一个 MLP 只看行数，决定整体放大多少；第二个只看查询自己，在 0 到 2 倍之间微调。官方代码把第二个 MLP 的最后一层初始化为 0，所以训练开始时没有查询级的差别，之后才慢慢学出来。

### 5. 三列一组

v2 把每个 Token 从一列改成三列，第 $j$ 组取 $(j,\,j+1,\,j+3)\bmod m$。列数不变，Token 数不变，但每一列会出现在 3 个组里，阶段一就能看到一部分列与列的组合。

为什么偏移量是 $0,1,3$？三个数两两相减得到 $1,2,3$（以及它们的相反数），互不相同，所以任意两列最多同组一次。若用 $0,1,2$，差值 1 会出现两次，相邻的列就会重复同组。

[▶ 动图：重复分组怎样覆盖列对](../../demos/tab-icl-group.html)

1. 7 列时，7 个组恰好让全部 21 对列各相遇一次。
2. 换成相邻三列，只覆盖 14 对，另有 7 对重复。
3. 不重叠分组的 Token 最少（3 个），但只覆盖 6 对，而且同伴由列的排列顺序决定。
4. 13 列时覆盖率降到 50%，仍然没有重复。剩下的组合由阶段二的行内交互负责。

官方代码用的偏移量写成 $1,2,4$，整体平移一位后就是 $0,1,3$，两者等价。[TabPFN-3](tabpfn.md) 也采用了三列一组。

### 6. 回归：直接预测 999 个分位数

对分位水平 $\alpha$，弹球损失是

```math
\ell_\alpha(y,q)=\begin{cases}\alpha\,(y-q) & y\ge q\\(1-\alpha)(q-y) & y<q\end{cases}
```

对 $q$ 求期望损失的导数并令其为 0，得到 $\alpha\,P(y>q)=(1-\alpha)\,P(y<q)$，也就是 $P(y<q)=\alpha$，正好是分位数的定义。

[▶ 动图：弹球损失怎样找到分位数](../../demos/tab-pinball.html)

1. 每条线只关心自己两侧各有多少样本，推拉平衡时就停在对应的分位点。
2. 加入 4 个 300 的极端值，样本均值从 2.03 跳到 7.99，而五条线几乎不动。力度只看样本在哪一侧，不看有多远。
3. 目标换成“一半是 0”，5%、25%、50% 三条线都停在 0 附近，如实反映了零膨胀。
4. 需要单个数值时，把所有分位数取平均。只有 5 条线时它与均值仍有差距（2.15 对 2.03），线越密越接近。

论文的初步实验中，这种做法的均方根误差好于直接用均方误差训练，也好于 TabPFN v2 的分桶方式。

## 手算例子：Softmax 为什么会被摊薄

1 个关键行得分 5，其余 $n-1$ 行得分 0，关键行的权重是 $\dfrac{e^5}{e^5+n-1}$：

| $n$ | 权重 |
| --- | --- |
| 100 | 0.60 |
| 1,000 | 0.13 |
| 100,000 | 0.0015 |

分数没变，数据变多，关键信息就被淹没了。若把分数按 $\log n$ 的比例放大，权重就能大致保持稳定。

## 从零实现

```python
import math, torch, torch.nn as nn, torch.nn.functional as F

for n in (100, 1000, 100000):
    s = torch.zeros(n); s[0] = 5.
    print(n, round(s.softmax(0)[0].item(), 4), "放大后", round((s * math.log(n)/math.log(100)).softmax(0)[0].item(), 4))

class MiniTabICL(nn.Module):
    def __init__(self, d=48, cls=2, h=4):
        super().__init__()
        self.cell = nn.Linear(1, d); self.ind = nn.Parameter(torch.randn(1, 8, d)*.1)
        self.a1, self.a2 = (nn.MultiheadAttention(d, h, batch_first=True) for _ in range(2))
        self.cls = nn.Parameter(torch.randn(1, cls, d)*.1)
        enc = lambda w, L: nn.TransformerEncoder(nn.TransformerEncoderLayer(w, h, 2*w, 0., "gelu", batch_first=True, norm_first=True), L, enable_nested_tensor=False)
        self.row, self.icl = enc(d, 1), enc(d*cls, 2)
        self.lab, self.out, self.ncls = nn.Embedding(2, d*cls), nn.Linear(d*cls, 1), cls
    def forward(self, X, y, ntr):                               # X: B,n,m
        B, n, m = X.shape
        c = self.cell(X.transpose(1, 2).reshape(B*m, n, 1))     # 阶段一：每列一个集合
        tr = c[:, :ntr]; ind = self.ind.expand(B*m, -1, -1)
        summ = self.a1(ind, tr, tr, need_weights=False)[0]      # 诱导点只看训练行
        c = c + self.a2(c, summ, summ, need_weights=False)[0]
        r = c.view(B, m, n, -1).transpose(1, 2).reshape(B*n, m, -1)
        r = self.row(torch.cat([self.cls.expand(B*n, -1, -1), r], 1))[:, :self.ncls].reshape(B, n, -1)   # 阶段二
        r = torch.cat([r[:, :ntr] + self.lab(y[:, :ntr].long()), r[:, ntr:]], 1)
        block = torch.zeros(n, n, dtype=torch.bool); block[:, ntr:] = True; block.fill_diagonal_(False)
        return self.out(self.icl(r, mask=block))[:, ntr:, 0]    # 阶段三

def task(b, n=40, m=3):                                         # 每列尺度随机，迫使模型感知列分布
    Z = torch.randn(b, n, m); w = torch.randn(b, m, 1)
    return Z * (torch.rand(b, 1, m)*4 + .5) + torch.randn(b, 1, m)*2, ((Z @ w)[..., 0] > 0).float()

torch.manual_seed(0); net = MiniTabICL(); opt = torch.optim.Adam(net.parameters(), 1e-3)
for _ in range(400):
    X, y = task(32); l = F.binary_cross_entropy_with_logits(net(X, y, 30), y[:, 30:])
    opt.zero_grad(); l.backward(); opt.step()
X, y = task(300); net.eval()
with torch.no_grad():
    p = net(X, y, 30); X2 = X.clone(); X2[:, 31:] += 5
    print("新任务准确率", round(((p > 0) == y[:, 30:]).float().mean().item(), 3))
    print("测试行互不影响", torch.allclose(net(X2, y, 30)[:, 0], p[:, 0], atol=1e-4))
```

## 关键实验：行数变多后，注意力还找得到目标吗

论文用“大海捞针”任务检验注意力缩放：在 $n$ 行里只有一行与查询匹配，要读出它的标签。下面训练时最多 256 行，测试时逐步加到 1.6 万行。

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
class Attn(nn.Module):
    """一次注意力：在 n 行里找到与查询匹配的一行，读出它的标签。"""
    def __init__(s, mode, d=16, h=32):
        super().__init__(); s.q, s.k = nn.Linear(d, h, bias=False), nn.Linear(d, h, bias=False); s.mode, s.h = mode, h
        s.s = nn.Parameter(torch.tensor(1/math.log(64)))
        s.base, s.gate = (nn.Sequential(nn.Linear(a, 64), nn.GELU(), nn.Linear(64, 1)) for a in (1, h)); nn.init.zeros_(s.gate[-1].weight); nn.init.zeros_(s.gate[-1].bias)
        s.v = nn.Parameter(torch.tensor([1., 0.]))
    def forward(s, x, X, y):                                # x: B,d  X: B,n,d  y: B,n (±1)
        q, k, L = s.q(x), s.k(X), math.log(X.shape[1])
        if s.mode == "SSMax": q = q*s.s*L
        if s.mode == "QASSMax": q = q*s.base(torch.tensor([L]))*(1 + torch.tanh(s.gate(q)))
        w = (torch.einsum("bh,bnh->bn", q, k)/s.h**.5).softmax(1); return s.v[0]*(w*y).sum(1) + s.v[1], w[:, 0]
def batch(b, n, d=16):
    X = F.normalize(torch.randn(b, n, d), dim=-1)*4; y = torch.randint(0, 2, (b, n)).float()*2 - 1
    return X[:, 0] + .3*torch.randn(b, d), X, y              # 第 0 行是要找的
def run(mode, seed, steps=1500):
    torch.manual_seed(seed); m = Attn(mode); opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(steps):
        x, X, y = batch(64, int(math.exp(torch.empty(1).uniform_(math.log(16), math.log(256))))); p, _ = m(x, X, y)
        l = F.binary_cross_entropy_with_logits(p*4, (y[:, 0] + 1)/2); opt.zero_grad(); l.backward(); opt.step()
    out = []
    for n in (64, 256, 1024, 4096, 16384):
        with torch.no_grad(): r = [(lambda o, y: ((o[0]*y[:, 0] > 0).float().mean(), o[1].mean()))(m(x, X, y), y) for x, X, y in (batch(50, n) for _ in range(8))]
        out += [sum(a for a, _ in r)/8, sum(b for _, b in r)/8]
    return torch.tensor(out)
for m in ("Softmax", "SSMax", "QASSMax"):
    r = run(m, 0).tolist(); print(m, "准确率", [round(v, 3) for v in r[0::2]], "匹配行权重", [round(v, 3) for v in r[1::2]])
```

3 个种子平均（代码跑其中 1 个，约 15 秒）。上半部分是准确率，下半部分是匹配行得到的注意力权重：

| 行数 | 64 | 256 | 1024 | 4096 | 16384 |
| --- | --- | --- | --- | --- | --- |
| Softmax，准确率 | 1.000 | 1.000 | 1.000 | 0.999 | 0.979 |
| SSMax，准确率 | 1.000 | 1.000 | 1.000 | 1.000 | **1.000** |
| QASSMax，准确率 | 0.999 | 0.999 | 0.993 | 0.990 | 0.964 |
| Softmax，权重 | 0.977 | 0.912 | 0.730 | 0.417 | 0.160 |
| SSMax，权重 | 0.991 | 0.991 | 0.988 | 0.979 | **0.960** |
| QASSMax，权重 | 0.994 | 0.991 | 0.979 | 0.950 | 0.881 |

怎么读：

1. 普通 Softmax 的权重从 0.98 一路降到 0.16，摊薄确实发生了。两种缩放都把权重保持在 0.88 以上。
2. 准确率比权重迟钝。权重只剩 0.16 时，准确率仍有 0.979，因为其余行的标签正负相抵。真实数据里其余行不会这么干净，摊薄的后果会更严重。
3. **在这个小实验里 QASSMax 不如更简单的 SSMax**，与论文相反。论文报告 QASSMax 在 1.5 万行时仍是 100%，SSMax 明显变差。我们的模型只有一层一个头，查询结构单一，用不上“按查询调整”的能力，而它的 $\mathrm{MLP}(\log n)$ 还要外推到训练时没见过的行数；SSMax 直接乘 $\log n$，外推是写死在公式里的。能力更强的形式需要更多样的预训练数据，才能体现优势。

## 实验结论

- 比 TabPFN v2 最多快 10 倍，50 万行、500 列约需 20 GB 显存。
- [TabArena](https://arxiv.org/pdf/2506.16791) 只评测了它的默认配置，因为原论文没有给出调参方案；基准中它的适用上限是 10 万行、500 列。
- 技术迭代很快。TabPFN-3 已改用类似的两段式结构，可见“先压行、再比较”成为了共识。

### 速度、显存与预训练成本

| | TabICL | TabICLv2 |
| --- | --- | --- |
| 1 万行、100 列 | 约 20 秒，TabPFN v2 为 100 秒 | 未单独给出 |
| 对 TabPFN 的加速 | 小表约 1.5 倍，大表 3 到 10 倍 | 5 万行、100 列时，比 2.5 快约 10.6 倍（H100） |
| 大表 | 10 万行、500 列约 5 GB 显存 | 100 万行、500 列不到 50 GB 显存，约 450 秒 |
| 合成表数量 | 约 8300 万张 | 约 3500 万张 |
| 预训练成本 | 约 60 个 A100 天 | 约 24.5 个 H100 天 |

精度方面，TabICL 在 188 个不超过 10 类的数据集上与 TabPFN v2 没有显著差别，在超过 1 万行的数据集上胜出。这个结果说明“先压成行”几乎没有损失精度。TabICLv2 的消融实验在论文第 7 节，主要以图呈现，我没有读到具体数字，因此这里不列各项改动的贡献。

## 常用实现里的细节

以官方包 `tabicl` 2.2.1 为准：

- 接口与 scikit-learn 相同，`fit` 只保存数据和预处理参数。可选权重有三个：v1、v1.1 和默认的 v2。
- 默认 `n_estimators=8`，每次打乱列顺序和类别编号，并在“不处理”和“幂变换”两种归一化之间切换，再平均。论文评测 TALENT 时用的是 32 次。
- 列顺序用拉丁方打乱，保证每一列在各次集成中出现在不同位置，比独立随机更均匀。这是在弥补阶段二的 RoPE 对列顺序的依赖。
- 标准分绝对值超过 `outlier_threshold=4.0` 的值会被截断。
- `softmax_temperature=0.9`，与 TabPFN 相同。
- 超过 10 类时有两套机制并存：阶段一的标签用混合进制拆开，例如 25 类拆成两个 5 进制的数位，各跑一遍再平均；阶段三仍然用类别树。

v1 论文承认的局限是推理较慢、只支持分类，以及没有与集成后的基线比较。去掉 RoPE 时，balance-scale 数据集上不同的行会塌缩成相似的向量，这说明必须有某种方式让模型分清“这是哪一列”。

## 可借鉴的思路

对用户面板来说，可以把“群体上下文”做成轻量版：先用主干得到每个用户的向量，再让它参考同一时点的几十个群体原型。这样能让模型知道“这周所有人都下降了”，把个人变化与大盘变化分开。原型只能用预测时点之前的数据计算。

## 注意

公式里 n 是行数，m 是列数。初版只支持分类。先压缩再比较意味着跨行阶段看不到单元格细节。

## 在谱系中的位置

继承 [TabPFN](tabpfn.md) 的合成预训练范式。

## 自测

1. 为什么把标签加在行向量上，而不是当成普通的一列输入？
2. 先把行压缩成向量再比较，会丢掉什么能力？
3. 诱导点为什么只看训练行？

<details>
<summary>参考答案</summary>

1. 标签只有训练行有。放在行向量上，列编码阶段完全不接触标签，测试行也无需填占位值，结构更干净。
2. 跨行阶段看不到具体单元格，无法临时决定“只按某一列来匹配”。若压缩时没保留该列信息，后面就找不回来。v2 提前加入标签正是为了缓解这一点。
3. 列的统计量若包含测试行，一条测试样本的预测就会受同批其他样本影响，结果取决于批次组成，也不符合逐条预测的部署方式。

</details>

## 参考资料

- 论文：[arXiv:2502.05564](https://arxiv.org/html/2502.05564)
- TabICLv2：[arXiv:2602.11139](https://arxiv.org/html/2602.11139)
- 代码：[soda-inria/tabicl](https://github.com/soda-inria/tabicl)
- Set Transformer：[arXiv:1810.00825](https://arxiv.org/abs/1810.00825)

---

上一篇：[TabPFN](tabpfn.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[PinnerFormer](../30-user-behavior/pinnerformer.md)
