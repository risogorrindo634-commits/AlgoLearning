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

### 2. 复杂度差在哪里

| | 行间注意力的对象 | 代价 |
| --- | --- | --- |
| TabPFN v2 | 每一列都做一次 $n\times n$ | $n^2m$ |
| TabICL | 只有一条行向量序列 | $n^2$ |

$m=100$ 列时，最贵的部分差 100 倍。

### 3. 超过 10 类怎么办

预训练只见过最多 10 类。分类数更多时建一棵类别树，每个节点最多 10 个分支，概率沿路径相乘。所有节点共用同一份行向量，不必重复前两个阶段。

### 4. TabICLv2 的改进

- **尽早加入标签**：第一阶段就让训练单元格带上标签信息，避免压缩时丢掉与目标有关的内容。
- **QASSMax**：训练行很多时，Softmax 权重被摊薄，关键的几行得不到关注。它让每个查询按 $\log n$ 自适应放大分数。
- **支持回归**：直接预测 999 个分位数。
- **用 Muon 优化器预训练**。模型约 2800 万参数，论文称不调参就超过 RealTabPFN-2.5，并能在 50 GB 显存内处理百万行。

[▶ 动图：行数增加时的注意力摊薄与计算量](../../demos/tab-icl-scale.html)

1. 关键行得分为 5，行数从 100 增加到 30 万，普通 Softmax 的权重从 60% 降到 0.049%，按 $\log n$ 放大后反而有 74.7%。
2. 关键行得分降到 2，放大也不能完全抵消，只剩 0.1%。原因见下面的推导。
3. 100 列时，30 万行的单元格级配对数是 9 万亿，先压成行后是 900 亿。

**放大为什么有效，何时无效**。关键行得分 $s$，放大系数 $c=\log n/\log n_0$，则关键行的未归一化权重是

```math
e^{sc}=n^{\,s/\log n_0}
```

其余行合计约为 $n$。当 $s>\log n_0$ 时，关键行随 $n$ 增长得更快，权重不会被摊薄； $s<\log n_0$ 时仍会趋于 0。取 $n_0=100$，分界线是 $\log100\approx4.6$，与动图中得分 5 和 2 的差别一致。这是简化版的分析，QASSMax 的放大系数由模型按查询学习得到。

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

## 实验结论

- 比 TabPFN v2 最多快 10 倍，50 万行、500 列约需 20 GB 显存。
- [TabArena](https://arxiv.org/pdf/2506.16791) 只评测了它的默认配置，因为原论文没有给出调参方案；基准中它的适用上限是 10 万行、500 列。
- 技术迭代很快。TabPFN-3 已改用类似的两段式结构，可见“先压行、再比较”成为了共识。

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
