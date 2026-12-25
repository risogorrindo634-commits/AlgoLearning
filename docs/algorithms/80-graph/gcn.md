# GCN：让每个节点参考自己的邻居

> **一句话**：每个节点把邻居和自己的特征按度数打折后加起来，再过一层普通的神经网络。叠几层，就能参考几步以内的人。

- 家族：图神经网络
- 时间：ICLR 2017（预印本 2016）
- 原文：[Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/pdf/1609.02907)

这一篇也是整个家族的入口：先讲清“消息传递”这个共同框架，后面几篇都是改动其中一步。

## 要解决什么问题

表格模型把每个用户当作独立的一行。但用户之间有关系：互相转账、共用设备、买过同样的东西。只看自己的特征，新用户几乎没有信息；看看他的邻居，往往就清楚了。

在 GCN 之前有三类做法，各有缺口：

| 做法 | 怎样用图 | 缺口 |
| --- | --- | --- |
| 手工特征 | 统计邻居数、邻居的平均消费 | 要靠人想，两步以外很难写 |
| 标签传播 | 把已知标签沿边扩散 | 用不上节点自己的特征 |
| DeepWalk | 在图上随机游走，把走过的节点当句子学向量 | 特征和标签都没参与，来了新节点要重新训练 |

GCN 把特征、图结构和标签放进同一个网络，端到端训练。

## 推导

### 第一步：什么是图上的“平滑”

设邻接矩阵 $A$，度数矩阵 $D$，每个节点有一个值 $x_i$。衡量“相邻节点差多少”的自然写法是

```math
\sum_{(i,j)}\Big(\frac{x_i}{\sqrt{d_i}}-\frac{x_j}{\sqrt{d_j}}\Big)^2=x^\top Lx,\qquad L=I-D^{-1/2}AD^{-1/2}
```

求和对每条边计一次。 $L$ 叫归一化拉普拉斯矩阵，它的特征值在 0 到 2 之间，特征向量就是图上的“频率”：特征值小的变化缓慢，相邻节点取值接近；特征值大的剧烈起伏，相邻节点常常反号。

### 第二步：图上的卷积就是调节各个频率

把信号投影到特征向量上，每个频率乘一个系数，再变回来，就是滤波： $g(L)x=U\,g(\Lambda)\,U^\top x$。直接做有两个问题：求特征分解太贵；学到的系数换一张图就不能用。

解决办法是把 $g$ 写成多项式 $g(L)=\sum_{k=0}^K\theta_kL^k$。 $L^k$ 只涉及 $k$ 步以内的邻居，所以不需要特征分解，只做稀疏矩阵乘法。这就是 ChebNet。

### 第三步：只留一次项，再叠很多层

GCN 取 $K=1$，令两个系数相等，得到

```math
g\,x\approx\theta\,(I+D^{-1/2}AD^{-1/2})\,x
```

一层只看一步，想看得远就叠层，层间加非线性。这与“用多个 3×3 小卷积代替一个大卷积”是同一个思路。

### 第四步：重新归一化

上式的矩阵特征值在 0 到 2 之间，叠很多层数值会爆炸。GCN 改成先加自环、再归一化：

```math
\hat A=\tilde D^{-1/2}\tilde A\tilde D^{-1/2},\quad\tilde A=A+I,\qquad H^{(l+1)}=\sigma\big(\hat AH^{(l)}W^{(l)}\big)
```

$\hat A$ 的最大特征值恰好是 1，不会放大。加自环还压低了最高频的绝对值：两个相连的点取值相反时，没有自环的传播只会让它们互换正负，有自环才会让它们相互抵消。

[▶ 动图：传播就是低通滤波](../../demos/gcn-filter.html)

1. 播放默认设置，橙色的噪声点被蓝线逐渐抹平，误差从 0.62 降到约 0.3，之后又慢慢变大。
2. 看下方的频率响应：左端（缓慢变化）始终是 1，右端很快降到 0。
3. 取消“加自环”，右端变成 −1。第 1 次传播时最高频的噪声一点没少，只是翻了个面。

### 换一种归一化会怎样

写成单个节点的形式，GCN 就是

```math
h_v'=\sigma\Big(\sum_{u\in N(v)\cup\{v\}}\frac{1}{\sqrt{\tilde d_u\tilde d_v}}\,Wh_u\Big)
```

除以 $\sqrt{\tilde d_v}$ 是因为接收方邻居多，不打折就会数值过大。除以 $\sqrt{\tilde d_u}$ 是因为发送方若连着所有人，它的消息就没有多少针对性。后面实验里会看到，这两种归一化差别不大，真正不能少的是**归一化本身**和**自环**。

## 共同框架：消息传递

把上式拆开，几乎所有图网络都是这三步：

```math
m_{u\to v}=M(h_u,h_v,e_{uv}),\qquad a_v=\mathrm{AGG}\{m_{u\to v}:u\in N(v)\},\qquad h_v'=U(h_v,a_v)
```

| 模型 | 改了哪一步 |
| --- | --- |
| GCN | 消息按度数打折，求和 |
| [GraphSAGE](graphsage.md) | 只抽一部分邻居；自己和邻居用不同的权重 |
| [GAT](gat.md) | 折扣由注意力学出来 |
| [GIN](gin.md) | 求和，更新用多层网络，追求区分能力 |
| [R-GCN](hetero-graph.md) | 不同关系用不同的 $W$ |
| [LightGCN](lightgcn.md) | 去掉 $W$ 和 $\sigma$，只剩传播 |

## 图解

```mermaid
flowchart LR
    X["节点特征 X"] --> P1["传播 ÂX<br/>和邻居平均"]
    P1 --> W1["乘 W，过 ReLU"]
    W1 --> P2["再传播一次"]
    P2 --> W2["乘 W，过 softmax"]
    W2 --> Y["每个节点的类别"]
    Y --> L["只在有标签的节点上<br/>计算损失"]
    A["图 A"] --> N["加自环，按度数归一化"] --> P1 & P2
```

只有少数节点有标签，但传播时所有节点都参与，所以无标签的节点也影响了模型。这就是题目里“半监督”的含义。

## 看它在数据上怎样工作

[▶ 动图：消息怎样沿着边流动](../../demos/gcn-message.html)

1. 播放两层，看 4 号节点先收自己的 0，再收左边和右边的消息。
2. 把层数加到 4。左边三人一直是正值，右边三人一直是负值，但差距逐层缩小。
3. 换成 1 号节点，它的邻居少，每条消息的折扣也小。

## 手算例子

4 个节点，2 号是中心，连着 1、3、4。加自环后的度数是 $[2,4,2,2]$。初始特征 $x=[1,0,0,4]$。

- 1 号： $\frac12\times1+\frac{1}{\sqrt8}\times0=0.5$
- 2 号： $\frac{1}{\sqrt8}\times1+\frac14\times0+\frac{1}{\sqrt8}\times0+\frac{1}{\sqrt8}\times4=1.768$
- 3 号： $\frac{1}{\sqrt8}\times0+\frac12\times0=0$
- 4 号： $\frac12\times4=2$

再传一次得到 $[0.875,\,1.326,\,0.625,\,1.625]$。3 号原本什么都没有，第二次才收到 1 号和 4 号的信息，因为它们相距两步。

## 从零实现，并与 PyTorch Geometric 对照

```python
import torch
from torch_geometric.nn import GCNConv


def norm_adj(A):  # 对称归一化：先加自环，再两边除以度数的平方根
    A = A + torch.eye(len(A))
    d = A.sum(1)
    return A / (d[:, None] * d[None, :]).sqrt()


# 一、手算例子：1—2—3 一条链，外加 2—4
A = torch.zeros(4, 4)
for i, j in [(0, 1), (1, 2), (1, 3)]:
    A[i, j] = A[j, i] = 1
P = norm_adj(A)
x = torch.tensor([1.0, 0, 0, 4])
print("归一化邻接矩阵\n", P.numpy().round(3))
print("传一次", (P @ x).numpy().round(3))
print("传两次", (P @ P @ x).numpy().round(3))


# 二、同一层的两种写法：矩阵相乘，和“沿边发消息再求和”
class GCNLayer(torch.nn.Module):
    def __init__(s, a, b):
        super().__init__()
        s.W = torch.nn.Linear(a, b, bias=False)

    def forward(s, x, edge, n):  # edge：2×边数，第一行是发送方，第二行是接收方
        loop = torch.arange(n)
        src, dst = torch.cat([edge[0], loop]), torch.cat([edge[1], loop])
        deg = torch.zeros(n).index_add_(0, dst, torch.ones(len(dst)))
        msg = s.W(x)[src] / (deg[src] * deg[dst]).sqrt()[:, None]  # 每条边一条消息
        return torch.zeros(n, msg.shape[1]).index_add_(0, dst, msg)  # 按接收方求和


torch.manual_seed(0)
n = 200
A = (torch.rand(n, n) < 0.03).float().triu(1)
A = A + A.T
X = torch.randn(n, 16)
edge = A.nonzero().T
mine, pyg = GCNLayer(16, 8), GCNConv(16, 8, bias=False)
pyg.lin.weight.data = mine.W.weight.data.clone()
print("沿边求和 与 矩阵相乘 的最大差异", (mine(X, edge, n) - norm_adj(A) @ mine.W(X)).abs().max().item())
print("与 PyTorch Geometric 的最大差异 ", (mine(X, edge, n) - pyg(X, edge)).abs().max().item())
```

一次运行的结果：矩阵写法、沿边求和的写法和 PyTorch Geometric 三者的最大差异都是 $1.2\times10^{-7}$，即单精度的舍入误差。真实项目都用沿边求和的写法，因为 $A$ 几乎全是 0，存成稠密矩阵装不下。

## 关键参数实验

三个圈子，900 人，每人平均 8 条边，特征噪声很大，每个圈子只给 10 个标签。

```python
import torch, torch.nn as nn, torch.nn.functional as F


def data(
    seed, n=900, c=3, din=6.0, dout=2.0, sig=2.0, d=16
):  # 三个圈子：圈内平均 din 条边，圈外平均 dout 条，特征带噪声
    torch.manual_seed(seed)
    y = torch.arange(n) % c
    same = y[:, None] == y[None]
    A = (torch.rand(n, n) < torch.where(same, din * c / n, dout * c / (n * (c - 1)))).float().triu(1)
    A = A + A.T
    X = F.normalize(torch.randn(c, d), dim=1)[y] * 2 + sig * torch.randn(n, d)
    i = torch.randperm(n)
    tr = torch.cat([i[y[i] == k][:10] for k in range(c)])
    te = i[~torch.isin(i, tr)]
    return A, X, y, tr, te


def prop(A, kind):  # 各种传播矩阵
    I = torch.eye(len(A))
    d = A.sum(1).clamp(min=1)
    if kind == "不看图":
        return I
    if kind == "直接相加 A+I":
        return A + I
    if kind == "行归一化 D⁻¹(A+I)":
        B = A + I
        return B / B.sum(1, keepdim=True)
    if kind == "先归一化再加 I":
        return I + A / (d[:, None] * d[None]).sqrt()
    if kind == "不加自环":
        return A / (d[:, None] * d[None]).sqrt()
    B = A + I
    d = B.sum(1)
    return B / (d[:, None] * d[None]).sqrt()


def run(P, X, y, tr, te, L=2, h=16, drop=0.5, wd=5e-4, act=True, seed=0):
    torch.manual_seed(seed)
    W = nn.ModuleList(
        nn.Linear(a, b) for a, b in zip([X.shape[1]] + [h] * (L - 1), [h] * (L - 1) + [int(y.max()) + 1])
    )
    opt = torch.optim.Adam(W.parameters(), 0.01, weight_decay=wd)

    def f(tr_):
        z = X
        for l, w in enumerate(W):
            z = P @ w(F.dropout(z, drop, tr_))
            z = F.relu(z) if l < L - 1 and act else z
        return z

    for _ in range(200):
        loss = F.cross_entropy(f(True)[tr], y[tr])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (f(False).argmax(1)[te] == y[te]).float().mean().item()


def table(rows, S=5, **dk):
    D = [data(s, **dk) for s in range(S)]
    for name, kind, kw in rows:
        a = torch.tensor([run(prop(d[0], kind), *d[1:], seed=s, **kw) for s, d in enumerate(D)]) * 100
        print(f"{name:<22} {a.mean():.1f} ± {a.std():.1f}")


K = "对称归一化（GCN）"
print("— 传播矩阵")
table([(k, k, {}) for k in ["不看图", "直接相加 A+I", "行归一化 D⁻¹(A+I)", "先归一化再加 I", "不加自环", K]])
print("— 层数")
table([(f"{L} 层", K, dict(L=L)) for L in (1, 2, 3, 4, 6, 8)])
print("— 去掉激活函数")
table([("2 层，无 ReLU", K, dict(act=False))])
for a, b in [(8, 0), (7, 1), (6, 2), (5, 3), (4, 4), (2, 6), (0, 8)]:
    print(f"— 圈内 {a} 条、圈外 {b} 条")
    table([("GCN", K, {}), ("不看图", "不看图", {})], din=a, dout=b)
```

5 份随机数据的平均：

| 传播方式（2 层） | 准确率 |
| --- | --- |
| 不看图 | 50.9 ± 3.3 |
| 直接相加 $A+I$，不归一化 | 87.8 ± 2.6 |
| 不加自环 | 87.1 ± 2.6 |
| 先归一化再加 $I$（第三步的写法） | 78.1 ± 2.6 |
| 行归一化 $\tilde D^{-1}\tilde A$ | 89.9 ± 2.3 |
| **对称归一化（GCN）** | **89.7 ± 1.9** |

| 层数 | 1 | 2 | 3 | 4 | 6 | 8 |
| --- | --- | --- | --- | --- | --- | --- |
| 准确率 | 76.5 | 89.7 | 92.3 | 92.9 | 78.3 | 33.3 |

- **看图带来近 39 个点的提升**，因为每个人的特征都很吵，八个邻居一平均，噪声就小了。
- 第三步的写法明显更差，因为自己占了一半权重，噪声没有被充分平均。
- 去掉 ReLU 仍有 89.1，说明这个任务上起作用的主要是传播，而不是非线性。
- 到 8 层掉到随机水平。原因在[过平滑与过压缩](oversmoothing.md)里分析。

### 图什么时候反而有害

固定每人 8 条边，只改变其中多少连向同一个圈子：

| 圈内 / 圈外 | 8/0 | 7/1 | 6/2 | 5/3 | 4/4 | 2/6 | 0/8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GCN | 99.8 | 97.4 | 89.7 | 74.7 | 56.3 | **38.8** | 49.2 |
| 不看图 | 50.9 | 50.9 | 50.9 | 50.9 | 50.9 | 50.9 | 50.9 |

最差的不是“邻居全是别的圈子”，而是 2/6：这时圈内占四分之一，与随机连边的三分之一相差不多，邻居几乎不含信息，却把自己的特征冲淡了。全是圈外时，“邻居都不像我”本身又成了线索。

[▶ 动图：邻居像不像自己](../../demos/gcn-homophily.html)

1. 默认 6/2，传播几次后准确率从 58% 升到 95% 左右。
2. 把“圈内的边”拉到 2，传播 10 次后只剩 36%，比不看图的 58% 还差。
3. 特征噪声降到 0.5，不看图已有 99%，传播 10 次反而降到 87%。**自身特征足够好时，图可能帮倒忙。**

## 实验结论

论文在三个引文网络上每类只用 20 个标签，准确率如下：

| 方法 | Citeseer | Cora | Pubmed |
| --- | --- | --- | --- |
| 不看图的 MLP | 46.5 | 55.1 | 71.4 |
| 标签传播 | 45.3 | 68.0 | 63.0 |
| DeepWalk | 43.2 | 67.2 | 65.3 |
| ChebNet， $K=3$ | 69.8 | 79.5 | 74.4 |
| 第三步的写法（单参数） | 69.3 | 79.2 | 77.4 |
| **GCN** | **70.3** | **81.5** | **79.0** |

- 从第三步到第四步，三个数据集都提高 1 到 2.3 个点，这是“重新归一化”的直接证据。
- 附录的层数实验里，最好的是 2 到 3 层；超过 7 层而不加残差，训练就很困难。
- 默认配置很小：2 层、16 个隐藏单元、dropout 0.5、权重衰减 $5\times10^{-4}$。

**它现在还行吗**。2024 年的 [Classic GNNs are Strong Baselines](https://arxiv.org/pdf/2406.08993) 给 GCN 加上归一化、dropout、残差并认真调参，在 ogbn-arxiv 上得到 73.53，与当时最好的图 Transformer（73.46）相当；在 Cora 上是 85.10，对方是 84.50。残差的作用在异配图上尤其大：Roman-Empire 上去掉残差，从 91.27 掉到 74.84。

## 注意

1. **先跑不看图的基线**。用 MLP 或[提升树](../00-foundations/gbdt.md)，再把“邻居特征的平均”拼进去当新列。很多业务数据上，这已经拿走了大部分收益。
2. **图是你造出来的**。一篇 [2025 年的立场论文](https://arxiv.org/pdf/2502.14546v1)把标准数据集的图换成一张固定的人造图，9 个实验里有 5 个结果不降反升，说明那些图原本就没有提供有用信息。
3. **防止时间泄漏**。用 3 月的标签训练，图里就不能有 4 月才出现的边。
4. **原始 GCN 要把整张图放进显存**，不支持边特征和有向边。大图用[邻居采样](graphsage.md)，多种关系用[异质图网络](hetero-graph.md)。

## 在谱系中的位置

后续改动分成几支：换聚合权重的 [GAT](gat.md)，讨论区分能力的 [GIN](gin.md)，处理大图的 [GraphSAGE](graphsage.md)，以及去掉一切非线性的 [LightGCN](lightgcn.md)。把图看作“只允许和邻居做注意力”，它就与 [Transformer](../00-foundations/transformer.md) 接上了，见[图 Transformer](graph-transformer.md)。

## 自测

1. 为什么加自环要在归一化之前，而不是之后？
2. 2 层 GCN 里，一个节点最多能受到多远的节点影响？
3. 圈内边占四分之一时，GCN 为什么比不看图还差？

<details>
<summary>参考答案</summary>

1. 归一化之后再加 $I$，矩阵最大特征值是 2，多层会放大；自己的权重也固定为一半，邻居起的作用太小。先加再归一化，最大特征值是 1，自己与邻居地位相同。
2. 两步。第一层让每个节点带上一步邻居的信息，第二层再传一步。
3. 三个圈子随机连边时，圈内约占三分之一，邻居平均起来接近全体平均，不含圈子信息。而平均的过程把自己原有的特征稀释了，所以更差。

</details>

## 参考资料

- Kipf 与 Welling，GCN：[arXiv:1609.02907](https://arxiv.org/pdf/1609.02907)
- Luo 等，经典图网络是很强的基线：[arXiv:2406.08993](https://arxiv.org/pdf/2406.08993)
- Bechler-Speicher 等，图学习的基准问题：[arXiv:2502.14546](https://arxiv.org/pdf/2502.14546v1)
- PyTorch Geometric 文档：[GCNConv](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.GCNConv.html)

---

[返回目录](../../../README.md) ｜ 下一篇：[GraphSAGE](graphsage.md)
