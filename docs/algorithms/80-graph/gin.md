# GIN 与 WL 测试：图网络到底能分辨什么

> **一句话**：消息传递网络分辨图的能力有一个上限，就是 1968 年的颜色细化算法。用求和加多层网络可以达到这个上限，用平均或最大值则达不到。

- 家族：图神经网络
- 时间：ICLR 2019（预印本 2018）
- 原文：[How Powerful are Graph Neural Networks?](https://arxiv.org/pdf/1810.00826)

## 要解决什么问题

图网络的论文很多，聚合函数有求和、平均、最大值、LSTM。以前靠实验比高低，换个数据集结论就变。GIN 换了一个问法：**存在两张不同的图，无论怎么训练，这个网络都给出相同的输出吗？** 如果存在，那是结构缺陷，不是训练问题。

## 推导

### 一把尺子：颜色细化

判断两张图是否同构很难。Weisfeiler 与 Lehman 在 1968 年提出一个简单的必要条件检验（WL 测试）：

1. 所有节点涂同一种颜色（有特征就按特征涂）。
2. 每一轮，把“自己的颜色 + 邻居颜色的清单”换成一个新颜色，清单不同则新颜色不同。
3. 如果两张图各颜色的数量不同，它们一定不同构。

[▶ 动图：颜色细化](../../demos/gin-wl.html)

1. 星形与链：第一轮就分开，因为星形中心有 3 个邻居。
2. 换成“六边形与两个三角形”：每个点都有两个同色邻居，颜色永远不变，**测试失败**。
3. 勾选“给一个点做标记”，六边形与两个三角形立刻能分开。打破对称性就能突破上限，这是后面补救方法的共同思路。

### 上限：图网络不会比它更强

第 $k$ 层图网络也是用“自己 + 邻居的集合”计算新表示。如果 WL 认为两个节点颜色相同，它们的输入就完全相同，网络的输出也必然相同。对层数做归纳，得到论文的引理 2：**图网络能分开的，WL 一定能分开。**

### 达到上限的条件：不能让不同的清单撞车

WL 的第 2 步要求“清单不同则新颜色不同”，也就是聚合函数对**多重集**（可以重复的集合）是单射。逐个检查：

| 邻居清单 | 求和 | 平均 | 最大值 |
| --- | --- | --- | --- |
| {1, 1} 与 {1, 1, 1} | 2 与 3，不同 | 1 与 1，**撞车** | 1 与 1，**撞车** |
| {1, 0.4} 与 {1, 1, 0.4, 0.4} | 1.4 与 2.8，不同 | 0.7 与 0.7，**撞车** | 1 与 1，**撞车** |
| {1, 0.4} 与 {1, 0.4, 0.4} | 1.4 与 1.8，不同 | 0.7 与 0.6，不同 | 1 与 1，**撞车** |

- 平均只保留**比例**，丢掉了数量。
- 最大值只保留**有没有**，丢掉了数量和比例。
- 求和也可能撞车，例如 {0.4, 0.4, 0.4, 0.4, 0.4} 与 {1, 1}。

所以光求和还不够。论文的引理 5 说：对个数有限的清单，总存在一个函数 $f$，使 $\sum f(x)$ 不撞车。直观的构造是把第 $i$ 种邻居编码成 $N^{-i}$，求和就像一个 $N$ 进制数，每一位记录一种邻居的个数。实际中不必手工设计，用一个 MLP 去学 $f$。

[▶ 动图：求和、平均、最大值各丢掉了什么](../../demos/gin-agg.html)

默认是左边 {2 蓝, 1 橙}、右边 {4 蓝, 2 橙}，只有求和能分开。试着把左边改成 0 蓝 5 橙、右边改成 2 蓝 0 橙：求和都是 2.00，也撞车了，这就是还需要 MLP 的原因。

### GIN 层

还要区分“自己”和“邻居”，给自己加一个系数 $1+\epsilon$：

```math
h_v^{(k)}=\mathrm{MLP}^{(k)}\Big((1+\epsilon^{(k)})\,h_v^{(k-1)}+\sum_{u\in N(v)}h_u^{(k-1)}\Big)
```

上一层 MLP 的末尾充当 $f$，这一层 MLP 的开头充当外层函数，所以一个 MLP 就够了。

整张图的表示把**每一层**的求和读出拼在一起：浅层记录局部结构，深层记录大范围结构。

```math
h_G=\mathrm{CONCAT}\Big(\sum_{v}h_v^{(k)}\ \Big|\ k=0,\dots,K\Big)
```

## 图解

```mermaid
flowchart TB
    Q{"两张图，WL 测试能分开吗"}
    Q -->|"不能"| N["所有消息传递网络都分不开<br/>要补充额外信息"]
    Q -->|"能"| M{"聚合是单射吗"}
    M -->|"求和 + MLP"| G["GIN：能分开"]
    M -->|"平均、最大值"| B["GCN、GraphSAGE：可能分不开"]
    N --> R["随机标记、环计数<br/>随机游走编码、子图、高阶网络"]
```

## 手算例子

星形（中心连 3 个点）与链（4 个点），所有特征为 1，取 $\epsilon=0$，MLP 换成恒等映射。

| | 每个节点的新值 | 图的读出 |
| --- | --- | --- |
| 星形，求和 | 中心 $1+3=4$，其余 $1+1=2$ | $4+2+2+2=10$ |
| 链，求和 | 两端 2，中间 3 | $2+3+3+2=10$ |

读出相同，恒等映射下**撞车了**。再加上平方这种简单的非线性： $16+4+4+4=28$，而 $4+9+9+4=26$，就分开了。这说明 MLP 不是装饰，而是单射的必要部分。

## 从零实现与实验

代码包括：WL 测试；三种聚合的 GIN；与 PyTorch Geometric 的对照；以及四个专门设计的任务。

```python
import torch, torch.nn as nn, torch.nn.functional as F, networkx as nx
from collections import Counter
from torch_geometric.nn import GINConv


def wl(A, rounds=3, color=None):  # 颜色细化：新颜色 = (自己的颜色, 邻居颜色的多重集)
    c = color or [0] * len(A)
    hist = []
    for _ in range(rounds):
        sig = [(c[i], tuple(sorted(c[j] for j in range(len(A)) if A[i][j]))) for i in range(len(A))]
        c = [hash(s) for s in sig]
        hist.append(Counter(c))
    return hist


mat = lambda G: nx.to_numpy_array(G).astype(int).tolist()
pairs = {
    "星形 与 链（4 个点）": (nx.star_graph(3), nx.path_graph(4)),
    "六边形 与 两个三角形": (nx.cycle_graph(6), nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3))),
    "十氢化萘 与 双环戊基": (
        nx.Graph([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (4, 6), (6, 7), (7, 8), (8, 9), (9, 5)]),
        nx.Graph([(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (5, 6), (6, 7), (7, 8), (8, 9), (9, 5), (4, 5)]),
    ),
}
for name, (a, b) in pairs.items():
    print(
        f"{name:<14} WL 能区分：{wl(mat(a)) != wl(mat(b))}   三角形个数：{sum(nx.triangles(a).values())//3} 与 {sum(nx.triangles(b).values())//3}"
    )


class GIN(nn.Module):  # A：批量邻接矩阵；agg 决定怎样汇总邻居
    def __init__(s, d, h, c, agg="sum", L=3):
        super().__init__()
        s.agg = agg
        s.eps = nn.Parameter(torch.zeros(L))
        s.m = nn.ModuleList(
            nn.Sequential(nn.Linear(d if l == 0 else h, h), nn.ReLU(), nn.Linear(h, h)) for l in range(L)
        )
        s.out = nn.Linear(h * L, c)

    def layer(s, l, x, A):
        if s.agg == "sum":
            m = A @ x
        elif s.agg == "mean":
            m = A @ x / A.sum(-1, keepdim=True).clamp(min=1)
        else:
            m = torch.where(A[..., None] > 0, x[:, None], -1e9).amax(2).clamp(min=-1e8)
        return s.m[l]((1 + s.eps[l]) * x + m)

    def forward(s, x, A):
        o = []
        for l in range(len(s.m)):
            x = s.layer(l, x, A)
            o.append(x.sum(1) if s.agg == "sum" else x.mean(1) if s.agg == "mean" else x.amax(1))
        return s.out(torch.cat(o, -1))  # 每一层的读出拼在一起


torch.manual_seed(0)
g = GIN(4, 8, 2)
A = (torch.rand(1, 30, 30) < 0.1).float().triu(1)
A = A + A.transpose(1, 2)
x = torch.randn(1, 30, 4)
pyg = GINConv(g.m[0], eps=0.0)  # 构造时会重置 MLP 的参数，所以先构造再比较
print("与 PyG 的最大差异", (g.layer(0, x, A)[0] - pyg(x[0], A[0].nonzero().T)).abs().max().item())


def graphs(task, N, seed):  # 每张图 12 个点，类别各半
    torch.manual_seed(seed)
    n = 12
    y = torch.arange(N) % 2
    x = torch.ones(N, n, 2)
    A = torch.zeros(N, n, n)
    for g in range(N):
        if task == "密度":
            G = nx.random_regular_graph(3 + int(y[g]), n, seed=seed * N + g)  # 每人 3 个还是 4 个邻居
        elif task == "比例":
            G = nx.random_regular_graph(3, n, seed=seed * N + g)
            k = 5 if y[g] else 7
            x[g] = F.one_hot((torch.randperm(n) < k).long(), 2).float()
        elif task == "有无":
            G = nx.random_regular_graph(3, n, seed=seed * N + g)
            x[g] = F.one_hot((torch.randperm(n) < int(y[g])).long(), 2).float()
        else:
            G = nx.cycle_graph(n) if y[g] else nx.disjoint_union(nx.cycle_graph(n // 2), nx.cycle_graph(n // 2))  # 环
        P = torch.randperm(n)
        B = torch.tensor(nx.to_numpy_array(G)).float()
        A[g] = B[P][:, P]
    return x, A, y


def run(task, agg, extra=None):
    (x, A, y), (u, B, v) = graphs(task, 200, 1), graphs(task, 200, 2)
    if extra:
        enc = lambda x, A: torch.cat(
            [x]
            + [
                torch.diagonal(torch.linalg.matrix_power(A / A.sum(-1, keepdim=True), k), dim1=1, dim2=2)[..., None]
                * 4
                for k in range(2, extra + 1)
            ],
            -1,
        )
        x, u = enc(x, A), enc(u, B)
    torch.manual_seed(0)
    net = GIN(x.shape[-1], 32, 2, agg)
    o = torch.optim.Adam(net.parameters(), 0.005)
    for _ in range(150):
        l = F.cross_entropy(net(x, A), y)
        o.zero_grad()
        l.backward()
        o.step()
    return (net(u, B).argmax(1) == v).float().mean().item() * 100


print("任务     求和    平均    最大值")
for t in ("密度", "比例", "有无", "环"):
    print(t, *[f"{run(t, a):6.1f}" for a in ("sum", "mean", "max")])
print(
    "环，补充随机游走返回概率（2 到 4 步 / 2 到 6 步）", round(run("环", "sum", 4), 1), round(run("环", "sum", 6), 1)
)
```

一次运行的结果。GIN 层与 PyTorch Geometric 的差异为 0。WL 测试对“六边形与两个三角形”以及一对著名的分子骨架“十氢化萘与双环戊基”都失败，后者两边都没有三角形，更难察觉。

| 任务（两类各半，随便猜 50%） | 求和 | 平均 | 最大值 |
| --- | --- | --- | --- |
| 密度：每人 3 个还是 4 个邻居 | **100** | 50 | 50 |
| 比例：某种节点占 5/12 还是 7/12 | 100 | 100 | 94.5 |
| 有无：图里有没有一个特殊节点 | 100 | 100 | 100 |
| 环：一个 12 环还是两个 6 环 | 50 | 50 | 50 |
| 环 + 随机游走返回概率（2 到 4 步） | 50 | – | – |
| 环 + 随机游走返回概率（2 到 6 步） | **100** | – | – |

与理论逐条吻合：平均看不到数量，任何聚合都看不到环。最后两行说明怎样补救。

[▶ 动图：补一点结构信息](../../demos/gin-walk.html)

从一个点出发随机走，计算第 $k$ 步恰好回到原点的概率。3 步能回来，说明在三角形里。把“小环的大小”调到 6，前 5 步两边完全相同，第 6 步才出现差别，所以上表里只算到 4 步没有用。

## 实验结论

论文在 9 个图分类数据集上用十折交叉验证，下面摘 5 个（准确率 %）：

| 方法 | RDT-B | RDT-M5K | COLLAB | MUTAG | NCI1 |
| --- | --- | --- | --- | --- | --- |
| WL 子树核 + SVM | 81.0 | 52.5 | 78.9 | 90.4 | **86.0** |
| **GIN，求和 + MLP** | **92.4** | **57.5** | **80.2** | 89.4 | 82.7 |
| 求和 + 单层 | 90.0 | 55.1 | 80.6 | 90.0 | 82.0 |
| 平均 + MLP | 50.0 | 20.0 | 79.2 | 83.5 | 80.9 |
| 平均 + 单层（GCN） | 50.0 | 20.0 | 79.0 | 85.6 | 80.2 |

- RDT 两列没有节点特征，平均聚合对所有节点输出同一个值，准确率恰好等于瞎猜，和上面的“密度”任务一样。
- 训练集上 GIN 几乎完全拟合，平均和最大值明显欠拟合。
- 学 $\epsilon$ 与固定为 0 差别不大，固定为 0 的测试成绩甚至略好。
- 数据集都很小，MUTAG 只有 188 张图，标准差高达 5 个点。NCI1 上传统的 WL 核仍然更好。

## 怎样超过 WL

| 思路 | 做法 | 代价 |
| --- | --- | --- |
| 补充结构特征 | 环的个数、随机游走返回概率、拉普拉斯特征向量 | 要预先计算，便宜，最常用 |
| 随机标记 | 给节点加随机数 | 输出有随机性，需要更多训练数据 |
| 子图方法 | 每次标记或删掉一个节点，各跑一遍再汇总 | 计算量乘以节点数 |
| 高阶网络 | 在节点对、三元组上做消息传递 | $O(n^2)$ 以上 |

## 注意

1. **能分辨不等于能预测**。表达力说的是“存在一组参数能分开”，不保证能学到，更不保证泛化。
2. **节点任务上常常不需要它**。用户有几十列特征时，每个人的颜色一开始就不同，WL 上限很少成为瓶颈。这时平均聚合往往更稳，因为不受度数影响。
3. **求和对度数敏感**。训练时邻居最多 50 个，上线遇到 5000 个，数值会远超训练范围。要加归一化，或对度数取对数作为单独特征。
4. **何时值得考虑**：没有节点特征，或标签与“数量”“环路”直接有关，例如分子性质、团伙结构识别。

## 在谱系中的位置

给 [GCN](gcn.md) 与 [GraphSAGE](graphsage.md) 的聚合方式做了理论排序。它留下的问题“怎样补上看不见的结构”，由[图 Transformer](graph-transformer.md) 的位置编码接着回答。

## 自测

1. 每个用户的邻居数差别很大，而且“联系人多少”本身就是重要信号，应该选哪种聚合？
2. 为什么六边形与两个三角形，叠再多层也分不开？
3. GIN 的准确率上限是 WL，为什么实验里在 RDT-B 上远远超过了 WL 子树核？

<details>
<summary>参考答案</summary>

1. 求和，或者平均再额外拼上邻居数。单用平均会丢掉数量。
2. 每个点看到的都是“自己 + 两个相同的邻居”，第一层输出全相同；下一层的输入因此又全相同。层数不会产生新的差别。
3. 上限说的是能不能区分两张图，不是分类准确率。WL 核把每种颜色当成互不相关的特征，稍有不同就算不同；GIN 学到的表示能让相似的结构彼此接近，因此泛化更好。

</details>

## 参考资料

- Xu 等，GIN：[arXiv:1810.00826](https://arxiv.org/pdf/1810.00826)
- PyTorch Geometric 文档：[GINConv](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.GINConv.html)

---

上一篇：[GAT 与 GATv2](gat.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[过平滑与过压缩](oversmoothing.md)
