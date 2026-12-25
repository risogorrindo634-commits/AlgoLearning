# 图 Transformer：Graphormer 与 GPS

> **一句话**：让所有节点两两做注意力，就不怕距离远；但这样会把图忘掉，所以要用位置编码把结构加回来。GPS 则让消息传递与全局注意力并排工作。

- 家族：图神经网络
- 时间：Graphormer 为 NeurIPS 2021；GPS 为 NeurIPS 2022
- 原文：[Do Transformers Really Perform Bad for Graph Representation?](https://arxiv.org/pdf/2106.05234) · [GPS](https://arxiv.org/pdf/2205.12454)

## 要解决什么问题

消息传递有两道天花板：远处的信息传不过来（[过压缩](oversmoothing.md)），以及[分辨不了某些结构](gin.md)。[Transformer](../00-foundations/transformer.md) 让任意两点直接交流，正好绕开第一道。

问题是 Transformer 眼里没有边。把节点当成一袋词元送进去，图就丢了。这一篇的主线就是：**怎样把图告诉注意力。**

[▶ 动图：信息怎样到达远处](../../demos/gt-reach.html)

1. 消息传递：目标在 10 步之外，每层多看一步，至少要 10 层，还要挤过唯一的桥。
2. 换成“全局注意力”：第一层就看得到目标，但所有同特征的节点权重都是 0.028，邻居和最远的点没有区别。
3. 换成“最短路偏置”：邻居权重 0.068，目标 0.005，结构回来了。惩罚拉到 1，几乎只看邻居，接近消息传递；拉到 0 又退回普通注意力。

## 把结构告诉注意力的三种方式

### 方式一：写进注意力分数（Graphormer）

```math
A_{ij}=\frac{(W_Qh_i)^\top(W_Kh_j)}{\sqrt d}+b_{\mathrm{SPD}(i,j)}+c_{ij}
```

- **空间编码** $b$：按 $i$ 到 $j$ 的最短路距离查表，每个距离一个可学习的数，每个头各一套。
- **边编码** $c_{ij}$：沿最短路把经过的边特征做加权平均。
- **中心性编码**：把入度、出度对应的可学习向量加到初始特征上，因为注意力看不到谁连得多。

论文证明，选取合适的参数，这种结构可以表示 GCN、GraphSAGE、GIN 的聚合。例如让 $b_1=0$、其他距离为 $-\infty$，注意力就只看邻居。最短路距离还能区分一些 WL 测试分不开的图：六边形里有距离为 3 的点对，两个三角形里没有。

**虚拟节点**：加一个与所有节点相连的点，用它的输出代表整张图，作用类似 BERT 的 [CLS]。

### 方式二：写进节点特征

给每个节点拼上描述其位置的向量：

- **拉普拉斯特征向量**：序列位置编码的正弦波，恰好就是一条链的拉普拉斯特征向量，所以这是它在图上的自然推广。麻烦在于特征向量乘 −1 仍是特征向量，训练时要随机翻转符号，或用对符号不敏感的网络。
- **随机游走返回概率**（RWSE）：第 $k$ 步回到自己的概率， $k=1,\dots,K$。没有符号问题，还能感知环。

[▶ 动图：给节点一个坐标](../../demos/gt-pe.html)

1. 选“两个圈子”，第 1 个特征向量在一个圈子为正、另一个为负，恰好指出每个点在哪边。
2. 选“一条链”，看到的就是越来越快的波。
3. 勾选“把符号翻过来”，颜色全反，但它同样合法。
4. 切到“随机游走返回概率”，在“一个环”上所有点完全相同。它说的是**结构像什么**，不是**在哪里**。

### 方式三：保留消息传递（GPS）

```math
X^{l+1}=\mathrm{MLP}\big(\underbrace{\mathrm{MPNN}^l(X^l,E^l,A)}_{\text{局部，用边特征}}+\underbrace{\mathrm{Attn}^l(X^l)}_{\text{全局，不看边}}\big)
```

两路并行再相加。局部那路负责图结构和边特征，全局那路就不必再关心图，可以直接换成任意**线性复杂度**的注意力，总成本从 $O(N^2)$ 降到 $O(N+E)$。GPS 更像一份配方：位置或结构编码、局部消息传递、全局注意力，三样各选一种。

## 图解

```mermaid
flowchart LR
    G["图"] --> PE["位置 / 结构编码"]
    X["节点特征"] --> S["相加或拼接"]
    PE --> S
    S --> L["消息传递<br/>只看邻居，用边特征"]
    S --> A["全局注意力<br/>看所有节点"]
    L --> P["相加，MLP"]
    A --> P
    P -->|"重复若干层"| S
    P --> O["输出"]
```

## 手算例子

一条链 1—2—3，特征全相同，所以点积部分全为 0。设偏置 $b_0=0,\ b_1=1,\ b_2=-1$。

- 节点 1 的分数： $(0,1,-1)$，指数 $(1,2.718,0.368)$，和 4.086，权重 $(0.245,0.665,0.090)$。
- 节点 2 的分数： $(1,0,1)$，指数 $(2.718,1,2.718)$，权重 $(0.422,0.155,0.422)$。

没有偏置时，三个权重都是 $\frac13$，三个节点的输出也完全相同，注意力分不出谁在中间。

## 从零实现与实验

环上每个点有一种颜色，每个点要报出**正对面**那个点的颜色。环有 24 个点时，目标在 12 步以外。

```python
import torch, torch.nn as nn, torch.nn.functional as F


def rings(B, n):  # 任务一：环上每个点有一种颜色，每个点要报出正对面那个点的颜色
    A = torch.roll(torch.eye(n), 1, 0)
    A = (A + A.T).expand(B, n, n).clone()
    c = torch.randint(4, (B, n))
    P = torch.stack([torch.randperm(n) for _ in range(B)])
    b = torch.arange(B)[:, None]
    y = torch.roll(c, n // 2, 1)
    return A[b[..., None], P[:, :, None], P[:, None]], c[b, P], y[b, P]


def spd(A, K):  # 最短路距离，超过 K 的记为 K+1
    n = A.shape[-1]
    D = torch.full_like(A, K + 1)
    R = torch.eye(n).expand_as(A).clone()
    D[R > 0] = 0
    for k in range(1, K + 1):
        R = ((R @ A + R) > 0).float()
        D = torch.where((R > 0) & (D > k), float(k), D)
    return D.long()


class Net(nn.Module):
    def __init__(s, kind, L=3, h=64, H=8, K=16):
        super().__init__()
        s.k, s.K, s.H, s.h = kind, K, H, h
        s.e = nn.Embedding(4, h)
        s.pe = nn.Linear(16, h)
        s.att = nn.ModuleList(nn.Linear(h, 3 * h) for _ in range(L))
        s.o = nn.ModuleList(nn.Linear(h, h) for _ in range(L))
        s.ff = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(h), nn.Linear(h, 2 * h), nn.GELU(), nn.Linear(2 * h, h)) for _ in range(L)
        )
        s.n = nn.ModuleList(nn.LayerNorm(h) for _ in range(L))
        s.g = nn.ModuleList(nn.Linear(h, h) for _ in range(L))
        s.bias = nn.Embedding(K + 2, H)
        nn.init.zeros_(s.bias.weight)
        s.out = nn.Linear(h, 4)

    def forward(s, A, c):
        x = s.e(c)
        B, n = c.shape
        deg = A.sum(-1, keepdim=True)
        M = A / deg
        if "随机游走" in s.k:
            W, r = M, []
            [(r.append(torch.diagonal(W, dim1=1, dim2=2)), W := W @ M) for _ in range(16)]
            x = x + s.pe(torch.stack(r, -1))
        b = s.bias(spd(A, s.K)).permute(0, 3, 1, 2) if "距离" in s.k else 0
        for l in range(len(s.att)):
            z = s.n[l](x)
            u = 0
            if "消息" in s.k:
                u = u + s.g[l](M @ z)
            if "注意力" in s.k:
                q, k, v = [t.view(B, n, s.H, -1).transpose(1, 2) for t in s.att[l](z).chunk(3, -1)]
                u = u + s.o[l](
                    ((q @ k.transpose(2, 3) / k.shape[-1] ** 0.5 + b).softmax(-1) @ v).transpose(1, 2).flatten(2)
                )
            x = x + u
            x = x + s.ff[l](x)
        return s.out(x)


def run(kind, n, L=3, steps=600, B=32):
    torch.manual_seed(0)
    m = Net(kind, L)
    o = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(steps):
        A, c, y = rings(B, n)
        l = F.cross_entropy(m(A, c).flatten(0, 1), y.flatten())
        o.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        o.step()
    A, c, y = rings(200, n)
    return (m(A, c).argmax(-1) == y).float().mean().item() * 100


if __name__ == "__main__":
    print("环上报出对面的颜色（随便猜 25%）      6 个点  12 个点  24 个点")
    for name, k, L in [
        ("消息传递 3 层", "消息", 3),
        ("消息传递 12 层", "消息", 12),
        ("注意力，不给位置", "注意力", 3),
        ("注意力 + 随机游走编码", "注意力 随机游走", 3),
        ("注意力 + 最短路偏置", "注意力 距离", 3),
        ("消息传递 + 注意力（GPS）", "消息 注意力", 3),
        ("GPS + 最短路偏置", "消息 注意力 距离", 3),
    ]:
        print(f"{name:<22}", *[f"{run(k, n, L):.0f}%" for n in (6, 12, 24)], sep="   ", flush=True)
```

准确率（随便猜 25%）：

| 模型 | 6 个点 | 12 个点 | 24 个点 |
| --- | --- | --- | --- |
| 消息传递，3 层 | 100% | 24% | 24% |
| 消息传递，12 层 | 100% | 100% | 24% |
| 注意力，不给位置 | 48% | 43% | 35% |
| 注意力 + 随机游走编码 | 49% | 42% | 35% |
| **注意力 + 最短路偏置** | **100%** | **100%** | **100%** |
| 消息传递 + 注意力（GPS） | 100% | 83% | 37% |
| GPS + 最短路偏置 | 100% | 100% | 100% |

- 3 层消息传递够不到 6 步以外；12 层在 24 个点上理论上够得到，却没有训练出来。
- 不给位置的注意力略高于 25%，因为它能统计全图的颜色，猜最多的那种。
- **随机游走编码在环上毫无帮助**：每个点的返回概率都一样。编码必须匹配任务，不能随便选一个。
- 最短路偏置让答案变成“看距离最大的那个点”，一层就能完成。

## 实验结论

**Graphormer** 在量子化学数据 PCQM4M 上的误差（越低越好）：

| 配置 | 验证误差 |
| --- | --- |
| GIN + 虚拟节点 | 0.1395 |
| **Graphormer（完整配置）** | **0.1234** |

消融实验（较小的模型）：

| 加入的结构信息 | 误差 |
| --- | --- |
| 都不加 | 0.2276 |
| 换成拉普拉斯位置编码 | 0.1483 |
| 空间编码 | 0.1427 |
| + 中心性编码 | 0.1396 |
| **+ 边编码** | **0.1304** |

不告诉它图的结构，误差接近两倍。最短路偏置贡献了绝大部分。

**GPS** 在 ZINC 上（误差）：完整 0.070；去掉消息传递变成 0.217；去掉位置编码是 0.113。在 PCQM4Mv2 上用 1940 万参数得到 0.0858，Graphormer 用 4830 万参数是 0.0864。

**一次重要的更正**。长程图基准 LRGB 最初显示 GPS 远胜消息传递。2023 年的[复查](https://arxiv.org/pdf/2309.00367)发现，多数差距来自没有认真调参：

| 模型 | Peptides-func（越高越好），原报告 | 调参后 | Peptides-struct（越低越好），原报告 | 调参后 |
| --- | --- | --- | --- | --- |
| GCN | 0.5930 | **0.6860** | 0.3496 | **0.2460** |
| GPS | 0.6535 | 0.6534 | 0.2500 | 0.2509 |

调好的 GCN 反而更好。所以不要因为论文里的“长程任务”就断定必须上图 Transformer。

## 图基础模型走到哪了

语言和表格都有了拿来即用的预训练模型，图还没有。困难在于每张图的特征含义、边的含义都不同，没有共同的“词表”。2025 年的[立场论文](https://arxiv.org/pdf/2502.14546v1)认为，目前还没有真正意义上的图基础模型，而且缺少能说明问题的基准。分子等单一领域内的预训练已经有用，跨领域的通用模型仍是开放问题。

## 注意

1. **先调好 [GCN](gcn.md)、[GraphSAGE](graphsage.md)**，加残差、归一化、dropout，再考虑图 Transformer。
2. **规模**。最短路距离要 $O(N^2)$ 存储，只适合几百个节点的小图。上亿节点的用户图要用邻居抽样加局部注意力。
3. **预处理要能增量更新**。拉普拉斯特征向量在加一条边后要重算，线上不方便。
4. **哪里最值得用**：分子、代码、电路这类小而结构丰富的图，且答案依赖远处。

## 在谱系中的位置

[GAT](gat.md) 只在邻居间做注意力，去掉这个限制就是本篇。结构编码回答了 [GIN](gin.md) 留下的表达力问题，全局注意力回答了[过压缩](oversmoothing.md)。

## 自测

1. 为什么 Transformer 处理句子时用简单的序号就够，处理图时却要专门设计编码？
2. 在什么图上，随机游走编码无法区分任何两个节点？
3. GPS 去掉全局注意力后是什么？去掉消息传递后是什么？

<details>
<summary>参考答案</summary>

1. 句子有唯一的顺序，图的节点没有。任意重新编号仍是同一张图，编码不能依赖编号，只能依赖连接关系。
2. 每个节点地位都相同的图，例如环、完全图、环面网格。
3. 前者是带位置编码的普通消息传递网络，后者是只靠位置编码了解图的 Transformer。

</details>

## 参考资料

- Ying 等，Graphormer：[arXiv:2106.05234](https://arxiv.org/pdf/2106.05234)
- Rampášek 等，GPS：[arXiv:2205.12454](https://arxiv.org/pdf/2205.12454)
- Tönshoff 等，长程图基准的重新评估：[arXiv:2309.00367](https://arxiv.org/pdf/2309.00367)

---

上一篇：[时间图网络](temporal-graph.md) ｜ [返回目录](../../../README.md)
