# LightGCN：推荐里的图网络，减到只剩传播

> **一句话**：在“用户—物品”图上，把 GCN 的权重矩阵和激活函数全部删掉，只让向量沿边平均几次，再把各层取平均。更简单，反而更准。

- 家族：图神经网络
- 时间：SIGIR 2020
- 原文：[LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation](https://arxiv.org/pdf/2002.02126)

## 要解决什么问题

协同过滤只有一种数据：谁点过什么。矩阵分解给每个用户、每件物品学一个向量，内积就是分数。它的弱点是只用了**直接**的交互：一个用户只点过 4 件物品，他的向量就只由这 4 件决定。

把交互画成二部图，就能看到更多：和他点过同样物品的人，那些人又点过什么。2019 年的 NGCF 把标准图卷积搬过来，效果更好但也更重。LightGCN 问的是：图卷积里的每个部件，在推荐里真的有用吗？

## 推导

### 从 NGCF 开始删

NGCF 的一层有特征变换 $W$，有非线性 $\sigma$，还有用户与物品逐元素相乘的一项。LightGCN 的作者逐个删除，Recall@20 如下：

| 变体 | Gowalla | Amazon-Book |
| --- | --- | --- |
| NGCF 原版 | 0.1547 | 0.0330 |
| 去掉特征变换 | 0.1686 | 0.0368 |
| 去掉非线性 | 0.1536 | 0.0336 |
| **两者都去掉** | **0.1742** | **0.0399** |

原因在于输入。普通图网络的节点有丰富的特征，需要 $W$ 去提炼。协同过滤里节点只有一个编号，编号对应的向量**本身就是自由参数**，再乘一个 $W$ 没有增加任何表达能力，只让训练更难。论文观察到 NGCF 的**训练**误差更高，可见是优化问题，而不是过拟合。

### 剩下的模型

```math
e_u^{(k+1)}=\sum_{i\in N(u)}\frac{1}{\sqrt{|N(u)|}\sqrt{|N(i)|}}\,e_i^{(k)},\qquad e_i^{(k+1)}=\sum_{u\in N(i)}\frac{1}{\sqrt{|N(i)|}\sqrt{|N(u)|}}\,e_u^{(k)}
```

```math
e=\sum_{k=0}^{K}\alpha_ke^{(k)},\quad\alpha_k=\frac{1}{K+1},\qquad\hat y_{ui}=e_u^\top e_i
```

可训练的只有第 0 层的向量，参数量与矩阵分解完全相同。

[▶ 动图：影响怎样沿着图走](../../demos/lgcn-prop.html)

1. 从小周出发，1 步到他买过的物品，2 步到买过同样东西的人，3 步才第一次到达没买过的物品，得分最高的是相机。
2. 把层数改成 1 或 2，走不到任何新物品。
3. 换成小吴，他和别人没有共同物品，走多少步都没用。**图不能解决孤立用户。**

### 为什么没有自环

式子里没有 $\hat A=A+I$。论文证明，对各层加权求和已经包含了自环的作用：把带自环的传播展开，

```math
(A+I)^Ke^{(0)}=\sum_{k=0}^{K}\binom Kk A^ke^{(0)}
```

正好是各层的加权和。所以层间平均一举两得：既补上自环，又缓解[过平滑](oversmoothing.md)。取 $\alpha_k\propto\alpha(1-\alpha)^k$，它就是 APPNP。

### 归一化在调节热度

一件爆款有上万人点过，说明不了口味；一件冷门只有几个人点过，却很能说明问题。 $1/\sqrt{|N(i)|}$ 的作用就是给热门物品降权。

[▶ 动图：归一化控制爆款的分量](../../demos/lgcn-norm.html)

1. $\beta=0$ 不归一化，爆款占用户向量的 45%。
2. $\beta=0.5$，也就是 LightGCN，爆款占 14%，冷门占 38%。
3. $\beta=1$，爆款只剩 2%，而一件只有 8 人点过的物品占了 68%，噪声太大。

### 训练目标：BPR

```math
L=-\sum_{(u,i,j)}\log\sigma(\hat y_{ui}-\hat y_{uj})+\lambda\|E^{(0)}\|^2
```

$i$ 是点过的， $j$ 是随机抽的没点过的，只要求前者分数更高。它是成对的比较，与[对比学习](../00-foundations/ssl-paradigms.md)里“拉近正例、推开负例”是同一个想法。

## 图解

```mermaid
flowchart LR
    E0["第 0 层：<br/>可训练的向量"] --> E1["邻居平均<br/>第 1 层"] --> E2["第 2 层"] --> E3["第 3 层"]
    E0 --> M["四层取平均"]
    E1 --> M
    E2 --> M
    E3 --> M
    M --> S["用户 · 物品 = 分数"] --> B["BPR 损失"]
    B -.->|"梯度只更新第 0 层"| E0
```

## 手算例子

用户 A 点过物品 1、2；用户 B 点过物品 2。度数：A 为 2，B 为 1，物品 1 为 1，物品 2 为 2。设 $e_A=1,e_B=0,e_1=0,e_2=0$，看 A 的影响怎样扩散。

- 第 1 层： $e_1=\frac{1}{\sqrt{1\cdot2}}=0.707$， $e_2=\frac{1}{\sqrt{2\cdot2}}=0.5$。
- 第 2 层： $e_A=\frac{0.707}{\sqrt2}+\frac{0.5}{2}=0.75$， $e_B=\frac{0.5}{\sqrt{1\cdot2}}=0.354$。
- 第 3 层： $e_1=\frac{0.75}{\sqrt2}=0.530$。

B 从没点过物品 1，但第 2 层之后 B 的向量里已经有 A 的成分，物品 1 也有，所以两者的内积不再是 0。

## 从零实现与关键参数实验

800 个用户、1000 件物品、9624 次训练交互，每人主要点自己两个兴趣圈里的物品。

```python
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import LGConv


def data(
    seed=0, U=800, I=1000, c=20, deg=12, noise=0.15
):  # 20 个兴趣圈；每人主要点自己两个圈里的物品，热门物品更常被点
    torch.manual_seed(seed)
    zu = torch.stack([torch.randperm(c)[:2] for _ in range(U)])
    zi = torch.randint(c, (I,))
    pop = 1 / torch.arange(1, I + 1)[torch.randperm(I)] ** 0.5
    W = ((zu[:, None] == zi[None, :, None]).any(-1).float() * (1 - noise) * c / 2 + noise) * pop
    n = (deg * torch.rand(U).mul(1.4).add(0.3)).long() + 4
    R = torch.zeros(U, I)
    T = torch.zeros(U, I)
    for u in range(U):
        it = torch.multinomial(W[u], int(n[u]))
        k = max(2, int(n[u] * 0.25))
        T[u, it[:k]] = 1
        R[u, it[k:]] = 1
    return R, T


def adj(R, kind="sym"):
    U, I = R.shape
    A = torch.zeros(U + I, U + I)
    A[:U, U:] = R
    A[U:, :U] = R.T
    d = A.sum(1).clamp(min=1)
    return {"sym": A / (d[:, None] * d[None]).sqrt(), "left": A / d[:, None], "none": A}[kind]


R, T = data()
P = adj(R)
torch.manual_seed(0)
E = torch.randn(len(P), 8)
print(
    "与 PyG LGConv 的最大差异",
    (P @ E - LGConv()(E, P.nonzero().T)).abs().max().item(),
    " 训练交互",
    int(R.sum()),
    " 稀疏度",
    f"{R.mean().item()*100:.2f}%",
)


class Rec(nn.Module):
    def __init__(s, n, L=3, W=False, act=False, mode="mean", d=64):
        super().__init__()
        s.E = nn.Parameter(torch.randn(n, d) * 0.1)
        s.L, s.act, s.mode = L, act, mode
        s.W = nn.ModuleList(nn.Linear(d, d) for _ in range(L if W else 0))

    def forward(s, P):
        x, o = s.E, [s.E]
        for l in range(s.L):
            x = P @ x
            if s.W:
                x = s.W[l](x)
            if s.act:
                x = F.leaky_relu(x, 0.2)
            o.append(x)
        return torch.stack(o).mean(0) if s.mode == "mean" else o[-1]


def run(L=3, epochs=250, lam=1e-4, kind="sym", seed=0, data_=None, **k):
    R, T = data_ or (globals()["R"], globals()["T"])
    U = len(R)
    P = adj(R, kind).to_sparse_csr()
    torch.manual_seed(seed)
    n = Rec(sum(R.shape), L, **k)
    o = torch.optim.Adam(n.parameters(), 0.01)
    u, i = R.nonzero().T
    best = 0
    for ep in range(epochs):
        z = n(P)
        j = torch.randint(R.shape[1], i.shape)
        s = (z[u] * (z[U + i] - z[U + j])).sum(1)
        reg = (n.E[u] ** 2 + n.E[U + i] ** 2 + n.E[U + j] ** 2).sum(1).mean() / 2
        l = -F.logsigmoid(s).mean() + lam * reg
        o.zero_grad()
        l.backward()
        o.step()
        if ep % 25 == 24:
            with torch.no_grad():
                z = n(P)
                S = z[:U] @ z[U:].T
                S[R > 0] = -1e9
                top = S.topk(20).indices
                best = max(best, (T.gather(1, top).sum(1) / T.sum(1)).mean().item())
    return best * 100


f = lambda **k: f"{sum(run(seed=s, **k) for s in range(3))/3:.1f}"
pop = R.sum(0).expand(len(R), -1).clone()
pop[R > 0] = -1
print("按热度推荐 Recall@20", round((T.gather(1, pop.topk(20).indices).sum(1) / T.sum(1)).mean().item() * 100, 1))
print("矩阵分解（0 层）", f(L=0))
print("LightGCN 层数 1–5 ", *[f(L=L) for L in range(1, 6)])
print("只用最后一层 1–5  ", *[f(L=L, mode="last") for L in range(1, 6)])
print("加回特征变换", f(W=True), " 加回激活", f(act=True), " 两者都加", f(W=True, act=True))
print("归一化：只按接收方", f(kind="left"))
for q in (6, 12, 40):
    D = data(1, deg=q)
    print(f"平均每人约 {q*.75:.0f} 次交互  矩阵分解 {run(L=0, data_=D):.1f}  LightGCN {run(data_=D):.1f}")
```

传播一步与 PyTorch Geometric 的 `LGConv` 最大差异 $1.8\times10^{-7}$。Recall@20，三个种子平均（最后一张表只跑一个种子）：

| 模型 | Recall@20 |
| --- | --- |
| 按热度推荐 | 10.7 |
| 矩阵分解 | 15.8 |
| **LightGCN，3 层** | **31.2** |
| 加回激活函数 | 32.2 |
| 加回特征变换 | 24.2 |
| 两者都加回 | 23.9 |
| 只按接收方归一化 | 27.3 |

| 层数 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| 各层平均 | 27.1 | 29.9 | 31.2 | 31.7 | 32.1 |
| 只用最后一层 | 32.0 | 32.4 | **32.8** | 31.2 | 26.5 |

| 平均每人的交互 | 矩阵分解 | LightGCN | 相对提升 |
| --- | --- | --- | --- |
| 约 4 次 | 9.4 | 23.8 | 153% |
| 约 9 次 | 16.3 | 30.9 | 90% |
| 约 30 次 | 28.2 | 36.8 | 30% |

- **有害的是特征变换**，激活函数单独加回没有坏处。与论文“两者都去掉最好”基本一致，但不完全相同。
- 层间平均不是最高分，3 层时只用最后一层还略好；它的好处是**层数选错也不会垮**，5 层时差 5.6 个点。
- **交互越少，图的帮助越大**。这是判断要不要用它的首要依据。

[▶ 动图：层数加深会怎样](../../demos/lgcn-layers.html)

浏览器里现场训练。默认设置下，只用最后一层在 2 层时到顶（36%），8 层掉到 10%；层间平均一路升到 38%。把“每人的交互数”降到 4，8 层时两种（9% 和 7%）都不如矩阵分解的 13%。这与上表“越稀疏图越有用”的趋势相反：演示用的图小得多，走 8 步已经混到一起。**规模和数据的生成方式会改变结论，要用自己的数据试。**

## 实验结论

Recall@20 / NDCG@20：

| 方法 | Gowalla | Yelp2018 | Amazon-Book |
| --- | --- | --- | --- |
| NGCF | 0.1570 / 0.1327 | 0.0579 / 0.0477 | 0.0344 / 0.0263 |
| Mult-VAE | 0.1641 / 0.1335 | 0.0584 / 0.0450 | 0.0407 / **0.0315** |
| **LightGCN** | **0.1830 / 0.1554** | **0.0649 / 0.0530** | **0.0411** / 0.0315 |

- 平均比 NGCF 高约 16%。但在 Amazon-Book 上，与自编码器 Mult-VAE 的差距很小。
- 只用最后一层时，2 层最好，之后下降；层间平均则基本随层数上升。
- 归一化只留一侧，Gowalla 从 0.1830 降到 0.1420（只除发送方）。
- 默认 64 维、Adam、学习率 0.001、3 层，不用 dropout，唯一重要的正则是 L2 系数。

## 注意

1. **新用户、新物品没有向量**，要重新训练，或用能吃特征的 [GraphSAGE](graphsage.md)。
2. **用在召回，不用在精排**。它输出的是可以做近邻检索的向量，用不上时间、场景、价格等特征。精排仍用[行为序列模型](../30-user-behavior/README.md)。
3. **没有时间**。去年买的和昨天买的权重相同。
4. **评估要按时间切分**。论文用随机切分，会把未来的共现放进训练图里，离线数字偏高。
5. **先调好矩阵分解和 item-CF**。交互足够多时，差距会缩小很多。

## 在谱系中的位置

它是 [GCN](gcn.md) 做减法的代表，与“只传播”、[APPNP](oversmoothing.md) 属于同一支。应用上接近[用户行为](../30-user-behavior/README.md)家族的召回阶段。边有时间时换用[时间图](temporal-graph.md)。

## 自测

1. LightGCN 与矩阵分解的参数一样多，为什么结果不同？
2. 层数为 1 时，用户的最终向量由什么组成？
3. 如果业务希望多推冷门，可以改哪一处？有什么风险？

<details>
<summary>参考答案</summary>

1. 参数相同，但打分函数不同。LightGCN 的向量是邻居向量的加权和，等于强制规定“共同邻居多的用户要相似”，这个约束在数据少时特别有用。梯度也会顺着边传给没有直接交互的节点。
2. 自己的初始向量，与他点过的物品向量的加权和，两者各占一半。
3. 增大物品一侧归一化的指数。风险是只有几个人点过的物品会主导向量，噪声变大。

</details>

## 参考资料

- He 等，LightGCN：[arXiv:2002.02126](https://arxiv.org/pdf/2002.02126)
- PyTorch Geometric 文档：[LightGCN](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.models.LightGCN.html)

---

上一篇：[异质图网络](hetero-graph.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[时间图网络](temporal-graph.md)
