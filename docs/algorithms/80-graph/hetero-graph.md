# 异质图网络：R-GCN、HGT 与 Simple-HGN

> **一句话**：真实业务图里有多种节点和多种关系，“买过”和“退过”不能一视同仁。给每种关系一套权重（R-GCN），或把关系放进注意力（HGT、Simple-HGN）。

- 家族：图神经网络
- 时间：R-GCN 2017（ESWC 2018）；HGT 为 WWW 2020；Simple-HGN 为 KDD 2021
- 原文：[R-GCN](https://arxiv.org/pdf/1703.06103) · [HGT](https://arxiv.org/pdf/2003.01332) · [Are we really making much progress?](https://arxiv.org/pdf/2112.14936)

## 要解决什么问题

电商的图里有用户、商品、店铺、设备；边有浏览、购买、退货、同设备登录。[GCN](gcn.md) 把它们当成同一种边，会出两类错：

1. **相反的证据互相抵消**。买过数码、退过母婴，都说明他喜欢数码，直接平均却得到零。
2. **特征不在一个空间**。用户有年龄，商品有价格，不能直接相加。

[▶ 动图：同样的邻居，不同的关系](../../demos/het-rel.html)

1. 默认每种关系一套权重，“退过”的权重是 −1，结果是 1.85，明确偏向数码。
2. 换成“忽略类型”，六条边平均得到 −0.03，像是没有偏好。
3. 把“退过”的权重改成 1，得到 −0.05，等于又退回了忽略类型。

## R-GCN：每种关系一个矩阵

```math
h_v'=\sigma\Big(W_0h_v+\sum_{r}\sum_{u\in N_r(v)}\frac{1}{|N_r(v)|}W_rh_u\Big)
```

按关系 $r$ 分组，组内平均，乘这一组专属的矩阵，再把各组相加。通常把反向的边也算作另一种关系，因为“用户买商品”和“商品被用户买”传递的信息不同。

### 关系太多怎么办：基分解

知识图谱有几百种关系，每种一个 $d\times d$ 矩阵，参数太多，而许多关系只出现几次。R-GCN 让所有关系共享 $B$ 个基矩阵，每种关系只学 $B$ 个组合系数：

```math
W_r=\sum_{b=1}^{B}a_{rb}V_b
```

参数从 $Rd^2$ 降为 $Bd^2+RB$。另一种办法是块对角分解：每个 $W_r$ 只在对角线上有若干小块。

[▶ 动图：关系种类越来越多](../../demos/het-basis.html)

$d=64$ 时，300 种关系的完整矩阵要 123 万个参数，8 个基只要 3.5 万。但只有 3 种关系时，8 个基反而更费（3.3 万对 1.2 万）。**关系种类比基的个数多得多，才值得用。**

## HGT：把类型放进注意力

HGT 把 [Transformer](../00-foundations/transformer.md) 的 Q、K、V 按类型拆开。对边 $e:s\to t$，记节点类型为 $\tau$，关系类型为 $\phi$：

```math
\mathrm{att}(s,e,t)=\mathrm{softmax}_{s}\Big(\big(K_{\tau(s)}h_s\big)\,W^{\mathrm{att}}_{\phi(e)}\,\big(Q_{\tau(t)}h_t\big)^\top\frac{\mu_{\langle\tau(s),\phi(e),\tau(t)\rangle}}{\sqrt d}\Big)
```

- **按节点类型**各有一套线性变换，先把不同的特征空间对齐。
- **按关系类型**有一个矩阵 $W_\phi$，决定这种关系怎样匹配。
- 标量 $\mu$ 是每种“谁—怎样—谁”三元组的整体重要性。
- 消息 $V_{\tau(s)}h_s$ 再乘一个按关系区分的矩阵，按注意力加权求和，最后加残差。

把权重拆成“源类型、关系、目标类型”三部分，罕见的组合也能借用各部分学到的内容，不必单独学一整个矩阵。

**时间**：HGT 给消息加上相对时间编码，用一组正弦表示“这条边发生在多久以前”，所以不用把图切成一张张快照。

**抽样**：普通的邻居抽样会让数量多的类型占满名额。HGT 为每种类型各留相同的名额，并按度数归一化的概率抽取，使子图保持稠密。

## Simple-HGN：先把基线做对

2021 年一项复查把 12 个异质图模型重新跑了一遍，发现**原版 GAT 只要输入处理得当，就能追平甚至超过大多数专门模型**。以前的论文给 GAT 的输入常常被不公平地删减过。作者随后只给 [GAT](gat.md) 加了三样东西：

```math
\alpha_{uv}\propto\exp\Big(\mathrm{LeakyReLU}\big(a^\top[\,Wh_v\,\|\,Wh_u\,\|\,W_r\,r_{\phi(u,v)}\,]\big)\Big)
```

1. **关系嵌入**：每种关系一个向量，放进注意力打分。所有关系共享 $W$，参数极少。
2. **残差**：节点表示和注意力分数都加残差。
3. **输出做 L2 归一化**。

要注意它的局限：注意力权重都是正数，关系嵌入只能决定“听多少”，不能像 R-GCN 的 $W_r$ 那样把“退过”变成**反方向**的证据。

## 图解

```mermaid
flowchart LR
    U1["买过的商品"] --> G1["W_买"]
    U2["退过的商品"] --> G2["W_退"]
    U3["看过的商品"] --> G3["W_看"]
    G1 --> S["相加"]
    G2 --> S
    G3 --> S
    ME["用户自己"] --> G0["W_0"] --> S
    S --> O["用户的新表示"]
```

## 手算例子

动图里的 6 件商品，正数是数码：买过 $1.0,0.8$；退过 $-0.9,-1.0$；看过 $0.1,-0.2$。

- 组内平均：买过 0.90，退过 −0.95，看过 −0.05。
- 权重取 $(1,-1,0.1)$： $0.90+0.95-0.005=1.85$（四舍五入）。
- 忽略类型：六个数相加是 $-0.2$，平均 $-0.03$。

## 从零实现与实验

1500 个人分两类。三种关系：“买过”连向同类，“退过”专门连向反类，“看过”随机连。只有 60 个标签。

```python
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import RGCNConv


class RGCN(nn.Module):  # 每种关系一个矩阵 W_r；bases 个基矩阵线性组合得到
    def __init__(s, a, b, R, bases=None):
        super().__init__()
        s.R, s.B = R, bases or R
        s.V = nn.Parameter(torch.randn(s.B, a, b) / a**0.5)
        s.c = nn.Parameter(torch.randn(R, s.B) / s.B**0.5 if bases else torch.eye(R), requires_grad=bool(bases))
        s.me = nn.Linear(a, b)

    def forward(s, x, e, t):
        W = torch.einsum("rb,bio->rio", s.c, s.V)
        o = s.me(x)
        for r in range(s.R):
            u, v = e[:, t == r]
            d = torch.bincount(v, minlength=len(x)).clamp(min=1)
            o = o + torch.zeros_like(o).index_add(0, v, x[u] @ W[r]) / d[:, None]
        return o


torch.manual_seed(0)
n = 80
X = torch.randn(n, 6)
e = torch.randint(n, (2, 500))
t = torch.randint(4, (500,))
m, p = RGCN(6, 5, 4), RGCNConv(6, 5, 4)
p.weight.data = m.V.data.clone()
p.root.data = m.me.weight.data.T.clone()
p.bias.data = m.me.bias.data.clone()
print("与 PyG 的最大差异", (m(X, e, t) - p(X, e, t)).abs().max().item())


class EdgeGAT(nn.Module):  # Simple-HGN 的做法：共享 W，只在注意力里加一个关系嵌入
    def __init__(s, a, b, R, H=4):
        super().__init__()
        s.H, s.b = H, b // H
        s.W = nn.Linear(a, b, bias=False)
        s.r = nn.Embedding(R, s.b * H)
        s.a = nn.Parameter(torch.randn(3, H, s.b) * 0.3)
        s.me = nn.Linear(a, b)

    def forward(s, x, e, t):
        u, v = e
        h = s.W(x).view(-1, s.H, s.b)
        q = F.leaky_relu((h[u] * s.a[0] + h[v] * s.a[1] + s.r(t).view(-1, s.H, s.b) * s.a[2]).sum(-1), 0.2)
        m = torch.full((len(x), s.H), -1e9).scatter_reduce(0, v[:, None].expand_as(q), q, "amax")
        w = (q - m[v]).exp()
        w = w / torch.zeros(len(x), s.H).index_add(0, v, w)[v]
        return s.me(x) + torch.zeros(len(x), s.H, s.b).index_add(0, v, w[..., None] * h[u]).flatten(1)


def data(seed, n=1500, d=8, good=6, noise=6, opp=6, rare=0):  # 三种关系：买过（同类）、退过（专挑反类）、看过（随机）
    torch.manual_seed(seed)
    y = torch.randint(2, (n,))
    X = F.normalize(torch.randn(2, d), dim=1)[y] * 1.2 + 1.5 * torch.randn(n, d)
    by = [torch.where(y == k)[0] for k in (0, 1)]
    E, T = [], []
    for r, (k, f) in enumerate([(good, 0), (opp, 1), (noise, 2)] + [(1, i % 2) for i in range(rare)]):
        v = torch.arange(n).repeat_interleave(k)
        v = v[torch.rand(len(v)) < 0.15] if r > 2 else v
        tgt = torch.randint(2, v.shape) if f == 2 else y[v] ^ f
        u = torch.stack([b[torch.randint(len(b), v.shape)] for b in by])[tgt, torch.arange(len(v))]
        E.append(torch.stack([u, v]))
        T.append(torch.full(v.shape, r))
    i = torch.randperm(n)
    return X, torch.cat(E, 1), torch.cat(T), y, i[:60], i[60:]


class Net(nn.Module):
    def __init__(s, f, d, h=32):
        super().__init__()
        s.a, s.b = f(d, h), f(h, h)
        s.o = nn.Linear(h, 2)

    def forward(s, x, e, t):
        return s.o(F.dropout(F.relu(s.b(F.dropout(F.relu(s.a(x, e, t)), 0.5, s.training), e, t)), 0.5, s.training))


def run(make, S=5, **k):
    A = []
    for sd in range(S):
        X, e, t, y, tr, te = data(sd, **k)
        R = int(t.max()) + 1
        torch.manual_seed(sd)
        f, one = make(R)
        t = t * 0 if one else t
        n = Net(f, X.shape[1])
        o = torch.optim.Adam(n.parameters(), 0.01, weight_decay=5e-4)
        for _ in range(100):
            l = F.cross_entropy(n(X, e, t)[tr], y[tr])
            o.zero_grad()
            l.backward()
            o.step()
        n.eval()
        A.append((n(X, e, t).argmax(1)[te] == y[te]).float().mean() * 100)
    A = torch.stack(A)
    return f"{A.mean():.1f} ± {A.std():.1f}"


M = {
    "忽略类型": lambda R: (lambda a, b: RGCN(a, b, 1), True),
    "R-GCN（每种关系一个矩阵）": lambda R: (lambda a, b: RGCN(a, b, R), False),
    "R-GCN（2 个基）": lambda R: (lambda a, b: RGCN(a, b, R, 2), False),
    "GAT，忽略类型": lambda R: (lambda a, b: EdgeGAT(a, b, 1), True),
    "GAT+关系嵌入": lambda R: (lambda a, b: EdgeGAT(a, b, R), False),
}
for title, k in {
    "三种关系": {},
    "没有“退过”": dict(opp=0),
    "再加 30 种稀有关系": dict(rare=30, good=1, opp=1),
}.items():
    print("—", title)
    [print(f"{a:<20} {run(f, **k)}", flush=True) for a, f in M.items()]
```

R-GCN 层与 PyTorch Geometric 的最大差异是 $9.5\times10^{-7}$。5 份数据的平均准确率：

| 方法 | 三种关系 | 没有“退过” | 再加 30 种稀有关系 |
| --- | --- | --- | --- |
| 忽略类型 | 65.4 ± 7.3 | 84.3 ± 7.5 | 62.8 ± 4.6 |
| **R-GCN** | **100.0 ± 0.0** | 98.8 ± 1.6 | **80.2 ± 6.3** |
| R-GCN，2 个基 | 100.0 ± 0.0 | 98.9 ± 1.0 | 67.2 ± 11.7 |
| GAT，忽略类型 | 63.9 ± 7.6 | 81.8 ± 5.3 | 62.9 ± 5.6 |
| GAT + 关系嵌入 | 91.1 ± 10.6 | 96.3 ± 2.7 | 74.4 ± 11.3 |

- 忽略类型时，“退过”是**有害**的：去掉它反而从 65 升到 84。区分类型后，它变成有用的证据。
- GAT 加一个关系嵌入就从 64 升到 91，但不如 R-GCN 稳定，原因就是上面说的，它不能把消息取反。
- 理论上基分解在稀有关系多时应当有优势，但**我的实验没有复现出这一点**：2 个基只有 67.2，完整矩阵有 80.2。这里 30 种关系只有两种方向，每种约 225 条边，还不够稀有；两个基学得又很不稳定。基分解是省参数的手段，不保证更准。

## 实验结论

**R-GCN** 的实体分类准确率：AIFB 95.83、AM 89.29，好于当时的对照；MUTAG（73.23）和 BGS（83.10）上反而落后，作者归因于少数高度数的枢纽节点，平均的归一化对它们不合适。用于知识图谱补全时，把 R-GCN 接在 DistMult 解码器前面，FB15k-237 上的 MRR 从 0.191 提高到 0.248。

**HGT** 在 1.79 亿节点、22 亿条边的学术图上预测论文领域，NDCG 为 0.615，HAN 是 0.544，GCN 是 0.508。去掉按类型区分的权重约降 4%，去掉时间编码约降 2%。

**公平复查**（Macro-F1）：

| 方法 | DBLP | IMDB | ACM | Freebase |
| --- | --- | --- | --- | --- |
| GCN，不分类型 | 90.84 | 57.88 | 92.17 | 27.84 |
| GAT，不分类型 | 93.83 | 58.94 | 92.26 | 40.74 |
| HAN | 91.67 | 57.74 | 90.89 | 21.31 |
| HGT | 93.01 | 63.00 | 91.12 | 29.28 |
| **Simple-HGN** | **94.01** | **63.53** | **93.42** | **47.72** |

不分类型的 GAT 在四个数据集里有三个超过 HGT。这提醒我们：**先认真调好简单基线**。

## 注意

1. **能不用图就先不用**。“过去 30 天退货次数”这种按关系分开的统计特征，给提升树用，常常就能拿到大部分收益。
2. **关系的划分是建模决定**。“1 天内浏览”和“半年前浏览”可以算两种关系。分得太细，每种都没有数据。
3. **小心答案藏在关系里**。预测退货时，“退过”这条边本身就可能是标签。
4. **关系种类少于十几种**，直接用 R-GCN 的完整矩阵；关系很多且特征丰富，用 GAT 加关系嵌入起步。

## 在谱系中的位置

R-GCN 是 [GCN](gcn.md) 的多关系版本，Simple-HGN 是 [GAT](gat.md) 的多关系版本，HGT 则更靠近[图 Transformer](graph-transformer.md)。数据库里的多张表用外键相连，天然就是一张异质图，直接在表上学习的做法见[关系型深度学习](../20-tabular/relational-dl.md)。边带有时间时，继续看[时间图](temporal-graph.md)。

## 自测

1. 为什么 GAT 加关系嵌入，学不到“退过 = 反向证据”？
2. 100 种关系， $d=32$，用 10 个基，参数减少到原来的多少？
3. 怎样判断区分关系类型是否有价值？

<details>
<summary>参考答案</summary>

1. softmax 之后权重都是正数，只能减少听取的程度，最多是忽略；所有关系又共享同一个 $W$，消息的方向不会因关系而改变。多层加非线性可以部分弥补。
2. 完整矩阵 $100\times1024=102400$；基分解 $10\times1024+1000=11240$，约 11%。
3. 用同一个网络，把所有关系编号改成同一个再训练一次，比较两者。还可以把关系编号随机打乱：如果准确率不变，说明类型没有被用上。

</details>

## 参考资料

- Schlichtkrull 等，R-GCN：[arXiv:1703.06103](https://arxiv.org/pdf/1703.06103)
- Hu 等，HGT：[arXiv:2003.01332](https://arxiv.org/pdf/2003.01332)
- Lv 等，异质图网络复查与 Simple-HGN：[arXiv:2112.14936](https://arxiv.org/pdf/2112.14936)

---

上一篇：[过平滑与过压缩](oversmoothing.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[LightGCN](lightgcn.md)
