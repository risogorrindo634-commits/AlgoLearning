# GAT 与 GATv2：让节点自己决定听谁的

> **一句话**：不再按度数平均邻居，而是给每条边打分，重要的邻居多听一点。GATv2 指出原版打分公式有缺陷：所有人都会偏爱同一个邻居，调换一下运算顺序就能修好。

- 家族：图神经网络
- 时间：GAT 为 ICLR 2018（预印本 2017）；GATv2 为 ICLR 2022
- 原文：[Graph Attention Networks](https://arxiv.org/pdf/1710.10903) · [How Attentive are Graph Attention Networks?](https://arxiv.org/pdf/2105.14491)

## 要解决什么问题

[GCN](gcn.md) 给邻居的权重是 $1/\sqrt{d_ud_v}$，只由图的形状决定，和内容无关。可是一个用户的联系人里既有家人，也有客服号和广告号。把他们一视同仁，有用的信号就被稀释了。

## 推导

### 给每条边打分

借用[注意力](../00-foundations/transformer.md)的想法。对边 $j\to i$，用一个小网络给出分数，再在 $i$ 的所有邻居之间做 softmax：

```math
e_{ij}=\mathrm{LeakyReLU}\big(a^\top[\,Wh_i\,\|\,Wh_j\,]\big),\qquad\alpha_{ij}=\frac{\exp(e_{ij})}{\sum_{k\in N(i)}\exp(e_{ik})},\qquad h_i'=\sigma\Big(\sum_{j}\alpha_{ij}Wh_j\Big)
```

三个设计各有原因：

- **只在邻居之间算**。Transformer 是所有位置两两计算，这里只算图上有的边，成本是 $O(|E|)$，图结构也由此进入模型。
- **softmax**。权重之和为 1，邻居多少不影响数值大小，不需要再按度数归一化。
- **多个头**。几组独立的 $W$ 和 $a$ 同时计算再拼接。单个头的分数在训练初期很不稳定，几个头平均下来更可靠。

[▶ 动图：注意力怎样分配给邻居](../../demos/gat-attend.html)

1. 播放：普通平均得到 0.24，被广告号的 −1 拖低；注意力把广告号压到 1%，结果是 0.75。
2. 把陡峭程度拉到 0，所有分数相同，退化成平均。拉到 5，几乎只听两三个人。
3. 勾选“随机丢掉两条边”，这是训练时对注意力做 dropout 的效果。论文在小数据集上用到 0.6。

### GAT 的缺陷：静态注意力

把 $a$ 拆成前后两半 $a=[a_1\|a_2]$，打分式变成

```math
e_{ij}=\mathrm{LeakyReLU}\big(\underbrace{a_1^\top Wh_i}_{\text{只和 }i\text{ 有关}}+\underbrace{a_2^\top Wh_j}_{\text{只和 }j\text{ 有关}}\big)
```

LeakyReLU 是单调的，softmax 也保持大小顺序。所以在 $i$ 的邻居中， $e_{ij}$ 的排名只由 $a_2^\top Wh_j$ 决定，**与 $i$ 是谁无关**。换一个查询者，注意力有深有浅，但第一名永远是同一个 $j$。GATv2 的作者把这叫作静态注意力。

问题出在 $a$ 和 $W$ 是两个相连的线性层，中间没有非线性，合起来仍是一个线性层。修正方法只是把非线性挪到中间：

```math
e_{ij}^{\text{v2}}=a^\top\mathrm{LeakyReLU}\big(W[\,h_i\,\|\,h_j\,]\big)
```

现在打分函数是一个有隐藏层的 MLP，能表示任意的“ $i$ 和 $j$ 是否匹配”。

[▶ 动图：静态注意力与动态注意力](../../demos/gat-static.html)

1. 左图里 8 个查询的黑框全在同一列。
2. 拖动“换一组随机参数”，左图的那一列会换位置，但始终是一整列；右图的黑框则分散开。
3. 改“分数放大”只改变深浅，不改变排名。

## 图解

```mermaid
flowchart LR
    I["接收方 h_i"] --> C["拼接"]
    J["发送方 h_j"] --> C
    C --> W["线性层 W"] --> N["LeakyReLU"] --> A["点乘 a，得到分数"]
    A --> S["在 i 的邻居之间 softmax"]
    S --> M["加权求和"]
    J --> M
    M --> O["h_i 的新表示"]
```

图中是 GATv2 的顺序。原版 GAT 把 LeakyReLU 放在点乘 $a$ 之后。

## 手算例子

两个查询 $q_1,q_2$，两个邻居 $k_1,k_2$，都已经变换成一维，取值 $q_1=1,q_2=-1,k_1=1,k_2=-1$。希望 $q_1$ 选 $k_1$， $q_2$ 选 $k_2$，也就是“同号的配对”。

**GAT**：分数是 $\mathrm{LeakyReLU}(a_1q+a_2k)$。 $q_1$ 选 $k_1$ 要求 $a_2>0$， $q_2$ 选 $k_2$ 要求 $a_2<0$，矛盾，做不到。

**GATv2**：用两个隐藏单元，分别计算 $q+k$ 和 $-q-k$，非线性取斜率 0.2 的 LeakyReLU， $a=(1,1)$：

| | $k_1=1$ | $k_2=-1$ |
| --- | --- | --- |
| $q_1=1$ | $2-0.4=1.6$ | $0$ |
| $q_2=-1$ | $0$ | $2-0.4=1.6$ |

两个查询各自选对了。

## 从零实现，并与 PyTorch Geometric 对照

代码先核对两种注意力，再复现 GATv2 论文的“字典查找”任务： $k$ 个查询各自要在同一批 $k$ 个键里，找到钥匙与自己相同的那个，读出它的值。

```python
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import GATConv, GATv2Conv


def edge_softmax(s, dst, n):  # 对每个接收节点的入边做 softmax
    m = torch.full((n,) + s.shape[1:], -1e9).scatter_reduce(0, dst[:, None].expand_as(s), s, "amax")
    e = (s - m[dst]).exp()
    return e / torch.zeros((n,) + s.shape[1:]).index_add_(0, dst, e)[dst]


class GAT(nn.Module):
    def __init__(s, a, b, heads=1, v2=False):
        super().__init__()
        s.v2, s.H, s.b = v2, heads, b
        s.src, s.dst = nn.Linear(a, b * heads, bias=False), nn.Linear(a, b * heads, bias=False)
        s.a1, s.a2 = nn.Parameter(torch.randn(heads, b) * 0.3), nn.Parameter(torch.randn(heads, b) * 0.3)
        if not v2:
            s.dst = s.src  # GAT：收发两端共用 W

    def forward(s, x, edge, need=False):
        n = len(x)
        u, v = edge
        hs, hd = s.src(x).view(n, s.H, s.b), s.dst(x).view(n, s.H, s.b)
        if s.v2:
            e = (F.leaky_relu(hs[u] + hd[v], 0.2) * s.a1).sum(-1)  # 先非线性，再和 a 点乘
        else:
            e = F.leaky_relu((hs[u] * s.a1).sum(-1) + (hd[v] * s.a2).sum(-1), 0.2)  # 先和 a 点乘，再非线性
        w = edge_softmax(e, v, n)
        out = torch.zeros(n, s.H, s.b).index_add_(0, v, w[..., None] * hs[u]).flatten(1)
        return (out, w) if need else out


torch.manual_seed(0)
n = 100
X = torch.randn(n, 8)
A = (torch.rand(n, n) < 0.05).float()
A.fill_diagonal_(1)
edge = A.nonzero().T
m = GAT(8, 4, 2)
p = GATConv(8, 4, 2, bias=False, add_self_loops=False)
p.lin.weight.data = m.src.weight.data.clone()
p.att_src.data, p.att_dst.data = m.a1.data[None].clone(), m.a2.data[None].clone()
print("GAT 与 PyG 的最大差异  ", (m(X, edge) - p(X, edge)).abs().max().item())
m = GAT(8, 4, 2, True)
p = GATv2Conv(8, 4, 2, bias=False, add_self_loops=False)
p.lin_l.weight.data, p.lin_r.weight.data = m.src.weight.data.clone(), m.dst.weight.data.clone()
p.att.data = m.a1.data[None].clone()
print("GATv2 与 PyG 的最大差异", (m(X, edge) - p(X, edge)).abs().max().item())


# 字典查找：k 个查询节点，各自要从同一批 k 个键节点里找到“钥匙”相同的那个，读出它的值
def lookup(v2, k, heads=1, steps=1500, h=64, seed=0):
    torch.manual_seed(seed)
    B = 32
    net = GAT(2 * k + 1, h, heads, v2)
    out = nn.Sequential(nn.ReLU(), nn.Linear(h * heads, k))
    opt = torch.optim.Adam([*net.parameters(), *out.parameters()], 3e-3)
    src = torch.arange(k).repeat(k)
    dst = k + torch.arange(k).repeat_interleave(k)
    off = (torch.arange(B) * 2 * k)[:, None]
    E = torch.stack([(src + off).flatten(), (dst + off).flatten()])

    def batch():
        val = torch.stack([torch.randperm(k) for _ in range(B)])
        I = torch.eye(k)
        key = torch.cat([I.expand(B, k, k), I[val], torch.zeros(B, k, 1)], -1)
        q = torch.cat([I.expand(B, k, k), torch.zeros(B, k, k), torch.ones(B, k, 1)], -1)
        return torch.cat([key, q], 1).flatten(0, 1), val.flatten()

    qi = (torch.arange(2 * k * B) % (2 * k)) >= k
    for _ in range(steps):
        x, t = batch()
        l = F.cross_entropy(out(net(x, E))[qi], t)
        opt.zero_grad()
        l.backward()
        opt.step()
    x, t = batch()
    z, w = net(x, E, True)
    W = w[: k * k, 0].view(k, k)
    return (out(z)[qi].argmax(1) == t).float().mean().item(), W


for k in (4, 8, 16):
    r = [lookup(False, k), lookup(False, k, 8, h=8), lookup(True, k)]
    print(
        f"k={k:<2} 准确率  GAT 1 头 {r[0][0]*100:.0f}%  GAT 8 头 {r[1][0]*100:.0f}%  GATv2 1 头 {r[2][0]*100:.0f}%   随便猜 {100/k:.0f}%"
    )
    if k == 4:
        print("GAT 的注意力（行：查询，列：键）\n", r[0][1].detach().numpy().round(2))
        print("GATv2 的注意力\n", r[2][1].detach().numpy().round(2))
```

一次运行的结果：两种实现与 PyTorch Geometric 的差异都是 0。字典查找的准确率：

| $k$ | GAT，1 头 | GAT，8 头 | GATv2，1 头 | 随便猜 |
| --- | --- | --- | --- | --- |
| 4 | 50% | 100% | 100% | 25% |
| 8 | 25% | 90% | 100% | 12% |
| 16 | 12% | 45% | 100% | 6% |

- 单头 GAT 的准确率恰好是 $2/k$ 左右：它对所有查询给出同样的排名，最多答对个别几个。
- $k=4$ 时打印出的注意力矩阵很直观：GAT 每一行都是第 3 列最大（0.77、0.35、0.35、0.35），GATv2 的最大值沿对角线排列（0.94、0.95、0.83、0.96）。
- 多头能补救一部分，因为每个头可以偏爱不同的键，但头数要跟着 $k$ 增长。

## 注意力到底有没有用

[▶ 动图：混进无关的边](../../demos/gat-noise.html)

1. 默认设置下，没有噪声边时平均聚合更好（接近 100%，注意力约 90%）：邻居都可靠，多听几个比挑选更划算。
2. 混入 30 条随机边后反过来：平均降到 79%，注意力是 85%，不看图是 83%。
3. 把特征噪声调到 3，三者几乎没有差别（66%、67%、65%）。特征太吵时，“像不像”本身就判断不准。

结论是：**邻居质量参差不齐，而且特征足以分辨好坏**，两个条件都满足时注意力才有价值。

## 实验结论

| 方法 | Cora | Citeseer | Pubmed | PPI（没见过的图） |
| --- | --- | --- | --- | --- |
| GCN | 81.5 | 70.3 | 79.0 | – |
| GCN，64 个隐藏单元 | 81.4 | 70.9 | 79.0 | – |
| 同结构，注意力固定为常数 | – | – | – | 0.934 |
| **GAT** | **83.0** | **72.5** | 79.0 | **0.973** |

PPI 那一行最能说明问题：GraphSAGE 论文的最好结果是 0.612，但只要把网络加宽、换成 GAT 的骨架，注意力全设成常数也有 0.934。**大部分提升来自更大的网络和跳跃连接，注意力本身贡献了最后的 0.039。**

GATv2 在四个大图上的对照：

| 数据集 | GAT，8 头 | GATv2，8 头 | GAT，1 头 | GATv2，1 头 |
| --- | --- | --- | --- | --- |
| ogbn-arxiv | 71.54 | 71.87 | 71.59 | 71.78 |
| ogbn-products | 77.23 | 78.46 | 79.04 | 80.63 |
| ogbn-mag | 31.75 | 32.52 | 32.20 | 32.61 |
| ogbn-proteins（AUC） | 78.63 | 79.52 | 70.77 | 77.23 |

GATv2 全部更好，但多数只高 0.2 到 1.6 个点。真实任务很少像字典查找那样必须依赖查询，所以缺陷没有显得很严重。论文还发现，随机加边时 GATv2 掉得更慢。

## 注意

1. **不要把注意力权重当作解释**。权重高只表示这条消息被多用了，不等于因果上重要；多个头还可能互相矛盾。
2. **默认用 GATv2**。复杂度同阶，参数略多，没有理由再用原版。
3. **边有特征时，把边特征也放进打分**：交易金额、通话次数往往比两端的特征更能说明关系强弱。
4. **超级节点上 softmax 会被摊薄**。一万个邻居分 1，每人都很小，有用的几个也被淹没。先抽样或先过滤。

## 在谱系中的位置

[GCN](gcn.md) 的加权版本。把“只在邻居之间”放宽到所有节点，就成了[图 Transformer](graph-transformer.md)。给每种关系加上嵌入，就是[异质图](hetero-graph.md)里很强的基线。打分式的结构与 [DIN](../30-user-behavior/din-sim.md) 的激活单元相似，都是“小网络判断两个对象是否相关”。

## 自测

1. 为什么 LeakyReLU 是非线性的，GAT 的排名却仍与查询无关？
2. 如果所有邻居的特征都相同，GAT 等价于什么？
3. 怎样设计一个实验，判断你的任务是否真的需要注意力？

<details>
<summary>参考答案</summary>

1. 非线性作用在求和之后的单个数上，而且是单调的。单调函数不改变大小顺序，而求和里与查询有关的部分对所有邻居相同，也不影响顺序。
2. 等价于普通平均，因为分数全部相同。
3. 保持网络宽度、层数、跳跃连接完全相同，只把注意力换成常数，比较两者。论文里的常数注意力对照就是这样做的。

</details>

## 参考资料

- Veličković 等，GAT：[arXiv:1710.10903](https://arxiv.org/pdf/1710.10903)
- Brody 等，GATv2：[arXiv:2105.14491](https://arxiv.org/pdf/2105.14491)
- PyTorch Geometric 文档：[GATv2Conv](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.GATv2Conv.html)

---

上一篇：[GraphSAGE](graphsage.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[GIN](gin.md)
