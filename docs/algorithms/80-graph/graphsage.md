# GraphSAGE：抽几个邻居就够了

> **一句话**：每个节点只随机抽几个邻居来汇总，并且学的是“怎样汇总”这个函数，所以图再大也能训练，新来的节点也能直接算。

- 家族：图神经网络
- 时间：NeurIPS 2017
- 原文：[Inductive Representation Learning on Large Graphs](https://arxiv.org/pdf/1706.02216)

## 要解决什么问题

[GCN](gcn.md) 训练时要用整张图。真实业务里有两个麻烦：

1. **图太大**。几亿个用户的图放不进显存。
2. **图一直在变**。每天都有新用户，不能天天重新训练。

DeepWalk 一类的方法给每个节点学一行向量，新节点没有这一行。GraphSAGE 改成学一个**函数**：输入自己的特征和邻居的特征，输出向量。函数学好之后，对任何节点都适用。论文把前者叫直推式，后者叫归纳式。

[▶ 动图：新用户来了怎么办](../../demos/sage-inductive.html)

1. 播放默认设置：新用户带着特征和两条边进来，套公式就得到向量，和 4、5 号接近。
2. 把方法换成 DeepWalk：表里没有他，只能重新训练。
3. 把新用户的边数改成 0：只剩自身特征这一项。冷启动靠的是**特征**，不是图。

## 推导

### 邻居爆炸

$L$ 层网络要读 $L$ 步以内的所有节点。平均每人 $d$ 个邻居，就是约 $d^L$ 个。 $d=16,L=3$ 时是 4096 个节点，只为算一个用户。小批量训练因此失去意义：一批 512 个用户，读到的几乎是全图。

更糟的是真实的图度数极不均匀，遇到有几十万粉丝的大号，一步就把内存用完。

### 用抽样代替全部

汇总邻居时求的是平均：

```math
\mu_v=\frac{1}{|N(v)|}\sum_{u\in N(v)}h_u
```

平均可以抽样估计。随机抽 $S$ 个邻居，得到的 $\hat\mu_v$ 期望正好是 $\mu_v$，标准误差约为 $\sigma/\sqrt S$。所以每层固定抽 $S_l$ 个，读取量的上限就是 $\prod_lS_l$，**与图有多大、度数有多高无关**。

[▶ 动图：算一个节点，要读多少个节点](../../demos/sage-sample.html)

1. 默认每人 16 个邻居，三层要读 4096 个，抽样后只读 45 个。
2. 把邻居数从 16 拉到 30，全量变成 27000，抽样仍是 45。
3. 把第一跳从 5 加到 16，抽样总量变成 3 倍多。越靠近根的一跳，对总量的影响越大。

[▶ 动图：抽几个邻居才够](../../demos/sage-variance.html)

从 1 个加到 5 个，误差减半还多；从 25 加到 50，只再减少一点。“邻居之间的差异”越大，需要抽得越多。

严格说，抽样只对**一层线性平均**无偏。中间隔着 ReLU，多层之后就有偏差了：先平均再过 ReLU，和先过 ReLU 再平均并不相等。所以推理时通常不抽样，而是逐层算出全图的表示。

### 自己和邻居分开

GCN 把自己当成一个普通邻居。GraphSAGE 把两者拼接起来，等于各用一套权重：

```math
h_v'=\sigma\big(W\,[\,h_v\,\|\,\hat\mu_v\,]\big)=\sigma\big(W_1h_v+W_2\hat\mu_v\big),\qquad h_v'\leftarrow h_v'/\|h_v'\|
```

这样即使邻居不像自己，模型也可以把 $W_2$ 学小，保留自己的特征。它相当于一条残差连接。

### 汇总函数

| 汇总 | 做法 | 特点 |
| --- | --- | --- |
| 平均 | $\mathrm{mean}(h_u)$ | 最简单，最常用 |
| 池化 | 每个邻居过一层网络，再逐维取最大 | 能抓住“有没有”某种邻居 |
| LSTM | 把邻居打乱后送入 LSTM | 表达力强，但结果依赖顺序，也最慢 |

### 没有标签时怎样训练

论文还给出无监督损失：随机游走中常常一起出现的两个节点，向量应当接近；随机抽的则应当远离。

```math
J(z_u)=-\log\sigma(z_u^\top z_v)-Q\,\mathbb E_{v_n\sim P_n}\log\sigma(-z_u^\top z_{v_n})
```

这与[对比学习](../00-foundations/ssl-paradigms.md)是同一种结构，“一起出现”就是正例的定义。

## 图解

```mermaid
flowchart RL
    A1["第 2 跳：每人抽 10 个"] --> B1["第 1 跳：抽 25 个"]
    B1 --> C["目标用户"]
    C --> D["拼接：自己 + 邻居平均"]
    D --> E["线性层，ReLU，归一化"]
    E --> F["用户向量"]
```

抽样时从目标往外抽，计算时从外往里算。

## 手算例子

新用户特征 $(0.15,0.9)$，两个邻居 $(0.1,1)$ 和 $(0.2,0.8)$，平均 $(0.15,0.9)$。取

```math
W_1=\begin{pmatrix}0.7&-0.2\\0.1&0.8\end{pmatrix},\quad W_2=\begin{pmatrix}0.5&0.1\\0&0.5\end{pmatrix}
```

- $W_1h=(0.105-0.18,\ 0.015+0.72)=(-0.075,\ 0.735)$
- $W_2\mu=(0.075+0.09,\ 0.45)=(0.165,\ 0.45)$
- 相加过 ReLU： $(0.09,\ 1.185)$

这就是动图最后一步显示的数字。整个过程没有用到“他是谁”，只用了特征和边。

## 从零实现与关键参数实验

2 万个节点的稀疏图，边有 70% 连向同类，另有 50 个超级节点。前一半节点有标签，后一半当作训练时没见过标签的“新人”。

```python
import torch, torch.nn as nn, torch.nn.functional as F, time


def data(n=20000, c=5, deg=16, homo=0.7, sig=3.0, d=32, seed=0):  # 稀疏大图：每条边以 homo 的概率连向同类
    torch.manual_seed(seed)
    y = torch.randint(c, (n,))
    by = [torch.where(y == k)[0] for k in range(c)]
    src = torch.arange(n).repeat_interleave(deg // 2)
    same = torch.rand(len(src)) < homo
    pick = torch.where(same, y[src], torch.randint(c, src.shape))
    dst = torch.stack([b[torch.randint(len(b), src.shape)] for b in by])[pick, torch.arange(len(src))]
    hub = torch.randint(50, (n // 2,))
    src = torch.cat([src, torch.randint(n, (n // 2,))])
    dst = torch.cat([dst, hub])  # 50 个超级节点
    X = F.normalize(torch.randn(c, d), dim=1)[y] * 2 + sig * torch.randn(n, d)
    return torch.stack([torch.cat([src, dst]), torch.cat([dst, src])]), X, y


edge, X, y = data()
n = len(y)
order = edge[1].argsort()
nbr = edge[0][order]
deg = torch.bincount(edge[1], minlength=n)
start = deg.cumsum(0) - deg  # CSR：每个点的邻居连续存放


def sample(nodes, S):  # 每个点有放回地抽 S 个邻居，一次取完
    return nbr[start[nodes][:, None] + (torch.rand(len(nodes), S) * deg[nodes][:, None]).long()]


class SAGE(nn.Module):
    def __init__(s, d, h, c, L=2):
        super().__init__()
        dims = [d] + [h] * (L - 1) + [c]
        s.me = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        s.nb = nn.ModuleList(nn.Linear(a, b, bias=False) for a, b in zip(dims, dims[1:]))

    def forward(s, nodes, S):  # S=[第一跳抽几个, 第二跳抽几个]
        layers = [nodes]
        for k in S:
            layers.append(sample(layers[-1], k).flatten())
        z = [X[v] for v in layers]  # 只读取抽到的节点
        for l, (W, U) in enumerate(zip(s.me, s.nb)):
            z = [W(z[i]) + U(z[i + 1].view(len(z[i]), S[i], -1).mean(1)) for i in range(len(z) - 1)]
            if l < len(s.me) - 1:
                z = [F.relu(v) for v in z]
        return z[0], sum(len(v) for v in layers)

    @torch.no_grad()
    def full(s):  # 推理时逐层算全图，不抽样
        z = X
        for l, (W, U) in enumerate(zip(s.me, s.nb)):
            m = torch.zeros(n, z.shape[1]).index_add_(0, edge[1], z[edge[0]]) / deg[:, None].clamp(min=1)
            z = W(z) + U(m)
            z = F.relu(z) if l < len(s.me) - 1 else z
        return z


seen = torch.arange(n) < n // 2  # 前一半节点有标签；后一半当作“新来的”


def go(S, steps=300, B=256):
    torch.manual_seed(1)
    net = SAGE(X.shape[1], 64, 5, len(S))
    opt = torch.optim.Adam(net.parameters(), 0.003)
    t = time.time()
    cnt = 0
    for _ in range(steps):
        b = torch.randint(n // 2, (B,))
        z, m = net(b, S)
        cnt += m
        loss = F.cross_entropy(z, y[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
    t = time.time() - t
    acc = (net.full().argmax(1)[~seen] == y[~seen]).float().mean().item()
    return acc, cnt / steps / B, t


print("度数：中位数", deg.median().item(), " 最大", deg.max().item())
for S in ([1], [5], [25], [1, 1], [5, 3], [10, 5], [25, 10], [25, 25], [10, 5, 5]):
    a, m, t = go(S)
    print(f"抽样 {S}  新节点准确率 {a*100:.1f}  每个样本读取 {m:.0f} 个节点  300 步 {t:.1f} 秒")
z = X[~seen]
torch.manual_seed(1)
W = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 5))
o = torch.optim.Adam(W.parameters(), 0.003)
for _ in range(300):
    b = torch.randint(n // 2, (256,))
    l = F.cross_entropy(W(X[b]), y[b])
    o.zero_grad()
    l.backward()
    o.step()
print("不看图", round((W(z).argmax(1) == y[~seen]).float().mean().item() * 100, 1))
```

一次运行的结果（耗时与机器有关）：

| 每跳抽样数 | 新节点准确率 | 每个样本读取的节点 | 300 步耗时 |
| --- | --- | --- | --- |
| 不看图 | 35.1 | 1 | – |
| 1 | 44.8 | 2 | 0.2 秒 |
| 5 | 62.3 | 6 | 0.2 秒 |
| 25 | 71.5 | 26 | 0.2 秒 |
| 1, 1 | 48.1 | 3 | 0.3 秒 |
| 5, 3 | 83.7 | 21 | 0.5 秒 |
| 10, 5 | 94.8 | 61 | 0.6 秒 |
| **25, 10（论文默认）** | **97.8** | 276 | 1.2 秒 |
| 25, 25 | 98.0 | 651 | 1.4 秒 |
| 10, 5, 5 | 99.5 | 311 | 2.1 秒 |

- **读取量相近时，两跳胜过一跳**：抽 26 个一跳邻居得 71.5，读 21 个两跳节点得 83.7。
- 从 25×10 加到 25×25，多读一倍多的节点，只涨 0.2。
- 图里最大的度数是 249，中位数是 16，抽样让两者的成本完全一样。

这是人造数据，特征噪声被特意调大，图的作用因此格外明显。

## 实验结论

论文在三个数据集上测试没见过的节点，指标是微平均 F1：

| 方法（有监督） | 引文 | Reddit | PPI |
| --- | --- | --- | --- |
| 只用特征 | 0.575 | 0.585 | 0.422 |
| DeepWalk + 特征 | 0.701 | 0.691 | – |
| GraphSAGE，GCN 式汇总 | 0.772 | 0.930 | 0.500 |
| GraphSAGE，平均 | 0.820 | 0.950 | 0.598 |
| GraphSAGE，LSTM | 0.832 | **0.954** | **0.612** |
| GraphSAGE，池化 | **0.839** | 0.948 | 0.600 |

- “GCN 式”与“平均”的差别只在自己和邻居是否分开，三个数据集分别差 4.8、2.0、9.8 个百分点，说明拼接这一步很重要。
- 两层比一层准确率高 10% 到 15%，超过两层只多 0 到 5%，耗时却是 10 到 100 倍。
- 默认 $S_1=25,S_2=10$。

### 工业版本：PinSage

Pinterest 把它用在 30 亿个节点、180 亿条边的“图钉—画板”图上，做了几处改动，[论文](https://arxiv.org/pdf/1806.01973)给出了各自的贡献：

| 改动 | 做法 | 离线收益 |
| --- | --- | --- |
| 按重要性选邻居 | 从节点出发做短的随机游走，取访问次数最多的 50 个，不再均匀抽 | 见下 |
| 重要性池化 | 用访问次数当权重求平均 | 46% |
| 难负例课程 | 第 1 轮只用随机负例，之后每轮多加 1 个“有点像但不对”的 | 12% |

离线命中率从最好的内容基线 27% 提高到 67%，线上转存率提高 10% 到 30%。

## 其他处理大图的办法

- **子图采样**（Cluster-GCN、GraphSAINT）：先切出一块子图，在上面做完整的 GCN。避免了一层层往外扩，但会丢掉跨块的边。
- **先传播，后训练**（SGC、SIGN）：把 $\hat AX,\hat A^2X,\dots$ 一次算好存成表，再训练普通的 MLP 或提升树。工程上最简单，值得先试。

## 注意

1. **训练抽样，推理要固定**。推理时也随机抽，同一个用户两次请求会得到不同的分数。用逐层全图计算，或固定随机种子。
2. **超级节点会淹没信息**。均匀抽样下，一个连着百万人的“热门商品”没有区分度，却总被抽到。按重要性抽，或给高度数节点降权。
3. **读数据常常是瓶颈**。每步要随机读取几百个节点的特征，实际速度往往取决于特征服务，而不是显卡。
4. **归纳不等于零成本**。新用户的特征若与训练时分布差得远，函数照样不准。

## 在谱系中的位置

直接改造自 [GCN](gcn.md)，汇总权重换成可学习的就是 [GAT](gat.md)。邻居抽样后来成为训练大图的标准做法，[异质图](hetero-graph.md)和[时间图](temporal-graph.md)都在用。推荐场景可与 [LightGCN](lightgcn.md) 对照。

## 自测

1. 为什么抽样能限制计算量，却不会让结果系统性偏大或偏小？这个说法在多层网络里还成立吗？
2. 新用户没有任何边，GraphSAGE 能给出有用的向量吗？
3. 为什么把自己和邻居拼接，比把自己当作一个邻居更好？

<details>
<summary>参考答案</summary>

1. 随机抽样的平均值，期望等于全体平均，所以一层线性汇总是无偏的。多层之间有非线性，偏差就会出现，因此推理时最好用全部邻居。
2. 能，但只依靠他自己的特征，等于一个 MLP。图对没有边的节点不提供信息。
3. 拼接后两者有各自的权重。邻居不可靠时可以少听邻居；当作普通邻居时，自己的特征只占 $1/(d+1)$，邻居越多越被稀释。

</details>

## 参考资料

- Hamilton 等，GraphSAGE：[arXiv:1706.02216](https://arxiv.org/pdf/1706.02216)
- Ying 等，PinSage：[arXiv:1806.01973](https://arxiv.org/pdf/1806.01973)
- PyTorch Geometric 教程：[邻居采样](https://pytorch-geometric.readthedocs.io/en/latest/tutorial/neighbor_loader.html)

---

上一篇：[GCN](gcn.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[GAT 与 GATv2](gat.md)
