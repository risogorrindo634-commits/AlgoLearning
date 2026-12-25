# 过平滑与过压缩：为什么图网络很难做深

> **一句话**：叠很多层，所有节点会变得一样，这是过平滑；远处的信息要挤过一条固定宽度的通道才能到达，这是过压缩。前者靠“每层留一点初始特征”解决，后者要改图的连接方式。

- 家族：图神经网络
- 时间：过平滑 2018；APPNP 为 ICLR 2019；GCNII 为 ICML 2020；过压缩 2020（ICLR 2021）；曲率改边 2021（ICLR 2022）
- 原文：[APPNP](https://arxiv.org/pdf/1810.05997) · [GCNII](https://arxiv.org/pdf/2007.02133) · [过压缩](https://arxiv.org/pdf/2006.05205) · [曲率与改边](https://arxiv.org/pdf/2111.14522)

## 要解决什么问题

残差网络可以做到上百层，[GCN](gcn.md) 却在 2 到 3 层时最好。[GCN 一篇的实验](gcn.md)里，8 层就掉到了随机水平。可是有些任务确实需要看得远，例如分子两端的相互作用，或者隔了好几手的资金链路。

“做深就变差”其实混合了三个原因，解决办法各不相同：

| 原因 | 现象 | 对策 |
| --- | --- | --- |
| 过平滑 | 所有节点的表示趋于相同 | 初始残差、先预测后传播 |
| 过压缩 | 训练误差也降不下去，远处的信息传不过来 | 补边、全连接层、全局注意力 |
| 普通的优化困难 | 去掉图，同样深的网络也训练不动 | 残差、归一化 |

## 过平滑

### 推导：反复平均的终点

$\hat A$ 的特征值满足 $1=\lambda_1>|\lambda_2|\ge\dots$（图连通且有自环时）。把特征 $x$ 按特征向量展开，传播 $k$ 次后：

```math
\hat A^kx=\sum_i\lambda_i^k\,(u_i^\top x)\,u_i\ \longrightarrow\ (u_1^\top x)\,u_1,\qquad u_1(v)\propto\sqrt{\tilde d_v}
```

其余分量以 $|\lambda_2|^k$ 的速度消失。终点 $u_1$ 只含度数的信息，与节点原来是什么无关。圈子越紧密、圈间连接越多， $|\lambda_2|$ 越小，坍缩越快。

用**狄利克雷能量**衡量相邻节点还差多少：

```math
\mathcal E(H)=\mathrm{tr}\big(H^\top(I-\hat A)H\big)\Big/\|H\|^2
```

它为 0 就是完全平滑。在下面实验用的图上，传播 0、1、2、4、8、16 次后分别是 0.79、0.46、0.27、0.12、0.037、0.004。

[▶ 动图：反复平均，最后都一样](../../demos/over-smooth.html)

1. 播放默认设置。前 3 次三种颜色各自收拢，这时平滑是**有益**的；15 次以后按度数折算的位置缩成一点。
2. 把“每步留住初始值”拉到 0.1，差异停在约 10%，圈子始终分得开。
3. 拉到 0.5，差异停在 25%，但各圈子内部也不够收拢。这就是要取舍的量。

所以过平滑不是“平滑有害”，而是**过了头**。

### 解法一：先预测，再传播（APPNP）

个性化 PageRank 的思路是：随机走，每一步有概率 $\alpha$ 跳回起点，于是走得再久也记得从哪里出发。用在图网络上：

```math
Z^{(0)}=f_\theta(X),\qquad Z^{(k+1)}=(1-\alpha)\,\hat AZ^{(k)}+\alpha Z^{(0)}
```

无穷次之后的极限是

```math
Z^{(\infty)}=\alpha\big(I-(1-\alpha)\hat A\big)^{-1}Z^{(0)}=\alpha\sum_{k=0}^{\infty}(1-\alpha)^k\hat A^kZ^{(0)}
```

距离越远，权重按 $(1-\alpha)^k$ 递减，但始终不会坍缩。另一个好处是传播步骤没有参数，看得多远与网络多深彻底分开。

### 解法二：初始残差加恒等映射（GCNII）

普通残差加的是上一层，而上一层自己也在变平滑。GCNII 每层都加回**第 0 层**：

```math
H^{(l+1)}=\sigma\Big(\big((1-\alpha)\hat AH^{(l)}+\alpha H^{(0)}\big)\big((1-\beta_l)I+\beta_lW^{(l)}\big)\Big),\qquad\beta_l=\log\Big(\frac{\lambda}{l}+1\Big)
```

- 第一个括号是初始残差，防止坍缩。
- 第二个括号让权重矩阵接近单位阵，而且越深越接近。几十个 $W$ 连乘会把某些方向压没，这一项减轻了它。

论文默认 $\alpha=0.1,\lambda=0.5$。

## 过压缩

### 推导：信息要挤过一根窄管子

$r$ 步以内的节点数大约按 $d^r$ 增长，但接收方只有一个固定长度的向量。节点 $s$ 的初始特征对节点 $i$ 最终表示的影响，可以用导数衡量。设每层更新和消息函数的导数上界为 $\alpha,\beta$，则

```math
\Big|\frac{\partial h_i^{(r+1)}}{\partial x_s}\Big|\le(\alpha\beta)^{r+1}\big(\hat A^{r+1}\big)_{is}
```

右边第二项只由图决定。桥两端的节点， $(\hat A^{r+1})_{is}$ 很小，无论怎样训练，梯度都传不回来。

[▶ 动图：影响每往上一层就缩小](../../demos/over-squash.html)

1. 播放：16 片叶子，一片叶子对根的影响从 1 变成 0.006。
2. 深度拉到 6，剩下 0.0004。
3. 勾选“加一层全连接”，每片叶子的影响变成 1/64，与距离无关。

与过平滑的区别要分清：过平滑是节点**之间**没有区别，过压缩是一个节点**装不下**该装的东西。所以前者加层数会恶化，后者加隐藏维度能缓解一点。

### 解法：改变信息的通路

- **末层全连接**。只在最后一层让所有节点两两相连，前面照旧用原图。
- **补边**。找出瓶颈处的边。论文 2111.14522 用曲率衡量：一条边两端的邻居互相重合得多，曲率为正；像桥一样连接两个互不相识的群体，曲率为负。在负曲率最严重的边旁边补一条绕行的边。
- **虚拟节点**。加一个连着所有人的节点，任意两点相距两步。
- **全局注意力**。见[图 Transformer](graph-transformer.md)。

[▶ 动图：在瓶颈处补几条边](../../demos/over-rewire.html)

默认只有一座桥，10 层后右边只收到 16%。补 1 条边变成 28%，补 4 条变成 47%。但补得越多，两个圈子的边界越模糊，**又会加快过平滑**。这两个问题互相牵制。

## 图解

```mermaid
flowchart TB
    A["加深后效果变差"] --> B{"训练误差也高吗"}
    B -->|"否，只有测试差"| O["过拟合：减小网络、加正则"]
    B -->|"是"| C{"末层能量接近 0 吗"}
    C -->|"是"| S["过平滑：APPNP、GCNII、初始残差"]
    C -->|"否"| D{"答案依赖很远的节点吗"}
    D -->|"是"| Q["过压缩：补边、虚拟节点、全局注意力"]
    D -->|"否"| N["优化问题：残差、归一化"]
```

## 手算例子

两个相连的节点，加自环后每人度数都是 2， $\hat A$ 的每个元素都是 $\frac12$。初始值 $(1,0)$。

- 普通传播一次就变成 $(0.5,0.5)$，区别全部消失。
- APPNP， $\alpha=0.1$：第 1 次 $0.9\times(0.5,0.5)+0.1\times(1,0)=(0.55,0.45)$。
- 第 2 次：两者平均仍是 0.5，所以还是 $(0.55,0.45)$。再传一千次也不变，差值恰好停在 $\alpha=0.1$。

## 从零实现与关键参数实验

### 过平滑

600 人，三个圈子，每圈 10 个标签，三份数据的平均。括号里是末层的能量。

```python
import torch, torch.nn as nn, torch.nn.functional as F, math


def data(seed, n=600, c=3, din=5.0, dout=1.0, sig=2.0, d=16):
    torch.manual_seed(seed)
    y = torch.arange(n) % c
    same = y[:, None] == y[None]
    A = (torch.rand(n, n) < torch.where(same, din * c / n, dout * c / (n * (c - 1)))).float().triu(1)
    A = A + A.T + torch.eye(n)
    X = F.normalize(torch.randn(c, d), dim=1)[y] * 2 + sig * torch.randn(n, d)
    i = torch.randperm(n)
    tr = torch.cat([i[y[i] == k][:10] for k in range(c)])
    g = A.sum(1)
    return A / (g[:, None] * g[None]).sqrt(), g, X, y, tr, i[~torch.isin(i, tr)]


def energy(H, P, g):  # 狄利克雷能量占比：相邻节点（按度数缩放后）平均差多少，0 表示完全一样
    return ((H * (H - P @ H)).sum() / (H * H).sum().clamp(min=1e-30)).item()


P, g, X, y, tr, te = data(0)
H = X
for k in range(65):
    if k in (0, 1, 2, 4, 8, 16, 32, 64):
        print(f"平滑 {k:2d} 次  能量占比 {energy(H, P, g):.4f}")
    H = P @ H


class Net(nn.Module):
    def __init__(s, kind, d, c, L, h=32, alpha=0.1, lam=0.5):
        super().__init__()
        s.k, s.al, s.L = kind, alpha, L
        s.i, s.o = nn.Linear(d, h), nn.Linear(h, c)
        s.W = nn.ModuleList(nn.Linear(h, h, bias=False) for _ in range(0 if kind in ("APPNP", "只传播") else L))
        s.b = [math.log(lam / (l + 1) + 1) for l in range(L)]

    def forward(s, X, P):
        dr = lambda v: F.dropout(v, 0.5, s.training)
        H0 = H = F.relu(s.i(dr(X)))
        if s.k in ("APPNP", "只传播"):  # 先预测，再传播：中间没有权重
            Z0 = Z = s.o(dr(H))
            a = s.al if s.k == "APPNP" else 0
            for _ in range(s.L):
                Z = (1 - a) * (P @ Z) + a * Z0
            return Z, Z
        for l, W in enumerate(s.W):
            M = P @ dr(H)
            if s.k == "GCN":
                H = F.relu(W(M))
            elif s.k == "GCN+残差":
                H = F.relu(W(M)) + H
            elif s.k == "只有初始残差":
                H = F.relu(W((1 - s.al) * M + s.al * H0))
            elif s.k == "只有恒等映射":
                H = F.relu((1 - s.b[l]) * M + s.b[l] * W(M))
            else:
                M = (1 - s.al) * M + s.al * H0
                H = F.relu((1 - s.b[l]) * M + s.b[l] * W(M))  # GCNII
        return s.o(dr(H)), H


def run(kind, L, S=3, **k):
    a, e = [], []
    for sd in range(S):
        P, g, X, y, tr, te = data(sd)
        torch.manual_seed(sd)
        n = Net(kind, 16, 3, L, **k)
        o = torch.optim.Adam(n.parameters(), 0.01, weight_decay=5e-4)
        for _ in range(150):
            l = F.cross_entropy(n(X, P)[0][tr], y[tr])
            o.zero_grad()
            l.backward()
            o.step()
        n.eval()
        z, H = n(X, P)
        a.append((z.argmax(1)[te] == y[te]).float().mean().item() * 100)
        e.append(energy(H, P, g))
    return f"{sum(a)/S:.1f} ({sum(e)/S:.3f})"


import sys

if __name__ == "__main__":
    print("准确率（末层能量占比）   2 层 / 4 层 / 8 层 / 16 层 / 32 层")
    for k in ("GCN", "GCN+残差", "只传播", "APPNP", "只有初始残差", "只有恒等映射", "GCNII"):
        print(f"{k:<8}", *[run(k, L) for L in (2, 4, 8, 16, 32)], sep="  ", flush=True)
    print("APPNP 16 步，不同 α", {a: run("APPNP", 16, alpha=a) for a in (0.0, 0.02, 0.1, 0.3, 0.6, 1.0)})
```

| 准确率（能量） | 2 层 | 4 层 | 8 层 | 16 层 | 32 层 |
| --- | --- | --- | --- | --- | --- |
| GCN | 91.2 (0.145) | 86.8 (0.097) | 33.3 (0) | 33.3 (0) | 33.3 (0) |
| GCN + 普通残差 | 79.2 (0.285) | 85.8 (0.194) | 88.4 (0.193) | 89.8 (0.149) | 68.5 (0.138) |
| 只传播，不留初始值 | 91.1 (0.197) | **95.5** (0.138) | 95.4 (0.112) | 74.1 (0.058) | 33.2 (0) |
| APPNP | 87.0 (0.247) | 91.8 (0.209) | 91.3 (0.219) | 89.2 (0.236) | 88.7 (0.240) |
| 只有初始残差 | 86.5 (0.165) | 89.6 (0.138) | 88.2 (0.153) | 87.1 (0.160) | 88.5 (0.160) |
| 只有恒等映射 | 91.0 (0.128) | 95.2 (0.089) | 94.4 (0.073) | 55.6 (0.017) | 33.0 (0) |
| **GCNII** | 88.4 (0.153) | 93.4 (0.115) | **93.9** (0.116) | 90.2 (0.129) | 88.9 (0.089) |

几点值得注意：

- GCN 在 8 层就坍缩，而**只传播**在 8 层仍有 95.4。同样平滑 8 次，差别只在中间的 $W$ 和 ReLU。可见 GCN 的崩溃有一大半是优化问题，不能全算在过平滑头上。
- 初始残差负责**不坍缩**，恒等映射负责**训练得动**。两者合用，8 到 32 层都不低于 88。
- 全表最好的却是 4 层的“只传播”。这个任务不需要看得很远，所以**深不是目的**。APPNP 与 GCNII 的价值是让层数不再是一个危险的参数。

APPNP 传 16 步，只改 $\alpha$：

| $\alpha$ | 0 | 0.02 | 0.1 | 0.3 | 0.6 | 1 |
| --- | --- | --- | --- | --- | --- | --- |
| 准确率 | 74.1 | **92.4** | 89.2 | 79.1 | 63.5 | 50.1 |

$\alpha=1$ 就是不看图。这份数据里自身特征很吵，所以要多听邻居， $\alpha$ 应当小。论文在引文网络上的建议是 0.05 到 0.2。

### 过压缩

深度为 $r$ 的二叉树，每片叶子有一把钥匙和一个值，根要报出指定钥匙对应的值。根必须记住**所有**叶子，因为消息传上来时还不知道要问哪一个。

```python
import sys, torch, torch.nn as nn, torch.nn.functional as F

mlp = lambda a, b, h: nn.Sequential(nn.Linear(a, h), nn.ReLU(), nn.Linear(h, b))


class Net(nn.Module):  # 深度 r 的二叉树：每片叶子有“钥匙”和“值”，根要报出钥匙与自己相同的那片叶子的值
    def __init__(s, r, h, full):
        super().__init__()
        m = 2**r
        s.r, s.h, s.full = r, h, full
        s.key, s.val = nn.Embedding(m, h), nn.Embedding(m, h)
        s.leaf = mlp(2 * h, h, 2 * h)
        s.up = nn.ModuleList(mlp(h, h, 2 * h) for _ in range(r))
        s.n = nn.ModuleList(nn.LayerNorm(h) for _ in range(r + 1))
        s.a = nn.Linear(h, h)
        s.out = mlp(2 * h, m, 2 * h)

    def forward(s, k, v, q):
        H = s.n[0](s.leaf(torch.cat([s.key(k), s.val(v)], -1)))
        leaves = H
        for l in range(s.r):
            H = s.n[l + 1](s.up[l](H[:, 0::2] + H[:, 1::2]))  # 父节点只收到两个孩子之和，固定 h 维
        root, qk = H[:, 0], s.key(q)
        if s.full:
            w = (s.a(qk)[:, None] @ leaves.transpose(1, 2) / s.h**0.5).softmax(-1)
            root = root + (w @ leaves)[:, 0]  # 末层全连接：根直接看每片叶子
        return s.out(torch.cat([root, qk], -1))


def run(r, h=32, full=False, steps=3000, B=256):
    torch.manual_seed(0)
    n = Net(r, h, full)
    o = torch.optim.Adam(n.parameters(), 2e-3)
    m = 2**r
    sch = torch.optim.lr_scheduler.OneCycleLR(o, 4e-3, steps)

    def batch(B):
        k = torch.rand(B, m).argsort(1)
        v = torch.randint(m, (B, m))
        q = torch.randint(m, (B,))
        return k, v, q, v[k == q[:, None]]

    for _ in range(steps):
        k, v, q, t = batch(B)
        l = F.cross_entropy(n(k, v, q), t)
        o.zero_grad()
        l.backward()
        o.step()
        sch.step()
    k, v, q, t = batch(4000)
    return (n(k, v, q).argmax(1) == t).float().mean().item() * 100


print("深度  叶子数  随便猜  4 维  8 维  32 维  8 维+末层全连接")
for r in (1, 2, 3, 4):
    print(
        f"{r}  {2**r:3d}  {100/2**r:4.0f}%",
        *[f"{run(r, **k):.0f}%" for k in (dict(h=4), dict(h=8), dict(h=32), dict(h=8, full=True))],
        sep="   ",
        flush=True,
    )
```

| 深度 | 叶子 | 随便猜 | 4 维 | 8 维 | 32 维 | 8 维 + 末层全连接 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 2 | 50% | 100% | 100% | 100% | 100% |
| 2 | 4 | 25% | 53% | 78% | 100% | 100% |
| 3 | 8 | 12% | 27% | 28% | 31% | 100% |
| 4 | 16 | 6% | 7% | 8% | 15% | **100%** |

这是**训练不到**，而不是过拟合，因为每一步都是新生成的数据。维度从 4 加到 32 只多撑住一层；而只在最后一层改变通路，问题就完全消失。

## 实验结论

GCNII 论文，Cora 上的准确率：

| 层数 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | --- | --- | --- | --- | --- | --- |
| GCN | 81.1 | 80.4 | 69.5 | 64.9 | 60.3 | 28.7 |
| JKNet + DropEdge | – | 83.3 | 82.6 | 83.0 | 82.5 | 83.2 |
| **GCNII** | 82.2 | 82.6 | 84.2 | 84.6 | 85.4 | **85.5** |

64 层时仍在缓慢上升。但从 8 层到 64 层只多了 1.3 个点，计算量是 8 倍。

过压缩的论文把末层换成全连接，不调其他任何参数：

- 分子性质数据 QM9 的误差平均降低约 42%。
- 蛋白质数据 ENZYMES 的错误率降低 12%，NCI1 降低 4.8%。
- 在它的二叉树实验里，GCN 和 GIN 只能拟合到深度 3，GAT 和 GGNN 到深度 4，深度 5 全部失败。

曲率改边的论文里，Cornell 从 52.69 提高到 54.60，Actor 从 23.84 提高到 28.42，而 Cora 上（82.76）还不如另一种按扩散加边的方法（83.21）。**邻居相似的图上收益很小。**

## 注意

1. **先从 2 层开始**，加到 3、4 层有提升再考虑更深。多数用户关系图里，三步以外已经是陌生人。
2. **想看得远，先试“只传播”**：把 $\hat AX,\hat A^2X,\dots$ 算好当特征，给[提升树](../00-foundations/gbdt.md)用。
3. **诊断时画能量随层数的曲线**，再与“同样深但不看图的 MLP”比较，就能分清是平滑还是优化。
4. **补边会改变图的含义**。为训练补的边不要写回业务图里。

## 在谱系中的位置

它解释了 [GCN](gcn.md) 的深度限制。它用的初始残差，与 [Transformer](../00-foundations/transformer.md) 里的普通残差目的不同：一个防止坍缩，一个方便优化。沿“改变通路”走到底，就是所有节点两两相连的[图 Transformer](graph-transformer.md)。

## 自测

1. 过平滑和过压缩，哪一个可以靠加大隐藏维度缓解？
2. APPNP 传播 1000 次，结果与传播 50 次差多少？
3. 为什么补边可能让过平滑更严重？

<details>
<summary>参考答案</summary>

1. 过压缩可以缓解一点，因为瓶颈是向量装不下。过平滑不行，维度再大，各节点还是会趋于相同。
2. $\alpha=0.1$ 时，剩余权重是 $0.9^{50}\approx0.5\%$，几乎没有差别，已经收敛。
3. 补边让图连接得更好， $|\lambda_2|$ 变小，其余分量消失得更快。

</details>

## 参考资料

- Li 等，最早指出 GCN 是拉普拉斯平滑：[arXiv:1801.07606](https://arxiv.org/abs/1801.07606)
- Gasteiger 等，APPNP：[arXiv:1810.05997](https://arxiv.org/pdf/1810.05997)
- Chen 等，GCNII：[arXiv:2007.02133](https://arxiv.org/pdf/2007.02133)
- Alon 与 Yahav，过压缩：[arXiv:2006.05205](https://arxiv.org/pdf/2006.05205)
- Topping 等，曲率与改边：[arXiv:2111.14522](https://arxiv.org/pdf/2111.14522)

---

上一篇：[GIN](gin.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[异质图网络](hetero-graph.md)
