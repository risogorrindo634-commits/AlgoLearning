# DCN V2：把“相乘”直接写进网络

> **一句话**：普通网络擅长相加和分段，不擅长相乘；交叉层每次都与最初的输入逐位相乘，用几层就能显式得到高阶特征交叉。

- 家族：用户行为
- 时间：DCN 2017；DCN V2 2020
- 原文：[DCN V2: Improved Deep & Cross Network](https://arxiv.org/abs/2008.13535)

## 要解决什么问题

“新用户”和“大额优惠”各自影响不大，**同时出现**时却很有用。这种效果叫特征交叉。推荐和流失模型里大量信号都是交叉：城市 × 机型，活跃程度 × 套餐类型。

线性模型要靠人工造交叉列，特征一多就造不完。多层感知机理论上能拟合任何函数，但它的基本动作是加权求和再截断，表达乘法要用许多折线去拼。

[▶ 动图：学一个乘法：加法网络与交叉层](../../demos/dcn-mult.html)

1. 播放。33 个参数的普通网络训练 3000 步，误差是 0.110；6 个参数的交叉层降到 0.000。
2. 把普通网络的宽度调到 32，误差降到 0.027。能逼近，但参数多得多。
3. 把目标换成“大于 0 才算”，情况反过来：普通网络 0.195，交叉层 0.319。**两种能力互补**，所以实际模型两者都用。

## 推导

### 第一步：从因子分解机说起

因子分解机给每个特征一个向量，两两做内积，得到二阶交叉。它固定为二阶，而且所有特征对的交叉方式相同。

### 第二步：第一代 DCN

让第 $l$ 层的输出再乘一次最初的输入 $x_0$：

```math
x_{l+1}=x_0\,(w_l^\top x_l)+b_l+x_l
```

阶数逐层加 1，参数只有 $2d$ 个。但括号里是**一个标量**，去掉残差后，每层的输出都只是 $x_0$ 的倍数。表达能力严重受限。

### 第三步：V2，标量换成向量

```math
x_{l+1}=x_0\odot(W_lx_l+b_l)+x_l
```

现在每一位都有自己的权重。 $W=\mathbf 1w^\top$ 时就退回第一代。

看第 $i$ 位的第一层输出：

```math
x_{1,i}=x_{0,i}+b_ix_{0,i}+\sum_jW_{ij}\,x_{0,i}x_{0,j}
```

$W_{ij}$ **就是特征 $i$ 与 $j$ 的交叉强度**，可以直接读出来。 $L$ 层之后，最高可得到 $L+1$ 阶交叉。

[▶ 动图：一层交叉里发生了什么](../../demos/dcn-layer.html)

1. 逐步播放，跟着“活跃”这一行看：先混合得 1.0，乘以最初的 1.0，再加回自己得 2.0。
2. 第二层改看“投诉”，而投诉那一位里已经含有“投诉 × 活跃”，再乘一次活跃，就出现三阶项。
3. 把“活跃看消费”的权重调到 0，对应的二阶项消失，一阶信息仍然保留。
4. 把“活跃”调到 0，活跃这一行无论怎样都是 0，因为每层都要乘最初的输入。

### 第四步：低秩近似

向量表拼接后 $d$ 可达几千， $W$ 有 $d^2$ 个参数。论文发现训练好的 $W$ 奇异值下降很快，于是分解成两个窄矩阵：

```math
x_{l+1}=x_0\odot\big(U_l(V_l^\top x_l)+b_l\big)+x_l,\qquad U_l,V_l\in\mathbb R^{d\times r}
```

[▶ 动图：交叉矩阵能压缩多少](../../demos/dcn-rank.html)

1. 默认只有 3 对特征真正有交叉。秩 3 只用 120 个参数（完整是 400），已保留 96%。
2. 把有交叉的特征对增加到 8，需要更高的秩。
3. 秩到 10 以后，两个窄矩阵的参数已不比完整矩阵少。只有 $r<d/2$ 时压缩才有意义。

论文还提出 DCN-Mix：用几个低秩专家加一个门，与 [MMoE](../60-optimization-transfer/multi-task-experts.md) 的思路相同。

### 第五步：与深层网络的两种接法

- **串联**：先交叉，再送进多层感知机。
- **并联**：两边各算各的，最后拼接。

哪一种更好取决于数据：论文在 Criteo 上串联更好，在 MovieLens 上并联更好。

## 图解

```mermaid
flowchart LR
    F["类别特征 → 向量<br/>数值特征"] --> X0["拼接成 x0"]
    X0 --> C1["交叉层一<br/>x0 ⊙ (W x + b) + x"]
    C1 --> C2["交叉层二"]
    X0 -.->|"每层都要再乘一次"| C2
    C2 --> D["多层感知机"] --> Y["点击或流失概率"]
```

## 手算例子

$x_0=[1,2]$， $b=0$， $W=\begin{bmatrix}0&0.5\\0&0\end{bmatrix}$。

- $Wx_0=[1,0]$，与 $x_0$ 逐位相乘得 $[1,0]$，加回得 $x_1=[2,2]$。
- 第二层用同一个 $W$： $Wx_1=[1,0]$，乘 $x_0$ 得 $[1,0]$， $x_2=[3,2]$。

第一代 DCN 用 $w=[0,0.5]$： $w^\top x_0=1$， $x_1=x_0\cdot1+x_0=[2,4]$。**第二位也被迫一起放大了**，这就是标量的问题。

## 从零实现

```python
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)

class CrossV1(nn.Module):                                                  # x_{l+1} = x0 · (w·x_l) + b + x_l：整层只有一个标量
    def __init__(s, d): super().__init__(); s.w, s.b = nn.Parameter(torch.randn(d) / d ** .5), nn.Parameter(torch.zeros(d))
    def forward(s, x0, x): return x0 * (x @ s.w)[:, None] + s.b + x
class CrossV2(nn.Module):                                                  # x_{l+1} = x0 ⊙ (W x_l + b) + x_l；rank 给定时 W = U Vᵀ
    def __init__(s, d, rank=None): super().__init__(); s.f = nn.Linear(d, d) if rank is None else nn.Sequential(nn.Linear(d, rank, bias=False), nn.Linear(rank, d))
    def forward(s, x0, x): return x0 * s.f(x) + x
class CrossNet(nn.Module):
    def __init__(s, layers): super().__init__(); s.l = nn.ModuleList(layers)
    def forward(s, x0):
        x = x0
        for l in s.l: x = l(x0, x)
        return x
def mlp(d, h, n): L = []; [L.extend([nn.Linear(d if i == 0 else h, h), nn.ReLU()]) for i in range(n)]; return nn.Sequential(*L)
size = lambda m: sum(p.numel() for p in m.parameters())

def cross_only():
    """a. 只考乘法：10 个特征，目标是若干项的乘积。"""
    r = np.random.default_rng(0); X = torch.tensor(r.uniform(-1, 1, (24000, 10)), dtype=torch.float32)
    tasks = {"二阶 x1x2": X[:, 0] * X[:, 1], "二阶 5 项之和": sum(X[:, 2 * i] * X[:, 2 * i + 1] for i in range(5)), "三阶 x1x2x3": X[:, 0] * X[:, 1] * X[:, 2]}
    for nm, y in tasks.items():
        y = y / y.std(); out = []
        for lab, make in (("MLP 64×2", lambda: nn.Sequential(mlp(10, 64, 2), nn.Linear(64, 1))), ("MLP 256×2", lambda: nn.Sequential(mlp(10, 256, 2), nn.Linear(256, 1))),
                          ("V1 两层", lambda: nn.Sequential(CrossNet([CrossV1(10) for _ in range(2)]), nn.Linear(10, 1))), ("V2 一层", lambda: nn.Sequential(CrossNet([CrossV2(10)]), nn.Linear(10, 1))), ("V2 两层", lambda: nn.Sequential(CrossNet([CrossV2(10) for _ in range(2)]), nn.Linear(10, 1)))):
            torch.manual_seed(0); m = make(); opt = torch.optim.Adam(m.parameters(), 5e-3); g = np.random.default_rng(1); S = 2500
            for i in range(S):
                for q in opt.param_groups: q["lr"] = 5e-3 * (1 - i / S)
                b = torch.as_tensor(g.integers(0, 20000, 256)); loss = F.mse_loss(m(X[b]).squeeze(1), y[b]); opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad(): out.append(f"{lab}（{size(m)}）{F.mse_loss(m(X[20000:]).squeeze(1), y[20000:]).sqrt().item():.4f}")
        print(f"{nm}  误差：" + "  ".join(out), flush=True)

def auc(s, y): o = np.argsort(np.argsort(s)) + 1; p = y == 1; return (o[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum())
F_, C = 8, 40                                                               # 8 个类别字段，各 40 种取值
def clicks(n, seed):
    w = np.random.default_rng(7); v = w.normal(size=(F_, C, 4)); a = w.normal(size=(F_, C)) * .35; r = np.random.default_rng(seed); X = r.integers(0, C, (n, F_)); e = lambda f: v[f, X[:, f]]
    z = sum(a[f, X[:, f]] for f in range(F_)) + .45 * ((e(0) * e(1)).sum(1) + (e(2) * e(3)).sum(1)) + .25 * (e(4) * e(5) * e(6)).sum(1) - 1; return torch.tensor(X), torch.tensor((r.random(n) < 1 / (1 + np.exp(-z))).astype(np.float32)), z
class Ctr(nn.Module):
    def __init__(s, kind, k=8):
        super().__init__(); d = F_ * k; s.kind = kind; s.e = nn.Embedding(F_ * C, k); nn.init.normal_(s.e.weight, 0, .1); s.lin = nn.Embedding(F_ * C, 1); nn.init.zeros_(s.lin.weight); s.off = torch.arange(F_) * C
        cr = {"低秩": lambda: CrossV2(d, 16), "V1": lambda: CrossV1(d), "V2": lambda: CrossV2(d)}; s.cross = next((CrossNet([f(), f()]) for n, f in cr.items() if n in kind), None)
        s.deep = mlp(d, 64, 2) if "MLP" in kind else None; s.out = nn.Linear(64 if s.deep else d, 1)
    def forward(s, X):
        i = X + s.off; first = s.lin(i).sum(1); x = s.e(i).flatten(1)
        if s.kind == "只有一阶": return first.squeeze(1)
        if s.cross: x = s.cross(x)
        if s.deep: x = s.deep(x)
        return (first + s.out(x)).squeeze(1)
def ctr():
    """b. 点击率：两组二阶交叉加一组三阶交叉，外加各字段自己的影响。"""
    Xe, ye, z = clicks(60000, 99); print(f"真实概率的 AUC {auc(z, ye.numpy()):.4f}")
    for n in (50000, 400000):
        X, y, _ = clicks(n + 20000, 1); Xv, yv = X[n:], y[n:].numpy()
        for kind in ("只有一阶", "MLP", "V1", "V2", "低秩 V2", "V2 → MLP"):
            R = []
            for seed in range(2):
                torch.manual_seed(seed); m = Ctr(kind); emb = [p for k_, p in m.named_parameters() if k_.startswith(("e.", "lin."))]; rest = [p for k_, p in m.named_parameters() if not k_.startswith(("e.", "lin."))]
                opt = torch.optim.AdamW([{"params": emb, "weight_decay": .02}, {"params": rest, "weight_decay": .01}], 3e-3); g = np.random.default_rng(seed); best = (0, 0)
                for i in range(2400):
                    b = torch.as_tensor(g.integers(0, n, 1024)); loss = F.binary_cross_entropy_with_logits(m(X[b]), y[b]); opt.zero_grad(); loss.backward(); opt.step()
                    if i % 200 == 199:
                        with torch.no_grad(): best = max(best, (auc(m(Xv).numpy(), yv), auc(m(Xe).numpy(), ye.numpy())))
                R.append(best[1])
            print(f"样本 {n:6d}  {kind:9s} 参数（不含向量表）{size(m) - m.e.weight.numel() - m.lin.weight.numel():6d}  AUC {np.mean(R):.4f} ± {np.std(R):.4f}", flush=True)
    with torch.no_grad():                                                   # 看 W 的分块大小：哪两个字段在交互
        torch.manual_seed(0); m = Ctr("V2"); opt = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=.01)
    for i in range(2000): b = torch.randint(0, n, (1024,)); loss = F.binary_cross_entropy_with_logits(m(X[b]), y[b]); opt.zero_grad(); loss.backward(); opt.step()
    W = m.cross.l[0].f.weight.detach().view(F_, 8, F_, 8).pow(2).sum((1, 3)).sqrt(); W = W + W.T; pr = sorted(((W[i, j].item(), i + 1, j + 1) for i in range(F_) for j in range(i)), reverse=True)
    print("第一层 W 最强的字段对：" + "  ".join(f"({j},{i}) {v:.2f}" for v, i, j in pr[:6]) + f"  其余平均 {np.mean([p[0] for p in pr[6:]]):.2f}")

if __name__ == "__main__":
    {"a": cross_only, "b": ctr}[sys.argv[1]]() if sys.argv[1:] else (cross_only(), ctr())
```

单线程 CPU 上约 6 分钟，可用参数 a、b 分别运行。

**a. 只考乘法**。10 个特征，误差以目标的标准差为单位：

| 目标 | 宽 64 的 MLP（4929 参数） | 宽 256 的 MLP（68865） | V1 两层（51） | V2 一层（121） | V2 两层（231） |
| --- | --- | --- | --- | --- | --- |
| 一项二阶 | 0.0110 | 0.0155 | **0.0000** | **0.0000** | 0.0137 |
| 五项二阶之和 | 0.0616 | 0.0319 | 0.8339 | **0.0001** | 0.0100 |
| 一项三阶 | 0.0291 | 0.0213 | 0.7746 | 1.0337 | **0.0026** |

- V1 只能处理最简单的情形。五项不同的交叉同时存在时完全失败，因为每层只有一个标量。
- V2 一层学不会三阶，误差为 1，等于没学。**层数必须够**。
- 层数过多也有小代价：二阶任务上两层不如一层。

**b. 点击率**。8 个类别字段，真实规律含两对二阶交叉和一组三阶交叉，理论上限 AUC 0.8255：

| 模型 | 参数（不含向量表） | 5 万样本 | 40 万样本 |
| --- | --- | --- | --- |
| 只有一阶 | 65 | 0.7262 | 0.7297 |
| MLP | 8385 | 0.7465 | 0.7947 |
| 交叉 V1，两层 | 321 | 0.7424 | 0.7551 |
| 交叉 V2，两层 | 8385 | **0.7619** | **0.8047** |
| 低秩 V2（秩 16） | 4289 | 0.7559 | 0.8025 |
| V2 → MLP 串联 | 16705 | 0.7426 | 0.8034 |

- **V2 两种规模下都最好**，与参数量相同的 MLP 相比分别高 0.015 和 0.010。
- **低秩版参数减半，只损失 0.002 到 0.006**。
- **串联 MLP 没有额外帮助**，小样本时还过拟合。这份数据只有乘法，没有需要折线的成分，真实数据通常两者都有。
- **W 确实能读出规律**。真实有交叉的字段是 (1,2)、(3,4) 和三元组 (5,6,7)。学到的第一层 W 中，(1,2) 为 9.02，(3,4) 为 8.98，其余字段对平均 2.81。三阶交叉不明显：(5,6) 为 4.09，与无关的 (6,8) 差不多。

## 实验结论

- 论文在 Criteo 上认真调参后比较：DCN V2 的 AUC 为 0.8115，低秩混合版 0.8112，普通深层网络 0.8098，xDeepFM 0.8099 而计算量是数倍。**差距只有 0.0017**，但在这个领域，0.001 已被视为有意义。
- 完整调参后，普通深层网络与许多专门的交叉模型相差无几，说明以往一些优势来自基线没调好。
- 谷歌的生产模型上，离线损失相对改善 0.6%。加一层交叉层，胜过再加一层同样大小的 ReLU 层（0.19% 对 0.15%）。
- 实用经验：交叉层放在输入与隐藏层之间，一到两层就能得到大部分收益；秩取输入维度的四分之一，基本不损失精度。

## 用在流失预测时

1. 类别字段多、取值多时，它是值得一试的神经基线。只有几十个数值列时，[提升树](../00-foundations/gbdt.md)的切分已经在做交叉。
2. 训练后按字段分块查看 $W$ 的大小，可以找出重要的字段对，再人工加进树模型。
3. 数值列要先标准化并截断极端值。每多一层就多乘一次，长尾数值会被放大。

## 注意

1. 所有结果都建立在良好的向量表上。类别取值很少见时，瓶颈在向量而不在交叉。
2. $W$ 的大小受向量尺度影响，比较前要保证各字段的向量长度相近。
3. 层数加深后，高阶项增长很快，学习率通常要调低。

## 在谱系中的位置

它是特征交叉这条线的代表。[OneTrans](onetrans.md) 把它当作基线的部件，[NuFormer](nuformer.md) 用它融合表格特征，[RankMixer](rankmixer.md) 则用换位和大型前馈层取代显式交叉。[FAT](fat.md) 用注意力表达字段之间的强度，相当于给 $W$ 分块。表格领域的对应做法是 [FT-Transformer](../20-tabular/ft-transformer.md)。

## 自测

1. 为什么每层都乘 $x_0$ 而不是乘 $x_l$ 自己？
2. 两层交叉最高得到几阶？要四阶需要几层？
3. 离线 AUC 只提升 0.001，值得上线吗？

<details>
<summary>参考答案</summary>

1. 乘 $x_0$ 每层只增加一阶，各阶都保留，增长可控。乘自己阶数会翻倍，数值容易爆炸，也会跳过中间的阶数。
2. 三阶。四阶需要三层。
3. 看规模和成本。先确认差距大于不同随机种子的波动，再用线上实验判断。

</details>

## 参考资料

- DCN V2：[arXiv:2008.13535](https://arxiv.org/pdf/2008.13535)

---

上一篇：[LONGER 与 HyFormer](longer-hyformer.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[RankMixer](rankmixer.md)
