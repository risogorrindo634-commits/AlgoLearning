# 关系型深度学习：直接在多张表上学习

> **一句话**：业务数据库有很多张表。传统做法先手工汇总成一张宽表，再训练树模型。关系型深度学习把外键当作边，让网络自己沿着表与表的关系去取信息。

- 家族：表格
- 时间：Relational Transformer 2025；KumoRFM-2 2026
- 原文：[Relational Transformer](https://arxiv.org/abs/2510.06377) · [KumoRFM-2](https://arxiv.org/abs/2604.12596)

## 要解决什么问题

预测流失要用到用户表、订单表、商品表、客服表。[GBDT](../00-foundations/gbdt.md) 只接受一行一个样本，所以要先写聚合：近 30 天订单数、平均金额、最近一次登录……这一步有三个毛病：

1. **费人力**。每个任务都要重新想、重新写。
2. **丢信息**。“买到的商品评分低”这类线索隔着两张表，不特意去写就不会有。
3. **容易泄漏**。漏写一个时间条件，就会把预测日之后的数据算进来。

关系型深度学习的想法是：**数据库本身就是一张图**。每一行是一个节点，外键是边。网络直接在图上学习该汇总什么。

## 推导

### 第一步：从用户出发取一张小图

不可能把整个数据库放进网络。对每个要预测的用户，从他的那一行出发，沿外键一跳一跳地取：

- 沿外键**往上**（订单指向的商品）：只有一行，总是取。
- 沿外键**往下**（指向用户的订单）：可能有很多，最多取 $w$ 行。
- 晚于预测时点的行，一律不取。

直到取满 $L$ 个格子为止。

[▶ 动图：从一位用户出发，沿外键取出一张小图](../../demos/rel-context.html)

1. 播放。第一跳取到预测日之前最近的 4 单，第二跳取到这些订单的 3 件商品，共 24 个格子。
2. 走 3 跳，会取到买过同样商品的其他人的订单，格子增加到 42 个。跳数越多，增长越快。
3. 勾选“忘记检查时间”，有 2 单来自未来。**时间检查写在取数的地方，一次写对，所有任务都不会漏**。

### 第二步：为什么跳数重要

[▶ 动图：压平成一行，会丢掉什么](../../demos/rel-flatten.html)

1. 播放。只看用户表 AUC 0.62，加上订单统计 0.72，再加上商品信息 0.91。
2. 把商品评分的作用调到 0，第二跳就没有收益。
3. 调到 3，两跳的 AUC 升到 0.95。

手工聚合也可以做到两跳，前提是有人想到要去写。

### 第三步：一个格子一个 Token

Relational Transformer（下称 RT）把每个格子变成一个 Token：

```math
e=\underbrace{f_{\text{类型}}(\text{值})}_{\text{数值先标准化}}+\ W\cdot\mathrm{TextEnc}(\text{“订单表的金额”})
```

列的身份来自**列名和表名的文字**，而不是编号。换一个数据库，只要名字有意义，模型就能猜到大概的含义。这是跨库使用的基础。

要预测的目标也是表里的一格，只是把值遮住。于是分类、回归、补缺失值都变成同一件事：**猜被遮住的格子**。

### 第四步：四种注意力

外键的结构用注意力的遮罩表达。设 $q$ 是当前格子， $c$ 是被读取的格子：

| 注意力 | $c$ 满足什么条件 | 作用 |
| --- | --- | --- |
| 列 | 与 $q$ 同一张表、同一列 | 比较：我的金额比别人高吗 |
| 特征 | 同一行，或 $q$ 所在行指向的父行 | 合并一行的信息，取商品的属性 |
| 邻居 | 所在行指向 $q$ 的行 | 汇总：这位用户的所有订单 |
| 全部 | 小图里的任何格子 | 兜底 |

一层里依次做前三种和“全部”注意力，再过前馈层。“邻居”注意力就是可以学习的聚合，代替了手写的求和与平均。

[▶ 动图：四种注意力：每个格子能看到谁](../../demos/rel-masks.html)

1. 播放。以用户的年龄为当前格子：列注意力只读到自己，特征注意力读到同一行，邻居注意力读到三张订单的格子。
2. 换成“订单甲的金额”：列注意力读到另外两单的金额，特征注意力读到用户和商品甲。
3. 取消“全部”注意力。只用前三种，一层之内仍能间接读到全部 12 个格子。

行与行之间没有位置编码。行的先后只通过日期这一格体现。

### 第五步：预训练与零样本

在多个数据库上遮住格子让模型猜，再用到没见过的数据库上。预测时，把**同一任务的历史标签**也作为一张表放进小图：上个月流失了没有、别的用户流失了没有。模型不更新参数，靠这些上下文作答。

### KumoRFM-2 的不同之处

- 分两阶段。先在每张表内部做列与行的交替注意力，每行压成一个向量；再沿外键在行之间传递，并让不同样本互相参考。
- 目标一开始就输入，表内的汇总因此知道“要预测什么”，能保留有关的部分。
- 上下文里可以放约 1 万个带标签的样本，并按时间切片。
- 预训练混合了合成数据与真实数据库。数量、参数规模和算力都没有公开。

## 图解

```mermaid
flowchart TB
    DB[("用户 / 订单 / 商品<br/>三张表")] -->|"传统"| FE["手写聚合"] --> W["一张宽表"] --> G["树模型"]
    DB -->|"关系型深度学习"| S["从用户出发，沿外键取小图<br/>只取预测日之前"]
    S --> T["每个格子一个 Token<br/>值 + 列名的文字向量"]
    T --> A["列注意力"] --> B["特征注意力"] --> C["邻居注意力"] --> D["全部注意力"]
    D -->|"重复多层"| A
    D --> O["猜出被遮住的格子"]
```

## 手算例子

用户甲有两单，分别买了商品 P（评分 4.5）和 Q（评分 2.0）。

- **一跳聚合**：订单数 2。看不到评分。
- **两跳聚合**：平均评分 $(4.5+2.0)/2=3.25$。
- **用注意力聚合**：假设网络认为较近的一单（Q）更重要，权重 0.8 和 0.2，结果是 $0.8\times2.0+0.2\times4.5=2.5$。

权重由网络根据日期、金额、评分一起决定，不用人来写“近 7 天”还是“近 30 天”。

信息分两步到达用户：先由特征注意力把商品评分带到订单，再由邻居注意力把订单汇总到用户。

## 从零实现

```python
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
torch.set_num_threads(1); NP, MAXO, LAB = 300, 8, 3                         # 300 件商品；每人最多看最近 8 单和 3 个过去的标签

def database(nu, seed):
    """三张表：用户（年龄、渠道）、商品（价格、评分）、订单（用户、商品、金额、时间）。买到低分商品多的人更容易流失，这条线索在两跳之外。"""
    r = np.random.default_rng(seed); price, qual = r.normal(size=NP), r.normal(size=NP); age, ch = r.normal(size=nu), r.integers(0, 2, nu) * 2. - 1; taste, act = r.normal(size=nu), np.exp(r.normal(size=nu) * .6); rows = []
    for u in range(nu):
        n = min(r.poisson(9 * act[u]) + 1, 40); t = np.sort(r.uniform(0, 100, n)); C = r.integers(0, NP, (n, 6)); p = (.9 * taste[u] * qual[C] + r.gumbel(size=(n, 6))).argmax(1); it = C[np.arange(n), p]; rows.append(np.c_[np.full(n, u), it, price[it] + .3 * r.normal(size=n), t])
    return dict(U=np.c_[age, ch], P=np.c_[price, qual], O=np.concatenate(rows), z=r.normal(size=nu))
def label(D, T, seed):
    """在时点 T 预测之后是否流失：看最近 30 天买到的商品评分、购买次数，再加这个人固有的倾向。"""
    O, r = D["O"], np.random.default_rng(seed); m = (O[:, 3] < T) & (O[:, 3] >= T - 30); u, q = O[m, 0].astype(int), D["P"][O[m, 1].astype(int), 1]; n = np.bincount(u, minlength=len(D["U"])); a = np.bincount(u, q, len(D["U"])) / np.maximum(n, 1); s = -.3 - 1.6 * a - .35 * (n - 3) + .3 * D["U"][:, 0] + 1. * D["z"]; return (r.random(len(s)) < 1 / (1 + np.exp(-s))).astype(int)
COL = ["目标", "年龄", "渠道", "金额", "多久以前", "价格", "评分"]; TAB = [0, 1, 1, 2, 2, 3, 3]
def context(D, T, labels):
    """从每位用户出发取子图：用户行 → 最近的订单（只取 T 之前）→ 每单指向的商品。每个格子一个 Token。返回 值、列、行号、父行号。"""
    O, nu = D["O"], len(D["U"]); O = O[O[:, 3] < T]; O = O[np.lexsort((O[:, 3], O[:, 0]))]; end = np.searchsorted(O[:, 0], np.arange(nu), "right"); st = np.searchsorted(O[:, 0], np.arange(nu)); S = 3 + LAB * 2 + MAXO * 4; V, C, R, P = np.zeros((nu, S)), np.zeros((nu, S), int), np.full((nu, S), -1), np.full((nu, S), -9)
    V[:, 1:3] = D["U"]; C[:, :3] = [0, 1, 2]; R[:, 0] = 99; P[:, 0] = 0; R[:, 1:3] = 0                    # 行 99 是待预测的任务行，它指向用户行 0
    for j, (Tj, y) in enumerate(labels): a = 3 + 2 * j; V[:, a], V[:, a + 1] = y * 2 - 1, (T - Tj) / 30; C[:, a:a + 2] = [0, 4]; R[:, a:a + 2] = 100 + j; P[:, a:a + 2] = 0
    for u in range(nu):
        for j, o in enumerate(O[max(st[u], end[u] - MAXO):end[u]][::-1]):
            a = 3 + LAB * 2 + 4 * j; it = int(o[1]); V[u, a:a + 4] = [o[2], (T - o[3]) / 30, *D["P"][it]]; C[u, a:a + 4] = [3, 4, 5, 6]; R[u, a:a + 2] = 1 + j; R[u, a + 2:a + 4] = 200 + it; P[u, a:a + 2] = [0, 0]; P[u, a + 2:a + 4] = -9
    PI = np.full((nu, S), -8)                                                # 订单行同时指向用户（行 0）和商品
    for j in range(MAXO): a = 3 + LAB * 2 + 4 * j; PI[:, a] = PI[:, a + 1] = np.where(R[:, a] > 0, R[:, a + 2], -8)
    return tuple(torch.tensor(x) for x in (V.astype(np.float32), C, R, P, PI))
class RT(nn.Module):
    """关系 Transformer：四种注意力各管一种连接。"""
    KINDS = ("列", "特征", "邻居", "全部")
    def __init__(s, use=KINDS, d=48, layers=2):
        super().__init__(); s.use = use; s.v = nn.Linear(1, d); s.c, s.t = nn.Embedding(7, d), nn.Embedding(4, d); s.mask = nn.Parameter(torch.randn(d) * .1); s.a = nn.ModuleList([nn.ModuleDict({k: nn.ModuleList([nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)]) for k in use}) for _ in range(layers)]); s.f = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) for _ in range(layers)]); s.o = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1)); s.register_buffer("tab", torch.tensor(TAB))
    def forward(s, B):
        V, C, R, P, PI = B; ok = R >= 0; h = s.v(V[..., None]) + s.c(C) + s.t(s.tab[C]); h = torch.cat([(s.mask + s.c(C[:, 0]) + s.t(s.tab[C[:, 0]]))[:, None], h[:, 1:]], 1); r, c = R[:, :, None], R[:, None]
        M = {"列": C[:, :, None] == C[:, None], "特征": (r == c) | (P[:, :, None] == c) | (PI[:, :, None] == c), "邻居": (P[:, None] == r) | (PI[:, None] == r), "全部": torch.ones(1, 1, 1, dtype=torch.bool)}; b, n, d = h.shape
        for A, f in zip(s.a, s.f):
            for k in s.use: ln, qkv, o = A[k]; q, K, v = qkv(ln(h)).view(b, n, 3, 4, d // 4).permute(2, 0, 3, 1, 4); m = (M[k] & ok[:, None])[:, None]; h = h + o((F.scaled_dot_product_attention(q, K, v, attn_mask=m | torch.eye(n, dtype=torch.bool))).transpose(1, 2).reshape(b, n, d))
            h = h + f(h)
        return s.o(h[:, 0])[:, 0]
def auc(s, y): o = np.argsort(np.argsort(s)) + 1; p = y == 1; return (o[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum())
def feats(D, T, labels, hop):
    O, nu = D["O"], len(D["U"]); X = [D["U"]] + ([np.stack([y for _, y in labels], 1)] if hop >= 1 else [])
    for w in (30, 100) if hop >= 1 else ():
        m = (O[:, 3] < T) & (O[:, 3] >= T - w); u = O[m, 0].astype(int); n = np.bincount(u, minlength=nu); g = lambda v: np.bincount(u, v, nu) / np.maximum(n, 1); X += [n, g(O[m, 2]), g(O[m, 3])] + ([g(D["P"][O[m, 1].astype(int), 1]), g(D["P"][O[m, 1].astype(int), 0])] if hop == 2 else [])
    return np.column_stack(X)
def setup(nu, seed): D = database(nu, seed); ts = (55., 70., 85.); return D, {T: label(D, T, seed + 7 + i) for i, T in enumerate((10., 25., 40., *ts))}
def pastlabels(Y, T): return [(t, Y[t]) for t in (T - 15, T - 30, T - 45)]
def cat(L): return tuple(torch.cat(x) for x in zip(*L))
def run(use, tr, va, te, seed, epochs=8, init=None, drop=None):
    torch.manual_seed(seed); m = RT(use) if use else RT(); best = (0, None)
    if init: m.load_state_dict(init)
    def hide(B):
        if drop is None: return B
        V, C, R, P, PI = (x.clone() for x in B); R[:, 3:3 + 2 * LAB] = -1; return V, C, R, P, PI
    pred = lambda B: torch.cat([m(tuple(x[a:a + 1000] for x in hide(B))) for a in range(0, len(B[0]), 1000)]).detach().numpy()
    if epochs == 0: return auc(pred(te[0]), te[1]), m
    n = len(tr[1]); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=.01); y = torch.tensor(tr[1], dtype=torch.float32); st = max(epochs, 1200 * 64 // n // 1) if n < 2000 else epochs
    for ep in range(min(st, 60)):
        for b in torch.randperm(n).split(64): l = F.binary_cross_entropy_with_logits(m(hide(tuple(x[b] for x in tr[0]))), y[b]); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
        with torch.no_grad(): a = auc(pred(va[0]), va[1])
        if a > best[0]: best = (a, {k: v.clone() for k, v in m.state_dict().items()})
    m.load_state_dict(best[1])
    with torch.no_grad(): return auc(pred(te[0]), te[1]), m
if __name__ == "__main__":
    D, Y = setup(3000, 0); DE, YE = setup(4000, 50); T = 85.; tr = (cat([context(D, t, pastlabels(Y, t)) for t in (55., 70.)]), np.r_[Y[55.], Y[70.]]); va = (context(D, T, pastlabels(Y, T)), Y[T]); te = (context(DE, T, pastlabels(YE, T)), YE[T]); print(f"流失比例 {te[1].mean():.3f}", flush=True)
    for hop, nm in enumerate(("只用用户表", "加订单统计与过去标签（一跳）", "再加商品统计（两跳）")):
        f = lambda D, Y, t: feats(D, t, pastlabels(Y, t), hop); print(f"提升树，{nm:16s} AUC {auc(HistGradientBoostingClassifier(max_iter=150, learning_rate=.05, max_leaf_nodes=12, random_state=0).fit(np.r_[f(D, Y, 55.), f(D, Y, 70.)], tr[1]).predict_proba(f(DE, YE, T))[:, 1], te[1]):.3f}", flush=True)
    K = RT.KINDS
    for nm, use, dr in (("四种注意力", K, None), ("去掉“列”", K[1:], None), ("去掉“特征”", ("列", "邻居", "全部"), None), ("去掉“邻居”", ("列", "特征", "全部"), None), ("去掉“全部”", K[:3], None), ("只用“全部”", ("全部",), None), ("不给过去的标签", K, 1)):
        R = [run(use, tr, va, te, s, drop=dr) for s in range(2)]; print(f"关系 Transformer，{nm:8s} AUC {np.mean([r[0] for r in R]):.3f}（{' / '.join(f'{r[0]:.3f}' for r in R)}）", flush=True)
```

三张表：用户、商品、订单，另有过去 3 次的流失标签。流失取决于最近 30 天买到的**商品评分**（两跳之外）、购买次数和用户固有的倾向。3000 位用户训练，另外 4000 位测试，单线程 CPU 约 40 分钟，2 个随机种子。这是有监督训练的缩小版，**没有做跨库预训练**。

| 做法 | AUC |
| --- | --- |
| 提升树，只用用户表 | 0.535 |
| 提升树，加订单统计与过去标签（一跳） | 0.713 |
| 提升树，再加商品统计（两跳） | 0.800 |
| 关系 Transformer，四种注意力 | **0.803** |
| 去掉“列” | 0.802 |
| 去掉“特征” | 0.799 |
| 去掉“邻居” | 0.791 |
| 去掉“全部” | 0.752（两个种子 0.783 / 0.721） |
| 只用“全部”，不给任何结构 | 0.766 |
| 四种注意力，但不给过去的标签 | 0.788 |

- **跳数决定了大部分差距**：0.535、0.713、0.800。每多用上一层表，收益都远大于换模型。
- **关系 Transformer 追平了手工特征，没有明显超过**。要注意手工特征占了便宜：窗口取 30 天，正好是生成数据时用的窗口，现实中没有人事先知道。
- **表结构有用**。只有“全部”注意力时，模型要自己猜哪些格子属于同一行，AUC 只有 0.766；告诉它结构后到 0.803。
- **单独去掉前三种中的一种影响很小**，因为“全部”注意力可以补位。去掉“全部”反而降得最多，而且两个种子相差很大。论文在零样本回归上得到相反的结果，去掉它略有提升。两边的规模和任务都不同。
- **过去的标签有帮助**，0.788 到 0.803。用户固有的倾向在其他列里看不到，只能从过去的结果推断。

## 实验结论

- **RT 零样本**：在 RelBench 上，从没见过目标数据库时，分类平均 AUC 69.7，“用该用户历史标签的平均值”这个简单基线是 66.7。约为有监督结果的 93%，参数只有 2200 万。
- **微调之后**：分类 AUC 77.2，不预训练直接训练 76.1，图网络 RelGNN 77.1，**分类上没有拉开差距**。回归的 R² 是 33.2，不预训练 28.4，提升明显。
- **历史标签最关键**：零样本时去掉用户自己的历史标签，AUC 从 70.1 掉到 53.8，几乎等于瞎猜。去掉别人的标签则没有影响。
- **列名的作用小于预期**：把列名打乱，70.1 只降到 69.5。
- **四种注意力**：在回归上，去掉列注意力，零样本 R² 从 22.8 降到 11.9；去掉“全部”注意力反而升到 23.7。分类上去掉哪一种都影响不大。
- **KumoRFM-2**：RelBench 二分类平均 AUC 79.6，RelGNN 78.1，“自动聚合 + LightGBM” 75.6，只用用户表的 LightGBM 63.7。这些数字由提供商业产品的团队自己报告。
- **手工聚合仍然不差**：上一行的 75.6 对 63.7 说明，多数收益来自“用上其他表”，模型换成神经网络是其次。

## 用在流失预测时

1. 先做一个对照：只用用户表、加一跳聚合、加两跳聚合，各训练一个树模型。如果两跳没有提升，关系型模型也很难有。
2. 表多、任务多、每个任务都要重新写特征的团队，收益最大。只有一两张表时，手写聚合更快。
3. 每张事件表都要有可靠的**发生时间**，还要有**入库时间**。迟到的数据用发生时间过滤，仍然会泄漏。
4. 把用户过去的流失标签放进输入。论文和上面的实验都说明它很有用。
5. RT 不能直接用于推荐或预测“会买哪件商品”，论文说明了这一点。推荐见 [用户行为](../30-user-behavior/README.md) 一族。

## 注意

1. 随机挑选子行还是取最近的行，对时间敏感的任务影响很大，要按任务来定。
2. 热门商品连着几万条订单，走到第三跳时必须限制宽度。
3. RT 不区分指向同一张表的多个外键，例如转账的付款人与收款人，论文列为不足。
4. 线上每次预测都要取一张小图，瓶颈常常在数据库，不在模型。

## 在谱系中的位置

它是表格模型从一张表走向多张表的一步。单表的上下文学习见 [TabPFN](tabpfn.md)、[TabICL](tabicl.md) 和 [TabDPT](tabr-tabdpt.md)。把一行看成一个节点、一条外键看成一条边，就是一张[异质图](../80-graph/hetero-graph.md)，那一族从图的角度讲同一件事。时间切分的原则与 [时间漂移](temporal-shift.md) 相同。

## 自测

1. 手工聚合和邻居注意力，本质区别在哪里？
2. 为什么用列名的文字，而不是给每一列一个编号？
3. 小图里为什么要排除预测时点之后的行，而不是只排除之后的标签？

<details>
<summary>参考答案</summary>

1. 都是把多行汇总成一行。手工聚合的窗口和权重由人写死；注意力的权重由数据决定，还可以同时参考多列。
2. 编号换一个数据库就失去意义，文字可以迁移到没见过的列。
3. 之后的行本身就透露结果。流失用户在预测日之后没有订单，只要看到“之后有没有订单”，就等于看到答案。

</details>

## 参考资料

- Relational Transformer：[arXiv:2510.06377](https://arxiv.org/pdf/2510.06377)
- KumoRFM-2：[arXiv:2604.12596](https://arxiv.org/pdf/2604.12596)

---

上一篇：[TabR、TabDPT、LimiX](tabr-tabdpt.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[PinnerFormer](../30-user-behavior/pinnerformer.md)
