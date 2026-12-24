# TS2Vec 与 SCARF：对比学习的两种“另一个版本”

> **一句话**：对比学习要给同一个样本造出两个版本，让它们互相认得。TS2Vec 用不同的上下文，SCARF 用别人的列值。造得好不好，决定模型学到什么。

- 家族：自监督
- 时间：TS2Vec 2021，发表于 AAAI 2022；SCARF 2021，发表于 ICLR 2022
- 原文：[TS2Vec](https://arxiv.org/abs/2106.10466) · [SCARF](https://arxiv.org/abs/2106.15147)

## 要解决什么问题

图像可以裁剪、翻转、改颜色，内容不变。时间序列和表格没有这样现成的操作：

- 序列翻转之后，上升变成下降，含义完全变了。
- 表格里把“年龄”加一点噪声可以，把“城市编号”加一点噪声就没有意义。

两篇论文给出了简单而通用的答案。

## 对比学习的公式

一批 $N$ 个样本，每个有两个版本，编码后得到 $z_i,z_i'$：

```math
\mathcal L=-\frac1N\sum_i\ln\frac{\exp(\mathrm{sim}(z_i,z_i')/\tau)}{\sum_j\exp(\mathrm{sim}(z_i,z_j')/\tau)}
```

这就是一道 $N$ 选 1 的选择题：在一批样本里找出自己的另一个版本。温度 $\tau$ 越小，越计较最像的那几个错误选项。

## 推导：SCARF

### 第一步：换成别人的值

对每一行，随机挑 60% 的列，每列都从**整个数据集的同一列**里随机取一个值填上。这叫从边缘分布采样。

[▶ 动图：给一行数据造“另一个版本”](../../demos/ts2-corrupt.html)

1. 逐步播放。橙色是被替换的列，右图看替换后落在哪里。换成别人的值，四千次里没有一次超出真实范围。
2. 改动办法换成“换成 0”，40% 超出范围，因为收入为 0 的用户并不存在。模型一眼就能看出哪里被改。
3. 换成“加正态噪声”，25% 超出范围。噪声大小还要逐列调整。
4. 但右图也说明问题：替换后的点可能落在没有数据的区域。每一列都合理，**搭配却不一定合理**。

这样做不需要知道列的含义，数值和类别都能用。

### 第二步：只改一边

SCARF 只改动一个版本，另一个保持原样。论文发现两边都改反而更差。改动比例在 50% 到 80% 之间都差不多。

### 第三步：它到底学到了什么

要从剩下 40% 的列认出原来那行，模型必须知道**列与列之间的关系**：看到登录少、投诉多，推断消费大概也低。如果各列互相独立，剩下的列就没有线索，预训练自然学不到什么。实验里会验证这一点。

## 推导：TS2Vec

### 第一步：正例是“同一时刻，不同上下文”

从一条序列随机截两段有重叠的部分。重叠处的每个时刻，在两段里看到的前后文不同，但应该得到相同的向量。

[▶ 动图：同一时刻，换了上下文也要认得](../../demos/ts2-crop.html)

1. 播放，绿点是同一时刻。它在第一段里左边有 14 步，在第二段里左边一步都没有。
2. 把第二段的起点调到 30，重叠从 30 步减少到 14 步，可用的比较变少。
3. 同时，网络在投影之后随机把一半时刻的向量清零，进一步制造差别。清零的是向量，不是原始数值，因为原始数值里的 0 可能有真实含义。

### 第二步：两个方向的负例

- **时间方向**：同一条序列里的其他时刻。学到随时间的变化。
- **样本方向**：同一时刻的其他序列。学到个体之间的差别。

两种损失相加。

### 第三步：逐级合并

把相邻两个时刻的向量取最大值，合并成一个，再算一次同样的损失，直到只剩一个时刻：

[▶ 动图：逐级合并，粗细都要对得上](../../demos/ts2-hier.html)

1. 播放。突发事件的数值 2.45 一直保留到最顶层，最后一层代表整条序列。
2. 合并办法换成“取平均”，顶层只剩 0.59，与没有突发时一样，短事件消失了。
3. 移动突发事件的位置，它在每一层都沿着一条路径向上走。

于是同一个模型可以给出任意粒度的向量：单个时刻、一段时间、整条序列，后者只要取最大值。

## 图解

```mermaid
flowchart TB
    subgraph S["SCARF：表格"]
        X["一行"] --> E1["编码器"]
        X --> C["60% 的列<br/>换成别人的值"] --> E2["同一个编码器"]
        E1 --> L1["在一批里认出自己"]
        E2 --> L1
    end
    subgraph T["TS2Vec：序列"]
        Y["一条序列"] --> A["裁剪一 + 随机清零"] --> F1["膨胀卷积"]
        Y --> B["裁剪二 + 随机清零"] --> F2["同一个网络"]
        F1 --> L2["重叠时刻两两对齐"]
        F2 --> L2
        L2 --> P["合并相邻时刻<br/>再比一次"] --> L2
    end
```

## 手算例子

**损失**。三个候选的相似度是 0.9（自己）、0.1、0。

- $\tau=1$（SCARF 的设置）： $e^{0.9}/(e^{0.9}+e^{0.1}+1)=2.46/4.57=0.54$，损失 0.62。
- $\tau=0.1$： $e^{9}/(e^9+e^1+1)\approx0.9995$，损失 0.0005，已经几乎没有可学的了。

**逐级合并**。 $[1,3,2,0]$ 取最大依次得到 $[3,2]$、 $[3]$；取平均依次得到 $[2,1]$、 $[1.5]$。

## 从零实现

```python
import sys, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifierCV
torch.set_num_threads(1)
def infonce(a, b, tau): a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1); return F.cross_entropy(a @ b.T / tau, torch.arange(len(a)))

# ---------- a. SCARF：表格 ----------
W0 = np.random.default_rng(42)
def table(n, seed, world):
    """30 列由 5 个隐藏因素产生（成组相关），或者彼此独立。标签由隐藏因素决定。"""
    r = np.random.default_rng(seed); A = np.random.default_rng(7).normal(size=(5, 30)); z = r.normal(size=(n, 5))
    if world == "列之间相关": X = np.tanh(z @ A / 1.5) + .4 * r.normal(size=(n, 30)); s = 1.5 * z[:, 0] * z[:, 1] + z[:, 2]
    else: X = r.normal(size=(n, 30)); s = 1.5 * X[:, 0] * X[:, 1] + X[:, 2]
    return X.astype(np.float32), (r.random(n) < 1 / (1 + np.exp(-1.5 * s))).astype(int)
enc = lambda: nn.Sequential(nn.Linear(30, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
def scarf(X, rate, how, steps=2000):
    """随机挑一部分列，换成别人在这一列的值，再要求与原来那行互相认出。"""
    torch.manual_seed(0); f, g = enc(), nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 64)); opt = torch.optim.Adam([*f.parameters(), *g.parameters()], 1e-3); X = torch.tensor(X); n = len(X)
    for _ in range(steps):
        x = X[torch.randint(0, n, (256,))]; m = torch.rand(x.shape) < rate; other = X[torch.randint(0, n, x.shape), torch.arange(30)] if how == "换成别人的值" else torch.zeros_like(x) if how == "换成 0" else x + torch.randn_like(x)
        L = infonce(g(f(x)), g(f(torch.where(m, other, x))), 1.); opt.zero_grad(); L.backward(); opt.step()
    return f
def finetune(f, X, y, seed, steps=400):
    torch.manual_seed(seed); f = copy.deepcopy(f) if f else enc(); m = nn.Sequential(f, nn.Linear(128, 2)); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); X, y = torch.tensor(X), torch.tensor(y); v = max(20, len(X) // 5); best = (9e9, None)
    for i in range(steps):
        b = torch.randint(v, len(X), (64,)); L = F.cross_entropy(m(X[b]), y[b]); opt.zero_grad(); L.backward(); opt.step()
        if i % 10 == 9:
            with torch.no_grad(): L = F.cross_entropy(m(X[:v]), y[:v]).item()
            if L < best[0]: best = (L, copy.deepcopy(m.state_dict()))
    m.load_state_dict(best[1]); return lambda Z: (lambda o: (o[:, 1] - o[:, 0]).detach().numpy())(m(torch.tensor(Z)))
def auc(s, y): o = np.argsort(np.argsort(s)) + 1; p = y == 1; return (o[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum())
def part_a():
    for world in ("列之间相关", "列之间独立"):
        U, _ = table(20000, 1, world); Z, yz = table(20000, 99, world); fs = {"SCARF，换 60%": scarf(U, .6, "换成别人的值"), "SCARF，换 20%": scarf(U, .2, "换成别人的值"), "换成 0，60%": scarf(U, .6, "换成 0"), "加噪声，60%": scarf(U, .6, "加噪声")}
        for n in (200, 1000, 5000):
            R = {k: [] for k in ("提升树", "从零训练", *fs)}
            for s in range(5):
                X, y = table(n, 100 + s, world); R["提升树"].append(auc(HistGradientBoostingClassifier(max_iter=80, learning_rate=.08, min_samples_leaf=min(20, n // 20), random_state=s).fit(X, y).predict_proba(Z)[:, 1], yz)); R["从零训练"].append(auc(finetune(None, X, y, s)(Z), yz))
                for k, f in fs.items(): R[k].append(auc(finetune(f, X, y, s)(Z), yz))
            print(f"[{world}] {n:4d} 条标签  " + "  ".join(f"{k} {np.mean(v):.3f}" for k, v in R.items()), flush=True)

# ---------- b. TS2Vec：每个时刻都有自己的向量 ----------
T = 96
def series(n, seed):
    """两类问题：整条属于哪种波形；每个时刻处于哪种状态（中途会切换）。"""
    r = np.random.default_rng(seed); c = r.integers(0, 3, n); st = np.zeros((n, T), int); t = np.arange(T)
    for i in range(n): a, b = sorted(r.integers(12, T - 12, 2)); st[i, a:b] = 1
    f = np.array([.06, .09, .13])[c]; base = np.sin(2 * np.pi * (f[:, None] * t + r.random((n, 1)))); burst = np.sin(2 * np.pi * (.3 * t + r.random((n, 1)))); x = base + .9 * st * burst + .7 * r.normal(size=(n, T)); return torch.tensor(x[:, None], dtype=torch.float32), c, st
class Enc(nn.Module):
    """先投影，再随机把一些时刻的向量清零，最后用膨胀卷积汇总上下文。"""
    def __init__(s, d=32): super().__init__(); s.i = nn.Conv1d(1, d, 1); s.c = nn.ModuleList([nn.Conv1d(d, d, 3, padding=2 ** k, dilation=2 ** k) for k in range(5)]); s.o = nn.Conv1d(d, d, 1)
    def forward(s, x, mask=0.):
        h = s.i(x); h = h * (torch.rand(len(x), 1, x.shape[-1]) >= mask)
        for c in s.c: h = h + c(F.gelu(h))
        return s.o(F.gelu(h)).transpose(1, 2)
def dual(a, b):
    """层级对比：每个尺度上，既与同一条的其他时刻比，也与同一时刻的其他序列比。"""
    tot, k = 0., 0
    while True:
        B, L, _ = a.shape; z = torch.cat([a, b], 0); s = torch.einsum("tik,tjk->tij", z.transpose(0, 1), z.transpose(0, 1)); tot = tot + ce(s)                      # 同一时刻，不同序列
        if L > 1: z = torch.cat([a, b], 1); tot = tot + ce(z @ z.transpose(1, 2))                                                                                # 同一序列，不同时刻
        k += 1
        if L == 1: return tot / k / 2
        a, b = (F.max_pool1d(v.transpose(1, 2), 2).transpose(1, 2) for v in (a, b))
def ce(s): n = s.shape[1]; s = s.masked_fill(torch.eye(n, dtype=torch.bool), -1e9); t = (torch.arange(n) + n // 2) % n; return F.cross_entropy(s.reshape(-1, n), t.repeat(len(s)))
def pre(X, how, steps=500):
    torch.manual_seed(0); m = Enc(); opt = torch.optim.AdamW(m.parameters(), 1e-3); g = np.random.default_rng(0)
    for _ in range(steps if how != "不训练" else 0):
        x = X[torch.randint(0, len(X), (32,))]; a1, a2, b1, b2 = 0, *sorted(g.integers(8, T - 40, 2)), 0; b1 = a2 + 32 + int(g.integers(0, T - a2 - 32 + 1)); b2 = T; lo, hi = a2, b1   # 两段裁剪 [a1,b1) 与 [a2,b2)，重叠部分 [lo,hi)
        if how == "TS2Vec": u, v = m(x[..., a1:b1], .5)[:, lo - a1:], m(x[..., a2:b2], .5)[:, :hi - a2]; L = dual(u, v)
        else: L = infonce(m(x[..., a1:b1]).amax(1), m(x[..., a2:b2]).amax(1), .2)
        opt.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
    return m
def part_b():
    X, _, _ = series(4000, 0); Xa, ca, sa = series(30, 1); Xe, ce_, se = series(2000, 2)
    for how in ("不训练", "只比较整条", "TS2Vec"):
        m = pre(X, how); f = lambda x: m(x).detach().numpy(); A, E = f(Xa), f(Xe); w = RidgeClassifierCV(np.logspace(-3, 3, 7)).fit(A.max(1), ca).score(E.max(1), ce_); p = LogisticRegression(max_iter=500).fit(A.reshape(-1, 32), sa.ravel()).score(E[:500].reshape(-1, 32), se[:500].ravel())
        print(f"{how:6s} 30 条标签  整条分类 {w:.3f}  逐时刻判断状态 {p:.3f}（多数类 {max(se.mean(), 1 - se.mean()):.3f}）", flush=True)
if __name__ == "__main__": {"a": part_a, "b": part_b}[sys.argv[1]]() if sys.argv[1:] else (part_a(), part_b())
```

单线程 CPU 上共约 6 分钟，可用参数 a、b 分别运行。

**a. SCARF**。30 列，2 万行无标签数据，2 万行测试，5 次抽样，数值为 AUC：

| 数据 | 标签 | 提升树 | 从零训练 | SCARF 换 60% | 换 20% | 换成 0 | 加噪声 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 列之间相关 | 200 | 0.742 | 0.768 | 0.802 | 0.802 | **0.809** | 0.804 |
| | 1000 | 0.810 | 0.833 | 0.839 | 0.838 | 0.839 | **0.840** |
| | 5000 | 0.836 | 0.847 | 0.848 | 0.848 | **0.849** | 0.848 |
| 列之间独立 | 200 | **0.690** | 0.641 | 0.649 | 0.651 | 0.628 | 0.645 |
| | 1000 | **0.789** | 0.740 | 0.746 | 0.749 | 0.735 | 0.721 |
| | 5000 | 0.839 | 0.840 | **0.855** | 0.852 | 0.854 | 0.844 |

- **列之间相关、标签少时，预训练有用**：200 条标签时比从零训练高 0.034。标签到 5000 条，优势只剩 0.001。
- **列之间独立时，标签少也几乎没有帮助**，提升树明显更好。预训练学的是列与列的关系，没有关系就没有可学的。
- **换值的办法在这里差别不大**，换成 0 与加噪声同样有效。原因是这份数据的列都已标准化，0 正好在中间，不是异常值。列的尺度和类型混杂时，结论可能不同。

**b. TS2Vec**。4000 条无标签序列，30 条有标签，长 96。一个任务判断整条属于哪种波形，另一个判断每个时刻是否处于“活跃状态”（全猜多数类是 0.747）：

| 预训练 | 整条分类 | 逐时刻判断 |
| --- | --- | --- |
| 不训练，随机网络 | 0.808 | 0.768 |
| 只比较整条的向量 | 0.970 | 0.797 |
| **TS2Vec** | **1.000** | **0.824** |

- **两种粒度上，逐时刻的层级对比都更好**。
- 随机网络在整条分类上已有 0.808。只报告预训练后的分数，会夸大预训练的作用。

## 实验结论

- **TS2Vec 分类**：125 个 UCR 数据集平均准确率 0.830，前一代 T-Loss 为 0.806；29 个多变量数据集 0.712 对 0.675。训练 0.9 小时，对方 38 小时。
- **其他任务**：单变量预测均方误差 0.209，Informer 为 0.310；雅虎异常检测 F1 为 0.745，此前最好 0.563。
- **消融**：去掉层级对比，准确率降 1.7 个百分点；去掉随机裁剪降 2.1；把卷积换成 Transformer 降 18.2。最后一项说明**骨干网络的影响比对比策略更大**。缺失 50% 数据时仍较稳定。
- **SCARF**：69 个分类数据集，每个 30 次。相对提升在全部标签时约 1% 到 2%，只有 25% 标签时约 2% 到 4%，标签有 30% 噪声时约 2% 到 3%。批量超过 128 后不再改善。论文也承认有些数据集上 XGBoost 更好。

## 用在流失预测时

1. 用户行为按天汇总成多列序列，用 TS2Vec 编码后取最大值，作为提升树的额外特征，与人工统计一起使用。
2. 每个时刻都有向量，可以画出某位用户在哪一天开始偏离平时的状态。
3. 用户画像列之间高度相关，适合 SCARF；但先用提升树做对照。
4. 预训练同样只能用预测时点之前的数据。TS2Vec 的卷积会看到后面的时刻，**逐日打分时必须把序列截断到当天**。

## 注意

1. **负例里会混进同类**。TS2Vec 把同一条序列的其他时刻都当作负例，而周期序列相隔一周的两天可能本应相同。
2. SCARF 换掉的列可能恰好决定标签。改动比例太高时，两个版本其实已是两类用户。
3. 对比学习的损失高低不能说明表示好坏，要用下游任务检查。

## 在谱系中的位置

两者都靠负例防止坍缩。[COLES](../30-user-behavior/coles-mlem.md) 用同一用户的不同片段作正例，粒度是整个人；TS2Vec 细到每个时刻。[TimeMAE](timemae.md) 遮住再重建，[T-JEPA](t-jepa.md) 预测表示，都不需要负例；[LeJEPA](lejepa.md) 用分布约束代替负例。概念总览见 [自监督学习](../00-foundations/ssl-paradigms.md)。

## 自测

1. SCARF 为什么从同一列里取别人的值，而不是取整行？
2. 合并相邻时刻时，取最大和取平均各适合什么情况？
3. 用户特征彼此几乎独立，还值得做 SCARF 预训练吗？

<details>
<summary>参考答案</summary>

1. 取整行就变成了另一个用户，不再是同一样本的另一个版本。逐列取值保证每个数值合理，又保留一部分原来的列作为线索。
2. 短暂的突发事件很重要时取最大；关心整体水平时取平均。
3. 通常不值得。预训练主要学列与列之间的关系，独立时没有可利用的关系，标签少的时候提升树更可靠。

</details>

## 参考资料

- TS2Vec：[arXiv:2106.10466](https://arxiv.org/pdf/2106.10466)
- SCARF：[arXiv:2106.15147](https://arxiv.org/pdf/2106.15147)

---

上一篇：[ZILN](../30-user-behavior/ziln.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TimeMAE](timemae.md)
