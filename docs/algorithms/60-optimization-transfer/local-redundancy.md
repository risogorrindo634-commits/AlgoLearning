# Local Redundancy：不用标签测可塑性

> **一句话**：给模型一批合成数据，看它“一步之内能改变多少”，以此估计还剩多少学习能力。

- 家族：优化、漂移与迁移
- 时间：ICML 2026
- 原文：[arXiv:2607.13432](https://arxiv.org/html/2607.13432)

## 要解决什么问题

预训练损失降到平台期后，很难判断哪个检查点最适合拿去微调。用下游标签逐个试又太贵。

## 图解

```mermaid
flowchart TB
    CK["某个检查点 θ"] --> S["合成输入<br/>例：随机图形、高斯序列"]
    S --> P["用模型自己的输出分布<br/>采样标签"]
    P --> B["做一次反向传播<br/>不更新权重"]
    B --> G["梯度平方范数的期望"]
    G --> LR["可塑性下界估计"]
    LR --> C["比较各检查点<br/>挑分数最高的去微调"]
```

## 从一步更新推导得分

### 1. 要测的量

可塑性的直观含义是：给它新的信息，它能改变多少。论文借用信息论里的“冗余”：在一族模型中，用单一预测代替最合适的那个模型，最坏情况下要多付出多少编码长度。这一族取为参数沿梯度方向附近的模型，就得到**局部冗余**。附近的模型彼此差别越大，说明走一小步能改变的越多。直接计算很困难，论文证明了一个可以计算的下界：

```math
\text{LocalRed}(\theta)\gtrsim\epsilon\cdot\mathbb E_{x,\ \tilde y\sim p_\theta(\cdot\mid x)}\big[\|\nabla_\theta\ell(\theta;x,\tilde y)\|^2\big]
```

右边只需要输入，不需要真实标签。

### 2. 为什么是梯度的平方范数

对损失做一步梯度下降 $\theta'=\theta-\epsilon\nabla\ell$，一阶展开得到

```math
\ell(\theta)-\ell(\theta')\approx\epsilon\,\nabla\ell^\top\nabla\ell=\epsilon\|\nabla\ell\|^2
```

所以梯度平方范数乘以步长，就是“一步能让损失下降多少”的一阶估计。完整展开还有二阶项 $\frac{\epsilon^2}{2}\nabla\ell^\top H\nabla\ell$， $H$ 是曲率矩阵。步长大时，这一项会让估计严重偏高。

[▶ 动图：只在小步长时可信](../../demos/opt-step.html)

1. 播放默认设置。步长 0.02 时估计 0.438，实际 0.390，相当接近。
2. 步长到 0.5，估计 10.946，实际只有 0.090。
3. 换到已学 30 个任务的检查点，梯度平方范数从 21.89 降到 1.72，同样步长能带来的改变也小得多。

### 3. 为什么标签要从模型自己采样

对最后一层，单个样本的梯度可以精确拆开。设 $h$ 为特征， $p$ 为输出概率，标签为 $y$，则

```math
\|\nabla_W\ell\|^2=\|p-e_y\|^2\cdot\|h\|^2
```

标签按 $p$ 抽样时，对 $y$ 取期望：

```math
\mathbb E_{y\sim p}\|p-e_y\|^2=\Big(1-\sum_kp_k^2\Big)
```

于是得分等于**输出的不确定性**乘以**特征的强度**。两种可塑性丧失都会让它变小：过分自信使第一项趋于 0，死神经元使第二项变小。

这也与 Fisher 信息矩阵有关：标签取自模型自身时，梯度外积的期望就是 Fisher 矩阵，它的迹正是这里的梯度平方范数的期望。

[▶ 动图：不确定性乘以特征](../../demos/opt-local.html)

1. 播放默认设置，200 次抽样的平均值为 6.02，理论期望是 5.57。
2. 自信程度调到 4，自采样得分降到 0.25，随机标签的得分反而是 14.04。后者反映的是标签有多离谱。
3. 死神经元调到 100%，得分为 0，最后一层没有任何可调之处。
4. 特征大小调到 3，得分变成 9 倍，但网络并没有因此更会学习。这是该指标的一个弱点：**它不是尺度不变的**。

### 4. 怎样用来挑检查点

1. 准备一批合成输入，例如随机图形或随机序列，所有检查点共用同一批。
2. 对每个检查点前向计算，从输出分布抽标签，再反向一次，记录梯度平方范数。不更新参数。
3. 在损失相近的检查点中，选得分较高的去微调。

### 5. 相关系数 0.09 有多大用处

设指标与真实表现的相关系数为 $r$，在 $n$ 个检查点里挑得分最高的。挑中者的平均表现比随机挑高出

```math
r\cdot\mathbb E\big[\max(Z_1,\dots,Z_n)\big]
```

个标准差。 $n=10$ 时期望最大值是 1.54。论文报告的 $r=0.089$，对应的收益只有 0.14 个标准差，而把 10 个全试一遍的收益是 1.54。

[▶ 动图：相关系数这么小，用来挑检查点有多大用处](../../demos/opt-corr.html)

1. 默认相关系数 0.1、10 个候选：平均好 0.17 个标准差，挑中真正最好的机会是 14%，乱猜是 10%。
2. 候选增加到 100 个，收益只到 0.25，全部试一遍则能到 2.50。
3. 相关系数调到 0.5，收益升到 0.78；到 0.9，升到 1.39。

所以这样弱的指标适合**完全没有标签、又不得不选一个**的场合，或者用来初筛，不适合代替小规模的试微调。

## 手算例子

两个检查点的特征相同， $\|h\|^2=10$：

| 检查点 | 输出 $p$ | $1-\sum p^2$ | 得分 |
| --- | --- | --- | --- |
| 甲 | $(0.6,0.3,0.1)$ | 0.54 | 5.4 |
| 乙 | $(0.98,0.01,0.01)$ | 0.039 | 0.39 |

乙的得分约为甲的 1/14。面对新任务时，乙需要更多步才能改变已有的判断。

## 从零实现

```python
import copy, torch, torch.nn as nn, torch.nn.functional as F

torch.manual_seed(0)
def net(): return nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
def task(s): g = torch.Generator().manual_seed(s); return torch.randn(256, 20, generator=g), torch.randint(0, 10, (256,), generator=g)
def train(m, x, y, n, lr=3e-3):
    o = torch.optim.Adam(m.parameters(), lr)
    for _ in range(n): l = F.cross_entropy(m(x), y); o.zero_grad(); l.backward(); o.step()
    return m

def local_red(m, n=400, kind="模型自己"):
    """E||∇ℓ||²：合成输入，标签从模型自己的输出分布采样，逐样本求梯度范数。"""
    g = torch.Generator().manual_seed(7); x = torch.randn(n, 20, generator=g); p = m(x).softmax(1).detach()
    y = torch.multinomial(p, 1, generator=g)[:, 0] if kind == "模型自己" else torch.randint(0, 10, (n,), generator=g); P = list(m.parameters())
    return sum(sum(q.pow(2).sum() for q in torch.autograd.grad(F.cross_entropy(m(x[i:i+1]), y[i:i+1]), P)).item() for i in range(n))/n

# 一步更新：损失下降 ≈ ε‖∇ℓ‖²
m = train(net(), *task(0), 50); x, y = task(1); P = list(m.parameters()); l = F.cross_entropy(m(x), y); G = torch.autograd.grad(l, P); eps = 1e-3
with torch.no_grad():
    for p, q in zip(P, G): p -= eps*q
print(f"一步实际下降 {l.item() - F.cross_entropy(m(x), y).item():.6f}   ε‖∇ℓ‖² = {eps*sum(q.pow(2).sum() for q in G).item():.6f}")

rows = []; m = net()
for t in range(41):                                                  # 连续训练 40 个任务，沿途存检查点
    if t in (0, 1, 2, 5, 10, 20, 30, 40):
        s = [F.cross_entropy(train(copy.deepcopy(m), *task(900+k), 60)(task(900+k)[0]), task(900+k)[1]).item() for k in range(4)]
        w = sum(p.pow(2).sum() for p in m.parameters()).sqrt().item(); rows.append((local_red(m), local_red(m, kind="随机"), w, sum(s)/4)); print(f"已学 {t:2d} 个任务  E‖∇‖²（自采样） {rows[-1][0]:8.2f}  （随机标签） {rows[-1][1]:9.1f}  权重范数 {w:5.1f}  学新任务 60 步后的损失 {rows[-1][3]:.3f}")
    m = train(m, *task(100+t), 300)
R = torch.tensor(rows); rk = lambda v: v.argsort().argsort().float()
for i, n in enumerate(("自采样梯度", "随机标签梯度", "权重范数")): print(f"{n} 与新任务损失的秩相关 {torch.corrcoef(torch.stack([rk(R[:, i]), rk(R[:, 3])]))[0, 1]:.2f}")
```

第一行验证了一阶近似：实际下降 0.001597，估计 0.001598。随后沿途比较 8 个检查点：

| 已学任务数 | 自采样得分 | 随机标签得分 | 权重范数 | 新任务损失 |
| --- | --- | --- | --- | --- |
| 0 | 5.58 | 5.6 | 6.9 | 0.523 |
| 5 | 380.75 | 2229.9 | 27.4 | 0.320 |
| 10 | 461.52 | 2692.4 | 34.6 | 0.480 |
| 20 | 234.85 | 2780.9 | 51.7 | 1.867 |
| 40 | 59.02 | 495.7 | 76.9 | 2.265 |

三个指标与新任务损失的秩相关分别为 −0.67、−0.31 和 0.62。自采样得分有一定的预测力，但有明显例外：**刚初始化的网络得分最低，学新任务却很快**。权重范数这样简单的指标也几乎一样好用。因此不能跨越差别很大的检查点直接比较绝对值，更不能省去简单基线。

## 关键参数实验

用 6 组不同的学习率与 L2，各连续训练 24 个随机任务，沿途存下 36 个检查点。每个检查点再去学 3 个新任务，各 60 步，用学完后的损失衡量可塑性。看哪个指标能提前预测它。

```python
import copy, torch, torch.nn as nn, torch.nn.functional as F
def net(): return nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
def task(s, shift=1.): g = torch.Generator().manual_seed(s); return torch.randn(256, 20, generator=g)*(.5 + 1.5*torch.rand(20, generator=g)) + shift*torch.randn(20, generator=g), torch.randint(0, 10, (256,), generator=g)
def train(m, x, y, n, lr=3e-3, l2=0.):
    o = torch.optim.Adam(m.parameters(), lr)
    for _ in range(n): l = F.cross_entropy(m(x), y) + l2*sum(p.pow(2).sum() for p in m.parameters()); o.zero_grad(); l.backward(); o.step()
    return m
def score(m, x, label="own", part="all", seed=7):             # 逐样本梯度平方范数；线性层可以由输入和误差信号直接算出
    A, z = [], x
    for f in m: A += [z] if isinstance(f, nn.Linear) else []; z = f(z)
    p = z.softmax(1); g = torch.Generator().manual_seed(seed); y = torch.multinomial(p.detach(), 1, generator=g)[:, 0] if label == "own" else torch.randint(0, 10, (len(x),), generator=g); d = (p - F.one_hot(y, 10)).detach(); L = [f for f in m if isinstance(f, nn.Linear)]; tot = 0.
    with torch.no_grad():
        for j in (2, 1, 0):
            tot = tot + d.pow(2).sum(1)*(A[j].pow(2).sum(1) + 1)
            if part == "last": break
            d = (d @ L[j].weight)*(A[j] > 0) if j else d
    return tot.mean().item()
def pool(seed=0):                                             # 不同学习率与 L2 训练出的检查点，沿途保存
    torch.manual_seed(seed); C = []
    for lr, l2 in ((1e-3, 0.), (3e-3, 0.), (1e-2, 0.), (3e-3, 1e-4), (3e-3, 1e-3), (1e-2, 1e-3)):
        m = net()
        for t in range(24):
            m = train(m, *task(1000*seed + 100 + t), 150, lr, l2)
            if t % 4 == 3: C.append((t, copy.deepcopy(m)))
    return C
def rank(a, b): r = lambda v: torch.tensor(v).argsort().argsort().float(); return torch.corrcoef(torch.stack([r(a), r(b)]))[0, 1].item()
def study(seed=0):
    C = pool(seed); new = [task(1000*seed + 900 + k) for k in range(3)]; good = [-sum(F.cross_entropy(train(copy.deepcopy(m), x, y, 60)(x), y).item() for x, y in new)/3 for _, m in C]       # 越大越容易学会新任务
    g = torch.Generator().manual_seed(5); X = torch.randn(400, 20, generator=g)*1.5; real = new[0][0]; W = lambda m: sum(p.pow(2).sum() for p in m.parameters()).sqrt().item(); dead = lambda m: 1 - torch.cat([(m[1](m[0](X)) > 0).any(0), (m[3](m[:3](X)) > 0).any(0)]).float().mean().item()
    S = {"自采样，400 条高斯输入": lambda m: score(m, X), "自采样，20 条": lambda m: score(m, X[:20]), "自采样，真实新任务输入": lambda m: score(m, real), "自采样，输入放大 5 倍": lambda m: score(m, 5*X), "随机标签": lambda m: score(m, X, "rand"), "只算最后一层": lambda m: score(m, X, part="last"), "除以权重范数平方": lambda m: score(m, X)/W(m)**2, "负的权重范数": lambda m: -W(m), "负的死神经元比例": lambda m: -dead(m), "负的已学任务数": lambda m: 0}
    out = {}
    for n, f in S.items(): v = [f(m) for _, m in C] if n != "负的已学任务数" else [-t - 1e-3*i for i, (t, _) in enumerate(C)]; best = good[max(range(len(v)), key=lambda i: v[i])]; out[n] = (rank(v, good), (best - sum(good)/len(good)))
    out["事后最优"] = (1., max(good) - sum(good)/len(good)); return out
print("指标  与新任务表现的秩相关  按它选比随机选多降低的损失")
for name, v in study(0).items(): print(name, *[round(a, 2) for a in v])
```

3 次独立重复的平均。全部试一遍、选出事后最好的，可以降低 0.62：

| 指标 | 与新任务表现的秩相关 | 按它选，比随机选多降低的损失 |
| --- | --- | --- |
| 自采样得分，400 条高斯输入 | 0.62 | **0.61** |
| 自采样得分，只用 20 条 | 0.47 | 0.20 |
| 自采样得分，用新任务的真实输入 | 0.59 | 0.49 |
| 自采样得分，输入放大 5 倍 | 0.58 | 0.44 |
| 随机标签的得分 | 0.17 | −0.42 |
| 只算最后一层 | 0.68 | 0.32 |
| **自采样得分除以权重范数平方** | **0.91** | 0.57 |
| 权重范数（越小越好） | 0.82 | 0.36 |
| 死神经元比例（越小越好） | 0.70 | 0.30 |
| 已学任务数（越少越好） | 0.10 | 0.36 |

怎么读：

- **标签必须从模型自己采样**。换成随机标签，相关性从 0.62 掉到 0.17，按它选甚至不如随机选，与第 3 节的推导一致。
- **修正尺度之后明显更好**。除以权重范数的平方，相关性从 0.62 升到 0.91。前面指出过，原始得分会随特征的尺度变大。这个修正是本文为小实验加的，论文没有采用，换到大模型上是否成立还不清楚。
- **简单指标很强**。单看权重范数就有 0.82，高于原始得分。论文里权重范数的相关性低于局部冗余，两边的结论不同。
- 合成输入够用，但条数不能太少。20 条时结果很不稳定，其中一次重复里，按它选比随机选还差。
- 这里的相关性远高于论文，因为检查点之间差别很大，而且没有扣除任务序号的影响。不能据此认为它在实际中也这么准。

## 实验结论

- 持续学习实验中，扣除任务序号的影响后，各指标与未来任务平均准确率的相关系数（×100）为：局部冗余 8.9，离初始化的距离 7.3，权重范数 4.6，休眠神经元比例 3.4，训练梯度范数 1.6。局部冗余最高，但换算后也只有 0.089，**相关性很弱**。
- 时间序列迁移 ETTm1 → ETTh2：按该指标选检查点，误差 0.1937；按最低验证损失选，0.1952；需要下游标签的线性探针为 0.1918。
- 证据限于较小的模型和相关性分析，还不能说明按它选择一定更好。

### 论文的其他检验

| 检验 | 结果 |
| --- | --- |
| 用随机图形代替真实的下一任务图片 | 得分的相关系数 0.964 |
| 用逐像素高斯噪声代替 | 0.847，数值偏差大得多 |
| 预测遗忘程度（秩相关 ×100） | 局部冗余 23.5，训练梯度范数 23.6，两者持平 |
| 500 个任务的总计算时间 | 80 秒，约为训练时间的 1.65%；死神经元比例要 290 秒，权重范数 1.5 秒 |

- 合成输入**要有结构**，随机图形比纯噪声更接近真实数据。
- 时间序列迁移中，不预训练的误差是 0.2168，标准误 0.0079。任何一种挑法都明显好于不预训练，而各种挑法之间只差 0.005 以内。**先确认预训练有用，再考虑挑哪个检查点。**
- 论文没有比较不同的采样条数、步长，也没有比较自采样标签与其他标签，这些只能参考上面的小实验。
- 定理要求步长足够小，给出的只是下界。得分高不保证学得好，作者也说明还需要干预实验来验证因果。

## 使用建议

1. 只要有少量下游标签，优先用线性探针或短时间试微调。
2. 没有标签时，把它与权重范数、死神经元比例、有效秩放在一起看。
3. 比较时固定输入、抽样种子和损失的归一化方式。改动结构或参数尺度后，分数不可比。

## 注意

证据是相关性而非因果。时序迁移实验中，按它选检查点的误差为 0.1937，按最低验证损失选为 0.1952，差距不大；需要标签的线性探针更好，为 0.1918。

## 在谱系中的位置

用来诊断 [可塑性丧失与 Shrink-and-Perturb](plasticity.md) 描述的现象。

## 自测

1. 为什么标签要从模型自己的分布里采样，而不是随便给？
2. 把某一层权重放大 2 倍、下一层缩小 2 倍，ReLU 网络的函数不变，这个得分会变吗？
3. 得分最高的检查点恰好是训练最早期的，能直接选它吗？

<details>
<summary>参考答案</summary>

1. 这样测的是模型自身分布附近的可变程度。随便给标签会让梯度主要反映“标签有多离谱”，而不是网络的学习能力。
2. 会变。函数相同，但各层的梯度大小改变了。所以它不适合在参数尺度差别很大的模型之间比较。
3. 不能。早期检查点可能只是还不确定，尚未学到有用特征。应先限定在损失相近的检查点中比较，再与线性探针或权重范数对照。

</details>

## 参考资料

- 论文：[arXiv:2607.13432](https://arxiv.org/abs/2607.13432)
- 可塑性丧失的背景：[Nature 2024 论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11338828/)

---

上一篇：[可塑性丧失与 Shrink-and-Perturb](plasticity.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[DeepHit](deephit.md)
