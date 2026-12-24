# ZILN：同时预测“会不会花钱”和“花多少”

> **一句话**：多数用户未来消费是 0，少数人消费极高。ZILN 用三个输出描述这种分布：花钱的概率、金额对数的均值和标准差，再用似然一起训练。

- 家族：用户行为
- 时间：2019
- 原文：[A Deep Probabilistic Model for Customer Lifetime Value Prediction](https://arxiv.org/abs/1912.07753)

## 要解决什么问题

预测用户未来 90 天的消费，数据有两个麻烦：

1. **零很多**。大部分人不再消费。
2. **尾巴很长**。在本文的模拟数据里，消费最高的 1% 用户占总额的 52%。

用均方误差直接回归，模型会被少数大客户牵着走。先取对数再回归，训练稳定了，换算回来的总额却严重偏低。

[▶ 动图：一条曲线装不下“零”和“长尾”](../../demos/ziln-fit.html)

1. 播放。70% 的人消费为 0，平均 12.2 元。用正态曲线去套，它认为 35% 的人消费为负。
2. 拆成“买不买”和“买多少”之后，估计的平均值是 12.0 元，与实际相符。
3. 把“长尾程度”调到 1.4，估计 23.3 元，实际 25.3 元。尾巴越长，少数样本的影响越大，任何估计都更不稳。

## 推导

### 第一步：写出分布

以概率 $p$ 消费，消费金额取对数后服从正态分布：

```math
P(y=0)=1-p,\qquad y\mid y>0\ \sim\ \mathrm{LogNormal}(\mu,\sigma^2)
```

$p,\mu,\sigma$ 都由网络根据用户特征 $x$ 输出，所以每位用户有自己的分布。

### 第二步：取负对数似然

```math
\mathcal L=\underbrace{-\mathbb 1_{y>0}\ln p-\mathbb 1_{y=0}\ln(1-p)}_{\text{会不会花钱}}
+\mathbb 1_{y>0}\underbrace{\Big[\ln(y\sigma\sqrt{2\pi})+\frac{(\ln y-\mu)^2}{2\sigma^2}\Big]}_{\text{花多少}}
```

第一部分是普通的二分类，**所有人都参与**。第二部分是对数空间里的回归，**只有花过钱的人参与**。两部分来自同一个似然，不需要手工设权重。

### 第三步：为什么它对大客户更稳

均方误差对预测值的梯度正比于 $\hat y-y$，一位消费 2000 元的客户，梯度是普通人的上百倍。ZILN 对 $\mu$ 的梯度是

```math
\frac{\partial\mathcal L}{\partial\mu}=\frac{\mu-\ln y}{\sigma^2}
```

金额从 200 变成 2000，梯度里的 $\ln y$ 只增加 2.3。

[▶ 动图：一个大客户，能把均方误差带偏多远](../../demos/ziln-outlier.html)

1. 播放，看大客户的金额逐步增大。到 2000 元时，均方误差的预测被拉到 243 元，对数正态是 106 元。此时 89% 的损失来自这一个人。
2. 把普通消费者增加到 80 人，两个预测变成 48 元和 29 元。人多之后影响变小，但这个人在均方误差里仍占 99% 的损失。
3. 注意对数正态的预测**低于这组人的真实平均**。它的稳健来自一个假设，假设不成立时就会有偏差。

### 第四步：换算回金额

```math
\mathbb E[y\mid x]=p\,\exp\!\Big(\mu+\frac{\sigma^2}{2}\Big)
```

$\sigma^2/2$ **不能省**。对数正态的中位数是 $e^\mu$，平均数因为长尾而更大。先取对数再做均方误差，相当于只估计了对数的平均值，既漏掉了这一项，又把大量的 0 混进平均，所以总额会低得离谱。

### 第五步：怎样评价

两类用途，需要两类指标：

- **挑出大客户**：只看排序。按预测从高到低排队，画出累计消费曲线，曲线下面积换算成基尼系数，再除以完美排序时的值。
- **算总额、定出价**：看数值。按预测分十组，比较每组的平均预测与平均实际。

[▶ 动图：算总额要校准，挑大客户要会排序](../../demos/ziln-rank.html)

1. 默认归一化基尼 0.53，各组平均偏差 9%。
2. 把“整体放大倍数”调到 2，基尼不变，偏差变成 100%。**只看排序指标发现不了这种错误**。
3. 把“排序的混乱程度”调到 2，基尼降到 0.30，偏差只有 11%。只看总额也不够。

## 图解

```mermaid
flowchart LR
    X["用户特征"] --> N["共享网络"]
    N --> P["p：会不会花钱"]
    N --> M["μ：金额对数的均值"]
    N --> S["σ：金额对数的标准差"]
    P --> E["期望 = p · exp(μ + σ²/2)"]
    M --> E
    S --> E
    P --> R["也可单独当作流失概率：1 − p"]
```

## 手算例子

某用户的输出是 $p=0.3$， $\mu=3$， $\sigma=1$。

- 如果花钱，中位数是 $e^3=20.1$ 元，平均是 $e^{3.5}=33.1$ 元。
- 期望消费 $0.3\times33.1=9.9$ 元。漏掉 $\sigma^2/2$ 会算成 6.0 元，少四成。
- 他实际花了 50 元：分类部分 $-\ln0.3=1.20$；金额部分 $\ln50+0.919+(3.912-3)^2/2=5.25$。合计 6.45。
- 他实际没花钱：损失只有 $-\ln0.7=0.36$， $\mu$ 和 $\sigma$ 不更新。

## 从零实现

```python
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)

def data(n, seed, tail="对数正态"):
    """未来 90 天消费：约九成为 0，其余长尾。会不会买和买多少由不同特征决定。"""
    r = np.random.default_rng(seed); X = r.normal(size=(n, 8)); p = 1 / (1 + np.exp(3 - 1.2 * X[:, 0] - .8 * X[:, 1] * (X[:, 2] > 0))); mu = 3 + .7 * X[:, 3] - .5 * X[:, 0] + .4 * np.sin(2 * X[:, 4]); sd = np.exp(-.2 + .3 * X[:, 5])
    if tail == "对数正态": amt, mean = np.exp(mu + sd * r.normal(size=n)), np.exp(mu + sd ** 2 / 2)
    else: k = 1.5; amt, mean = np.exp(mu) * r.gamma(k, 1 / k, n), np.exp(mu)                       # 伽马：没有对数正态那么长的尾巴
    return torch.tensor(X, dtype=torch.float32), torch.tensor(np.where(r.random(n) < p, amt, 0), dtype=torch.float32), p * mean

def ziln_loss(o, y):
    """第一个输出决定会不会买，后两个输出是金额对数的均值和标准差，只在买过的人身上计算。"""
    pos = (y > 0).float(); sd = F.softplus(o[:, 2]).clamp_min(1e-3); ly = y.clamp_min(1e-6).log()
    return F.binary_cross_entropy_with_logits(o[:, 0], pos) + (pos * (ly + sd.log() + .9189 + (ly - o[:, 1]) ** 2 / (2 * sd ** 2))).mean()
ziln_mean = lambda o: torch.sigmoid(o[:, 0]) * torch.exp(o[:, 1] + F.softplus(o[:, 2]) ** 2 / 2)
def tweedie(o, y, q=1.5): m = o[:, 0].clamp(-6, 8); return (-y * torch.exp((1 - q) * m) / (1 - q) + torch.exp((2 - q) * m) / (2 - q)).mean()
METHODS = {"均方误差": (1, lambda o, y: ((o[:, 0] - y / 20) ** 2).mean(), lambda o: o[:, 0] * 20), "对数后均方误差": (1, lambda o, y: ((o[:, 0] - torch.log1p(y)) ** 2).mean(), lambda o: torch.expm1(o[:, 0])),
           "Tweedie": (1, tweedie, lambda o: o[:, 0].clamp(-6, 8).exp()), "ZILN": (3, ziln_loss, ziln_mean)}
def fit(name, X, y, seed, steps=3000):
    k, loss, pred = METHODS[name]; torch.manual_seed(seed); m = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, k)); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2); g = np.random.default_rng(seed); n = len(X); v = n // 5; best = (1e9, None)
    for i in range(steps):
        b = torch.as_tensor(g.integers(v, n, 512)); L = loss(m(X[b]), y[b]); opt.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
        if i % 100 == 99:
            with torch.no_grad(): L = loss(m(X[:v]), y[:v]).item()
            if L < best[0]: best = (L, {a: b.clone() for a, b in m.state_dict().items()})
    m.load_state_dict(best[1]); return lambda X: pred(m(X)).detach().double().numpy()

def gini(s, y): o = np.argsort(-s, kind="stable"); c = np.cumsum(y[o]) / y.sum(); return 2 * (c.mean() - .5)
def report(p, y, mean):
    y = y.double().numpy(); o = np.argsort(-p); D = np.array_split(o, 10); mape = np.mean([abs(p[d].mean() - mean[d].mean()) / mean[d].mean() for d in D[:5]])
    return gini(p, y) / gini(y, y), y[o[:len(o) // 10]].sum() / y.sum(), p.sum() / mean.sum(), mape
if __name__ == "__main__":
    for tail in ("对数正态", "伽马"):
        X, y, mean = data(20000, 0, tail); Xe, ye, me = data(100000, 99, tail); r = report(me, ye, me); q = np.sort(y.numpy())[::-1]
        print(f"[金额服从{tail}] 有消费的占 {(y > 0).float().mean():.3f}，消费最高的 1% 占总额 {q[:200].sum() / q.sum():.2f}；用真实期望排序：归一化基尼 {r[0]:.3f}，前 10% 覆盖金额 {r[1]:.3f}")
        for nm in METHODS:
            R = np.array([report(fit(nm, X, y, s)(Xe), ye, me) for s in range(5)]); a, s = R.mean(0), R.std(0)
            print(f"   {nm:8s} 归一化基尼 {a[0]:.3f} ± {s[0]:.3f}  前 10% 覆盖 {a[1]:.3f}  预测总额 / 真实期望 {a[2]:.2f} ± {s[2]:.2f}  前五组平均偏差 {a[3]:.2f}", flush=True)
```

单线程 CPU 上约 4 分钟。2 万用户训练，10 万用户测试，约 8% 的人有消费，5 个随机种子。偏差与“真实期望”比较，因为数据是模拟的，真实期望已知。

**真实金额服从对数正态**（ZILN 的假设成立，用真实期望排序时基尼为 0.585）：

| 损失 | 归一化基尼 | 前 10% 用户覆盖的金额 | 预测总额 / 真实 | 前五组平均偏差 |
| --- | --- | --- | --- | --- |
| 均方误差 | 0.485 ± 0.013 | 0.378 | 0.91 ± 0.10 | 0.10 |
| 对数后均方误差 | 0.410 ± 0.018 | 0.315 | **0.12** | 0.87 |
| Tweedie | 0.517 ± 0.004 | 0.369 | 0.87 ± 0.06 | 0.11 |
| **ZILN** | **0.542 ± 0.004** | **0.396** | **0.99 ± 0.03** | **0.06** |

**真实金额服从伽马分布**（ZILN 的假设不成立，上限 0.552）：

| 损失 | 归一化基尼 | 前 10% 用户覆盖的金额 | 预测总额 / 真实 | 前五组平均偏差 |
| --- | --- | --- | --- | --- |
| 均方误差 | 0.462 ± 0.015 | 0.345 | 1.03 ± 0.18 | 0.19 |
| 对数后均方误差 | 0.414 ± 0.020 | 0.320 | 0.17 | 0.82 |
| Tweedie | 0.508 ± 0.003 | 0.350 | **0.97 ± 0.03** | **0.05** |
| ZILN | **0.513 ± 0.004** | **0.353** | 1.14 ± 0.07 | 0.14 |

- **假设成立时，ZILN 的排序和总额都最好**。
- **假设不成立时，排序仍不输，总额却高估 14%**。原因是 $\exp(\sigma^2/2)$ 会放大对尾巴的误判。此时 Tweedie 更准。
- **取对数再回归不能用来算总额**，只剩真实值的 12% 到 17%。
- 均方误差的总额平均不差，但不同种子之间波动最大（±0.10 与 ±0.18），训练一次的结果不可靠。

## 实验结论

- 论文在 Kaggle Acquire Valued Shoppers 数据（31.1 万顾客、20 家公司）上与均方误差比较。用深层网络时，斯皮尔曼相关提高 48.0%，归一化基尼提高 11.4%，分组偏差降低 68.9%。用线性模型时分别是 23.9%、28.6% 和 60.0%。
- KDD Cup 98 捐款数据上提升很小：斯皮尔曼 0.027 对 0.020，基尼 0.190 对 0.184。最好的一次运行利润为 15498 美元，当年冠军为 14712 美元；这是多次运行中的最好值，不能当作平均表现。
- 论文没有与 Tweedie 这类损失比较。上面的实验说明，它是一个应该加入的强对照。

## 用在流失预测时

1. $1-p$ 就是“未来 90 天不消费”的概率，与期望消费一起得到，可以直接按“流失概率 × 价值”安排挽留顺序。
2. 但**挽留价值不等于期望消费**。高价值用户可能不需要挽留，要用 [增量建模](../70-decision/uplift-metalearners.md) 判断。
3. 历史特征要截断在预测时点之前。未来窗口没有走完的用户不能记作 0，处理办法见 [延迟反馈](../60-optimization-transfer/delayed-feedback.md)。

## 注意

1. $\sigma$ 要用 softplus 保证为正，并设下限，否则少数样本会把它压到接近 0，损失发散。
2. 先画消费者金额对数的直方图。明显有两个峰或固定套餐价时，单个对数正态不合适。
3. 上线前必须检查总额。偏高时，在验证集上乘一个校正系数，不影响排序。
4. 有退款时金额可能为负，需要单独处理。

## 在谱系中的位置

它把“分类”和“回归”合进一个似然，与 [ESMM](../60-optimization-transfer/esmm-pcgrad.md) 把点击和转化连成一条链的想法相近。[HL-Gauss](../50-world-models/hl-gauss.md) 走另一条路：不假设分布形状，把金额切成许多格子来分类。校准的一般方法见 [概率校准](../70-decision/calibration.md)。

## 自测

1. 为什么未消费用户不参与 $\mu$ 和 $\sigma$ 的训练？
2. 线上只需要挑出前 5% 的大客户，还需要关心分组偏差吗？
3. ZILN 的总额比实际高 14%，可能是什么原因？

<details>
<summary>参考答案</summary>

1. 他们没有“消费金额”可言。强行把 0 放进对数回归，会把均值拉向一个没有意义的位置。
2. 如果只挑人，可以不关心。如果还要用它定出价或预算，就必须关心。
3. 真实的尾巴比对数正态短，但拟合出的 $\sigma$ 偏大，指数再把误差放大。可以画金额对数的分布来检查，或改用 Tweedie 对照。

</details>

## 参考资料

- ZILN：[arXiv:1912.07753](https://arxiv.org/pdf/1912.07753)

---

上一篇：[用户模型的规模规律](scaling-laws.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TS2Vec 与 SCARF](../40-self-supervised/ts2vec-scarf.md)
