# 增量建模与元学习器：该挽留谁，而不是谁会走

> **一句话**：流失模型告诉你谁会走，增量模型告诉你挽留谁有用。元学习器把后者拆成几次普通的回归，任何模型都能拿来用。

- 家族：从预测到决策
- 时间：元学习器 S/T/X 2017，发表于 PNAS 2019；R-Learner 2017
- 原文：[元学习器](https://arxiv.org/abs/1706.03461) · [R-Learner](https://arxiv.org/abs/1712.04912)

## 要解决什么问题

假设预算只够给 20% 的人发挽留券。把券发给流失风险最高的人，看起来理所当然，却可能白花钱。按“发券前后的变化”，用户分成四类：

| | 不发券会留下 | 不发券会走 |
| --- | --- | --- |
| **发券会留下** | 怎样都留：浪费 | **发券才留：唯一值得发的** |
| **发券会走** | 发券反而走：有害 | 怎样都走：浪费 |

流失风险最高的人里，很多属于“怎样都走”。

[▶ 动图：发券给谁：风险最高，还是增量最大](../../demos/uplift-target.html)

1. 默认最容易被说服的是风险居中的人。按风险选 60 人，预计多留下 −0.1 人，还不如随机选的 3.6 人；按增量选，多留下 15.7 人。
2. 把“最听劝的人的风险”调到 0.9，两种选法的结果接近了。**风险模型够不够用，取决于谁最听劝，这必须靠实验来回答**。
3. 把发放比例调到 100%，所有选法都一样，还会包含那些发券反而走的人。

## 推导

### 第一步：写清楚要估计什么

记 $W=1$ 为发券， $Y(1),Y(0)$ 为同一人发券与不发券的结果。想要的是**条件平均增量**：

```math
\tau(x)=E[\,Y(1)-Y(0)\mid X=x\,]
```

难点在于，每个人只能看到其中一个结果。**没有任何一个样本带有增量的标签**。

要从数据里估计它，需要两个条件：

- **无未观测混杂**：给定特征 $x$ 后，是否发券与潜在结果无关。随机实验天然满足。
- **有重叠**：每种人都既有发券的，也有没发券的，即 $0<e(x)<1$，其中 $e(x)=P(W=1\mid x)$ 称为**倾向得分**。

### 第二步：S-Learner 与 T-Learner

**S（单个模型）**：把是否发券当作普通的一列，训练一个模型，预测时分别填 1 和 0 再相减：

```math
\hat\tau_S(x)=\hat\mu(x,1)-\hat\mu(x,0)
```

**T（两个模型）**：两组各训练一个，再相减：

```math
\hat\tau_T(x)=\hat\mu_1(x)-\hat\mu_0(x)
```

S 的偏差朝向 0：发券这一列往往远不如其他特征重要，正则化会忽略它。T 的问题是两个模型**各自的误差不会抵消**，哪怕真实增量处处相同，相减后也会出现虚假的起伏。

### 第三步：X-Learner，借另一组的模型补出缺失的结果

实践中发券组常常很小。T-Learner 里发券组的模型就学不好。X 分三步：

1. 像 T 一样训练 $\hat\mu_0,\hat\mu_1$。
2. 用对方的模型补出缺失的结果，得到每个人的差值：

```math
\tilde D^1=Y^1-\hat\mu_0(X^1),\qquad\tilde D^0=\hat\mu_1(X^0)-Y^0
```

3. 分别对差值做回归，得到 $\hat\tau_1,\hat\tau_0$，按倾向得分加权：

```math
\hat\tau(x)=e(x)\,\hat\tau_0(x)+(1-e(x))\,\hat\tau_1(x)
```

发券的人很少时 $e(x)$ 小，权重落在 $\hat\tau_1$ 上，而它依靠的正是用大量未发券样本学好的 $\hat\mu_0$。关键在于：**结果的形状可能很复杂，差值的形状往往简单**，简单的东西用少量样本就能学会。

[▶ 动图：发券的人很少时，三种估法](../../demos/uplift-learners.html)

1. 发券只有 14 人。T-Learner 的误差是 0.21，X-Learner 是 0.08。
2. S-Learner 只有 0.04，因为这里的真实增量处处相同，正合它的偏好。
3. 把发券人数加到 200，差距缩小到 0.08、0.03、0.05。

更换随机种子重复 16 次，发券 14 人时三者的平均误差是 T 0.26、S 0.07、X 0.11，趋势一致，单次会有波动。

### 第四步：R-Learner，先剥掉主效应

令 $m(x)=E[Y\mid x]$。可以证明（Robinson 分解）：

```math
Y-m(X)=\big(W-e(X)\big)\,\tau(X)+\varepsilon
```

推导只有一步： $E[Y\mid X,W]=\mu_0(X)+W\tau(X)$，对 $W$ 取平均得 $m(X)=\mu_0(X)+e(X)\tau(X)$，两式相减即可。于是直接最小化：

```math
\hat\tau=\arg\min_\tau\sum_i\Big[\big(Y_i-\hat m(X_i)\big)-\big(W_i-\hat e(X_i)\big)\tau(X_i)\Big]^2
```

它等价于一个带权回归：目标是 $\frac{Y-\hat m}{W-\hat e}$，权重是 $(W-\hat e)^2$，所以任何支持样本权重的模型都能用。 $\hat m,\hat e$ 必须用**交叉拟合**得到，也就是预测某个样本时不能用它自己训练过，否则残差会偏小。

### 第五步：没有个体答案，怎样评估

在随机实验数据上，按模型分数从高到低排队。每多看一段，就比较这段里两组的结果差，累加起来：

```math
Q(k)=\sum_{i\le k}Y_iW_i-\frac{N_1(k)}{N_0(k)}\sum_{i\le k}Y_i(1-W_i)
```

$N_1(k),N_0(k)$ 是前 $k$ 人中两组的人数。曲线与随机直线之间的面积就是 Qini 系数。

[▶ 动图：没有个体答案，也能给排序打分](../../demos/uplift-qini.html)

1. 播放。橙色竖线是当前位置比随机排序多留下的人数。
2. 默认有 20% 的人发券有反效果，曲线先升后降，最高点就是合理的发放比例。
3. 把“模型的误差”调到 1，面积从 51.6 降到 9.7，排序几乎没有价值。

## 图解

```mermaid
flowchart TB
    D["随机实验数据<br/>特征、是否发券、结果"] --> S["S：一个模型<br/>发券是一列"]
    D --> T["T：两组各一个模型"]
    T --> X["X：互相补出缺失结果<br/>再对差值回归"]
    D --> R["R：先减去平均结果和<br/>倾向得分，再回归残差"]
    S --> U["每人的增量估计"]
    T --> U
    X --> U
    R --> U
    U --> Q["Qini 曲线<br/>在另一份随机数据上评估"]
    Q --> P["按预算选人"]
```

## 手算例子

某人发了券，最终留下， $Y=1$。模型给出 $\hat\mu_0=0.5,\hat\mu_1=0.7,\hat m=0.6,\hat e=0.5$。

- T： $0.7-0.5=0.2$。
- X 的差值： $\tilde D^1=1-0.5=0.5$。它只是一个很吵的样本，要与相似的人一起回归才有意义。
- R 的目标： $\frac{1-0.6}{1-0.5}=0.8$，权重 $0.25$。

再算一段 Qini。前 100 人中发券 60 人、留下 42 人；未发券 40 人、留下 20 人。折算后未发券应留下 $20\times60/40=30$ 人，于是 $Q=42-30=12$。

## 从零实现

四种学习器都用同一个提升树作底座，在三种数据上比较：随机实验、只给 5% 的人发券、按风险发券（存在混杂）。

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as GB, HistGradientBoostingClassifier as GC
from sklearn.model_selection import cross_val_predict
sig = lambda z: 1 / (1 + np.exp(-z)); kw = dict(max_iter=100, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=40, random_state=0)

def data(n, seed, mode):                                                 # Y=1 表示留存。x0 是流失风险，x1、x2 决定优惠券是否有用
    r = np.random.default_rng(seed); X = r.normal(size=(n, 8)); base = sig(1. - 1.5 * X[:, 0] + .5 * np.sin(2 * X[:, 3])); tau = .25 * (X[:, 1] > 0) * (np.abs(X[:, 0]) < 1) - .08 * (X[:, 2] > 1)
    p1 = np.clip(base + tau, .01, .99); e = {"随机实验": np.full(n, .5), "只发 5%": np.full(n, .05), "按风险发券": np.clip(sig(1.5 * X[:, 0]), .05, .95)}[mode]
    W = (r.random(n) < e).astype(int); return X, W, (r.random(n) < np.where(W, p1, base)).astype(float), p1 - base, base

fit = lambda X, y, w=None: GB(**kw).fit(X, y, sample_weight=w)
def learners(X, W, Y):
    s = fit(np.c_[X, W], Y); m0, m1 = fit(X[W == 0], Y[W == 0]), fit(X[W == 1], Y[W == 1]); out = {}
    out["S"] = lambda A: s.predict(np.c_[A, np.ones(len(A))]) - s.predict(np.c_[A, np.zeros(len(A))]); out["T"] = lambda A: m1.predict(A) - m0.predict(A)
    prop = GC(**kw).fit(X, W); t1 = fit(X[W == 1], Y[W == 1] - m0.predict(X[W == 1])); t0 = fit(X[W == 0], m1.predict(X[W == 0]) - Y[W == 0]); g = lambda A: prop.predict_proba(A)[:, 1]
    out["X"] = lambda A: g(A) * t0.predict(A) + (1 - g(A)) * t1.predict(A)                                                   # 人少的一组的残差，用人多的一组的模型来补
    e = np.clip(cross_val_predict(GC(**kw), X, W, cv=5, method="predict_proba")[:, 1], .02, .98); m = cross_val_predict(GB(**kw), X, Y, cv=5)      # 交叉拟合
    r = fit(X, (Y - m) / (W - e), (W - e) ** 2); out["R"] = r.predict; return out                                          # R 损失 = 加权最小二乘

def qini(score, W, Y, k=100):                                            # 随机实验上，按分数从高到低逐步发券，累计多留下多少人；减去随机发券的直线
    o = np.argsort(-score); w, y = W[o], Y[o]; n1, n0 = np.cumsum(w), np.cumsum(1 - w); g = np.cumsum(y * w) - np.cumsum(y * (1 - w)) * n1 / np.maximum(n0, 1); return (g - np.arange(1, len(g) + 1) / len(g) * g[-1]).mean() / len(g) * 1000

if __name__ == "__main__":
    A, Wt, Yt, tau, base = data(40000, 99, "随机实验"); top = lambda s: tau[np.argsort(-s)[:len(s) // 5]].mean()
    print(f"平均增量 {tau.mean():.3f}；把券发给 20% 的人：随机 {tau.mean():.3f}  流失风险最高 {top(-base):.3f}  真实增量最高 {top(tau):.3f}")
    for mode in ("随机实验", "只发 5%", "按风险发券"):
        res = {k: [] for k in "STXR"}
        for seed in range(3):
            X, W, Y, _, _ = data(10000, seed, mode)
            for k, f in learners(X, W, Y).items(): s = f(A); res[k].append((np.sqrt(np.mean((s - tau) ** 2)), top(s), qini(s, Wt, Yt), s.mean()))
        naive = Y[W == 1].mean() - Y[W == 0].mean(); print(f"[{mode}] 两组直接相减 {naive:+.3f}")
        for k, v in res.items(): v = np.mean(v, 0); print(f"   {k}  误差 {v[0]:.3f}  前 20% 的真实增量 {v[1]:.3f}  Qini {v[2]:.1f}  平均估计 {v[3]:.3f}")
```

单线程 CPU 上约 1 分钟。先看为什么需要增量模型：平均增量为 0.058，如果发给流失风险最高的 20%，这些人的平均增量只有 **0.021**，比随机发还差；理论最优是 0.240。

前 20% 人群的真实增量，三个种子平均：

| 训练数据 | 两组直接相减 | S | T | X | R |
| --- | --- | --- | --- | --- | --- |
| 随机实验 | +0.069 | **0.225** | 0.208 | 0.223 | 0.211 |
| 只发 5% | +0.055 | **0.199** | 0.170 | 0.170 | 0.111 |
| 按风险发券 | −0.204 | **0.229** | 0.205 | 0.215 | 0.198 |

- **最简单的 S-Learner 三次都最好**。这里的增量本身小而集中，许多人恰好为 0，正好符合它“偏向 0”的习惯。
- **X 在只发 5% 时没有体现优势**。论文强调的场景是未发券组远多于发券组，但那需要差值足够简单，而且结果噪声不能太大。这里结果是 0 或 1，每个差值都极吵，发券组只有约 500 人。
- **R 在极不均衡时最差**：目标要除以 $W-\hat e$，偶尔会得到很大的值。
- 按风险发券时，直接比较两组得到 **−0.204**，会得出“发券有害”的错误结论，而四种学习器都能纠正，因为影响发券的特征都在数据里。

## 实验结论

- 元学习器论文：没有哪一种处处最好。增量接近 0 或两组规律相近时用 S；两组规律完全不同时用 T；人数悬殊或增量形状简单时用 X。
- 2026 年在 Criteo 约 1400 万条营销数据上的[对比](https://arxiv.org/abs/2604.06123)：S-Learner 的 Qini 最高（0.376），前 20% 的人贡献了 77.7% 的新增转化。
- **增量模型不一定胜过流失模型**。比利时 Orange 公开了[三次真实挽留活动](https://arxiv.org/abs/2312.07206)的数据：1.19 万人，流失率从 3.6% 到 3.4%，差别极小。普通流失模型的 AUUC 为 0.26%，增量随机森林 0.19%，T-Learner 0.25%，标准差却在 0.37% 到 0.47% 之间，分不出高低。

最后一条很有现实意义：增量信号比流失信号弱得多，**样本不够或者活动本身没什么效果时，增量模型学到的主要是噪声**。

## 用在流失预测时

1. 先做随机实验。哪怕只留出 5% 到 10% 的随机发放，它既是训练数据，也是唯一可靠的评估数据。
2. 先看平均增量是否显著。平均都看不出效果时，不要急着建个体模型。
3. 基线至少三个：随机、按流失风险、S-Learner。
4. 上线后持续保留一小块随机流量，否则下一版模型只能在有偏的数据上训练。

## 注意

1. 增量模型的误差**无法**在单个样本上检查，只能检查排序和分组平均。
2. 发券之后才产生的变量（例如是否打开）绝不能当特征。
3. 结果率极低时，Qini 曲线波动很大，应配合自助法给出区间。

## 在谱系中的位置

底座可以是任何模型，常用[梯度提升树](../00-foundations/gbdt.md)。下一步的[因果森林与 DragonNet](causal-forest-dragonnet.md) 把“估计增量”直接写进树的切分和网络的结构。[ESMM](../60-optimization-transfer/esmm-pcgrad.md) 处理的也是“只看到一部分结果”，但它回答的是相关而不是因果。需要决定一连串动作时，见[世界模型](../50-world-models/dreamerv3.md)。

## 自测

1. 为什么两个很准的流失模型相减，可能得到很差的增量模型？
2. 只有观察数据（客服主观决定给谁发券）时，还能用这些方法吗？
3. Qini 曲线在中途达到最高，说明什么？

<details>
<summary>参考答案</summary>

1. 增量通常比流失概率本身小得多。两个模型各自的小误差相减后不会抵消，与真正的增量处在同一量级。
2. 前提是影响客服决定的因素都被记录下来，并且每类人都有发和不发的。若客服依据了未记录的通话印象，结论仍有偏差。
3. 在那之后的人，平均增量为负。继续发券会减少留存，最高点对应的比例就是上限。

</details>

## 参考资料

- 元学习器：[arXiv:1706.03461](https://arxiv.org/pdf/1706.03461)
- R-Learner：[arXiv:1712.04912](https://arxiv.org/pdf/1712.04912)，附录中的完整数值表没有读到
- 电信挽留数据集：[arXiv:2312.07206](https://arxiv.org/html/2312.07206v1)
- 大规模对比：[arXiv:2604.06123](https://arxiv.org/abs/2604.06123)，只读了摘要

---

[返回目录](../../../README.md) ｜ 下一篇：[因果森林与 DragonNet](causal-forest-dragonnet.md)
