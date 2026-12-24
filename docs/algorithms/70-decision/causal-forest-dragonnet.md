# 因果森林与 DragonNet：把“估计增量”写进模型里

> **一句话**：因果森林按“增量差别最大”来切分，并用另一半样本估计，所以能给出区间；DragonNet 让网络同时预测结果和发券概率，只保留与混杂有关的信息。

- 家族：从预测到决策
- 时间：因果森林 2015，发表于 JASA 2018；广义随机森林 2016；DragonNet 2019
- 原文：[因果森林](https://arxiv.org/abs/1510.04342) · [广义随机森林](https://arxiv.org/abs/1610.01271) · [DragonNet](https://arxiv.org/abs/1906.02120)

## 要解决什么问题

[元学习器](uplift-metalearners.md)把增量拆成几次普通回归，每次都在为“预测结果”优化，而不是为“估计增量”优化。它们也很难回答：某个人的增量估计是 0.1，**可信吗**？

这两类方法各自直接面对增量：

| | 因果森林 | DragonNet |
| --- | --- | --- |
| 目标 | 每个人的增量及其区间 | 主要是人群的平均增量 |
| 核心办法 | 切分标准、诚实估计 | 共享表示、定向正则 |
| 适合 | 表格，几千到几百万行 | 高维或非结构化输入 |

符号沿用上一篇： $W$ 是否发券， $Y$ 结果， $e(x)$ 倾向得分， $\tau(x)$ 增量。

## 第一部分：因果森林

### 第一步：叶子里怎样估计

落在同一片叶子的人彼此相似，直接比较两组的平均：

```math
\hat\tau(L)=\bar Y_{L,\,W=1}-\bar Y_{L,\,W=0}
```

### 第二步：怎样切分

普通回归树让叶子内的**结果**尽量一致。因果树让左右两边的**增量**差别尽量大：

```math
\Delta=\frac{n_Ln_R}{n^2}\big(\hat\tau_L-\hat\tau_R\big)^2
```

逐个切分点重算增量太慢。广义随机森林先算一次伪结果

```math
\rho_i=\frac{(W_i-\bar W)\big(Y_i-\bar Y-(W_i-\bar W)\hat\tau_P\big)}{\mathrm{Var}(W)}
```

它表示“样本 $i$ 想把父节点的增量往哪个方向拉”。然后在 $\rho$ 上做一次普通的回归切分，速度与普通随机森林相同。

### 第三步：诚实，切分与估计分开

切分时专挑增量差别大的位置，再用同一批人报告增量，必然偏高，就像挑出考得最好的一次当平均成绩。

[▶ 动图：同一批人又选切分又报成绩，会凭空造出增量](../../demos/cf-honest.html)

1. 这里真实增量全为 0。重复 300 次，不诚实的做法平均报告 0.66，诚实的做法是 0.00。
2. 把“可选特征数”调到 20，可挑选的位置更多，虚高升到 0.83。调到 1，仍有 0.45。
3. 把样本数加到 800，虚高只从 0.66 降到 0.54。**多收集数据不能代替诚实**。

**诚实树**把样本分成两半，一半决定切分，一半估计叶子里的增量。代价是每一步只用了一半数据。森林里每棵树重新划分，所以每个样本都有机会扮演两种角色。

诚实不只是减少虚高。论文依靠它证明了估计渐近服从正态分布，这才有资格谈置信区间。

### 第四步：森林是一种自适应的近邻

很多棵树合起来，样本 $i$ 对目标点 $x$ 的权重就是“与 $x$ 落在同一片叶子的频率”：

```math
\alpha_i(x)=\frac1B\sum_{b=1}^B\frac{\mathbf 1[X_i\in L_b(x)]}{|L_b(x)|}
```

再用这些权重解一个局部的加权回归。与普通近邻的区别是：“近”由**对增量有影响的特征**决定，无关特征不参与。这和 [ModernNCA](../20-tabular/modernnca.md) 学习距离的想法一致。

### 第五步：先去掉混杂

若高活跃的人更容易拿到券，树会先忙着切开活跃度来消除混杂，浪费了切分次数。**局部中心化**先用两个模型减去可以预测的部分：

```math
\tilde Y=Y-\hat m(X),\qquad\tilde W=W-\hat e(X)
```

再在残差上建森林。这与 R-Learner 是同一个分解。

[▶ 动图：先剥掉混杂，再比较](../../demos/cf-residual.html)

1. 默认高活跃的人更容易拿到券。直接比较得到 2.19，真实增量是 1.0。
2. 播放到最后，两个坐标都换成残差，斜率变成 0.93。
3. 把“发券偏向高活跃”调到 0，第一步就是对的。随机实验不需要校正。

## 第二部分：DragonNet

### 只保留与混杂有关的信息

倾向得分有一个重要性质：若控制全部特征 $X$ 能消除混杂，那么**只控制 $e(X)$ 这一个数也够**。只影响结果、与发券无关的特征，不是混杂。

DragonNet 据此设计了三个头：

1. 共享表示 $Z(x)$。
2. 两个结果头 $Q(0,x),Q(1,x)$，各有两层。
3. 倾向得分头 $g(x)$，**只有一层线性**。它太弱，只能逼着共享表示自己带上发券概率的信息。

```math
\mathcal L=\frac1n\sum_i\big(Q(w_i,x_i)-y_i\big)^2+\alpha\,\mathrm{CE}\big(g(x_i),w_i\big)
```

去掉倾向得分头就是 TARNet。DragonNet 预测结果的能力反而更差，估计增量却更好：它牺牲了与混杂无关的预测信息。

### 定向正则

统计学里有一个更可靠的公式，叫**双重稳健**估计：

```math
\hat\psi=\frac1n\sum_i\Big[Q(1,x_i)-Q(0,x_i)+\Big(\frac{w_i}{g(x_i)}-\frac{1-w_i}{1-g(x_i)}\Big)\big(y_i-Q(w_i,x_i)\big)\Big]
```

前半部分用模型补出两种结果，后半部分用加权残差修正模型的错误。只要结果模型和倾向得分有**一个**是对的，它就是对的。

[▶ 动图：两张保险：一个模型错了也没关系](../../demos/cf-doubly.html)

1. 默认两个模型都正确，三种估计都围绕 1.0。
2. 取消“结果模型正确”，第一种估计变成 2.23，双重稳健仍然准确。
3. 再勾选回来，改为取消“发券概率模型正确”，轮到第二种出错，双重稳健依旧准确。
4. 两个都取消，三种都是 2.23，它也无能为力。

DragonNet 不在训练后再套公式，而是加一个可学习的标量 $\varepsilon$ 和一项正则：

```math
\tilde Q=Q+\varepsilon\Big(\frac{w}{g}-\frac{1-w}{1-g}\Big),\qquad\gamma=\frac1n\sum_i(y_i-\tilde Q_i)^2
```

对 $\varepsilon$ 求导并令其为 0，恰好得到“修正项的平均等于 0”。于是训练收敛时，直接用 $\tilde Q(1,x)-\tilde Q(0,x)$ 求平均，就满足双重稳健的方程。

## 图解

```mermaid
flowchart LR
    subgraph F["因果森林"]
        A["数据"] --> R["减去可预测部分"] --> S["一半样本<br/>按增量差别切分"]
        R --> E["另一半样本<br/>估计叶子增量"]
        S --> E --> T["多棵树平均<br/>增量 + 区间"]
    end
    subgraph D["DragonNet"]
        X["特征"] --> Z["共享表示"]
        Z --> Q0["不发券的结果"]
        Z --> Q1["发券的结果"]
        Z --> G["发券概率<br/>一层线性"]
        Q0 --> P["平均增量<br/>带定向正则"]
        Q1 --> P
        G --> P
    end
```

## 手算例子

**切分**。父节点 100 人，某切分把 60 人分到左边，增量 0.3；40 人在右边，增量 −0.1。得分 $0.6\times0.4\times0.4^2=0.0384$。另一切分 90 对 10，增量 0.2 对 −0.3：得分 $0.9\times0.1\times0.5^2=0.0225$。虽然差距更大，但右边人太少，不划算。

**双重稳健**。某人发了券， $y=1$， $Q(1)=0.7,Q(0)=0.5,g=0.25$。模型部分 $0.2$，修正部分 $\frac{1}{0.25}(1-0.7)=1.2$，合计 1.4。单个人的值很夸张，因为他“本不太可能拿到券”，要代表四个人。平均之后才有意义，这也说明 $g$ 接近 0 时方差会失控。

## 从零实现

因果树、诚实划分、分组估计误差的森林，以及 DragonNet，都写在一起。

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor as GB, HistGradientBoostingClassifier as GC
from sklearn.model_selection import cross_val_predict
sig = lambda z: 1 / (1 + np.exp(-z))

def data(n, seed, confounded=True, effect=True):
    r = np.random.default_rng(seed); X = r.normal(size=(n, 6)); e = sig(1.2 * X[:, 0]) if confounded else np.full(n, .5); tau = 1. * (X[:, 1] > 0) if effect else np.zeros(n); W = (r.random(n) < e) * 1.
    return X, W, 1.5 * X[:, 0] + np.sin(X[:, 2]) + tau * W + r.normal(size=n), tau, e

def grow(X, W, Y, est, r, leaf=10, depth=6, mtry=4):
    """选择切分用 X、W、Y；叶子里的效果用 est=(X,W,Y) 估计。est 与前者不同就是“诚实树”。"""
    theta = lambda w, y: ((w - w.mean()) @ y) / max(((w - w.mean())**2).sum(), 1e-9)
    def node(I, J, d):
        t = theta(est[1][J], est[2][J]) if len(J) > 3 else 0.; w, y = W[I], Y[I]
        if d == 0 or len(I) < 2 * leaf or len(J) < 2 * leaf: return t
        wc = w - w.mean(); rho = wc * (y - y.mean() - wc * theta(w, y)) / max(wc.var(), 1e-9); best = (0, None)                       # GRF 的伪结果：在它上面做普通回归切分
        for f in r.choice(X.shape[1], mtry, False):
            o = np.argsort(X[I, f]); c = np.cumsum(rho[o]); k = np.arange(1, len(I)); gain = (c[:-1]**2 / k + (c[-1] - c[:-1])**2 / (len(I) - k))[leaf - 1:-leaf]
            if len(gain) and gain.max() > best[0]: q = gain.argmax() + leaf - 1; best = (gain.max(), f, (X[I, f][o[q]] + X[I, f][o[q + 1]]) / 2)
        if best[1] is None: return t
        _, f, v = best; a, b = X[I, f] <= v, est[0][J, f] <= v
        if min(b.sum(), (~b).sum()) < leaf: return t
        return f, v, node(I[a], J[b], d - 1), node(I[~a], J[~b], d - 1)
    return node(np.arange(len(X)), np.arange(len(est[0])), depth)

def predict(t, X):
    if not isinstance(t, tuple): return np.full(len(X), t)
    out = np.empty(len(X)); a = X[:, t[0]] <= t[1]; out[a], out[~a] = predict(t[2], X[a]), predict(t[3], X[~a]); return out

def residual(X, W, Y): kw = dict(max_iter=80, learning_rate=.06, max_leaf_nodes=8, random_state=0); return W - cross_val_predict(GC(**kw), X, W, cv=5, method="predict_proba")[:, 1], Y - cross_val_predict(GB(**kw), X, Y, cv=5)

def forest(X, W, Y, Xt, honest=True, groups=40, per=4, seed=0):          # 每组共用一半样本，组间方差减去组内方差 → 估计误差
    r = np.random.default_rng(seed); P = np.empty((groups, per, len(Xt)))
    for g in range(groups):
        half = r.permutation(len(X))[:len(X) // 2]
        for b in range(per):
            s = r.choice(half, len(half) // 2, False); m = len(s) // 2; i, j = (s[:m], s[m:]) if honest else (s, s); P[g, b] = predict(grow(X[i], W[i], Y[i], (X[j], W[j], Y[j]), r), Xt)
    v = P.mean(1).var(0, ddof=1) - P.var(1, ddof=1).mean(0) / per; return P.mean((0, 1)), np.sqrt(np.maximum(v, 1e-6))

class Dragon(nn.Module):                                               # 共享表示 → 两个结果头 + 倾向得分头，外加一个标量 ε
    def __init__(self, d=6, h=64): super().__init__(); self.z = nn.Sequential(nn.Linear(d, h), nn.ELU(), nn.Linear(h, h), nn.ELU()); self.q = nn.ModuleList(nn.Sequential(nn.Linear(h, 32), nn.ELU(), nn.Linear(32, 1)) for _ in range(2)); self.g = nn.Linear(h, 1); self.eps = nn.Parameter(torch.zeros(1))
    def forward(self, x): z = self.z(x); return self.q[0](z)[:, 0], self.q[1](z)[:, 0], torch.sigmoid(self.g(z)[:, 0]).clamp(.02, .98)

def dragon(X, W, Y, prop=1., treg=1., steps=1200, seed=0):
    torch.manual_seed(seed); x, w, y = (torch.tensor(v, dtype=torch.float32) for v in (X, W, Y)); m = Dragon(X.shape[1]); opt = torch.optim.Adam(m.parameters(), 2e-3, weight_decay=1e-4)
    for _ in range(steps):
        i = torch.randint(0, len(x), (256,)); q0, q1, g = m(x[i]); q = torch.where(w[i] > 0, q1, q0); l = F.mse_loss(q, y[i]) + prop * F.binary_cross_entropy(g, w[i])
        if treg: l = l + treg * F.mse_loss(q + m.eps * (w[i] / g - (1 - w[i]) / (1 - g)), y[i])                                      # 定向正则
        opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad(): q0, q1, g = m(x); k = (g > .03) & (g < .97); d = q1 - q0 + (m.eps * (1 / g + 1 / (1 - g)) if treg else 0); return d[k].mean().item()

if __name__ == "__main__":
    import sys; part = sys.argv[1] if len(sys.argv) > 1 else "all"; Xt, _, _, tau, _ = data(1000, 77)
    if part in ("all", "a"):
        rows = {}
        for seed in range(3):
            X, W, Y, _, _ = data(3000, seed); Wr, Yr = residual(X, W, Y)
            for n, a in {"直接用原始数据": (X, W, Y), "先去掉混杂再建树": (X, Wr, Yr)}.items(): p, s = forest(*a, Xt, seed=seed); rows.setdefault(n, []).append((np.sqrt(((p - tau)**2).mean()), p[tau == 0].mean(), p[tau == 1].mean()))
        for n, v in rows.items(): v = np.mean(v, 0); print(f"{n}  误差 {v[0]:.3f}  真实增量 0 的人估成 {v[1]:.3f}  真实增量 1 的人估成 {v[2]:.3f}", flush=True)
    if part in ("all", "b"):
        for honest in (False, True):
            out = []
            for seed in range(4): X, W, Y, t, _ = data(1500, seed, False, False); p, s = forest(X, W, Y, Xt[:300], honest, 40, 20, seed); out.append((p.std(), np.abs(p).max(), np.mean(np.abs(p) <= 1.96 * s)))
            v = np.mean(out, 0); print(f"真实增量全为 0，{'诚实' if honest else '不诚实'}  估计值的离散程度 {v[0]:.3f}  最大的假增量 {v[1]:.3f}  95% 区间覆盖率 {v[2]:.3f}", flush=True)
    if part in ("all", "c"):
        for n in (500, 3000):
            res = {}
            for seed in range(6):
                X, W, Y, t, e = data(n, seed); res.setdefault("两组相减", []).append(Y[W == 1].mean() - Y[W == 0].mean() - t.mean())
                for k, a in {"TARNet": dict(prop=0., treg=0.), "DragonNet": dict(treg=0.), "DragonNet+定向正则": {}}.items(): res.setdefault(k, []).append(dragon(X, W, Y, seed=seed, **a) - t.mean())
            print(f"样本 {n}  平均增量的误差  " + "  ".join(f"{k} {np.abs(v).mean():.3f}（偏差 {np.mean(v):+.3f}）" for k, v in res.items()), flush=True)
```

单线程 CPU 上约 5 分钟，可以用参数 a、b、c 分别运行三部分。

**a. 有混杂时，先去混杂**（真实增量一半人为 0，一半人为 1）：

| | 误差 | 增量为 0 的人估成 | 增量为 1 的人估成 |
| --- | --- | --- | --- |
| 直接建森林 | 0.660 | 0.813 | 1.377 |
| 先减去可预测部分 | **0.139** | 0.045 | 0.893 |

**b. 真实增量全为 0 时，会不会无中生有**：

| | 估计值的离散程度 | 最大的假增量 | 95% 区间实际覆盖 |
| --- | --- | --- | --- |
| 不诚实 | 0.274 | 1.013 | 0.902 |
| 诚实 | **0.068** | **0.250** | 0.838 |

诚实森林的假增量小得多。但两者的区间都没达到 95%，**诚实的反而更低**：它的估计很集中，误差的估计也偏小。这里只有 40 组共 800 棵树，正式的软件包默认几千棵。区间不能只看公式，要用模拟检查。

**c. 平均增量的误差**，六个种子平均：

| 样本 | 两组相减 | TARNet | DragonNet | DragonNet + 定向正则 |
| --- | --- | --- | --- | --- |
| 500 | 1.495 | 0.206 | 0.225 | **0.170** |
| 3000 | 1.402 | **0.064** | 0.073 | 0.085 |

三种网络都远胜直接相减，彼此之间没有稳定的差别。本例只有 6 个特征，共享表示装得下全部信息，“只保留混杂”没有用武之地。论文也报告 DragonNet 的优势随样本增加而缩小。

## 实验结论

- **因果森林**：特征为 8 维、5000 个样本时，均方误差 0.03，50 近邻为 0.21；95% 区间实际覆盖 0.90。维度更高、规律更尖锐时，覆盖率会降到 0.73。
- **局部中心化**：混杂与异质性同时存在时，误差从 1.92 降到 0.91（10 维，800 样本）。
- **DragonNet**：ACIC 2018 数据上，平均增量的误差从 TARNet 的 1.45 降到 0.55，加定向正则后 0.35；IHDP 上只从 0.13 降到 0.11。约一半的数据集有提升，提升时幅度大。结果对“截掉极端倾向得分”的阈值很敏感。

## 用在流失预测时

1. 需要向业务方说明“哪些人群增量显著”时，用因果森林，把区间下限大于 0 的人作为首批对象。
2. 只要一个活动总体值不值，用双重稳健估计平均增量，不必建个体模型。
3. 历史活动几乎都不是随机的。先画出两组倾向得分的分布，几乎没有重叠的人群，任何方法都估不出来。

## 注意

1. 森林给出的个体增量被平均过，通常比真实差异更平缓，适合排序，绝对值要保守解读。
2. 所有方法都假设混杂因素已被记录。这一条**无法用数据检验**，只能靠业务判断和敏感性分析。
3. 倾向得分预测得越准不代表越好。若能完美预测谁会拿到券，就没有可比较的人了。

## 在谱系中的位置

从[随机森林与提升树](../00-foundations/gbdt.md)继承切分，从[元学习器](uplift-metalearners.md)继承残差分解。DragonNet 的共享底座加多个头，结构上是[多任务学习](../60-optimization-transfer/multi-task-experts.md)的特例。因果森林的区间依赖渐近理论，想要有限样本下的保证，见[保形预测](conformal-prediction.md)。

## 自测

1. 诚实树每一步只用一半样本，为什么误差反而可能更小？
2. DragonNet 的倾向得分头为什么故意设计得很弱？
3. 双重稳健估计“一个错了也没关系”，是不是意味着可以随便选模型？

<details>
<summary>参考答案</summary>

1. 不诚实的树把噪声当成增量报告出来，偏差很大。诚实树方差稍大，但去掉了这部分偏差。
2. 如果头自己很强，它就能从任意表示里算出发券概率，共享表示不必改变。只有一层线性时，概率信息必须已经在共享表示里。
3. 不是。它要求至少一个模型足够准确。两个都有明显错误时，误差会相乘，倾向得分接近 0 或 1 时还会放大噪声。

</details>

## 参考资料

- 因果森林：[arXiv:1510.04342](https://arxiv.org/pdf/1510.04342)
- 广义随机森林：[arXiv:1610.01271](https://arxiv.org/pdf/1610.01271)
- DragonNet：[arXiv:1906.02120](https://arxiv.org/pdf/1906.02120)

---

上一篇：[增量建模与元学习器](uplift-metalearners.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[概率校准](calibration.md)
