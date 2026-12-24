# 概率校准：让“80%”真的是 80%

> **一句话**：排序准确不等于概率准确。用一小份没见过的数据，学一个从分数到概率的单调映射，就能修正过度自信。

- 家族：从预测到决策
- 时间：Platt 缩放 1999；保序回归 2002；温度缩放 2017
- 原文：[On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599)

## 要解决什么问题

AUC 只看排序。把所有概率都除以 10，AUC 一点不变。但业务常常直接使用概率：

- 预期损失 = 流失概率 × 客户价值。
- 挽留成本 4 元、收益 40 元，那么概率高于 10% 就该出手。
- 把几个模型的概率相加或比较。

[▶ 动图：概率不准，按成本定的阈值就会错](../../demos/cal-threshold.html)

1. 校准的概率按 $4/40=0.10$ 划线，触达 82% 的人，正好落在收益曲线的最高点附近。
2. 过度自信的模型同样按 0.10 划线，实际上是在真实概率 0.32 处划线，只触达 42% 的人，少赚 20%。两者的 AUC 完全相同。
3. 把“过度自信倍数”调到 1，两条线重合。

## 推导

### 第一步：什么叫校准

```math
P(\,Y=1\mid\hat p=p\,)=p\quad\text{对所有 }p
```

所有被预测为 0.8 的人里，应当恰好有 80% 流失。注意它只约束**平均**：给每个人都预测总体流失率，是完美校准的，却毫无用处。校准必须和区分能力一起看。

### 第二步：怎样测量

把样本按预测概率分成 $M$ 组，计算加权平均差距：

```math
\mathrm{ECE}=\sum_{m=1}^M\frac{|B_m|}{n}\,\big|\,\bar y(B_m)-\bar p(B_m)\,\big|
```

ECE 依赖分组方式，样本少时还会偏大。所以最好同时看**对数损失**，它既奖励区分，也奖励校准。

### 第三步：为什么会过度自信

用对数损失训练时，一旦训练集的样本都分对了，把所有分数继续放大，损失仍会下降。模型于是不断提高自信，测试集上的概率越来越极端。Guo 等人发现，网络更深更宽、使用批归一化、减少权重衰减，都会加剧这个现象。

### 第四步：三种修正

固定原模型，在**校准集**上学一个从分数 $z$ 到概率的映射：

| 方法 | 公式 | 参数 | 能修什么 |
| --- | --- | --- | --- |
| 温度缩放 | $\sigma(z/T)$ | 1 个 | 整体过度自信或不够自信 |
| Platt 缩放 | $\sigma(az+b)$ | 2 个 | 再加上整体偏高或偏低 |
| 保序回归 | 任意单调阶梯函数 | 随数据增加 | 任何单调的扭曲 |

$T$ 用校准集上的对数损失选出， $T>1$ 表示原来过度自信。三种方法都是单调的，所以前两种完全不改变 AUC；保序回归会把一段分数合并成同一个值，AUC 可能略降。

多分类时，温度缩放把所有类别的分数除以同一个 $T$，最大的仍然最大，**预测类别和准确率都不变**。

[▶ 动图：可靠性图：说 80% 的时候，真的有 80% 吗](../../demos/cal-reliability.html)

1. 播放，温度从 1 升到 3.05，ECE 从 0.155 降到 0.009，各点移到对角线上。
2. 把“过度自信倍数”调到 0.6，最佳温度变成小于 1，模型原本过于谨慎。
3. 把“整体偏移”调到 1，温度怎么调都不能完全对齐。它只能把分数往 0 收缩，还需要平移。

### 第五步：灵活程度要与校准集大小匹配

[▶ 动图：校准集多大，才敢用灵活的方法](../../demos/cal-methods.html)

1. 默认真实形状是两级台阶，只有 100 个校准样本。播放五份不同的校准集，橙色阶梯每次都不一样，五次平均后 Platt 最准。
2. 把样本数调到 10000，保序回归紧贴真实曲线，另外两种受形状限制，无法再改善。
3. 把真实形状改成“标准 S 形”，温度缩放用最少的数据就够了。

## 图解

```mermaid
flowchart LR
    D["训练集"] --> M["训练模型<br/>然后固定"]
    M --> Z["分数 z"]
    C["校准集<br/>模型没见过"] --> Z
    Z --> F["学单调映射<br/>温度、Platt、保序"]
    F --> P["校准后的概率"]
    T["更新时期的测试集"] --> E["可靠性图<br/>ECE、对数损失"]
    P --> E
    P --> A["按成本设阈值"]
```

## 手算例子

**温度**。分数 $z=4$， $\sigma(4)=0.982$。若 $T=2.5$，则 $\sigma(1.6)=0.832$。分数 $z=-4$ 对称地从 0.018 变成 0.168。排序不变，两端都向中间收。

**负样本采样后的还原**。训练时只保留比例 $r$ 的负样本，模型学到的概率 $q$ 偏高。真实的几率是 $q/(1-q)$ 再乘 $r$，整理得：

```math
p=\frac{q}{q+(1-q)/r}
```

$r=0.2,q=0.6$ 时， $p=\frac{0.6}{0.6+0.4/0.2}=0.231$。

## 从零实现

标签由已知概率生成，所以可以直接检验概率准不准。故意把一个 MLP 训练到过拟合。

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
torch.manual_seed(0)

def data(n, seed, shift=0.):                                             # 真实流失概率已知，可以直接检验“概率准不准”
    r = np.random.default_rng(seed); X = r.normal(size=(n, 20)).astype(np.float32); z = 1.2 * X[:, 0] - X[:, 1] + .8 * X[:, 2] * X[:, 3] - 1 + shift
    p = 1 / (1 + np.exp(-z)); return X, (r.random(n) < p).astype(np.float32), p

def train(X, y, steps):                                                 # 故意训练到过拟合的 MLP
    m = nn.Sequential(nn.Linear(20, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 1)); opt = torch.optim.Adam(m.parameters(), 1e-3); X, y = torch.tensor(X), torch.tensor(y)
    for _ in range(steps): i = torch.randint(0, len(X), (256,)); l = F.binary_cross_entropy_with_logits(m(X[i])[:, 0], y[i]); opt.zero_grad(); l.backward(); opt.step()
    return lambda A: m(torch.tensor(A)).detach().numpy()[:, 0].astype(np.float64)

sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -60, 60)))
def ece(p, y, bins=15):                                                 # 等频分箱：|平均预测 − 实际比例| 的加权平均
    o = np.argsort(p); return sum(len(b) * abs(p[b].mean() - y[b].mean()) for b in np.array_split(o, bins)) / len(p)
nll = lambda p, y: -np.mean(y * np.log(np.clip(p, 1e-7, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-7, 1)))

def temperature(z, y):                                                  # 只有一个参数：黄金分割搜索使对数损失最小的 T
    f = lambda t: nll(sig(z / np.exp(t)), y); a, b = -3., 4.; g = (5 ** .5 - 1) / 2
    for _ in range(60): c, d = b - g * (b - a), a + g * (b - a); a, b = (a, d) if f(c) < f(d) else (c, b)
    return np.exp((a + b) / 2)

def calibrators(z, y):
    T = temperature(z, y); pl = LogisticRegression().fit(z[:, None], y); iso = IsotonicRegression(out_of_bounds="clip").fit(z, y)
    return T, {"不校准": sig, "温度缩放": lambda v: sig(v / T), "Platt": lambda v: pl.predict_proba(v[:, None])[:, 1], "保序回归": iso.predict}

if __name__ == "__main__":
    X, y, _ = data(4000, 0); Xt, yt, pt = data(40000, 1); Xc, yc, _ = data(5000, 2)
    for steps in (200, 1000, 4000):
        f = train(X, y, steps); z = f(Xt); T, _ = calibrators(f(Xc), yc)
        print(f"训练 {steps:4d} 步  AUC {roc_auc_score(yt, z):.3f}  训练集对数损失 {nll(sig(f(X)), y):.3f}  测试 {nll(sig(z), yt):.3f}  ECE {ece(sig(z), yt):.3f}  最佳温度 {T:.2f}")
    f = train(X, y, 1000); z, zc = f(Xt), f(Xc)
    for n in (100, 1000, 5000):
        print(f"校准集 {n:4d}  " + "  ".join(f"{k} ECE {ece(g(z), yt):.3f} 损失 {nll(g(z), yt):.3f} AUC {roc_auc_score(yt, g(z)):.3f}" for k, g in calibrators(zc[:n], yc[:n])[1].items()))
    Xs, ys, _ = data(40000, 3, shift=-1.); zs = f(Xs); g = calibrators(zc, yc)[1]["Platt"]; print(f"整体流失率从 {yt.mean():.3f} 降到 {ys.mean():.3f}：沿用旧校准 ECE {ece(g(zs), ys):.3f}，用新时期 1000 人重做 {ece(calibrators(zs[:1000], ys[:1000])[1]['Platt'](zs[1000:]), ys[1000:]):.3f}")
    Xb, yb, _ = data(40000, 5); r = np.random.default_rng(4); keep = (yb == 1) | (r.random(len(yb)) < .2); h = train(Xb[keep], yb[keep], 800); q = sig(h(Xt)); fix = q / (q + (1 - q) / .2)
    print(f"负样本只留 20%：平均预测 {q.mean():.3f}，实际 {yt.mean():.3f}；按采样率还原后 {fix.mean():.3f}，ECE {ece(q, yt):.3f} → {ece(fix, yt):.3f}，AUC {roc_auc_score(yt, q):.3f} / {roc_auc_score(yt, fix):.3f}")
```

单线程 CPU 上约 1 分钟。

**训练越久，越自信**：

| 训练步数 | AUC | 训练集对数损失 | 测试对数损失 | ECE | 最佳温度 |
| --- | --- | --- | --- | --- | --- |
| 200 | 0.821 | 0.385 | 0.495 | 0.042 | 1.35 |
| 1000 | 0.775 | 0.037 | 0.909 | 0.181 | 3.94 |
| 4000 | 0.773 | 0.000 | 1.749 | 0.229 | 8.98 |

从 1000 步到 4000 步，AUC 几乎不变，对数损失却翻了一倍。只盯着 AUC 完全看不出来。

**不同校准集大小**（1000 步的模型；ECE / 对数损失）：

| 校准样本 | 不校准 | 温度 | Platt | 保序回归 |
| --- | --- | --- | --- | --- |
| 100 | 0.176 / 0.897 | 0.090 / 0.552 | 0.070 / **0.543** | **0.049** / 0.622 |
| 1000 | 0.176 / 0.897 | 0.064 / 0.538 | **0.011 / 0.526** | 0.029 / 0.566 |
| 5000 | 0.176 / 0.897 | 0.066 / 0.538 | **0.013 / 0.526** | 0.019 / 0.537 |

- 温度缩放停在 0.064。这个模型除了过度自信，整体还有偏移，一个参数修不完。**二分类优先用 Platt**。
- 100 个样本时，保序回归的 ECE 最低，对数损失却更差，AUC 也从 0.777 降到 0.751。它在两端给出了 0 和 1 这样的极端值。**ECE 单独看会误导**。
- 过拟合损失的 0.05 左右 AUC（0.821 对 0.775）无法靠校准找回。校准不能代替早停。

**时期变化**：整体流失率从 34.2% 降到 20.9% 后，沿用旧校准的 ECE 是 0.130；用新时期 1000 人重做，降到 0.015。

**负样本采样**：只保留 20% 负样本，平均预测 0.606，实际 0.342。用公式还原后为 0.353，ECE 从 0.264 降到 0.019，AUC 都是 0.828。

## 实验结论

- Guo 等人（ECE，百分比）：CIFAR-100 的 ResNet-110 从 16.53 降到 1.26，ImageNet 的 DenseNet-161 从 6.28 到 1.99。只有一个参数的温度缩放，在多数图像任务上胜过更复杂的方法。Reuters 上本来就准（0.85），校准后略差（0.91）。
- 2021 年的[重新检验](https://arxiv.org/abs/2106.07998)发现，ViT、MLP-Mixer 等较新的图像模型校准明显更好，“越大越不准”不再普遍成立。**不要假设，要测量**。

## 用在流失预测时

1. 校准集要取**离上线最近**的一段时间，不能与训练集重叠，也不能用来选超参数。
2. 按新老用户、地区分组各画一张可靠性图。总体校准可能掩盖两组的反向偏差。
3. 做了负样本采样、类别加权或 [HEPA](../40-self-supervised/hepa.md) 那样的正样本加权，概率必然偏高，一定要还原或重新校准。
4. 每月重做一次校准，成本很低，往往比重训模型更能恢复概率的准确性。

## 注意

1. 提升树也需要检查。强正则时偏保守，轮数过多时偏自信。
2. 校准之后不要再改动模型，包括与其他模型平均。平均后需要重新校准。
3. 样本少时 ECE 本身有正偏差，比较两个模型时要用同样的样本和分组。

## 在谱系中的位置

[负采样的过度自信](../30-user-behavior/sasrec.md)是同一问题在推荐里的表现，gSASRec 在训练时就修正它。[DeepHit](../60-optimization-transfer/deephit.md) 的排序项会破坏校准，用完需要检查。校准给出一个可信的概率，[保形预测](conformal-prediction.md)则给出一个有覆盖保证的区间。概率可信之后，[增量建模](uplift-metalearners.md)回答该对谁行动。

## 自测

1. 一个模型 AUC 为 0.5，它可能是完美校准的吗？
2. 为什么不能直接用训练集来拟合温度？
3. 校准后 ECE 下降，但对数损失上升，说明什么？

<details>
<summary>参考答案</summary>

1. 可能。给每个人都预测总体流失率，就是校准的，只是没有区分能力。
2. 训练集上模型几乎全对，最优温度会小于 1，反而让它更自信。必须用模型没见过的数据。
3. 映射可能过拟合了校准集，把一些样本推到接近 0 或 1，错了就受重罚；或者合并了分数，损失了区分能力。

</details>

## 参考资料

- 温度缩放：[arXiv:1706.04599](https://arxiv.org/pdf/1706.04599)
- 新一代模型的校准：[arXiv:2106.07998](https://arxiv.org/pdf/2106.07998)

---

上一篇：[因果森林与 DragonNet](causal-forest-dragonnet.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[保形预测](conformal-prediction.md)
