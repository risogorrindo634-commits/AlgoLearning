# 时间漂移下的表格学习：切分、时间嵌入与特征调制

> **一句话**：数据的含义会随时间改变。先把训练和验证切对，再让模型知道“现在是什么时候”，并据此重新解释每个特征。

- 家族：表格学习
- 时间：时间切分与时间嵌入 2025；特征调制 2025，NeurIPS 2025
- 原文：[Understanding the Limits of Deep Tabular Methods with Temporal Shift](https://arxiv.org/abs/2502.20260) · [Feature-aware Modulation for Learning from Temporal Tabular Data](https://arxiv.org/abs/2512.03678)

## 要解决什么问题

表格模型的评测大多随机划分训练和测试，默认两者分布相同。真实业务里，训练用过去，部署在未来。产品改版、价格调整、季节更替，都会让同一个数字的含义改变。

漂移至少有三种，应对方式不同：

| 类型 | 例子 | 这一篇的办法 |
| --- | --- | --- |
| 特征的分布变了 | 全体用量逐月上涨 | 特征调制、当期排名 |
| 规律本身变了 | 过去低活跃会流失，改版后不再如此 | 用更新的数据、时间嵌入 |
| 周期性变化 | 假期用量普遍下降 | 时间嵌入里的周期项 |

[▶ 动图：“用量 30”在年初算高，在年底只算普通](../../demos/shift-semantic.html)

1. 播放 24 个月。真正决定标签的是“在当月是否偏高”，这条规律从未改变。
2. 但第 0 月学到的固定阈值，准确率从 100% 降到第 5 月的 75%、第 24 月的 25%。随时间调整的阈值始终是 100%。
3. 把“波动每月放大”调到 0，第 24 月的固定阈值准确率是 19%。只要整体水平在上涨，固定阈值就会失效。

## 推导

### 第一步：先把切分做对

常见做法是把时间轴切成“训练、验证、测试”三段。它有一个不起眼的代价：**验证集占据了离测试最近的那一段**，模型永远学不到最新的规律。

2025 年 2 月的论文把影响拆成两部分：

- **训练滞后**：训练数据的末尾离测试有多远。消除滞后平均提升 1.62%。
- **验证偏差**：验证集离训练多远，应当与测试离训练多远相当。减小偏差平均提升 0.59%。

由此得到的切分是：**训练集紧贴测试期，验证集放在训练集之前**。时间倒过来看，验证与训练的距离，正好模拟测试与训练的距离。论文报告平均提升 2.18%。

[▶ 动图：划分方式决定训练数据有多旧](../../demos/shift-split.html)

1. 默认规律每周移动 0.05。常见切分的测试准确率是 51.0%，训练紧贴测试的切分是 70.6%。
2. 把移动速度调到 0，三种切分都是 94.3%。**没有漂移时，怎么切都一样**。
3. 随机验证在这里得分相同，但论文发现它让结果的波动扩大到原来的 2.5 倍左右，模型选择不稳定。

> 把验证集放在训练之前，看上去像是“用未来预测过去”。它只用来选超参数和早停，测试期的数据从未参与训练，所以不构成对测试的泄漏。更稳妥的办法是：用常规切分选好超参数，再用全部最新数据重训一次。

### 第二步：告诉模型现在是什么时候

直接把时间戳当一列加入，模型只会切出“第 40 周之前/之后”，对没见过的第 50 周毫无帮助。论文改用周期项加趋势项：

```math
\psi(t)=\big[\sin(2\pi kt/T),\ \cos(2\pi kt/T),\ \ldots,\ \text{趋势}(t)\big],\qquad T\in\{\text{年, 月, 周, 日}\}
```

未来的日期虽然没见过，但“一年中的第几周”见过，所以能够推广。平均提升 0.54%，对普通 MLP 是 1.31%。

### 第三步：让时间直接修改特征

只把 $\psi(t)$ 拼在输入后面，网络得自己学会“在 5 月把用量减去 30 再看”，这是乘法关系，MLP 学起来费力。特征调制直接给出这种结构。每个特征有三个由时间算出的参数：

```math
\tilde x=\gamma(\psi)\cdot\mathrm{YJ}\big(x;\lambda(\psi)\big)+\beta(\psi)
```

- $\beta$ 平移：对付整体上涨。
- $\gamma$ 缩放：对付波动变大。
- $\lambda$ 改变形状：Yeo-Johnson 变换，把右偏的长尾压回来。

```math
\mathrm{YJ}(x;\lambda)=\begin{cases}\dfrac{(x+1)^\lambda-1}{\lambda}&x\ge0,\ \lambda\neq0\\[4pt]-\dfrac{(1-x)^{2-\lambda}-1}{2-\lambda}&x<0,\ \lambda\neq2\end{cases}
```

[▶ 动图：先改形状，再缩放，再平移](../../demos/shift-yj.html)

1. 默认 $\lambda=-0.2$，偏度从 4.00 变为 0.12，长尾被压平。
2. 把 $\lambda$ 调到 1， $\gamma$ 调到 1， $\beta$ 调到 0，分布完全不变。所以可以从“什么都不改”开始训练。
3. $\gamma$ 只改宽窄， $\beta$ 只改位置，两者都不能修复偏斜。

调制放在输入、中间层还是输出？论文对 MLP 的结果是：只放输入提升 1.83%，只放输出 1.02%，只放中间 0.26%，全放 2.09%。**越靠近原始特征越有用**，因为含义的变化就发生在那里。

## 图解

```mermaid
flowchart LR
    T["时间戳"] --> P["周期项 + 趋势项"]
    P --> M["小网络<br/>算出 λ、γ、β"]
    X["原始特征"] --> Y["改形状、缩放、平移"]
    M --> Y
    Y --> N["任意骨干<br/>MLP / TabM"]
    N --> O["预测"]
    P -.->|"只拼接时间嵌入"| N
```

## 手算例子

| | 平均用量 | 波动 | 用量 30 的标准分 |
| --- | --- | --- | --- |
| 1 月 | 20 | 5 | $(30-20)/5=2.0$，很高 |
| 12 月 | 32 | 10 | $(30-32)/10=-0.2$，普通 |

令 $\lambda=1$， $\gamma=1/\text{波动}$， $\beta=-\text{均值}/\text{波动}$，调制就等于标准分。也就是说，“按当月标准化”是特征调制的一个特例，而后者还能学出更灵活的形式。

## 从零实现

第一列的整体水平随周变化，标签只取决于“在当周是否偏高”。前 48 周训练，后 12 周测试。

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

def data(kind, seed=0, weeks=60, n=300):                                # x0 的整体水平随周变化；标签只看“在当周是否偏高”
    r = np.random.default_rng(seed); w = np.repeat(np.arange(weeks), n); X = r.normal(size=(len(w), 6)); level = 1.5 * np.sin(2 * np.pi * w / 13) if kind == "季节" else .05 * w; scale = 1.
    z = X[:, 0].copy(); logit = 2.2 * (z > .4) + 1.2 * X[:, 1] * (z > -.5) - 1.2; y = (r.random(len(w)) < 1 / (1 + np.exp(-1.5 * logit))).astype(np.float32); X[:, 0] = level + scale * z; return X.astype(np.float32), w.astype(np.float32), y

def psi(w, end=48.): t = w[:, None] / end; k = torch.tensor([1., 2, 4]) * 2 * np.pi / 52 * end; return torch.cat([torch.sin(t * k), torch.cos(t * k), 2 * t - 1], 1)      # 年、半年、季度周期的傅里叶项 + 趋势

def yj(x, lam):                                                         # Yeo-Johnson：λ=1 时恒等，λ 偏离 1 时拉伸一侧
    p, q = x.clamp(min=0) + 1, (-x).clamp(min=0) + 1; l = lam.clamp(.05, 1.95); return torch.where(x >= 0, (p**l - 1) / l, -(q**(2 - l) - 1) / (2 - l))

class Net(nn.Module):
    def __init__(self, mode, d=6, h=64):
        super().__init__(); self.mode = mode; self.f = nn.Sequential(nn.Linear(d + (7 if mode == "embed" else 0), h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
        self.m = nn.Sequential(nn.Linear(7, 32), nn.ReLU(), nn.Linear(32, 3 * d)); nn.init.zeros_(self.m[2].weight); nn.init.zeros_(self.m[2].bias)               # 从“什么都不改”开始
    def forward(self, x, w):
        p = psi(w)
        if self.mode == "embed": x = torch.cat([x, p], 1)
        if self.mode == "modulate": g, b, l = self.m(p).chunk(3, 1); x = g.exp() * yj(x, 1 + torch.tanh(l)) + b
        return self.f(x)[:, 0]

def fit(mode, tr, te, steps=1500):
    X, w, y = map(torch.tensor, tr); mu, sd = X.mean(0), X.std(0); out = []
    for seed in range(3):
        torch.manual_seed(seed); m = Net(mode); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-3)
        for s in range(steps): b = torch.randint(0, len(y), (256,)); l = F.binary_cross_entropy_with_logits(m((X[b] - mu) / sd, w[b]), y[b]); opt.zero_grad(); l.backward(); opt.step(); opt.param_groups[0]["lr"] = 2e-3 * (1 - s / steps)
        with torch.no_grad(): out.append(roc_auc_score(te[2], m((torch.tensor(te[0]) - mu) / sd, torch.tensor(te[1]))))
    return np.mean(out)

if __name__ == "__main__":
    gbdt = lambda tr, te, f=lambda x, w: x: roc_auc_score(te[2], HistGradientBoostingClassifier(random_state=0, max_iter=150, learning_rate=.05).fit(f(tr[0], tr[1]), tr[2]).predict_proba(f(te[0], te[1]))[:, 1])
    def rank(x, w): x = x.copy(); [x.__setitem__((w == k, 0), x[w == k, 0].argsort().argsort() / (w == k).sum()) for k in np.unique(w)]; return x
    for kind in ("季节", "趋势"):
        X, w, y = data(kind); cut = lambda lo, hi: tuple(v[(w >= lo) & (w < hi)] for v in (X, w, y)); tr, te = cut(0, 48), cut(48, 60)
        print(f"[{kind}漂移] 提升树 {gbdt(tr, te):.3f}  提升树+周序号 {gbdt(tr, te, lambda x, w: np.c_[x, w]):.3f}  提升树+当周排名 {gbdt(tr, te, rank):.3f}  " + "  ".join(f"{n} {fit(k, tr, te):.3f}" for n, k in {"静态 MLP": "static", "MLP+时间嵌入": "embed", "MLP+特征调制": "modulate"}.items()))
    print("趋势漂移下的训练滞后，都用 36 周训练", {f"距测试 {48 - e} 周": round(gbdt(cut(e - 36, e), te), 3) for e in (36, 42, 48)}, "(提升树)")
```

单线程 CPU 上约 80 秒。AUC：

| 方法 | 季节性漂移 | 持续上涨 |
| --- | --- | --- |
| 提升树 | 0.787 | 0.815 |
| 提升树 + 周序号 | 0.766 | 0.838 |
| 提升树 + **当周排名** | **0.876** | **0.876** |
| 静态 MLP | 0.782 | 0.833 |
| MLP + 时间嵌入 | 0.856 | 0.828 |
| MLP + 特征调制 | 0.859 | 0.785 |

这张表里有两个不太舒服的事实：

- **特征调制在持续上涨时反而最差**。季节会重复，训练时见过；趋势要外推，由网络算出的 $\beta(t)$ 到了没见过的时间就不可靠。
- **最简单的当周排名两边都最好**。它不需要外推，直接用测试当周的全体用户作为参照。代价是需要成批打分，并且会抹掉“全体一起变差”这种信号。

另外，都用 36 周训练，训练末尾距测试 12 周、6 周、0 周的 AUC 分别是 0.778、0.806、0.820。训练滞后的影响不小。

## 实验结论

- 特征调制用在 [TabM](tabm.md) 上取得最好的平均名次 3.5，比 TabM 再提升 0.56%；MLP 提升 2.09%。作者称这是第一次有深度表格方法在时间漂移下稳定超过提升树。
- 对已使用[分段线性编码](numerical-embeddings.md)的 MLP，提升只有 0.18%。两种方法都在改造数值特征，作用重叠。
- 检索类方法受滞后影响更大。[ModernNCA](modernnca.md) 消除滞后的提升是 2.19%，高于平均。

## 用在用户行为预测时

按投入产出排序：

1. **最后用全部最新数据重训**，消除训练滞后。几乎零成本。
2. **加入当期排名或当期标准分**，与原始值并存，两种信号都保留。
3. **时间嵌入只放周期项**，至少有一整年数据时才加入年周期，否则模型只会记住日期。
4. 以上都做完仍有明显衰减，再尝试特征调制。

## 注意

1. 用随机划分得到的漂亮分数，在时间切分下常常大幅缩水，应以后者为准。
2. 当期统计量必须只用打分时已有的数据计算。先算完整周再给周中打分，就是泄漏。
3. 突变（例如产品改版）既不是周期也不是趋势，任何时间函数都推不出来，只能靠新数据。

## 在谱系中的位置

与序列模型里的 [RevIN 与 SAN](../60-optimization-transfer/revin-san.md) 解决同一个问题，但作用在表格行上。[样本年龄与多窗口训练](../60-optimization-transfer/sample-age.md)从样本权重的角度处理过时数据。骨干可以是 [TabM](tabm.md) 或 [RealMLP](realmlp.md)。

## 自测

1. 验证集离测试最近，选出的超参数更可信，为什么仍可能得不偿失？
2. 只有 10 个月数据时加入年周期项，会出现什么问题？
3. 什么情况下“当周排名”会漏掉重要信号？

<details>
<summary>参考答案</summary>

1. 最近的数据被用来选参数，没有用来学规律。漂移明显时，规律过时的损失可能大于超参数更准的收益。
2. 周期项的每个取值只出现过一次，它等同于日期编号，模型会把那个月的偶然情况当作季节规律。
3. 全体用户一起变化时，例如服务故障使所有人用量减半，排名完全不变。

</details>

## 参考资料

- 时间切分与时间嵌入：[arXiv:2502.20260](https://arxiv.org/pdf/2502.20260)
- 特征调制：[arXiv:2512.03678](https://arxiv.org/pdf/2512.03678)

---

上一篇：[FT-Transformer](ft-transformer.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[ModernNCA](modernnca.md)
