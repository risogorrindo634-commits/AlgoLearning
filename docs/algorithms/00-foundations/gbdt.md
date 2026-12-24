# GBDT：梯度提升树

> **一句话**：一棵接一棵地种小树，每棵新树只负责修正前面所有树加起来还剩下的误差。

- 家族：基础构件
- 时间：1999 – 2001（Friedman）；XGBoost 2016、LightGBM 2017、CatBoost 2018
- 原文：[Greedy Function Approximation: A Gradient Boosting Machine](https://projecteuclid.org/journals/annals-of-statistics/volume-29/issue-5/Greedy-function-approximation-A-gradient-boosting-machine/10.1214/aos/1013203451.full) · [Stochastic Gradient Boosting](https://doi.org/10.1016/S0167-9473(01)00065-2)

这一篇讲三大实现共同的原理：一棵树怎样长出来，为什么“拟合残差”等于在函数空间做梯度下降，以及学习率、树深、采样各自控制什么。读完后再看三篇实现：

| 实现 | 核心问题 | 关键创新 |
| --- | --- | --- |
| [XGBoost](xgboost.md) | 怎样把任意损失和正则化统一进分裂准则 | 二阶目标、稀疏感知、加权分位数草图、块结构 |
| [LightGBM](lightgbm.md) | 数据和特征都很多时怎样快一个数量级 | 直方图做差、按叶生长、GOSS、EFB |
| [CatBoost](catboost.md) | 类别特征和提升过程本身的标签泄漏 | 有序目标编码、有序提升、对称树 |

## 要解决什么问题

表格数据有三个特点：各列含义和量纲都不同，规律常常是“超过某个阈值就突变”，而且混有不少无用的列。线性模型表达不了阈值和交互，单棵深树能表达但极不稳定。GBDT 的做法是用很多棵浅树相加：每棵树都简单、稳定，合起来却可以逼近复杂函数。

## 第一步：一棵回归树怎样长出来

### 分裂准则从哪里来

树把空间切成若干矩形区域，每个区域输出一个常数。给定一个区域内的样本，使平方误差最小的常数就是均值 $\bar y$，此时的误差是 $\sum(y_i-\bar y)^2=\sum y_i^2-\frac{(\sum y_i)^2}{n}$。

把区域切成左右两块， $\sum y_i^2$ 不变，所以误差的减少量只与各侧的**和**与**个数**有关：

```math
\Delta=\frac{S_L^2}{n_L}+\frac{S_R^2}{n_R}-\frac{S^2}{n},\qquad S=\sum y_i
```

这个形式非常重要。它意味着：

1. 把特征排好序，从左到右扫描，每移动一个样本只需更新 $S_L$ 和 $n_L$，一次加法就能得到新的 $\Delta$。
2. 后来的 XGBoost 只是把 $S$ 换成梯度和 $G$，把 $n$ 换成二阶导和 $H+\lambda$，其余完全相同。

### 为什么只能贪心

找全局最优的树是 NP 难问题，所以实际做法是自顶向下，每个节点只选当前最好的一刀。贪心的代价是看不见“单看都没用、合起来才有用”的交互。例如 $y=x_1\oplus x_2$（异或），第一刀的 $\Delta$ 理论上为 0。实践中靠样本的随机不平衡切出第一刀，第二层才显出巨大收益，这就是深度至少为 2 的一个理由。

[▶ 动图：一棵树怎样长出来](../../demos/gbdt-split.html)

这个动图把扫描过程一格一格放出来：

1. 播放时只看中间的绿线。切点每右移一格， $S_L$ 做一次加法，绿线多出一个点。扫描结束后在最高处切开，再对两个子节点重复。
2. 数据是“中间高、两边低”，根节点的曲线有两个峰。第一刀只能选其中一个，第二层才能切出另一个，这就是贪心的含义。
3. 把“叶子最少样本”从 2 调到 8，误差平方和反而从 5.23 降到 2.72。限制改变了第一刀的位置，后面的刀因此更好。**每一步都最优，合起来不一定最优。**

## 第二步：为什么拟合残差就是梯度下降

### 从参数空间到函数空间

普通梯度下降更新参数： $\theta\leftarrow\theta-\eta\nabla_\theta L$。Friedman 换了一个角度：把模型在 $n$ 个训练点上的输出 $F=(F(x_1),\dots,F(x_n))$ 直接看成 $n$ 个自由变量，对它们求导：

```math
r_i=-\frac{\partial \ell(y_i,F(x_i))}{\partial F(x_i)}
```

沿 $r$ 走一步，训练误差下降最快。但这样只更新了 $n$ 个训练点，对新样本没有定义。解决办法是训练一棵树去**近似**这个方向：树在每个区域输出一个常数，于是方向被推广到整个空间。

平方损失 $\frac12(y-F)^2$ 的负梯度恰好是残差 $y-F$，所以“拟合残差”只是特例。换成别的损失，拟合的就不再是残差，而是**伪残差**。

[▶ 动图：函数空间里的梯度下降](../../demos/gbdt-descent.html)

只留两个样本，就能把“函数空间”画在平面上。

1. 默认设置下，残差箭头与等高线垂直，路径沿直线走向目标。每一轮剩下的距离乘以 $1-\eta$。
2. 把 $\eta$ 调到 1.5，会越过目标再折返；调到 2.2，每一步都比上一步更远，训练发散。平方损失下 $\eta<2$ 才收敛，道理与普通梯度下降相同。
3. 取消勾选“树能把两个样本分开”。树只能输出同一个数，路径被限制在对角线上，停在 $(2,2)$。**树的分区能力决定了能走哪些方向**，这是函数空间梯度下降与普通梯度下降的真正区别。

### 完整算法

```text
输入：数据 (x_i, y_i)，损失 ℓ，学习率 η，棵数 M
F₀ = argmin_c Σ ℓ(y_i, c)                     # 平方损失为均值，绝对值损失为中位数，对数损失为对数几率
对 m = 1 … M：
    r_i = −∂ℓ(y_i, F)/∂F，在 F = F_{m−1}(x_i) 处取值   # 负梯度
    用平方误差拟合一棵树到 (x_i, r_i)，得到区域 R₁ … R_J    # 树只负责决定“怎样分区”
    对每个区域：w_j = argmin_w Σ_{i∈R_j} ℓ(y_i, F_{m−1}(x_i) + w)   # 用原损失重新求叶子值
    F_m(x) = F_{m−1}(x) + η · w_{j(x)}
```

倒数第二行常被忽略。树的**结构**用平方误差去拟合梯度，但**叶子值**要用真正的损失重新求一遍。例如绝对值损失的负梯度只有 $\pm1$，若直接输出均值，步长与误差大小无关；换成区域内残差的中位数才合理。

### 换损失就换任务

| 损失 | 初值 $F_0$ | 负梯度 $r_i$ | 叶子值 | 适用 |
| --- | --- | --- | --- | --- |
| 平方 $\frac12(y-F)^2$ | 均值 | $y-F$ | 残差均值 | 普通回归 |
| 绝对值 $\lvert y-F\rvert$ | 中位数 | $\mathrm{sign}(y-F)$ | 残差中位数 | 有离群点 |
| 分位数 $\tau$ | $\tau$ 分位数 | $\tau$ 或 $\tau-1$ | 残差的 $\tau$ 分位数 | 预测区间 |
| 对数损失， $p=\sigma(F)$ | $\ln\frac{\bar y}{1-\bar y}$ | $y-p$ | $\frac{\sum r_i}{\sum p_i(1-p_i)}$ | 二分类 |
| 指数损失 $e^{-yF}$ | 0 | $ye^{-yF}$ | 见论文 | 等价于 AdaBoost |

对数损失那一行的叶子值没有闭式解，表里是一步牛顿法的结果。这已经是 XGBoost 二阶目标的雏形。

[▶ 动图：损失函数与离群点](../../demos/gbdt-loss.html)

1. 平方损失下，4 个离群点的负梯度远大于其他点，60 轮之后曲线被拽出鼓包，正常点处的偏离为 0.49。
2. 换成绝对值损失，所有负梯度都变成 $\pm1$，同样的数据偏离只有 0.18。Huber 居中，为 0.25。
3. 换成 0.9 分位数，曲线整体上移，停在约九成的点之上。模型和树都没有改，只改了梯度和叶子值。

## 图解

```mermaid
flowchart TB
    X["样本 x"] --> T1["第 1 棵树<br/>拟合负梯度"]
    T1 --> E1["更新预测<br/>重新求负梯度"]
    E1 --> T2["第 2 棵树<br/>拟合新的负梯度"]
    T2 --> E2["更新预测<br/>重新求负梯度"]
    E2 --> T3["第 M 棵树"]
    T1 --> S(("η 倍求和"))
    T2 --> S
    T3 --> S
    S --> Y["预测 F(x)"]
```

## 看它在数据上怎样工作

[▶ 动图：梯度提升逐轮拟合](../../demos/gbdt-boosting.html)

建议按下面的顺序操作：

1. 用默认参数点“播放”，注意第一棵树总是先切在 $x\approx6$ 的跳变处，因为那里能减少的误差最多。
2. 把学习率拉到 1。前几轮误差下降更快，但曲线很快开始追逐单个噪声点。
3. 把树深设为 1。一棵树只有一刀，需要很多轮才能拼出正弦的弧度。
4. 把树深设为 4。两三轮就贴住训练点，下方残差几乎消失，这正是过拟合的样子。

训练完成后，预测就是让样本走过每一棵树，把叶子值乘以 $\eta$ 相加：

[▶ 动图：一个样本怎样得到预测](../../demos/gbdt-predict.html)

把“活跃天数”从 5 调到 7，再调到 0，看哪几棵树换了路径。再把天数固定为 7，“消息数”从 50 降到 0，预测会明显下降，而天数为 0 时改消息数影响小得多：这就是树表达的特征交互。

## 手算例子：三轮提升

6 个用户， $x$ 为本周活跃天数， $y$ 为下周使用时长。树深 1， $\eta=0.5$。

| $x$ | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| $y$ | 1 | 1 | 2 | 6 | 6 | 8 |

**初始**： $F_0=4$，残差 $r=[-3,-3,-2,2,2,4]$，误差平方和 46。

**第 1 棵**：残差总和为 0，所以 $\Delta=\frac{S_L^2}{n_L}+\frac{S_R^2}{n_R}$。逐个切点计算：

| 切在 | $S_L$ | $\Delta$ |
| --- | --- | --- |
| 1 之后 | −3 | $9/1+9/5=10.8$ |
| 2 之后 | −6 | $36/2+36/4=27$ |
| **3 之后** | −8 | $64/3+64/3=\mathbf{42.67}$ |
| 4 之后 | −6 | $36/4+36/2=27$ |
| 5 之后 | −4 | $16/5+16/1=19.2$ |

选 $x\le3.5$，左叶 $-8/3$，右叶 $+8/3$。乘 0.5 后， $F_1=[2.67,2.67,2.67,5.33,5.33,5.33]$，误差平方和降到 14。

**第 2 棵**：残差为 $[-1.67,-1.67,-0.67,0.67,0.67,2.67]$，最佳切点仍是 3.5。 $F_2=[2,2,2,6,6,6]$，误差 6。

**第 3 棵**：残差变成 $[-1,-1,0,0,0,2]$。现在切 3.5 只能减少 2.67，而切 5.5 能减少 4.8。**切点换了地方**，因为主要矛盾变成第 6 个用户。 $F_3=[1.8,1.8,1.8,5.8,5.8,7.0]$，误差 2.4。

第三轮最能说明提升的本质：残差自动把注意力引向还没学好的样本。

## 从零实现，并与 scikit-learn 对照

```python
import numpy as np

class Tree:
    """按平方误差生长的回归树（CART）。"""
    def __init__(self, depth, min_leaf=1): self.depth, self.min_leaf = depth, min_leaf
    def fit(self, X, r): self.root = self._grow(X, r, self.depth); return self
    def _grow(self, X, r, depth):
        n, node = len(r), {"value": r.mean()}
        if depth == 0 or n < 2 * self.min_leaf: return node
        best = 1e-12
        for j in range(X.shape[1]):
            o = np.argsort(X[:, j], kind="stable"); x, c = X[o, j], np.cumsum(r[o])[:-1]
            i = np.arange(1, n)                                       # 左边放 i 个样本
            gain = c**2 / i + (c[-1] + r[o][-1] - c)**2 / (n - i) - r.sum()**2 / n
            gain[(x[1:] == x[:-1]) | (i < self.min_leaf) | (n - i < self.min_leaf)] = -1
            k = gain.argmax()
            if gain[k] > best: best = gain[k]; node.update(col=j, cut=(x[k] + x[k+1]) / 2, gain=gain[k])
        if "col" in node:
            m = X[:, node["col"]] <= node["cut"]
            node["L"], node["R"] = self._grow(X[m], r[m], depth-1), self._grow(X[~m], r[~m], depth-1)
        return node
    def predict(self, X):
        out = np.empty(len(X))
        def walk(node, idx):
            if "col" not in node: out[idx] = node["value"]; return
            m = X[idx, node["col"]] <= node["cut"]; walk(node["L"], idx[m]); walk(node["R"], idx[~m])
        walk(self.root, np.arange(len(X))); return out

# 一、复现手算例子
X = np.arange(1., 7)[:, None]; y = np.array([1., 1, 2, 6, 6, 8]); F = np.full(6, y.mean())
for m in range(1, 4):
    t = Tree(1).fit(X, y - F); F = F + 0.5 * t.predict(X)
    print(f"第 {m} 棵 切点 {t.root['cut']} 预测 {F.round(3)} 误差平方和 {((y-F)**2).sum():.2f}")

# 二、与 scikit-learn 逐点对照
from sklearn.ensemble import GradientBoostingRegressor
rng = np.random.default_rng(0); X = rng.normal(size=(1000, 5))
y = np.sin(2*X[:, 0]) + (X[:, 1] > .3) * X[:, 2] + .1 * rng.normal(size=1000)
F = np.full(1000, y.mean())
for _ in range(50): F += 0.1 * Tree(3).fit(X, y - F).predict(X)
sk = GradientBoostingRegressor(n_estimators=50, learning_rate=0.1, max_depth=3).fit(X, y)
print("与 scikit-learn 的最大差异", np.abs(F - sk.predict(X)).max())
```

运行结果：手算的三轮完全复现，第二部分与 scikit-learn 的最大差异在 $10^{-15}$ 量级，即浮点误差，说明这几十行就是完整算法，没有隐藏步骤。

## 三个旋钮各控制什么

### 与随机森林的根本区别

把期望误差拆成偏差平方、方差和噪声。随机森林平均许多**相互独立训练的深树**，深树偏差小、方差大，平均主要压低方差。提升依次叠加**浅树**，浅树方差小、偏差大，叠加主要压低偏差。下面的代码在 20 份不同训练集上重复训练，直接测出两项，再检查学习率与行采样的作用。

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

def make(n, seed):
    r = np.random.default_rng(seed); X = r.uniform(-1, 1, (n, 8))
    f = np.sin(4*X[:, 0]) + 2*(X[:, 1] > .2)*X[:, 2] + X[:, 3]*X[:, 4]
    return X, f, f + r.normal(size=n)*.5
Xt, ft, _ = make(2000, 999)

# 偏差与方差：在 20 份不同训练集上重复训练
def bv(new):
    P = np.stack([new().fit(X, y).predict(Xt) for X, _, y in (make(400, s) for s in range(20))])
    return f"偏差² {((P.mean(0)-ft)**2).mean():.3f}  方差 {P.var(0).mean():.3f}  合计 {((P-ft)**2).mean():.3f}"
print("单棵深树        ", bv(lambda: DecisionTreeRegressor()))
print("随机森林 200 棵 ", bv(lambda: RandomForestRegressor(200, max_features=.5, n_jobs=4)))
for n in (1, 10, 100, 1000): print(f"提升 {n:4d} 棵深 3", bv(lambda: GradientBoostingRegressor(n_estimators=n, max_depth=3)))

# 学习率与子采样：用验证集选最佳棵数
X, _, y = make(1000, 1)
for lr in (1., .3, .1, .03):
    for sub in (1., .5):
        g = GradientBoostingRegressor(n_estimators=int(60/lr), learning_rate=lr, max_depth=3, subsample=sub, random_state=0).fit(X, y)
        e = [((p-ft)**2).mean() for p in g.staged_predict(Xt)]; print(f"η={lr:<4} 行采样={sub} 最佳棵数 {np.argmin(e)+1:4d} 误差 {min(e):.4f}  跑满后 {e[-1]:.4f}")
```

一次运行的结果（随机森林和单棵树没有固定种子，数值会有小幅浮动）：

| 模型 | 偏差² | 方差 | 合计 |
| --- | --- | --- | --- |
| 单棵深树 | 0.173 | 0.550 | 0.724 |
| 随机森林 200 棵 | 0.232 | 0.055 | 0.287 |
| 提升 1 棵 | 0.977 | 0.005 | 0.982 |
| 提升 10 棵 | 0.473 | 0.035 | 0.508 |
| 提升 100 棵 | 0.122 | 0.084 | 0.206 |
| 提升 1000 棵 | 0.073 | 0.130 | 0.203 |

棵数增加，偏差一路下降，方差一路上升，这就是需要早停的原因。随机森林增加棵数不会过拟合，提升会，不过过程很慢。

### 学习率与棵数

| $\eta$ | 不采样：最佳棵数 / 误差 | 行采样 50%：最佳棵数 / 误差 |
| --- | --- | --- |
| 1.0 | 8 / 0.172 | 3 / 0.290 |
| 0.3 | 109 / 0.113 | 45 / 0.130 |
| 0.1 | 354 / 0.104 | 171 / 0.075 |
| 0.03 | 1076 / 0.104 | 705 / **0.067** |

- 学习率缩小为三分之一，需要的棵数大约变为三倍，误差先明显改善，之后趋于平稳。
- 小学习率为什么更好：每棵树只走一小步，后面的树有机会从别的角度修正，相当于对很多棵相近的树做平均。它与 $\ell_1$ 正则化路径有密切联系。
- **行采样要和小学习率配合**。 $\eta=1$ 时采样反而更差，因为单棵树的噪声没有机会被后面的树平均掉； $\eta\le0.1$ 时采样带来明显改善，树也训练得更快。

[▶ 动图：GBDT 关键参数](../../demos/gbdt-params.html)

在下拉框里依次切换四个参数，每次比较三条验证曲线（实线）和训练曲线（虚线）：

| 参数 | 应该看到什么 |
| --- | --- |
| 学习率 | $\eta$ 为 1、0.1、0.02 时，最低点分别在第 1、28、152 轮。小步长的谷底又宽又平 |
| 树深 | 深 6 的训练误差最低，验证误差却最差（0.285 对深 3 的 0.244） |
| 叶子最少样本 | 至少 8 个时最好。1 个时曲线布满尖刺，30 个时切不出细节 |
| 行采样 | 每轮只用一半样本，误差从 0.241 降到 0.235；只用 10% 也能追上，但要约四倍的棵数 |

这是 120 个点的模拟数据，数值只用来看趋势。

### 树深决定交互阶数

深度为 $d$ 的树，每条路径最多涉及 $d$ 个特征，所以整个模型最多表达 $d$ 阶交互：

- 深度 1： $F(x)=\sum_jf_j(x_j)$，纯加性模型，没有交互，但可以逐列画图解释。
- 深度 2：最多两两交互。
- 实践中 4 到 8 通常足够，因为真实数据很少有很强的高阶交互。

[▶ 动图：树深与特征交互](../../demos/gbdt-interaction.html)

1. “同号为正”时，深 1 的验证误差始终停在 1.1 左右，200 棵树也没有进展；深 4 在第 41 轮降到 0.13。
2. 切到“各管各的”，深 1 反而最好（0.098 对深 4 的 0.108）。规律本身没有交互时，多余的深度只会拟合噪声。
3. 切到“圆环”，深 1 只能画出十字形的亮带，因为它是两个单变量函数之和。

## 为什么神经网络在表格上难以取胜

Grinsztajn 等人在中等规模表格上做了对照实验，归纳出三个原因：

1. **网络偏好平滑函数**。人为平滑目标函数后，树的优势缩小，说明树擅长的正是带台阶的函数。
2. **网络更怕无用特征**。加入不含信息的列，MLP 掉分更多。树在分裂时会自动跳过没有增益的列。
3. **表格的坐标轴有意义**。对特征做随机旋转后，排名反转。MLP 对旋转不敏感，等于浪费了“每一列本身就有含义”这条信息。

谱系里的表格网络正是逐条补救：[数值嵌入](../20-tabular/numerical-embeddings.md)对付第 1 条，[RealMLP](../20-tabular/realmlp.md) 的特征缩放对付第 2 条，逐列嵌入对付第 3 条。也要避免过度解读：McElfresh 等人在 176 个数据集上发现，很多数据集上两类方法差别很小，认真调参比换模型更重要。

## 注意

1. **不能外推**。训练集里最大的活跃次数是 100，遇到 500 时给出的仍是最边上那片叶子的值。有趋势的目标要先差分，或改为预测增长率。
2. **必须按时间切分**。用户行为数据随机切分会让未来信息进入训练集，离线分数虚高。
3. **不能直接读长序列**。它没有“顺序”概念，需要先人工聚合出近 7 天、近 30 天之类的特征。
4. **特征重要性会误导**。按增益统计的重要性偏向取值多的列，相关的列会互相瓜分重要性。建议在验证集上用置换重要性或 SHAP 复核。
5. **输出概率不一定校准**。用了样本加权或早停很早时，应单独检查校准曲线。

## 三个实现怎么选

| 场景 | 建议 | 理由 |
| --- | --- | --- |
| 第一次尝试，数值特征为主 | LightGBM 或 XGBoost（`hist`） | 速度快，资料多 |
| 百万行以上或高维稀疏 | LightGBM | GOSS 与 EFB 正是为此设计 |
| 类别特征多且取值多 | CatBoost | 有序编码避免泄漏，默认参数稳健 |
| 几千行的小数据 | CatBoost，或限制叶子数的 XGBoost | 按叶生长在小数据上容易过拟合 |
| 自定义损失、单调约束 | 三者都支持，XGBoost 文档最完整 | |

认真调参后，三者精度通常非常接近。选型时训练速度、类别处理和部署方式往往比精度差别更重要。

## 在谱系中的位置

三个主要实现是 [XGBoost](xgboost.md)、[LightGBM](lightgbm.md) 和 [CatBoost](catboost.md)。“多模型相加”的思想启发了 [TabM](../20-tabular/tabm.md) 这类单网隐式集成；“阈值切分”对应网络侧的 [PLE 与 PLR](../20-tabular/numerical-embeddings.md)。

## 自测

1. 为什么叶子值要用原损失重新求解，而不是直接用负梯度的均值？
2. 学习率减半，为什么通常要增加棵数？为什么最终误差可能更低？
3. 随机森林加树不会过拟合，提升加树会。原因是什么？

<details>
<summary>参考答案</summary>

1. 负梯度只给出方向，不给出合适的步长。绝对值损失的负梯度只有 ±1，用均值会让步长与真实误差大小无关。
2. 每步幅度变小，要走更多步才能达到同样的拟合程度。多棵相近的小步相互平均，降低了方差，所以误差可能更低。
3. 随机森林的树各自独立训练，加树只是把平均值估得更准。提升的每棵新树都在减小训练误差，信号学完之后剩下的残差就是噪声，继续加树就会拟合噪声。

</details>

## 参考资料

- Friedman，2001，《Greedy Function Approximation》：[Project Euclid](https://projecteuclid.org/journals/annals-of-statistics/volume-29/issue-5/Greedy-function-approximation-A-gradient-boosting-machine/10.1214/aos/1013203451.full)。算法 1 就是上面的伪代码。
- Hastie、Tibshirani、Friedman，《The Elements of Statistical Learning》第 10 章：[官方免费版](https://hastie.su.domains/ElemStatLearn/)。讲提升与指数损失、收缩与 $\ell_1$ 路径的关系。
- Grinsztajn 等，树模型为何在表格上仍占优：[arXiv:2207.08815](https://arxiv.org/pdf/2207.08815)
- McElfresh 等，神经网络何时胜过提升树：[arXiv:2305.02997](https://arxiv.org/pdf/2305.02997)
- XGBoost 官方教程，从目标函数推导提升树：[Introduction to Boosted Trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html)
- scikit-learn 用户指南：[Gradient-boosted trees](https://scikit-learn.org/stable/modules/ensemble.html#gradient-boosted-trees)

---

[返回目录](../../../README.md) ｜ 下一篇：[XGBoost](xgboost.md)
