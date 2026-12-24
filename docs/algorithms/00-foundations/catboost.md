# CatBoost：有序提升与对称树

> **一句话**：给样本排一个随机的“先后顺序”，每个样本的编码和残差都只用排在它前面的样本计算，从而切断标签泄漏。

- 家族：基础构件
- 时间：NeurIPS 2018（预印本 2017）
- 原文：[arXiv:1706.09516](https://arxiv.org/abs/1706.09516) · 代码：[catboost/catboost](https://github.com/catboost/catboost)

先读 [GBDT](gbdt.md)。

## 要解决什么问题

CatBoost 的作者指出，当时所有提升库都有同一类隐蔽的缺陷：**用样本自己的标签参与构造它自己的输入或残差**。它在两个地方出现：

1. **目标编码**：用类别的平均标签代替类别，均值里含有样本自己的标签。
2. **提升过程本身**：计算样本的残差时，用的模型正是在这个样本上训练出来的。

训练时一切都好，测试时样本自己的标签不在其中，分布就变了。论文称之为**预测偏移**。

## 泄漏一：目标编码

### 贪心编码错在哪里

高基数类别（城市、商品 ID）不适合 one-hot，常用平滑后的平均标签代替：

```math
\hat x_i=\frac{\sum_{j:\,x_j=x_i}y_j+a\,p}{\sum_{j:\,x_j=x_i}1+a}
```

$p$ 是先验（通常取整体均值）， $a$ 是先验的权重。求和包含 $j=i$ 自己。

极端情形：每个用户 ID 只出现一次。此时 $\hat x_i=\frac{y_i+ap}{1+a}$，编码与标签一一对应，一个阈值就能在训练集上全对。测试集的 ID 都没见过，编码全是 $p$，准确率回到 50%。

### 三种修补办法及其缺陷

| 方法 | 做法 | 缺陷 |
| --- | --- | --- |
| 留出法 | 一半数据算编码，一半训练 | 两边都只用了一半数据 |
| 留一法 | 去掉自己再求均值 | **仍然泄漏**，见下 |
| K 折 | 用其他折的标签 | 减轻但没有根除 |

留一法为什么仍然泄漏：设某列只有一个取值，共 $n$ 个样本，正例 $n_+$ 个。去掉自己后，正例的编码是 $\frac{n_+-1}{n-1}$，负例是 $\frac{n_+}{n-1}$。编码只有两种取值，且与标签完全对应，一刀就能分开，而这一列本来毫无信息。

### 有序编码

随机排列样本，只用排在前面的同类样本：

```math
\hat x_i=\frac{\sum_{j:\,\sigma(j)<\sigma(i),\,x_j=x_i}y_j+a\,p}{\sum_{j:\,\sigma(j)<\sigma(i),\,x_j=x_i}1+a}
```

它满足两条要求：编码与自己的标签条件独立；每个样本都参与训练，数据没有浪费。测试样本使用全部训练数据来算编码。

[▶ 动图：CatBoost 有序目标编码](../../demos/catboost-ordered.html)

动图中标签与城市完全无关。先看有序模式，再切换到贪心模式，比较最后一步正例和负例的平均编码。贪心模式会凭空拉开差距。

有序编码的弱点是排在最前面的样本几乎没有历史，编码噪声大。所以 CatBoost 使用多个排列，不同的树用不同排列。

## 泄漏二：提升过程本身

### 论文的可计算例子

这是全文最精彩的部分。设两个独立的 0/1 特征， $y=c_1x_1+c_2x_2$，没有噪声。做两轮提升，每轮一个树桩，第一轮用 $x_1$，第二轮用 $x_2$，学习率为 1。理想情况下两轮就能完全学会。

结论（定理 1）：

- 两轮使用**相互独立**的数据：期望预测等于真值，误差只有指数级小量。
- 两轮使用**同一份**数据：期望预测多出偏差

```math
-\frac{c_2(x_2-\frac12)}{n-1}
```

为什么会这样：第一轮叶子值 $\hat h_1(1)$ 是 $x_1=1$ 的样本的平均标签，其中混入了这批样本里 $x_2$ 的偶然比例。用同一批样本算残差，这种偶然性会被**系统性地减掉一部分**，使第二轮低估 $x_2$ 的作用。样本越少，偏差越大。

用模拟可以直接验证，取 $c_1=1,c_2=2$，预测点 $(1,1)$，真值为 3：

```python
import numpy as np
# 复现论文定理 1：两个独立的 0/1 特征，y = c1*x1 + c2*x2，两棵树桩，学习率 1
def stump(x, r): return np.array([r[x == v].mean() if (x == v).any() else 0. for v in (0, 1)])
rng = np.random.default_rng(0); c1, c2 = 1., 2.
for n in (10, 20, 40):
    out = {}
    for mode in ("同一份数据", "两份独立数据"):
        P = []
        for _ in range(20000):
            A = rng.integers(0, 2, (n, 2)); B = A if mode == "同一份数据" else rng.integers(0, 2, (n, 2))
            h1 = stump(A[:, 0], A @ [c1, c2]); r = B @ [c1, c2] - h1[B[:, 0]]; h2 = stump(B[:, 1], r)
            P.append(h1[1] + h2[1])                                   # 预测点 x=(1,1)，真值 c1+c2=3
        out[mode] = np.mean(P) - 3
    print(n, {k: round(float(v), 4) for k, v in out.items()}, " 理论 −c2/2/(n−1) =", round(-c2/2/(n-1), 4))
```

| $n$ | 同一份数据的偏差 | 理论值 | 独立数据的偏差 |
| --- | --- | --- | --- |
| 10 | −0.116 | −0.111 | 0.001 |
| 20 | −0.055 | −0.053 | 0.002 |
| 40 | −0.024 | −0.026 | −0.000 |

### 有序提升

理想做法：为每个样本 $i$ 维护一个只用前 $i-1$ 个样本训练的模型，用它算第 $i$ 个样本的残差。

```text
随机排列 σ，令 M_i = 0（i = 1 … n）
重复 M 轮：
    对每个样本 i：r_i = y_i − M_{σ(i)−1}(x_i)            # 这个模型没有见过 i
    对每个 i：用排在前 i 个的样本及其残差训练 ΔM，M_i += ΔM
```

直接实现要维护 $n$ 个模型，不可行。CatBoost 的两个简化：

1. **所有模型共享树结构**，只有叶子值不同，叶子值用前缀和算出。
2. **只保留前 $2^k$ 个样本对应的模型**，共约 $\log_2n$ 个。第 $i$ 个样本使用不超过它的最大 $2^k$。

这样存储从 $O(sn^2)$ 降到 $O(sn)$， $s$ 为排列个数，计算量与普通提升同阶。实测每棵树的时间约为普通模式的 1.7 倍（Epsilon 数据集上 1.9 秒对 1.1 秒）。

编码与提升必须使用**同一个排列**，否则某个样本的标签可能经由别人的编码绕回来。

## 对称树

CatBoost 的每一层所有节点使用**同一个**切分条件，深度 6 的树只有 6 个条件、64 片叶子。

```mermaid
flowchart TB
    R["第 1 层：活跃天数 > 10？"] -->|否| A["第 2 层：付费 > 0？"]
    R -->|是| B["第 2 层：付费 > 0？"]
    A -->|否| L0["叶 00"]
    A -->|是| L1["叶 01"]
    B -->|否| L2["叶 10"]
    B -->|是| L3["叶 11"]
```

- **推理快**。叶子编号就是把各条件的真假拼成二进制数，不需要逐层跳转，可以用向量指令批量计算。
- **自带正则化**。一个切分必须对整层都有好处才会被选中，不容易钻个别角落。
- **代价是表达力弱**。同样叶子数下，拟合能力不如按叶生长，通常需要更多棵树。

怎样选切分：把整层所有节点的增益加起来，取总和最大的条件。

## 类别组合

单独的“城市”和“设备”可能都没什么用，“城市 × 设备”却很有用。全部组合太多，CatBoost 贪心处理：建树时把**当前树里已经用过的**类别与其余类别组合，当场计算有序编码。论文测得，允许两两组合平均使对数损失改善 1.86%，最多 11.3%；三阶只再多一点（2.04%）。

## 手算例子

三个“北京”样本按排列顺序的标签为 1、0、1， $a=1,p=0.5$：

| 顺序 | 前面的正例数 / 个数 | 有序编码 | 贪心编码 |
| --- | --- | --- | --- |
| 1 | 0 / 0 | 0.5 | $(2+0.5)/4=0.625$ |
| 2 | 1 / 1 | $(1+0.5)/2=0.75$ | 0.625 |
| 3 | 1 / 2 | $(1+0.5)/3=0.5$ | 0.625 |

新来的“北京”用户使用全部三个样本，编码为 0.625。同一城市在训练时有不同编码，这是正常的，相当于一种噪声正则化。

## 泄漏有多严重：实验

```python
import numpy as np
from catboost import CatBoostClassifier

def ordered_ts(c, y, perm, a=1., p=.5):
    s, n, out = {}, {}, np.empty(len(c))
    for i in perm:                                                   # 先读再写：自己的标签还没进入统计
        k = c[i]; out[i] = (s.get(k, 0) + a*p) / (n.get(k, 0) + a); s[k] = s.get(k, 0) + y[i]; n[k] = n.get(k, 0) + 1
    return out
def greedy_ts(c, y, a=1., p=.5): S, N = np.bincount(c, y), np.bincount(c); return ((S + a*p)/(N + a))[c]

rng = np.random.default_rng(0); n = 4000
city = rng.integers(0, 1500, n); y = rng.integers(0, 2, n)           # 高基数类别，与标签完全无关
corr = lambda t: round(np.corrcoef(t, y)[0, 1], 3)
print("编码与标签的相关系数：贪心", corr(greedy_ts(city, y)), " 有序", corr(ordered_ts(city, y, rng.permutation(n))))

# 放进模型：类别是纯噪声，x 有真实信号
x = rng.normal(size=n); y = (rng.random(n) < 1/(1+np.exp(-1.5*x))).astype(int); tr, te = np.arange(0, 3000), np.arange(3000, n)
S, N = np.bincount(city[tr], y[tr], 1500), np.bincount(city[tr], minlength=1500); te_enc = ((S+.5)/(N+1))[city[te]]
from sklearn.metrics import roc_auc_score as auc
par = dict(iterations=200, depth=4, learning_rate=.1, verbose=0, random_seed=0, thread_count=4)
for name, enc in (("贪心编码", greedy_ts(city[tr], y[tr])), ("有序编码", ordered_ts(city[tr], y[tr], rng.permutation(3000)))):
    m = CatBoostClassifier(**par).fit(np.c_[x[tr], enc], y[tr]); print(name, " 训练 AUC", round(auc(y[tr], m.predict_proba(np.c_[x[tr], enc])[:, 1]), 3), " 测试 AUC", round(auc(y[te], m.predict_proba(np.c_[x[te], te_enc])[:, 1]), 3))
import pandas as pd
D = pd.DataFrame(dict(x=x, city=city.astype(str))); m = CatBoostClassifier(**par, cat_features=["city"]).fit(D.iloc[tr], y[tr])
print("CatBoost 自动处理  测试 AUC", round(auc(y[te], m.predict_proba(D.iloc[te])[:, 1]), 3), "  只用 x 的上限", round(auc(y[te], x[te]), 3))
```

| 设置 | 训练 AUC | 测试 AUC |
| --- | --- | --- |
| 贪心编码 | 0.952 | **0.627** |
| 有序编码 | 0.851 | 0.827 |
| CatBoost 自动处理 | – | 0.827 |
| 只用真实信号 $x$ | – | 0.839 |

类别列与标签完全无关。贪心编码让它与标签的相关系数达到 0.60，模型被误导，测试 AUC 从约 0.84 跌到 0.63。**训练集分数很高、线上很差的模型，首先应检查目标编码。**

## 论文结果

| 对比（对数损失） | 结果 |
| --- | --- |
| Adult | CatBoost 0.2695，LightGBM 0.2760，XGBoost 0.2754 |
| Amazon（全是类别特征） | CatBoost 0.1394，另外两者约 0.163 |
| 有序对普通模式 | 小数据收益最大，Internet 上普通模式差 3.9% |
| 贪心编码对有序编码 | Amazon 上差约 40% |
| 只用对称树，不用其他创新 | 与基线相差约 0.2% |

最后一行说明，精度优势主要来自有序处理和类别特征，不是来自对称树。这些数字出自 CatBoost 作者自己的调参流程，后来的独立评测中三者差距通常更小。

## 参数提示

| 参数 | 说明 |
| --- | --- |
| `cat_features` | 直接传原始字符串列，**不要先做 one-hot 或目标编码** |
| `boosting_type` | `Ordered` 适合小数据；`Plain` 更快，默认值随设备和数据量而定 |
| `depth` | 默认 6，常用 4 到 10 |
| `one_hot_max_size` | 取值数不超过它的列用 one-hot |
| `max_ctr_complexity` | 类别组合的最高阶数 |
| `has_time` | 数据有真实时间顺序时打开，用实际顺序代替随机排列 |

`has_time` 对用户行为特别有用：真实时间就是最自然的排列，编码只使用过去的标签，与线上情形一致。

## 注意

1. `Plain` 模式只关闭有序提升，类别编码仍然是有序的。
2. 类别分布会随时间漂移的场景，测试时的编码来自训练期统计，要定期重新训练。
3. 时间上的泄漏它管不了。如果标签是“未来 30 天是否流失”，相邻样本的标签窗口会重叠，即使打开 `has_time`，前一行的标签在当时也可能尚未揭晓，需要自己留出间隔。

## 在谱系中的位置

与 [XGBoost](xgboost.md)、[LightGBM](lightgbm.md) 同属 [GBDT](gbdt.md) 的三大实现。“只用过去的信息”这一原则也贯穿后面的序列模型，例如 [Transformer](transformer.md) 的因果掩码。

## 自测

1. 留一法已经去掉了自己的标签，为什么仍然泄漏？
2. 有序编码中，排列靠前的样本有什么问题？CatBoost 怎样缓解？
3. 对称树为什么推理快？

<details>
<summary>参考答案</summary>

1. 去掉自己之后，正例的同类均值必然比负例低一点。编码的细微差别仍然由自己的标签决定，树可以用一刀分开。
2. 前面的同类样本太少，编码几乎等于先验，方差大。CatBoost 使用多个排列，并在计算切分得分时降低排在最前的样本的影响。
3. 每层只有一个条件，6 个条件的真假直接拼成叶子编号，没有依赖数据的跳转，便于向量化。

</details>

## 参考资料

- Prokhorenkova 等：[arXiv:1706.09516](https://arxiv.org/pdf/1706.09516)。定理 1 与有序提升在第 4 节，实现细节在第 5 节。
- 官方文档，类别特征怎样转为数值：[Transforming categorical features](https://catboost.ai/docs/en/concepts/algorithm-main-stages_cat-to-numberic)

---

上一篇：[LightGBM](lightgbm.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[Transformer 与自注意力](transformer.md)
