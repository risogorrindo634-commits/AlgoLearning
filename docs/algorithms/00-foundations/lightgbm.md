# LightGBM：直方图、按叶生长、GOSS 与 EFB

> **一句话**：分裂增益只依赖每个箱里的梯度之和，所以可以少看样本、少看特征、少做扫描，而几乎不损失精度。

- 家族：基础构件
- 时间：NeurIPS 2017
- 原文：[LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://proceedings.neurips.cc/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf) · 代码：[microsoft/LightGBM](https://github.com/microsoft/LightGBM)

先读 [GBDT](gbdt.md) 与 [XGBoost](xgboost.md)。LightGBM 使用相同的二阶目标和增益公式，改变的是**怎样更便宜地算出它**。

## 要解决什么问题

建一棵树的时间几乎都花在统计梯度上，代价约为 $O(\text{样本数}\times\text{特征数})$。要快一个数量级，只能从三个方向下手：

| 方向 | 技术 | 直观想法 |
| --- | --- | --- |
| 每次统计更便宜 | 直方图与做差 | 特征值不必精确，分成 255 档足够 |
| 看更少的样本 | GOSS | 已经学好的样本不必都看 |
| 看更少的特征 | EFB | 从不同时非零的稀疏列可以合成一列 |

另外还改了树的生长顺序：每次只切收益最大的那片叶子。

## 图解

```mermaid
flowchart TB
    D["原始特征"] --> B["分箱：每列最多 255 档<br/>每个值 1 字节"]
    B --> E["EFB：互斥稀疏列<br/>合并成一列"]
    E --> G["每轮算 g、h"]
    G --> S["可选 GOSS：<br/>大梯度全留，小梯度抽样"]
    S --> H["对小的子节点建直方图"]
    H --> M["大的子节点 = 父 − 小"]
    M --> P["选全树增益最大的叶子<br/>切一刀"]
    P --> Q{"达到 num_leaves？"}
    Q -->|否| H
    Q -->|是| R["输出叶子值，进入下一轮"]
```

## 技术一：直方图算法

### 原理

训练前把每列连续值映射成 0 到 254 的箱号。处理一个节点时：

```text
对每一列 j：
    H_j[箱] = (0, 0)
    对节点中每个样本 i：
        H_j[箱号(i, j)] += (g_i, h_i)      # 代价 O(节点样本数)
    从左到右扫 255 个箱，累加并计算增益    # 代价 O(255)
```

相比预排序，内存从“每个值 4 字节再加 4 字节索引”降为 1 字节，访问也更连续。

### 做差为什么是关键

父节点的每个样本恰好落在左右之一，所以对每一箱都有：

```math
H_{\text{父}}[b]=H_{\text{左}}[b]+H_{\text{右}}[b]
```

只扫样本**较少**的一侧，另一侧直接相减。较小的一侧不超过父节点的一半，所以每一层至少省一半扫描，切得越不均匀省得越多。

[▶ 动图：LightGBM 直方图与做差](../../demos/lightgbm-histogram.html)

### 分箱会损失多少精度

切点只能落在箱边界上，单棵树会略差。但提升有很多轮，这一轮切偏一点，下一轮会补上。分箱还起到正则化作用，避免切点去迎合个别样本。论文实验中直方图版本与精确算法的精度基本相同。

## 技术二：按叶生长

传统做法按层切，同一层的叶子不论收益大小都要切。LightGBM 在所有叶子中选增益最大的切。叶子总数相同时，按叶生长的训练损失更低。

[▶ 动图：按层生长与按叶生长](../../demos/lightgbm-leafwise.html)

动图中真实规律只在右上角有起伏。12 片叶子时，按层的误差为 0.046，按叶为 0.033。把叶子数拉到 20 可以看到，按叶生长会继续在同一小块里深挖，**样本少时这就是在拟合噪声**。所以：

- 主要的复杂度参数是 `num_leaves`，不是 `max_depth`。
- 不要设成 $2^{\text{max\_depth}}$。官方建议深度为 7 时取 70 到 80，而不是 127。
- 用 `min_data_in_leaf` 兜底，大数据上设几百到几千。

## 技术三：GOSS，单边梯度采样

### 为什么不能直接丢掉小梯度样本

梯度小说明样本已经学得不错，对增益贡献小。但全部丢掉会改变数据分布，模型会误以为世界上只有难样本。GOSS 的做法：

1. 按 $|g|$ 排序，保留最大的 $a\times100\%$，记为 $A$。
2. 从其余样本中随机抽 $b\times100\%$，记为 $B$。
3. 计算增益时，给 $B$ 中样本的梯度乘以 $\frac{1-a}{b}$。

放大系数的来历：小梯度样本共有 $(1-a)n$ 个，只抽了 $bn$ 个，每个抽中的样本要代表 $\frac{(1-a)n}{bn}$ 个。这样估计出的梯度之和是无偏的：

```math
\mathbb E\Big[\sum_{A_L}g_i+\frac{1-a}{b}\sum_{B_L}g_i\Big]=\sum_{L}g_i
```

增益里有平方项，所以增益本身不是严格无偏，但误差会随样本数增加而缩小。

### 为什么比随机采样准

估计的方差来自**被抽样的那部分**。大梯度样本数值大、彼此差别大，随机采样时抽到或漏掉一个影响很大。GOSS 把它们全部保留，抽样只发生在数值接近 0 的部分，方差自然小。论文定理 3.2 给出了误差上界，并指出纯随机采样是 $a=0$ 的特例。

[▶ 动图：GOSS 单边梯度采样](../../demos/lightgbm-goss.html)

默认参数下同样使用 60 个样本，GOSS 估计增益的均方根误差为 0.016，随机采样为 0.047。把 $a$ 调到 0，GOSS 就退化为随机采样，两者只剩抽样波动的差别。

### 手算

10 个样本， $a=0.2,b=0.2$。梯度为 $[5,-4,0.3,0.2,-0.1,0.1,0.2,-0.2,0.1,0.1]$。

- 保留 5 与 −4。
- 从其余 8 个中抽 2 个，例如 0.3 与 0.1，各乘 $0.8/0.2=4$。
- 梯度和的估计： $1+4\times0.4=2.6$，真实值为 $1+0.7=1.7$，误差 0.9。
- 若用纯随机抽 4 个并乘 2.5，抽中 5 而漏掉 −4 时，误差约为 10。

GOSS 在当前版本中**不是默认开启**的，需要设置 `data_sample_strategy="goss"`。初始几轮所有样本梯度都大，官方实现会先用全量数据训练若干轮。

## 技术四：EFB，互斥特征捆绑

### 直觉

one-hot 之后的“城市=北京”与“城市=上海”从不同时为 1。把它们合成一列，取值 0、1、2 分别表示都不是、北京、上海，信息没有丢失，直方图却只要建一次。

### 两个子问题

**哪些列可以捆在一起**。把特征看成图的顶点，同时非零的两列连边，最少捆绑数就是图着色数，属于 NP 难问题。实际用贪心：按冲突数从多到少排序，依次放入第一个冲突不超过上限的捆绑，放不下就新开一个。允许少量冲突可以捆得更紧。

**怎样合并**。让不同特征占用不重叠的箱号区间：

| 特征 A（箱 0–9） | 特征 B（箱 0–19） | 合并后 |
| --- | --- | --- |
| 7 | 0 | 7 |
| 0 | 5 | 15（5 加偏移 10） |
| 0 | 0 | 0 |

合并后切在“≤ 9”就是区分“B 是否非零”，切在 15 等于切 B 在 5 处，原来的切点都能表达。

直方图的代价从 $O(\text{样本}\times\text{特征})$ 降到 $O(\text{样本}\times\text{捆绑数})$。

[▶ 动图：EFB 互斥特征捆绑](../../demos/lightgbm-efb.html)

右侧矩阵记录任意两列同时非零的次数，贪心算法据此逐列分配。冲突上限为 0 时，6 列合并成 3 列，信息完全保留。把上限调到 3，可以压到 2 列，但有 4 处取值被覆盖（黑框）。捆得越紧越快，丢得也越多。

### 各技术贡献多少

论文表 2，每轮训练秒数：

| 数据集 | XGBoost 精确 | XGBoost 直方图 | 无 GOSS、EFB | 只加 EFB | LightGBM |
| --- | --- | --- | --- | --- | --- |
| Allstate（极稀疏） | 10.85 | 2.63 | 6.07 | 0.71 | **0.28** |
| Flight Delay | 5.94 | 1.05 | 1.39 | 0.27 | **0.22** |
| LETOR（稠密） | 5.55 | 0.63 | 0.49 | 0.46 | **0.31** |
| KDD12 | 191.99 | 内存不足 | 168.26 | 20.23 | **12.67** |

- 相对没有 GOSS 与 EFB 的基线，加速 1.6 到 21 倍，精度基本不变。
- 稀疏数据的提速主要来自 EFB。稠密的 LETOR 上 EFB 几乎没用，只有 GOSS 起作用。
- 这是 2017 年的对比。XGBoost 后来加入了更快的 `hist`，今天的差距小得多。

## 技术五：类别特征的最优切分

把 $k$ 个类别分成两组有 $2^{k-1}-1$ 种方法。Fisher 在 1958 年证明了一个捷径：对这类凸目标，**先按每个类别的 $\sum g/\sum h$ 排序，最优分组一定是排序后的一刀**。所以只要排序再扫一遍，代价 $O(k\log k)$。

例：四个城市的 $(\sum g,\sum h)$ 为 A(−4, 5)、B(3, 5)、C(−1, 5)、D(5, 5)。比值排序为 A、C、B、D，只需检查 3 个切点，而不是 7 种分组。最优为 {A, C} 对 {B, D}。

这种方法很强，也容易在高基数列上过拟合，因为样本很少的类别会排到两端。相关的限制参数有 `cat_smooth`、`cat_l2`、`min_data_per_group`。基数特别高时可以比较 [CatBoost](catboost.md) 的编码方式。

[▶ 动图：类别特征的最优切分](../../demos/lightgbm-category.html)

动图先排序再扫描，最后把所有分组穷举一遍作对照。8 个城市有 127 种分法，排序后只试 7 刀，最高增益完全相同。注意城市 C：只有 2 个样本，比值却最极端，调大 `cat_smooth` 能把它拉回来。

## 分布式训练

| 方式 | 每台机器持有 | 通信内容 | 适合 |
| --- | --- | --- | --- |
| 特征并行 | 全部数据 | 只传最佳切点 | 特征多、样本少 |
| 数据并行 | 一部分行 | 合并直方图，借做差省一半 | 样本多、特征少 |
| 投票并行 | 一部分行 | 每台先投票选出候选特征，只合并这些列 | 两者都多 |

## 从零实现，并与官方库对照

实现包括直方图、做差、按叶生长。为了只比较算法本身，特征直接取 32 个整数档位，这样分箱结果唯一。

```python
import numpy as np, lightgbm as lgb

def hist(B, g, idx, nb):
    """一次扫描得到所有列的直方图：形状 (列, 箱, 2)，存 ΣG 和样本数。"""
    H = np.zeros((B.shape[1], nb, 2))
    for j in range(B.shape[1]): H[j, :, 0] = np.bincount(B[idx, j], g[idx], nb); H[j, :, 1] = np.bincount(B[idx, j], minlength=nb)
    return H

def best(H, min_data):
    G, N = H[0, :, 0].sum(), H[0, :, 1].sum(); c = H.cumsum(1)[:, :-1]; GL, NL = c[..., 0], c[..., 1]
    with np.errstate(divide="ignore", invalid="ignore"): gain = GL**2/NL + (G-GL)**2/(N-NL) - G**2/N
    gain[(NL < min_data) | (N-NL < min_data)] = -np.inf
    j, b = np.unravel_index(gain.argmax(), gain.shape); return gain[j, b], j, b

def leafwise(B, g, leaves, nb, min_data=20):
    """平方损失 h=1，λ=0。返回每个样本的叶子输出和扫描过的样本数。"""
    idx = np.arange(len(g)); H = hist(B, g, idx, nb); L = [(best(H, min_data), idx, H)]; scanned = len(g)
    while len(L) < leaves:
        k = max(range(len(L)), key=lambda i: L[i][0][0]); (gain, j, b), idx, H = L[k]
        if gain <= 0: break
        m = B[idx, j] <= b; small, big = sorted((idx[m], idx[~m]), key=len)
        Hs = hist(B, g, small, nb); scanned += len(small)            # 只扫小的一侧
        L[k] = (best(Hs, min_data), small, Hs); L.append((best(H - Hs, min_data), big, H - Hs))   # 大的一侧 = 父 − 小
    out = np.empty(len(g))
    for _, idx, _ in L: out[idx] = -g[idx].mean()
    return out, scanned

rng = np.random.default_rng(0); B = rng.integers(0, 32, (5000, 6))   # 已经分好箱的特征，32 个取值
y = np.sin(B[:, 0]/4) + (B[:, 1] > 20)*B[:, 2]/10 + .2*rng.normal(size=5000); F = np.full(5000, y.mean()); total = 0
for _ in range(30): d, s = leafwise(B, F - y, 15, 32); F += .1*d; total += s
m = lgb.train(dict(objective="regression", num_leaves=15, learning_rate=.1, min_data_in_leaf=20, min_data_in_bin=1, lambda_l2=0, min_sum_hessian_in_leaf=0, verbose=-1), lgb.Dataset(B.astype(float), y), 30)
print("与官方 LightGBM 的最大差异", np.abs(F - m.predict(B.astype(float))).max())
print(f"平均每棵树扫描 {total/30/5000:.2f} 倍样本量；若不做差、按 5 层计要 5 倍")
```

30 棵树后与官方库的最大差异约为 $10^{-8}$。每棵树平均只扫描 2.28 倍样本量：根节点扫 1 遍，之后 14 次分裂合计只用了 1.28 遍，做差的效果由此可见。

## 调参顺序

1. `learning_rate=0.05`，设较大的棵数并早停。
2. `num_leaves`：从 31 开始，试 15、63、127。
3. `min_data_in_leaf`：与 `num_leaves` 一起调，小数据试 10 到 50，大数据试几百以上。
4. `feature_fraction`、`bagging_fraction`（必须同时设 `bagging_freq` 才生效）取 0.6 到 0.9。
5. 仍过拟合时，再加 `lambda_l2`、`path_smooth` 或降低 `max_bin`。

[▶ 动图：LightGBM 关键参数](../../demos/lightgbm-params.html)

1. **`num_leaves`**：60 片叶子的训练误差几乎降到 0，验证误差在第 7 轮后急剧上升；3 片叶子到第 155 轮还没学好；15 片最好。
2. **`min_data_in_leaf`**：同样允许 31 片叶子，至少 20 个样本时最低误差为 0.530，不加限制为 0.553，至少 80 个时欠拟合。
3. **`max_bin`**：4 箱时决策边界对不准（0.576），16 箱已经和 255 箱几乎一样（0.521 对 0.519）。这解释了为什么直方图损失的精度很小。
4. **`feature_fraction`**：只有 2 列有用时，藏起它们等于训练在噪声上。先看有用的列有多少，再决定采样比例。

## 注意

1. **几千行以下的小数据要格外小心**。默认 31 片叶子、每叶至少 20 个样本，可能已经偏大。
2. **类别列要传整数编码并声明**，否则会被当作有序数值。负数会被当作缺失。
3. **`max_bin` 对长尾列有影响**。金额之类的列大部分取值挤在低端，分箱按样本数划分，高端可能只剩一两个箱。先取对数没有用，因为单调变换不改变分位数。真正有效的是增大 `max_bin`，或另加一列“是否高额”。
4. **结果的可复现性**。多线程浮点累加的顺序不同会带来微小差异，需要完全一致时设 `deterministic=true`。

## 在谱系中的位置

目标函数来自 [XGBoost](xgboost.md)，共同的理论基础在 [GBDT](gbdt.md)。它与 [CatBoost](catboost.md) 走了相反的路线：一个让树更灵活，一个让树更规整。

## 自测

1. 为什么做差时要扫样本较少的一侧？
2. GOSS 中若忘记乘 $(1-a)/b$，会产生什么后果？
3. 对金额取对数，会改变 LightGBM 的结果吗？

<details>
<summary>参考答案</summary>

1. 建直方图的代价与样本数成正比，相减的代价只与箱数有关。扫小的一侧，总代价不超过父节点的一半。
2. 小梯度样本的作用被低估，增益几乎只由难样本决定，叶子值会偏向离群样本，相当于训练分布被改变。
3. 作为**特征**取对数基本不变，因为树只关心大小顺序，分箱也按分位数进行。作为**标签**取对数会改变损失，结果明显不同。

</details>

## 参考资料

- Ke 等，2017：[论文 PDF](https://proceedings.neurips.cc/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf)
- 官方特性说明，含做差、类别切分与分布式：[Features](https://lightgbm.readthedocs.io/en/latest/Features.html)
- 官方调参指南：[Parameters Tuning](https://lightgbm.readthedocs.io/en/latest/Parameters-Tuning.html)
- Fisher，1958，《On Grouping for Maximum Homogeneity》：[JASA](https://doi.org/10.1080/01621459.1958.10501479)

---

上一篇：[XGBoost](xgboost.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[CatBoost](catboost.md)
