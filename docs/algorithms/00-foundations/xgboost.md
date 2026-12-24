# XGBoost：二阶目标与系统优化

> **一句话**：把任意损失在当前预测处近似成二次函数，于是叶子值和分裂增益都有闭式解，再用一整套系统设计让它跑得快。

- 家族：基础构件
- 时间：KDD 2016
- 原文：[arXiv:1603.02754](https://arxiv.org/abs/1603.02754) · 代码：[dmlc/xgboost](https://github.com/dmlc/xgboost)

先读 [GBDT](gbdt.md)，那里解释了为什么可以用树去拟合负梯度。

## 要解决什么问题

传统 GBDT 有三处不够严谨或不够快：

1. 树的结构按平方误差选，叶子值按原损失求，**两步用的目标不一致**。
2. 正则化只有学习率和棵数，树本身的复杂度没有进入目标函数。
3. 每个节点都要对每列排序，数据大时非常慢，也没有处理缺失值的原则性办法。

XGBoost 用一个统一的目标函数解决前两条，用算法和系统设计解决第三条。

## 推导一：从目标函数到分裂增益

### 1. 写出带正则的目标

第 $t$ 轮加入树 $f_t$，它有 $T$ 片叶子，叶子值为 $w$：

```math
\mathcal L^{(t)}=\sum_i\ell\big(y_i,\hat y_i^{(t-1)}+f_t(x_i)\big)+\gamma T+\frac12\lambda\lVert w\rVert^2
```

### 2. 二阶泰勒展开

在 $\hat y_i^{(t-1)}$ 处展开，去掉与 $f_t$ 无关的常数：

```math
\tilde{\mathcal L}^{(t)}=\sum_i\Big[g_if_t(x_i)+\tfrac12h_if_t(x_i)^2\Big]+\gamma T+\tfrac12\lambda\sum_jw_j^2
```

其中 $g_i=\partial\ell/\partial\hat y$， $h_i=\partial^2\ell/\partial\hat y^2$。损失函数从此只以 $g,h$ 两个数的形式出现，**后面的建树算法与损失无关**。

### 3. 按叶子归并

同一片叶子的样本输出相同，令 $G_j=\sum_{i\in I_j}g_i$， $H_j=\sum_{i\in I_j}h_i$：

```math
\tilde{\mathcal L}^{(t)}=\sum_{j=1}^T\Big[G_jw_j+\tfrac12(H_j+\lambda)w_j^2\Big]+\gamma T
```

每片叶子是一个独立的一元二次函数，求极值得：

```math
w_j^*=-\frac{G_j}{H_j+\lambda},\qquad \tilde{\mathcal L}^*=-\frac12\sum_j\frac{G_j^2}{H_j+\lambda}+\gamma T
```

右边的 $\tilde{\mathcal L}^*$ 是“结构分数”，用来比较两棵不同形状的树。

### 4. 分裂增益

一片叶子分成左右两片，结构分数的减少量是：

```math
\text{Gain}=\frac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma
```

逐项理解：

- 平方损失下 $h=1$， $H$ 就是样本数， $\lambda=0$ 时完全退回到 CART 的方差减少量。
- $\lambda$ 相当于给每片叶子加入 $\lambda$ 个“假想的零梯度样本”，把输出往 0 拉。样本越少，影响越大。
- $\gamma$ 是每多一片叶子的固定成本，增益必须超过它才值得分裂。

[▶ 动图：二阶近似与叶子值](../../demos/xgboost-newton.html)

1. 先看绿色切线：一阶信息只给方向，没有说该走多远。橙色抛物线有最低点，步长 $-G/(H+\lambda)$ 由此而来。
2. 默认参数下，两三步就到达最优的 1.10。
3. 把正例个数调到 19、当前 $F$ 调到 −3、 $\lambda$ 调到 0。此处 $H$ 很小，抛物线极宽，第一步冲得过远。**二阶近似只在附近可信**， $\lambda$ 与 $\eta$ 都是在限制步子。
4. 把 $\lambda$ 调到 20，抛物线变窄，每一步都更保守。

### 5. 二阶信息到底有什么用

把目标改写成平方形式：

```math
\sum_i\frac12h_i\Big(f_t(x_i)-\Big(-\frac{g_i}{h_i}\Big)\Big)^2+\text{常数}
```

这是一个**加权回归**：目标是 $-g_i/h_i$（牛顿步），权重是 $h_i$。对数损失下 $h=p(1-p)$，已经判得很确定的样本权重接近 0，处在 0.5 附近的样本权重最大。树因此自动把切分精力放在决策边界附近。

## 图解

```mermaid
flowchart TB
    A["当前预测 ŷ"] --> B["算每个样本的 g 与 h"]
    B --> C["对每个节点、每一列"]
    C --> D["从左到右扫描<br/>累加 G_L、H_L"]
    D --> E["缺失值试放左边<br/>和右边"]
    E --> F{"最大增益 > 0？"}
    F -->|是| G["分裂，记录切点<br/>和缺失值默认方向"]
    G --> C
    F -->|否| H["成为叶子<br/>w = −G/(H+λ)"]
    H --> I["ŷ ← ŷ + η·w<br/>进入下一轮"]
    I --> A
```

## 看它怎样找切点

[▶ 动图：XGBoost 扫描分裂点](../../demos/xgboost-split.html)

操作建议：

1. 播放一遍，观察虚线每右移一格，只有一个用户从橙变蓝， $G_L,H_L$ 只做一次加法。
2. 把 $\lambda$ 从 0 调到 3，增益曲线整体变低，靠边的切点（一侧样本很少）降得最多。
3. 把 $\gamma$ 调大，曲线整体平移下去；全部低于 0 时，节点停止分裂。
4. 切换缺失值方向，比较两条曲线的最高点。XGBoost 对每个节点都做这个比较。

## 手算例子：二分类的一次分裂

4 个用户，上一轮 $\hat y=0$，所以 $p=0.5$， $h=0.25$。标签按活跃天数排序为 $[1,1,0,0]$， $\lambda=1,\gamma=0$。

1. $g=p-y=[-0.5,-0.5,0.5,0.5]$， $h=[0.25,0.25,0.25,0.25]$。
2. 切在中间： $G_L=-1,H_L=0.5$； $G_R=1,H_R=0.5$。
3. 增益 $=\frac12\left[\frac{1}{1.5}+\frac{1}{1.5}-\frac{0}{2}\right]=0.667$。
4. 叶子值：左 $-\frac{-1}{1.5}=0.667$，右 $-0.667$。
5. 取 $\eta=0.3$，左侧新的对数几率为 0.2，概率从 0.5 升到 $\sigma(0.2)=0.55$。

注意叶子值是**对数几率**的增量，不是概率。

## 推导二：数据太大时怎样找候选切点

### 加权分位数草图

精确枚举要求全部数据放进内存并排序。近似做法是只试少量候选切点。候选应该怎样选？普通分位数让每个桶的样本**数**相等，但从上面的加权回归形式看，每个样本的重要性是 $h_i$，所以应让每个桶的 **$h$ 之和**相等。定义加权排名：

```math
r_k(z)=\frac{1}{\sum h}\sum_{x<z}h,\qquad |r_k(s_j)-r_k(s_{j+1})|<\varepsilon
```

候选点相邻间隔不超过 $\varepsilon$，大约有 $1/\varepsilon$ 个。XGBoost 设计了一种支持合并与剪枝的带权草图，在分布式环境下也能保证误差。

例：6 个样本的 $h=[0.01,0.01,0.25,0.25,0.24,0.24]$。普通三分位切在第 2、4 个之后，第一个桶几乎不含信息；加权后切在第 3、5 个之后，把分辨率留给不确定的样本。

候选有两种更新频率：全局方案每棵树提一次，局部方案每次分裂后重提。局部方案需要的候选更少，适合深树。

[▶ 动图：加权分位数草图](../../demos/xgboost-sketch.html)

默认设置下，按样本数等分的 5 个桶， $h$ 之和分别是 0.00、0.20、1.81、1.00、0.04，第一个桶几乎浪费了一个候选切点。改为按 $h$ 等分后，切点向决策边界集中。把“自信程度”调到 0，所有 $h$ 相等，两种切法重合。

### 稀疏感知

缺失值、大量的零和 one-hot 都会造成稀疏。算法 3 的做法是**只遍历有值的样本**，缺失样本的合计由“父节点总和减去有值样本的和”得到，再把它整体放左或放右各算一次增益。复杂度因此只与非缺失的条目数有关。论文在 Allstate-10K 数据上测得，比不利用稀疏性的版本快 50 倍以上。

缺失本身也是信息。“从未填写年龄”的用户可能更像流失用户，学出来的默认方向会反映这一点。所以交给 XGBoost 之前**通常不要用均值填补**。

## 推导三：系统设计

| 设计 | 做法 | 效果 |
| --- | --- | --- |
| 列块 | 每列提前排序一次，按 CSC 格式存储，之后反复使用 | 精确算法从 $O(Kd\lVert x\rVert_0\log n)$ 降到 $O(Kd\lVert x\rVert_0+\lVert x\rVert_0\log n)$ |
| 列并行 | 各列的扫描互不依赖 | 多核近线性加速 |
| 缓存预取 | 按列访问会让 $g,h$ 的读取跳来跳去，先攒到线程缓冲区再累加 | 大数据集上约快 2 倍 |
| 块大小 | 每块 $2^{16}$ 个样本 | 兼顾缓存与并行 |
| 外存计算 | 块压缩加多盘分片 | 17 亿样本最少 4 台机器可训练 |

提升是串行的，后一棵树必须等前一棵。XGBoost 的“并行”发生在**一棵树内部**的切点搜索。

论文中 Higgs 100 万样本、500 棵树的结果：XGBoost 每棵 0.68 秒，AUC 0.8304；scikit-learn 每棵 28.5 秒，AUC 0.8302。

## 从零实现，并与官方库对照

实现包括二阶目标、精确贪心、缺失值双向尝试、`min_child_weight`。数据含 15% 缺失。

```python
import numpy as np, xgboost as xgb
sig = lambda z: 1 / (1 + np.exp(-z))

def grow(X, g, h, depth, lam, gamma, mcw):
    """精确贪心加稀疏感知。返回预测函数。"""
    G, H = g.sum(), h.sum(); score = lambda a, b: a * a / (b + lam); best, bj = 1e-6, None
    for j in range(X.shape[1] if depth else 0):
        ok = np.flatnonzero(~np.isnan(X[:, j])); o = ok[np.argsort(X[ok, j], kind="stable")]; x = X[o, j]
        Gm, Hm = G - g[o].sum(), H - h[o].sum()                      # 缺失样本的合计，不参与排序
        for miss_left in (False, True):                             # 缺失值两个方向各试一遍
            GL, HL = np.cumsum(g[o]) + Gm*miss_left, np.cumsum(h[o]) + Hm*miss_left
            with np.errstate(divide="ignore", invalid="ignore"): gain = score(GL, HL) + score(G-GL, H-HL) - score(G, H)   # 官方省略了 1/2
            gain[np.r_[x[1:] == x[:-1], False] | (HL < mcw) | (H-HL < mcw)] = -np.inf   # 最后一个切点：有值的全在左，缺失的在右
            if len(gain) and gain.max() > best: k = gain.argmax(); best, bj, ml = gain[k], j, miss_left; cut = (x[k]+x[k+1])/2 if k+1 < len(x) else np.inf
    if bj is None or best < gamma: w = -G / (H + lam); return lambda Z: np.full(len(Z), w)
    go = lambda Z: np.where(np.isnan(Z[:, bj]), ml, Z[:, bj] < cut)
    m = go(X); L, R = (grow(X[s], g[s], h[s], depth-1, lam, gamma, mcw) for s in (m, ~m))
    return lambda Z: np.where(go(Z), L(Z), R(Z))

rng = np.random.default_rng(0); X = rng.normal(size=(2000, 6)); logit = 2*X[:, 0]*(X[:, 1] > 0) - X[:, 2]
y = (rng.random(2000) < sig(logit)).astype(float); X[rng.random(X.shape) < .15] = np.nan      # 15% 缺失
F, trees = np.zeros(2000), []
for _ in range(20):
    p = sig(F); t = grow(X, p - y, p * (1 - p), 4, 1.0, 0.0, 1.0); trees.append(t); F += 0.3 * t(X)
b = xgb.train(dict(objective="binary:logistic", tree_method="exact", eta=.3, max_depth=4, reg_lambda=1, gamma=0, min_child_weight=1, base_score=.5), xgb.DMatrix(X, y), 20)
print("与官方 XGBoost 的最大概率差异", np.abs(sig(F) - b.predict(xgb.DMatrix(X))).max())
```

20 棵深 4 的树之后，每个样本的预测概率与官方库的最大差异约为 $10^{-7}$，即单精度浮点误差。有一个容易漏掉的细节：**“有值的全部放左，缺失的全部放右”也是一个合法切点**，漏掉它结果就会不同。

## 现在的 XGBoost 与论文有什么不同

- 主流用法是 `tree_method="hist"`：训练前做一次分箱，之后每个节点建直方图，思路与 [LightGBM](lightgbm.md) 相同。论文的近似算法对应 `approx`，每棵树之前都按 $h$ 重新求分位数。
- `grow_policy="lossguide"` 提供按叶生长，默认仍是按层。
- 官方文档说明，二阶导为常数的损失推荐 `hist`；二阶导不为常数时 `approx` 有时更准，但把 `hist` 的 `max_bin` 调大往往能追上。
- 已内置类别特征支持，不必先做 one-hot。

## 参数与公式的对应关系

| 参数 | 公式中的位置 | 调大的效果 |
| --- | --- | --- |
| `eta` | $\eta$ | 学得更快，更易过拟合 |
| `reg_lambda` | $\lambda$ | 叶子值缩小，小叶子受影响最大 |
| `reg_alpha` | $\alpha\lVert w\rVert_1$ | $\lvert G\rvert\le\alpha$ 的叶子输出为 0 |
| `gamma` | $\gamma$ | 分裂更少 |
| `min_child_weight` | $H_L,H_R$ 的下限 | 禁止证据不足的叶子 |
| `max_depth` | 交互阶数 | 表达力更强 |
| `subsample`、`colsample_*` | 不在目标中 | 降低树之间的相关性 |

`min_child_weight` 限制的是 $H$，不是样本数。二分类中 $h\le0.25$，默认值 1 至少需要 4 个样本；若样本都已预测得很确定， $h=0.01$，就需要 100 个。稀有事件（流失率 1%）初期 $h\approx0.01$，默认值已经相当严格，叶子长不出来时先检查它。

推荐的调参顺序：固定 $\eta=0.05$ 到 $0.1$ 并开启早停，先调 `max_depth` 与 `min_child_weight`，再调两种采样比例，最后调 $\lambda$ 与 $\gamma$。

[▶ 动图：XGBoost 关键参数](../../demos/xgboost-params.html)

三个模型用同一份数据训练，只差一个参数。上排的颜色深浅就是输出的极端程度：

1. **`reg_lambda`**：取 0 时颜色最深，验证误差从第 12 轮起迅速回升；取 20 时颜色变淡，到第 97 轮才到最低，之后也几乎不变坏。三者的最低误差其实接近（0.529、0.527、0.523），差别主要在**对早停的容忍度**。
2. **`gamma`**：取 2 时训练提前停滞，停在 0.574，属于欠拟合。
3. **`min_child_weight`**：取 1 略好于 0，取 6 开始欠拟合。
4. **`max_depth`**：深 8 只用 8 轮就到最低，深 2 需要 53 轮，而且达不到同样的水平。
5. **`colsample_bytree`**：这份数据只有 2 列有用、3 列是噪声，列采样有害。列很多且互相冗余时，结论通常相反。

## 注意

1. **`scale_pos_weight` 会破坏校准**。它放大正类的 $g$ 和 $h$，排序指标可能改善，但输出不再是真实概率。需要概率时应事后校准，或干脆不用。
2. **自定义损失要保证 $h>0$**。非凸处的负二阶导会让叶子值方向反转，常见做法是截断到一个小正数。
3. **早停用掉了验证集**。报告最终成绩要用另一份测试集。
4. **论文公式有 $\frac12$，代码里没有**。官方实现的增益省略了这个系数，所以 `gamma` 的实际尺度是公式中的两倍。

## 在谱系中的位置

它是 [GBDT](gbdt.md) 的工程化代表，[LightGBM](lightgbm.md) 在同一目标上继续提速，[CatBoost](catboost.md) 修正其中的标签泄漏。它也是 [TabM](../20-tabular/tabm.md)、[RealMLP](../20-tabular/realmlp.md) 等表格网络的标准对手。

## 自测

1. 若所有样本的 $h$ 都相等，加权分位数草图和普通分位数有区别吗？
2. $\lambda\to\infty$ 时模型会怎样？
3. 为什么缺失值只需要试两个方向，而不需要单独建一片叶子？

<details>
<summary>参考答案</summary>

1. 没有区别，每个样本的权重相同。平方损失就是这种情况。
2. 所有叶子值趋近 0，增益也趋近 0，模型停留在初始预测。
3. 二叉树每次只能分两份。如果缺失确实自成一类，“有值的全放左，缺失的全放右”这个切点就会得到最高增益，效果等于单独一片叶子。

</details>

## 参考资料

- Chen 与 Guestrin，2016：[arXiv:1603.02754](https://arxiv.org/abs/1603.02754)。目标在第 2 节，切点算法在第 3 节，系统设计在第 4 节。
- 官方教程：[Introduction to Boosted Trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html)
- 建树方法说明：[Tree Methods](https://xgboost.readthedocs.io/en/stable/treemethod.html)
- 参数表：[XGBoost Parameters](https://xgboost.readthedocs.io/en/stable/parameter.html)

---

上一篇：[GBDT](gbdt.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[LightGBM](lightgbm.md)
