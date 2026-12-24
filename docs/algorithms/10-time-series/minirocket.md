# MiniRocket 与 Hydra：不训练的卷积特征

> **一句话**：用几千个固定卷积把序列变成一行特征，再训练一个线性分类器，几分钟就能得到接近最强水平的时间序列分类结果。

- 家族：时间序列
- 时间：Rocket 2019；MiniRocket 2020；Hydra 2022
- 原文：[MiniRocket](https://arxiv.org/abs/2012.08791) · [Hydra](https://arxiv.org/abs/2203.13652)

这一族的其他文章几乎都在做**预测未来的数值**。这一篇讲另一类任务：**给整段序列判一个类别**，例如这条心电图是否异常，这位用户是否会流失。

## 要解决什么问题

分类常常取决于“某种形状出现过没有、出现了多少”，而不在乎它发生在哪一刻。把每个时间点当成一列交给线性模型或提升树，形状一旦平移，对应的列就全变了。

卷积天然适合找形状。但训练深度卷积网络又慢又需要调参，几百条样本时还容易过拟合。Rocket 系列提出一个大胆的问题：**卷积核能不能干脆不学？**

## 推导

### 第一步：一个核加一个阈值，得到一个特征

卷积响应 $z_t=\sum_j w_jx_{t+jd}$ 表示“ $t$ 附近有多像核的形状”。最后只保留一个数，即响应超过阈值 $b$ 的时间占比（PPV）：

```math
\mathrm{PPV}(x)=\frac1L\sum_t\mathbf 1[\,z_t>b\,]
```

[▶ 动图：卷积、阈值、数占比](../../demos/rocket-conv.html)

1. 播放，看核滑过序列。橙点的权重是 2，蓝点是 −1。遇到快速抖动时，响应剧烈起伏。
2. 整条序列最终变成一个数，默认是 0.14。
3. 拖动“整体抬高”，PPV 不变。因为 9 个权重加起来等于 0，**水平被自动抵消**。

占比比最大值好在哪里？最大值只知道“最像的那次有多像”，一次噪声就能改变它；占比还知道“有多少时间像”。

### 第二步：84 个核从哪来

最初的 Rocket 随机生成一万个核。MiniRocket 发现几乎不需要随机：长度固定为 9，权重只取 −1 和 2，并要求和为 0。于是必须恰好有 3 个 2 和 6 个 −1，共有 $C(9,3)=84$ 种。

这样的核可以大幅共享计算：

```math
\sum_jw_jx_{t+jd}=-\sum_{j=0}^{8}x_{t+jd}+3\!\!\sum_{j\in\{\text{三个位置}\}}\!\!x_{t+jd}
```

第一项对 84 个核完全相同，只算一次。每个核再加 3 个数，**整个过程不需要乘法**。

### 第三步：用膨胀率覆盖不同快慢

长度 9 的核只能看 9 个相邻点。膨胀率 $d$ 让它每隔 $d$ 个点取一个，感受野变成 $8d+1$。

[▶ 动图：同一个核，用不同膨胀率去读](../../demos/rocket-dilation.html)

1. 每排的橙点和蓝点分得越开，这个特征越有用。隆起宽度为 14 时， $d=1$ 的 AUC 是 0.47，完全分不开； $d=4$ 达到 0.96。
2. 把宽度调到 4，最好的膨胀率变成 2。
3. 事先不知道该看多宽，所以 MiniRocket 把一系列按指数增长的膨胀率全部用上。

### 第四步：阈值取自数据

随机抽一条训练序列，做卷积，取其响应的分位数作为阈值。这样阈值必然落在响应的实际范围内，不会出现“全部超过”或“全部不超过”的废特征。

84 个核 × 若干膨胀率 × 若干阈值，合计约 1 万个特征。之后交给岭分类器，正则强度用快速的留一法选择。

### Hydra：让核互相竞争

另一类经典方法是“字典法”：把序列切成小段，每段归入最像的“单词”，再统计词频。Hydra 用卷积实现了它：

1. 把随机核分成若干组，每组 $k$ 个。
2. 每个时刻，组内响应最大的核获胜，累加它的响应；响应最小的核也记一次数。
3. 每个核的总分就是特征。

[▶ 动图：每个时刻只给最像的那个核记一分](../../demos/rocket-hydra.html)

1. 播放，每个时刻只有一个核得分。最后得到一张“哪种形状出现了多少”的统计表。
2. 切换序列，柱子的分布随之改变。
3. $k=1$ 时没有竞争，接近 Rocket； $k$ 很大时接近传统字典。论文推荐 64 组、每组 8 个。

PPV 问“每个核各自响了多久”，Hydra 问“谁最像”。两者的信息互补，所以常把特征拼接使用。

## 图解

```mermaid
flowchart LR
    X["一条序列"] --> M["84 个固定核<br/>× 多种膨胀率"]
    M --> P["与阈值比较<br/>取时间占比"]
    X --> H["分组随机核<br/>每组竞争"]
    H --> C["统计每个核<br/>获胜的得分"]
    P --> F["拼成一行特征"]
    C --> F
    F --> R["标准化 + 岭分类器"]
    R --> Y["类别"]
```

## 手算例子

核 $w=[-1,-1,2,-1,2,-1,2,-1,-1]$，和为 $-6+6=0$。

- 平坦序列，全部为 5：响应 $=5\times0=0$。
- 抖动序列 $x=[0,0,1,0,1,0,1,0,0]$：响应 $=2+2+2=6$。
- 把抖动序列整体抬高 100：响应 $=6+100\times0=6$，不变。

若 5 个位置的响应是 $[0,6,-3,4,1]$，阈值 $b=2$，则 PPV $=2/5=0.4$。

## 从零实现

三类序列：短促的抖动、缓慢的隆起、二者都没有。位置随机，每条序列还有自己的水平。训练 400 条，测试 2000 条。

```python
import itertools, numpy as np
from sklearn.linear_model import RidgeClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
IDX = np.array(list(itertools.combinations(range(9), 3)))               # C(9,3)=84 个核：3 个位置是 2，其余 6 个是 -1

def shifts(X, d):                                                       # 第 j 行是把序列平移 (j-4)*d 后的版本，越界补 0
    n, L = X.shape; P = np.pad(X, ((0, 0), (4 * d, 4 * d))); return np.stack([P[:, j * d:j * d + L] for j in range(9)])

class MiniRocket:
    def __init__(self, features=9996): self.f = features
    def _conv(self, X, d): S = shifts(X, d); A = -S.sum(0); return (A + 3 * S[t].sum(0) for t in IDX)       # 共享 -ΣX，每个核只多加 3 项
    def fit(self, X):
        L = X.shape[1]; per = max(1, self.f // 84); m = max(0, np.log2(max(1, (L - 1) / 8)))
        self.dil, cnt = np.unique(np.floor(2 ** np.linspace(0, m, min(per, 32))).astype(int), return_counts=True)
        self.q = [max(1, int(round(c * per / cnt.sum()))) for c in cnt]; r = np.random.default_rng(0); phi = (5 ** .5 + 1) / 2; n = 0; self.b = []
        for d, q in zip(self.dil, self.q):
            B = []
            for C in self._conv(X, d): u = (np.arange(n + 1, n + q + 1) * phi) % 1; n += q; B.append(np.quantile(C[r.integers(len(X))], u))
            self.b.append(B)
        return self
    def transform(self, X):
        out = []
        for d, B in zip(self.dil, self.b):
            for i, (C, b) in enumerate(zip(self._conv(X, d), B)):
                if i % 2 and 8 * d < X.shape[1]: C = C[:, 4 * d:-4 * d]     # 一半的核不用补零的边缘
                out.append((C[:, :, None] > b).mean(1))                    # PPV：响应超过阈值的时间占比
        return np.concatenate(out, 1)

def hydra(X, g=32, k=8, seed=0):                                        # 每组 k 个随机核竞争，每个时刻只给赢家记分
    r = np.random.default_rng(seed); W = r.normal(size=(g, k, 9)); W -= W.mean(-1, keepdims=True); W /= np.abs(W).sum(-1, keepdims=True); out = []
    for d in [2 ** e for e in range(int(max(0, np.log2(max(1, (X.shape[1] - 1) / 8)))) + 1)]:
        for Z in (X, np.diff(X, axis=1, prepend=X[:, :1])):
            R = np.einsum("gkj,jnt->gknt", W, shifts(Z, d)); hi, lo = R.argmax(1), R.argmin(1); top = R.max(1)
            for i in range(k): out += [np.where(hi == i, top, 0).sum(-1).T, (lo == i).sum(-1).T]
    F = np.concatenate(out, 1); return np.sqrt(np.clip(F, 0, None))

def data(n, L, seed):                                                   # 三类：短促尖峰串、缓慢隆起、二者都没有；位置随机，外加个人水平与噪声
    r = np.random.default_rng(seed); y = r.integers(0, 3, n); t = np.arange(L); X = r.normal(size=(n, L)) * .6; w = max(3, L // 8)
    for i in range(n):
        c = r.uniform(w, L - w)
        if y[i] == 0: X[i] += 1.6 * np.cos(np.pi * (t - round(c))) * (abs(t - c) <= w)
        if y[i] == 1: X[i] += 1.6 * np.exp(-((t - c) / (w / 1.5)) ** 2)
    return X + r.normal(size=(n, 1)) * 2, y

if __name__ == "__main__":
    W = np.full((84, 9), -1.); np.put_along_axis(W, IDX, 2., 1); print("核的个数", len(W), " 每个核权重之和", set(W.sum(1)))
    x = np.random.default_rng(0).normal(size=(1, 40)); C = list(MiniRocket()._conv(x, 2))[5]; ref = [(W[5] * np.pad(x[0], 8)[i:i + 17:2]).sum() for i in range(40)]
    print("与直接卷积的最大差异", np.abs(C[0] - ref).max()); ridge = lambda: make_pipeline(StandardScaler(), RidgeClassifierCV(np.logspace(-3, 5, 12)))
    for L in (96, 24, 12):
        (X, y), (Xt, yt) = data(400, L, 0), data(2000, L, 1); m = MiniRocket().fit(X); A, B = m.transform(X), m.transform(Xt); H, Ht = hydra(X), hydra(Xt); S = lambda f, a, b: f.fit(a, y).score(b, yt)
        print(f"长度 {L:3d}  原始值+岭 {S(ridge(), X, Xt):.3f}  原始值+提升树 {S(HistGradientBoostingClassifier(random_state=0), X, Xt):.3f}  MiniRocket({A.shape[1]}) {S(ridge(), A, B):.3f}  Hydra({H.shape[1]}) {S(ridge(), H, Ht):.3f}  两者拼接 {S(ridge(), np.hstack([A, H]), np.hstack([B, Ht])):.3f}")
```

CPU 上约 50 秒。测试准确率（瞎猜约 0.33）：

| 序列长度 | 原始值 + 岭 | 原始值 + 提升树 | MiniRocket | Hydra | 两者拼接 |
| --- | --- | --- | --- | --- | --- |
| 96 | 0.488 | 0.541 | **0.987** | 0.962 | 0.985 |
| 24 | 0.496 | 0.504 | 0.890 | 0.852 | **0.892** |
| 12 | 0.564 | 0.766 | 0.926 | 0.897 | **0.927** |

- 只有 400 条样本，1 万个特征也没有过拟合，靠的是岭回归的正则。
- 序列短到 12 步，优势缩小但仍在。注意 12 步的数据里隆起只占三四个点，任务本身也变了，所以三行之间不能直接比高低。
- 拼接在这里几乎没有额外收益。真实数据种类更多，论文的结论更有参考价值。

## 实验结论

- MiniRocket 在 109 个 UCR 数据集上训练加测试共约 8 分钟，Rocket 约 2 小时，准确率基本相同。
- Hydra 在 112 个数据集上约 37 分钟；与 MultiRocket 拼接之后，准确率与当时最强但非常慢的集成模型 HIVE-COTE 2 没有显著差别。
- 2023 年的[大规模评测](https://arxiv.org/abs/2304.13029)仍把这两者列为最好的一档。2026 年用表格基础模型做分类的 [TS2TabPFN](https://arxiv.org/abs/2608.04174) 准确率 0.8627，HIVE-COTE 2 为 0.8674，差异不显著。

## 用在流失预测时

12 周、多列的面板可以直接看成短的多变量序列。值得先跑的一条基线是：**MiniRocket 特征与普通统计特征拼接，再交给线性模型或提升树**。

- 若它明显胜过只用统计量的提升树，说明时间形状里有信息，值得上更复杂的序列模型。
- 若没有差别，复杂的序列编码器大概率也不会有惊喜。

12 步时可用的膨胀率只有 1，感受野 9 步已覆盖大半，所以它的优势不如长序列明显。

## 注意

1. **水平会被抹掉**。权重和为 0，所以“消费很高”与“消费很低”的平坦用户几乎没有区别。必须把均值、最近值另外拼上。
2. 一行 1 万个浮点数，100 万用户约 40 GB。数据量大时应减少特征，或分批用逻辑回归训练。
3. 特征本身没有直观含义，解释性不如手工统计量。
4. 多变量版本会随机组合通道，通道非常多时覆盖不全。

## 在谱系中的位置

与深度序列模型并列的另一条路：**固定特征加简单模型**。[TTM](ttm.md) 从小模型的方向追求效率。它输出的一行特征可以接[梯度提升树](../00-foundations/gbdt.md)或 [TabPFN](../20-tabular/tabpfn.md)。若需要从大量无标签序列里学表示，见 [TimeMAE](../40-self-supervised/timemae.md)。

## 自测

1. 为什么要求权重和为 0？这在什么任务里是坏事？
2. 膨胀率为 8 的核感受野是多少？用在 24 步的序列上会怎样？
3. Hydra 中每组只有 1 个核时，得分等于什么？

<details>
<summary>参考答案</summary>

1. 让响应与整体水平无关，只反映形状。若类别由绝对水平决定，例如“余额是否归零”，信息就丢失了。
2. $8\times8+1=65$ 步，远超 24。大部分输入是补的零，响应失去意义，所以实现中按序列长度限制最大膨胀率。
3. 每个时刻都是它获胜，得分就是响应之和，也就是对序列做一次全局求和，没有竞争带来的选择性。

</details>

## 参考资料

- Rocket：[arXiv:1910.13051](https://arxiv.org/abs/1910.13051)
- MiniRocket：[arXiv:2012.08791](https://arxiv.org/pdf/2012.08791)
- Hydra：[arXiv:2203.13652](https://arxiv.org/pdf/2203.13652)
- 时间序列分类评测：[arXiv:2304.13029](https://arxiv.org/abs/2304.13029)

---

[返回目录](../../../README.md) ｜ 下一篇：[时序分类的预训练模型](ts-classification.md)
