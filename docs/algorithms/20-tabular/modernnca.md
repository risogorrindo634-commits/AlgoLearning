# ModernNCA：可学习的近邻投票

> **一句话**：学一个空间，让标签相同的样本靠在一起，然后按距离加权投票。

- 家族：表格学习
- 时间：ICLR 2025
- 原文：[arXiv:2407.03257](https://arxiv.org/abs/2407.03257)

## 要解决什么问题

近邻法直观好用，但原始特征空间里的距离没有意义。需要把“怎么量距离”学出来。

## 图解

```mermaid
flowchart LR
    Q["查询样本"] --> E["编码器"]
    T["训练样本<br/>（每步随机抽一部分）"] --> E
    E --> D["潜空间距离"]
    D --> S["对负距离做 Softmax<br/>越近权重越大"]
    LB["训练样本的标签"] --> V["加权平均标签"]
    S --> V
    V --> Y["预测"]
```

## 距离是怎样学出来的

### 1. 从 2004 年的 NCA 说起

邻域成分分析（NCA）学习一个线性变换，使得在新空间里“随机选一个邻居，它与我同类”的概率最大。它一直没有流行，因为早期实现用全量数据和 L-BFGS，只能处理小数据。ModernNCA 逐项替换了过时的部分：

| | 原版 NCA | ModernNCA |
| --- | --- | --- |
| 变换 | 线性，通常降维 | 深层网络，可以升维 |
| 目标 | 概率之和 | 对数概率之和 |
| 优化 | L-BFGS，全量 | SGD，小批量 |
| 预测 | 硬 KNN | 对全部训练样本软加权 |
| 数值特征 | 原值 | PLR 编码 |

光是前几项训练方式的改动（仍用线性变换），就让平均排名从 4.40 提高到 2.96。

### 2. 训练一步

1. 取一个小批量作为查询。
2. 从训练集中随机抽取 5%–60% 作为候选邻居（SNS）。
3. 全部过编码器，算欧氏距离（论文用的是不平方的距离）。
4. 排除查询样本自己，做 Softmax，加权平均标签。
5. 分类用负对数似然，回归用均方误差。

SNS 不仅省算力。论文发现抽 30%–50% 常常比用全部更好，因为它相当于对“参考哪些邻居”做了 dropout。

**梯度在推什么**。查询 $i$ 的损失是 $-\log\sum_{j:y_j=y_i}p_{ij}$，其中 $p_{ij}\propto e^{-d_{ij}}$。对距离求导：

```math
\frac{\partial\mathcal L}{\partial d_{ij}}=\begin{cases}\dfrac{p_{ij}}{P_i}-p_{ij}\;\ge0 & y_j=y_i\\[2mm]-p_{ij}\;\le0 & y_j\ne y_i\end{cases}\qquad P_i=\sum_{j:y_j=y_i}p_{ij}
```

梯度下降会减小同类的距离，增大异类的距离。力度与 $p_{ij}$ 成正比，所以只有**已经比较近**的样本才会被推动。远处的异类不必管，它们本来就没有投票权。

[▶ 动图：ModernNCA 学习距离](../../demos/tab-nca.html)

1. 第 2 列是放大了 5 倍的噪声。训练前，黑圈样本只有 65% 的票来自同类；20 步后为 89%，最后接近 100%。
2. 编码器给有用列的系数约为 4.76，给噪声列只有 0.02。它自己完成了特征选择和缩放。
3. 噪声放大倍数调到 10，结果几乎不变，而普通 KNN 会因此大受影响。
4. 勾选“训练时不排除自己”，训练损失降得更低（0.004），留一法准确率反而只有 95%。

### 3. 推理

需要整个训练集的嵌入。可以预先算好存起来，每个查询做一次距离计算。

### 4. 投票范围由谁决定

公式里没有温度参数，因为编码器可以整体放大或缩小潜空间，效果等同于调温度。放大后只听最近的几个邻居，缩小后全体投票。

[▶ 动图：近邻投票的范围与漂移](../../demos/tab-nca-vote.html)

1. $\tau=0.02$ 时，10% 的错误标签周围出现孤岛，准确率 86.8%。 $\tau=0.2$ 时最好，为 95.7%。
2. 候选抽样比例降到 40%，最好的准确率仍有 92.6%。对这个二维例子，少用候选会损失一些精度，换来的是训练开销下降。论文中抽样还能带来正则效果，这里没有体现。
3. 规律漂移角度调到 30°，最好只有 82.2%，60° 时为 65.3%。邻居的标签停在过去，怎么调 $\tau$ 都没有用。

### 5. 为什么要改用对数概率

设 $P_i$ 是查询 $i$ 从同类邻居得到的总票数。2004 年的 NCA 最大化 $\sum_iP_i$，ModernNCA 最大化 $\sum_i\log P_i$。两者的梯度只差一个系数：

```math
\nabla\log P_i=\frac{1}{P_i}\nabla P_i
```

当 $P_i$ 接近 0，也就是查询几乎完全被异类包围时，原版的梯度也接近 0，这个样本等于被放弃；对数版会把它放大 $1/P_i$ 倍，优先处理。从对数几率看，前者的推力是 $P(1-P)$，后者是 $1-P$。

[▶ 动图：目标函数把力气花在谁身上](../../demos/tab-nca-loss.html)

1. 最难的查询从 $P=0.02$ 出发，两种推力分别是 0.020 和 0.980，相差约 50 倍。
2. 30 步后，对数概率把它推到 0.87，概率之和只到 0.03。其余三个较容易的查询，两者差别不大。
3. 勾选“标签其实标错了”。同样的行为变成了缺点：对数概率在全力迁就一个错误标签。因此**标签越干净，对数概率越合适；标签越脏，概率之和越稳**。

### 6. 距离函数的选择

$p_{ij}\propto e^{-d_{ij}}$ 看起来只要求“越近越大”，但 $d$ 的形式决定了权重衰减得多快：

- 欧氏距离：权重按距离指数衰减，尾巴较长。
- 平方距离：等于高斯核，衰减快得多。潜空间维度高时，距离平方的数值很大，Softmax 几乎变成只看最近的一个样本。
- 点积：不是距离，向量越长得票越多，与“近”无关。
- 余弦：只看方向，必须另配温度，否则所有得分都挤在 $-1$ 到 $1$ 之间，投票接近平均。

论文按平均排名比较（越低越好）：

| 距离 | 分类 | 回归 |
| --- | --- | --- |
| **欧氏（采用）** | 2.593 | **2.500** |
| 余弦 | **2.111** | 2.529 |
| 平方欧氏 | 2.630 | 2.722 |
| L1 | 3.769 | 3.889 |
| 点积 | 3.852 | 3.222 |

余弦在分类上其实更好，作者选欧氏是因为它在两类任务上都稳。

## 手算例子

查询的潜向量与 3 个训练样本的距离是 $[0.5,1,3]$，标签 $[1,1,0]$。

权重正比于 $[e^{-0.5},e^{-1},e^{-3}]=[0.607,0.368,0.050]$，归一化得 $[0.592,0.359,0.049]$，预测正类概率 $0.951$。

最远的邻居仍有约 5% 的发言权，这和硬 KNN 的“非此即彼”不同，也是它可以求梯度的原因。

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

w = (-torch.tensor([0.5, 1., 3.])).softmax(0); print(w, (w * torch.tensor([1., 1., 0.])).sum())

class ModernNCA(nn.Module):
    def __init__(self, d, h=64):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Linear(h, h), nn.BatchNorm1d(h))
    def forward(self, q, cand, y, mask=None):                   # y: 候选的 one-hot
        dist = torch.cdist(self.f(q), self.f(cand))
        if mask is not None: dist = dist.masked_fill(mask, float("inf"))
        return (-dist).softmax(-1) @ y

def data(n):
    X = torch.randn(n, 10); return X, ((X[:, 0]**2 + X[:, 1]**2) > 1.4).long()     # 圆形边界 + 8 列噪声

def run(exclude_self):
    torch.manual_seed(0); (X, y), (Xt, yt) = data(1500), data(1000); Y = F.one_hot(y, 2).float()
    m = ModernNCA(10); opt = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=1e-3)
    for _ in range(300):
        qi, ci = torch.randperm(1500)[:128], torch.randperm(1500)[:600]           # SNS：抽 40%
        if not exclude_self: ci = torch.cat([qi, ci])
        same = qi[:, None] == ci if exclude_self else None
        p = m(X[qi], X[ci], Y[ci], same); loss = F.nll_loss((p + 1e-8).log(), y[qi])
        opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); acc = (m(Xt, X, Y).argmax(1) == yt).float().mean().item()
    return round(loss.item(), 3), round(acc, 3)

torch.manual_seed(0)
(X, y), (Xt, yt) = data(1500), data(1000)
knn = y[torch.cdist(Xt, X).topk(15, largest=False).indices].float().mean(1).round()
print("原始空间 KNN 准确率", round((knn == yt).float().mean().item(), 3))
print("排除自己 (训练损失, 测试准确率)", run(True))
print("不排除   (训练损失, 测试准确率)", run(False))
```

## 关键参数实验

10 列里只有 3 列有用，边界是一个圆与一条直线的异或，训练标签有 10% 是错的，测试用干净标签。

```python
import torch, torch.nn as nn, torch.nn.functional as F
def data(n, noise=.1):
    X = torch.randn(n, 10); y = ((X[:, 0]**2 + X[:, 1]**2 > 1.4) ^ (X[:, 2] > .8)).long()
    return X, torch.where(torch.rand(n) < noise, 1 - y, y), y
def dist(a, b, kind):
    if kind == "cos": return -10*F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T
    if kind == "dot": return -(a @ b.T)/a.shape[1]**.5
    if kind == "l1": return torch.cdist(a, b, p=1)
    d = torch.cdist(a, b); return d**2 if kind == "sq" else d
def run(seed, ratio=.4, kind="l2", loss="log", self_ok=False, h=64, steps=400, linear=False):
    torch.manual_seed(seed); X, y, _ = data(1500); U, _, c = data(3000); Y = F.one_hot(y, 2).float()
    f = nn.Linear(10, h) if linear else nn.Sequential(nn.Linear(10, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Linear(h, h), nn.BatchNorm1d(h))
    opt = torch.optim.AdamW(f.parameters(), 3e-3, weight_decay=1e-3); best = (0, 0)
    for s in range(steps):
        q, k = torch.randperm(1500)[:128], torch.randperm(1500)[:int(1500*ratio)]
        D = dist(f(X[q]), f(X[k]), kind)
        if not self_ok: D = D.masked_fill(q[:, None] == k, float("inf"))
        p = ((-D).softmax(1) @ Y[k])[torch.arange(128), y[q]]
        l = -(p + 1e-8).log().mean() if loss == "log" else -p.mean(); opt.zero_grad(); l.backward(); opt.step()
        if s % 20 == 19:
            f.eval()
            with torch.no_grad(): P = (-dist(f(U), f(X), kind)).softmax(1) @ Y; a = (P.argmax(1) == c).float()
            f.train(); best = max(best, (a[:1000].mean().item(), a[1000:].mean().item()))
    return best[1]
for r in (.05, .3, 1.): print("候选比例", r, round(run(0, ratio=r), 3))
for k in ("l2", "sq", "l1", "cos", "dot"): print("距离", k, round(run(0, kind=k), 3))
print("概率之和", round(run(0, loss="sum"), 3), " 不排除自己", round(run(0, self_ok=True, ratio=1.), 3), " 线性变换", round(run(0, linear=True), 3))
```

4 个种子平均的测试准确率（代码跑其中 1 个，约 20 秒）：

| 候选比例 | 5% | 10% | 30% | 50% | 80% | 100% |
| --- | --- | --- | --- | --- | --- | --- |
| 准确率 | 0.848 | 0.851 | 0.856 | **0.860** | 0.856 | 0.854 |

| 距离 | 欧氏 | 平方欧氏 | L1 | 余弦（温度 0.1） | 点积 |
| --- | --- | --- | --- | --- | --- |
| 准确率 | 0.856 | 0.728 | 0.732 | **0.872** | 0.818 |

| 标签错误率 | 0 | 10% | 20% | 30% |
| --- | --- | --- | --- | --- |
| 对数概率 | 0.911 | 0.856 | 0.790 | **0.689** |
| 概率之和 | **0.917** | **0.875** | **0.811** | 0.685 |

| 其他改动 | 准确率 |
| --- | --- |
| 不排除查询自己 | 0.685 |
| 编码器换成一个线性变换 | **0.902** |

怎么读：

1. 候选比例从 30% 到全部都差不多，50% 略好。这与论文“30% 到 50% 优于全部”的方向一致，但差距只有 0.6 个百分点，主要的好处还是省算力。
2. 不排除自己的代价最大。查询离自己距离为 0，直接抄自己的标签就能让损失很低，什么也学不到。
3. 平方距离和 L1 明显更差，余弦最好，与论文分类任务的排序基本一致。余弦的好成绩依赖温度，这里取 0.1。
4. **这个例子里概率之和反而略好**，与论文相反。标签有噪声时可以用上一节的推导解释，但没有噪声时它也不输，说明 1500 行的小数据上，对数概率更容易过拟合少数难点。论文在 45 个真实数据集上的排名是 2.074 对 2.519，对数概率占优。
5. 线性变换最好，因为真正有用的操作就是压掉 7 列噪声，圆形边界交给近邻投票即可。深层编码器在这里只是多了过拟合的机会。论文也说明了这一点：线性版 L-NCA 的平均排名为 6.64，已经比普通 MLP 的 7.45 好。

## 实验结论

- 300 个数据集上，分类平均排名第一；回归排名 4.47，接近 CatBoost 的 4.10。
- 平均训练时间 87.5 秒，TabR 为 173 秒；显存 5.36 GB，TabR 为 10.13 GB，CatBoost 只要 1.06 GB。
- **时间切分是它的弱点**。[TabReD](https://arxiv.org/html/2406.19380v4) 报告检索类模型（TabR、ModernNCA）在按时间切分的工业数据上优势减弱。原因不难理解：邻居来自过去，规律变了，邻居的标签就不再可靠。论文作者也把分布漂移列为局限。

### 从 NCA 到 ModernNCA，每一步值多少

27 个分类数据集上的平均排名，逐步累加：

| 版本 | 新增改动 | 平均排名 |
| --- | --- | --- |
| NCAv0 | 用 PyTorch 重写的原版 | 4.400 |
| NCAv1 | 投影到更高维，而不是降维 | 3.708 |
| NCAv2 | L-BFGS 换成随机梯度下降 | 3.296 |
| NCAv3 | 概率之和换成对数概率 | 3.192 |
| NCAv4（L-NCA） | 硬近邻换成软投票 | **2.962** |
| MLP（对照） | | 3.000 |

最大的一步是“不降维”。旧方法把降维当作目标，恰恰丢掉了信息。做到最后，一个**纯线性**的模型就追平了 MLP，之后才轮到深层编码器和 PLR。

其他对照：

- PLR 编码让 ModernNCA 的分类排名从 3.037 变为 2.630，回归从 3.389 变为 3.222。
- 编码器用 MLP（2.333 / 2.333）、残差网络（2.352 / 2.806）或线性层（2.778 / 2.433），差别不大。
- 候选样本随机抽（1.869 / 1.508），比按类别均衡抽（2.230）好，与按距离抽（1.901 / 1.492）接近，但便宜得多。

### 与最强对手的胜负

| 对手 | 胜 | 平 | 负 |
| --- | --- | --- | --- |
| CatBoost | 38% | 27% | 35% |
| TabR | 41% | 36% | 23% |
| XGBoost | 49% | 19% | 32% |

“平均第一”听起来很强，拆开看与 CatBoost 几乎五五开。对具体数据集来说，两个都试比相信排名更可靠。

| 模型 | 训练时间（秒） | 显存或内存（GB） |
| --- | --- | --- |
| XGBoost | 4.5 | 0.84 |
| CatBoost | 20.5 | 1.06 |
| MLP | 30.4 | 1.15 |
| L-NCA | 33.6 | 1.42 |
| ModernNCA | 87.5 | 5.36 |
| FT-Transformer | 111.9 | 4.98 |
| TabR | 173.3 | 10.13 |

### 参数怎么设

| 参数 | 论文的做法 | 说明 |
| --- | --- | --- |
| 候选比例 | 在 5% 到 60% 之间搜索 | 数据越大可以越小，先从 30% 开始 |
| 批大小 | 1024 | 只影响查询数量，与候选比例无关 |
| 编码器 | BatchNorm、线性、ReLU、Dropout、线性，最后再接一个 BatchNorm | 末尾的 BatchNorm 固定了潜空间的整体尺度，等于固定了温度的量级 |
| 数值编码 | PLR 的 lite 版 | 见 [PLE 与 PLR](numerical-embeddings.md) |

作者列出的两项局限：没有建模时间关系，加入时间嵌入会有帮助；特征数远大于样本数时，高维空间里所有点的距离趋于相同，近邻不再有意义。

## 用在用户行为预测前要确认

1. 邻居的标签在预测时点是否已经产生。4 周后的流失标签，最近 4 周的样本都不能用。
2. 同一用户的历史样本是否出现在候选里。若有，模型可能只是认出了这个人。
3. 线上能否容纳候选库。可以把训练集聚成几百个原型来代替。

## 注意

推理时要保留训练样本，部署内存随数据量增长。时间切分任务还要防止邻居来自未来。

## 在谱系中的位置

与 [TabPFN](tabpfn.md)、[TabICL](tabicl.md) 一样属于“参考其他样本”的思路，区别在于它仍需要在每个数据集上训练。

## 自测

1. 不排除样本自身时，训练损失会怎样？
2. 梯度与 $p_{ij}$ 成正比会带来什么初始化上的隐患？
3. 它与普通 MLP 分类器相比，新增了哪种能力，又多付出了什么？

<details>
<summary>参考答案</summary>

1. 会迅速降到接近 0。自己与自己的距离为 0、权重最大，等于抄答案，泛化则很差。
2. 若开始时潜空间过大，除最近邻外 $p$ 都接近 0，几乎没有梯度。批归一化把尺度控制在合理范围，有助于避免这个问题。
3. 可以直接利用训练标签，新增样本不重训也能参与投票。代价是推理时要保存候选库并计算距离，延迟和内存随候选数增长。

</details>

## 参考资料

- 论文：[arXiv:2407.03257](https://arxiv.org/pdf/2407.03257)
- 官方工具箱 LAMDA-TALENT，含大量表格模型：[LAMDA-Tabular/TALENT](https://github.com/LAMDA-Tabular/TALENT)
- 同类方法 TabR：[arXiv:2307.14338](https://arxiv.org/abs/2307.14338)

---

上一篇：[TabM](tabm.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TabPFN](tabpfn.md)
