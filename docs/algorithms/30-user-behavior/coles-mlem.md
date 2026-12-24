# CoLES 与 MLEM：事件序列的对比学习

> **一句话**：从同一个用户身上截两段流水，让它们的表示相近，和别人的远离。

- 家族：用户行为
- 时间：SIGMOD 2022；2024
- 原文：[CoLES arXiv:2002.08232](https://arxiv.org/abs/2002.08232) · [MLEM arXiv:2401.15935](https://arxiv.org/abs/2401.15935)

## 要解决什么问题

事件序列很难像图片那样做旋转、裁剪式增强，乱改金额或顺序会破坏含义。直接截取子片段既自然又安全。

## 图解

```mermaid
flowchart TB
    U1["用户 A 的流水"] --> S1["随机片段 A1"]
    U1 --> S2["随机片段 A2"]
    U2["用户 B 的流水"] --> S3["随机片段 B1"]
    S1 & S2 & S3 --> E["事件编码器 + 序列编码器"]
    E --> L["A1 与 A2 拉近<br/>A 与 B 推远"]
    L --> C["CoLES 用户表示"]
    C --> M["MLEM：把对比表示<br/>与生成式表示对齐"]
    G["生成式模型<br/>重建后续事件"] --> M
```

## 切片、编码、拉近推远

### 1. 切片算法

对长度为 $T$ 的序列重复 $k$ 次（论文取 5）：

1. 从 $[1,T]$ 均匀抽长度 $T_i$。
2. 若 $T_i$ 在 $[m,M]$ 之间，再随机抽起点，保留这一段连续片段；否则丢弃。

片段必须**连续**，因为局部的顺序和间隔是有意义的信息。片段可以重叠。

[▶ 动图：CoLES 随机切片](../../demos/ub-slices.html)

1. 播放默认设置：5 次抽样保留了 4 段，组成 6 对正样本，平均重叠 31%。
2. 把最短长度调到 30、最长仍为 30，几乎所有片段都会被丢弃，这位用户当次没有正样本。
3. 多换几次随机，观察有时只留下 1 到 2 段。训练时一批里要放足够多的用户。

### 2. 编码器

事件编码器把类别特征做嵌入、数值特征做批归一化，拼接成事件向量；序列编码器是 GRU，取最后状态并归一化到单位长度。论文比较过几种编码器：LSTM 与 GRU 接近，Transformer 在四个数据集中的三个上明显更差，见下面的消融表。

### 3. 损失

```math
L=\begin{cases}\tfrac12d^2 & \text{同一用户}\\ \tfrac12\max(0,\rho-d)^2 & \text{不同用户}\end{cases}
```

$\rho$ 是间隔（论文多用 0.5）。不同用户只要离得够远就不再推，避免把所有人无限推散。负样本用难例挖掘最好：优先选目前离得最近的不同用户。

**为什么只差一个间隔就能防止坍缩**。只有拉近项时，把所有人映射到同一点就能得到零损失。推远项在 $d<\rho$ 时的梯度大小为 $\rho-d$，越近推得越重； $d\ge\rho$ 后梯度为零。于是平衡状态是：同一用户缩成小团，团与团之间至少隔开约 $\rho$。

**难负例和随机负例，差在哪里**。一批里不同用户的点对很多，大部分已经离得足够远，梯度恰好为零。随机抽到它们，这一步就白算了。论文因此给每个片段取最近的 5 个不同用户。

[▶ 动图：推开谁](../../demos/ub-hardneg.html)

1. 默认取最近的 2 个负例、 $\rho=0.5$：平均 68% 的负例产生推力，最终识别率 94%。
2. $\rho$ 降到 0.2，只有 48% 产生推力，识别率 86%，最近的两位用户只隔 0.04。间隔太小，分不开的人就不再被推。
3. 每点负例数从 2 加到 6，识别率反而降到 89%。新加入的负例没有那么难，把最难那一对的权重摊薄了。

**这个损失等价于在比较两种方差**。设同一用户两个片段的表示独立地来自同一分布，均值 $\mu_u$，协方差 $\Sigma_u$，那么

```math
\mathbb E\Big[\tfrac12\lVert z-z'\rVert^2\Big]=\tfrac12\Big(2\,\mathbb E\lVert z-\mu_u\rVert^2\Big)=\operatorname{tr}\Sigma_u
```

拉近项的期望恰好是**用户内方差**。推远项要求不同用户的 $\mu_u$ 隔开，也就是保住**用户间方差**。整个目标和线性判别分析是同一件事：寻找“人与人差别大、同一人前后差别小”的特征。由此可以直接推出几个参数的方向：

- **片段越长**，片段内的统计量越稳定，方差约按 $1/L$ 下降，用户内噪声变小。但太长时两段几乎重叠，拉近项变得不费力，学不到东西。
- **片段越多**，正样本对按 $k(k-1)/2$ 增长。 $k=5$ 时每人有 10 对，计算量仍只是编码 5 段。
- 一个特征能否留下，看它的用户间方差与用户内方差之比，而不是看它对业务有没有用。

### 4. 隐含假设

方法成立的前提是序列“近似周期、可重复”，即不同时段的片段来自同一分布。用户的消费习惯大体符合，**而用户流失恰恰是这个假设被打破的时刻**。

**把这个假设写成公式**。设片段特征由稳定部分 $a_u$ 和随时间变化的部分 $b_{u,t}$ 组成，线性编码器的权重为 $w_a,w_b$。同一用户两个片段的距离平方是

```math
d^2=w_b^2\,(b_{u,t}-b_{u,t'})^2
```

稳定部分相减后消失，只剩变化的部分。最小化它的唯一办法就是让 $w_b\to0$。训练目标直接命令编码器忽略变化。

[▶ 动图：CoLES 学到什么、忽略什么](../../demos/ub-contrast.html)

1. 播放默认设置。训练前两类特征的权重相近，250 步后稳定特征平均 0.60，变化特征只剩 0.08。
2. 勾选“只把相邻片段当正样本”，变化特征保留到 0.32。相邻片段之间变化小，惩罚也就轻。
3. 间隔 $\rho$ 调到 3，所有距离一起变大，但两类特征的权重之比变化不大。间隔控制尺度，不决定留下什么。

### 5. MLEM 怎样补救

生成式模型用 RNN 编码、Transformer 解码来重建序列，保留细节与动态；对比式模型就是 CoLES，保留身份。MLEM 先训练并冻结对比编码器，再训练生成编码器，用 SigLIP 损失让同一用户的两种表示靠近：

```math
L=\alpha L_{gen}+\beta L_{align},\qquad \alpha=1,\ \beta=10
```

**为什么用 SigLIP 而不是 InfoNCE**。对齐损失把一批里 $B\times B$ 对表示逐对当作二分类：

```math
L_{align}=-\frac1B\sum_{i,j}\log\sigma\big(y_{ij}\,(t\,g_i^\top c_j+b)\big),\qquad y_{ij}=\begin{cases}1&i=j\\-1&i\neq j\end{cases}
```

$g_i$ 来自生成编码器， $c_j$ 来自冻结的对比编码器。每一对的损失互不依赖，不需要在整批上做归一化，小批量也稳定。对角线只有 $B$ 个正例，其余 $B^2-B$ 个都是负例，所以要用可学习的偏置 $b$ 抵消开头的严重不平衡。

## 手算例子

单位向量满足 $d^2=2-2\cos\theta$，间隔 0.5：

| 情形 | $\cos\theta$ | $d$ | 损失 |
| --- | --- | --- | --- |
| 同一用户，很像 | 0.98 | 0.2 | 0.02 |
| 同一用户，不像 | 0.5 | 1.0 | 0.5 |
| 不同用户，太像 | 0.98 | 0.2 | $\frac12(0.3)^2=0.045$ |
| 不同用户，已分开 | 0.5 | 1.0 | 0 |

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

def slices(T, k=5, m=15, M=40):
    out = []
    while len(out) < k:
        n = int(torch.randint(1, T+1, (1,)))
        if m <= n <= M: s = int(torch.randint(0, T-n+1, (1,))); out.append((s, n))
    return out

def coles_loss(z, uid, rho=0.5):
    d = torch.cdist(z, z); same = uid[:, None] == uid; eye = torch.eye(len(z)).bool()
    pos = 0.5*d[same & ~eye].pow(2).mean()
    hard = d.masked_fill(same, 9.).topk(5, largest=False).values         # 难例：最近的 5 个他人片段
    return pos + 0.5*F.relu(rho - hard).pow(2).mean()

def users(b, T=60):
    """每人固定的类别偏好（身份）；一半的人最后 15 步金额下滑（动态）。"""
    pref = torch.randn(b, 6)*1.5; c = torch.distributions.Categorical(logits=pref[:, None].expand(-1, T, -1)).sample()
    drop = (torch.rand(b) < .5).float(); a = 0.6*torch.randn(b, T); a[:, -15:] -= 0.8*drop[:, None]
    return torch.cat([F.one_hot(c, 6).float(), a[..., None]], -1), pref.argmax(1), drop

class Enc(nn.Module):
    def __init__(self, d=48): super().__init__(); self.g = nn.GRU(7, d, batch_first=True)
    def forward(self, x): return self.g(x)[1][0]

def probe(f, kind):
    x, who, drop = users(1500); xt, wt, dt = users(3000); y, yt = (who, wt) if kind == "身份" else (drop.long(), dt.long())
    with torch.no_grad(): h, ht = f(x), f(xt)
    mu, sd = h.mean(0), h.std(0) + 1e-6; h, ht = (h-mu)/sd, (ht-mu)/sd; l = nn.Linear(h.shape[1], int(y.max())+1); o = torch.optim.Adam(l.parameters(), .02, weight_decay=1e-3)
    for _ in range(300): s = F.cross_entropy(l(h), y); o.zero_grad(); s.backward(); o.step()
    return round((l(ht).argmax(1) == yt).float().mean().item(), 3)

torch.manual_seed(0); con = Enc(); opt = torch.optim.Adam(con.parameters(), 2e-3)
for _ in range(250):                                                       # 对比学习：同一用户的片段靠近
    x, _, _ = users(48); z, u = [], []
    for s, n in slices(60, 4): z.append(F.normalize(con(x[:, s:s+n]), dim=1)); u.append(torch.arange(48))
    l = coles_loss(torch.cat(z), torch.cat(u)); opt.zero_grad(); l.backward(); opt.step()
torch.manual_seed(0); gen, dec = Enc(), nn.Linear(48, 7); opt = torch.optim.Adam([*gen.parameters(), *dec.parameters()], 2e-3)
for _ in range(400):                                                       # 预测式：由前缀预测后续事件的平均特征
    x, _, _ = users(128); t = int(torch.randint(20, 55, (1,)))
    l = F.mse_loss(dec(gen(x[:, :t])), x[:, t:t+5].mean(1)); opt.zero_grad(); l.backward(); opt.step()
rnd = Enc()
for n, f in (("随机编码器", rnd), ("对比学习", con), ("预测未来", gen)): print(n, " 身份", probe(f, "身份"), " 近期下滑", probe(f, "下滑"))
```

身份一项，对比学习明显高于随机编码器（约 0.88 对 0.73），说明它确实学到了用户偏好。近期下滑一项，随机编码器已有约 0.96，预训练只带来小幅提高，说明这个信号本来就容易读出，不能把高分归功于预训练。

因此，随机编码器是探针评测必不可少的参照。

## 关键参数实验

合成 1600 位用户，每位有三种性质：**类型**（偏爱哪几类，稳定）、**黏性**（会不会连着买同一类，属于顺序信息）、**是否换口味**（最后四分之一时间偏好改变）。预训练后冻结编码器，用逻辑回归分别读出三种性质。

```python
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
def users(n, T=120, C=12, seed=0):                         # 类型决定常买哪几类；黏性决定是否连着买同一类；末段可能换口味
    g = torch.Generator().manual_seed(seed); typ = torch.randint(0, 8, (n,), generator=g); base = torch.randn(8, C, generator=torch.Generator().manual_seed(7))*1.3
    logit = base[typ] + .5*torch.randn(n, C, generator=g); stick = torch.randint(0, 2, (n,), generator=g); shift = torch.randint(0, 2, (n,), generator=g); x = torch.zeros(n, T, dtype=torch.long)
    alt = torch.randn(n, C, generator=g)*1.3
    for t in range(T):
        new = torch.multinomial(((logit if t < 90 else torch.where(shift[:, None] > 0, alt, logit))).softmax(1), 1, generator=g)[:, 0]
        keep = torch.rand(n, generator=g) < torch.where(stick > 0, .45, .0); x[:, t] = torch.where(keep & (t > 0), x[:, t-1], new)
    return x, typ, stick, shift
class Enc(nn.Module):
    def __init__(s, C=12, h=48): super().__init__(); s.e, s.g = nn.Embedding(C, 16), nn.GRU(16, h, batch_first=True)
    def forward(s, x): return F.normalize(s.g(s.e(x))[1][0], dim=-1)
def run(seed, how="slice", neg="hard", rho=.5, L=30, near=False, steps=300):
    X, typ, stick, shift = users(1600, seed=seed); torch.manual_seed(seed); m = Enc(); opt = torch.optim.Adam(m.parameters(), 3e-3); T = X.shape[1]
    for _ in range(steps):
        u = torch.randperm(1000)[:64]; V = []
        s0 = torch.randint(0, T - L + 1, (64,))
        for k in range(4):
            if how == "slice": s = torch.randint(0, T - L + 1, (64,)) if not near else (s0 + torch.randint(-L//2, L//2, (64,))).clamp(0, T - L); idx = s[:, None] + torch.arange(L)
            else: idx = torch.rand(64, T).argsort(1)[:, :L].sort(1)[0]
            V.append(X[u].gather(1, idx))
        z = m(torch.cat(V)); D = (2 - 2*z @ z.T).clamp_min(1e-9).sqrt(); same = u.repeat(4)[:, None] == u.repeat(4)[None]; pos = D[same & ~torch.eye(256, dtype=torch.bool)]
        N = D.masked_fill(same, 9.); n = N.topk(5, largest=False).values if neg == "hard" else N[torch.arange(256)[:, None], torch.randint(0, 256, (256, 5))]
        l = .5*pos.pow(2).mean() + .5*F.relu(rho - n).pow(2).mean() if neg != "none" else .5*pos.pow(2).mean(); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad(): full, last = m(X), m(X[:, -L:])
    f = lambda Z, y: LogisticRegression(max_iter=500).fit(Z[:1000], y[:1000]).score(Z[1000:], y[1000:])
    return torch.tensor([f(full, typ), f(full, stick), f(torch.cat([full, m(X[:, :60]).detach()], 1), shift), n.lt(rho).float().mean().item() if neg != "none" else 0.])
for name, o in {"默认": {}, "随机抽点": dict(how="pick"), "没有负例": dict(neg="none"), "间隔 1.0": dict(rho=1.)}.items(): print(name, [round(v, 3) for v in run(0, **o).tolist()])   # 类型、黏性、是否换口味、有效负例占比
```

3 个随机种子平均的准确率（类型是 8 选 1，后两项是 2 选 1）：

| 设置 | 类型 | 黏性 | 换口味 |
| --- | --- | --- | --- |
| **连续切片、难负例、 $\rho=0.5$** | 0.930 | 0.597 | 0.659 |
| 随机抽点，不连续 | **0.966** | 0.534 | 0.680 |
| 随机负例 | 0.911 | 0.508 | 0.622 |
| 没有负例 | 0.124 | 0.477 | 0.492 |
| $\rho=0.2$ | 0.686 | 0.490 | 0.554 |
| $\rho=1.0$ | 0.981 | 0.779 | 0.708 |
| 片段长 10 | 0.589 | 0.558 | 0.531 |
| 片段长 60 | 0.987 | 0.573 | 0.682 |
| 只取相邻片段 | 0.955 | 0.577 | 0.716 |
| 不训练 | 0.361 | 0.624 | 0.599 |

怎么读：

- **没有负例就坍缩**。类型准确率 0.124，正好等于 8 选 1 乱猜，比不训练还差得多。
- **连续切片留住了一些顺序信息**，黏性 0.597 高于随机抽点的 0.534，方向与论文一致。但类型这一项随机抽点更高，因为它覆盖整段历史，统计更准。论文在真实数据上是切片全面占优，这里的数据比真实流水简单。
- **黏性一项，默认设置不如不训练**（0.597 对 0.624）。这就是上面推导的后果：对区分用户没有多大帮助的信息会被丢掉。
- **这里 $\rho=1.0$ 最好**，与论文常用的 0.5 不同。间隔的合适取值取决于用户数、维度和相似程度，应当自己扫一遍。
- 只取相邻片段，换口味一项从 0.659 升到 0.716，支持“改进思路”一节的设想。这只是合成数据上的证据。

## 实验结论

冻结嵌入接 LightGBM（论文表 6）：

| 数据集 | 人工特征 | CoLES |
| --- | --- | --- |
| Age（准确率） | 0.631 | **0.638** |
| Churn（AUROC） | 0.825 | **0.843** |
| Assessment | 0.602 | 0.601 |
| Retail | **0.547** | 0.539 |
| Scoring（AUROC） | 0.779 | **0.792** |

- 与精心设计的人工特征各有胜负，不是全面碾压。
- 企业案例中，零售流失任务单用 CoLES 为 0.65，**不如**基线的 0.74；两者合用为 0.76。对比表示更适合作为补充。
- MLEM 在多数数据集上最好或并列，PhysioNet 除外；在 ABank 上需要 47 小时 A100 训练，成本明显更高。

### 论文的消融：哪一步真正重要

下面都是 CoLES 论文的结果，每次只换一个部件，嵌入接 LightGBM。

| 部件 | 选项 | Age | Churn | Assessment | Retail |
| --- | --- | --- | --- | --- | --- |
| 取片段 | 随机抽点 | 0.613 | 0.820 | 0.563 | 0.523 |
| | 不重叠的连续段 | 0.619 | 0.819 | 0.563 | 0.505 |
| | **随机切片** | **0.639** | **0.823** | **0.618** | **0.542** |
| 编码器 | LSTM | 0.621 | **0.823** | **0.620** | 0.535 |
| | **GRU** | **0.638** | 0.812 | 0.618 | **0.542** |
| | Transformer | 0.622 | 0.780 | 0.542 | 0.499 |
| 损失 | **对比损失** | **0.639** | **0.823** | **0.618** | **0.542** |
| | 二项偏差 | 0.621 | 0.769 | 0.589 | 0.535 |
| | 三元组 | 0.636 | 0.781 | 0.600 | 0.541 |
| 负例 | 随机 | 0.626 | 0.815 | 0.593 | 0.530 |
| | 按距离加权 | 0.629 | 0.821 | 0.603 | 0.536 |
| | **难负例** | **0.639** | **0.823** | **0.618** | **0.542** |

- **取片段的方式影响最大**，Assessment 上从 0.563 到 0.618。损失函数的影响次之。
- **Transformer 在这里不占优**。序列不长、用户只有几万时，GRU 的归纳偏置更合适。
- 与其他无监督任务比，“判断两段是否相邻”（NSP）在 Churn 上为 0.830，CoLES 为 0.843；Age 上 NSP 0.622，CoLES 0.638。领先都不大。

**微调之后**。标签充足时，从零训练的监督模型为 0.628 / 0.817 / 0.602 / 0.542，CoLES 预训练再微调为 0.644 / 0.827 / 0.615 / 0.552，四项都有小幅提高。

**论文各数据集的设置**，可以当作起点：

| | Age | Churn | Assessment | Retail |
| --- | --- | --- | --- | --- |
| 嵌入宽度 | 800 | 1024 | 100 | 800 |
| 学习率 | 0.001 | 0.004 | 0.002 | 0.002 |
| 每批用户数 | 64 | 128 | 256 | 256 |
| 片段最短 / 最长 | 25 / 200 | 15 / 150 | 100 / 500 | 30 / 180 |

### MLEM 的完整结果

线性探针（Pendulum 是均方误差，越低越好，其余越高越好）：

| 方法 | ABank | Age | PhysioNet | Pendulum | TaoBao |
| --- | --- | --- | --- | --- | --- |
| 对比式 | 0.678 | 0.623 | **0.819** | **0.37** | 0.680 |
| 生成式 | 0.753 | 0.610 | 0.759 | 0.74 | **0.689** |
| 两个损失直接相加 | 0.703 | 0.602 | 0.733 | 0.59 | 0.680 |
| **MLEM** | **0.757** | **0.627** | 0.762 | 0.41 | 0.683 |

- **直接相加常常比单独一个还差**，分两步、用对齐损失连接才有效。
- 微调后差距明显缩小：ABank 上从零训练 0.768，MLEM 0.790，生成式单独也有 0.788。若本来就要微调，MLEM 相对生成式的收益很小。
- 作者打乱事件顺序后重新评测，除 Pendulum 和 PhysioNet 外结果几乎不变。这说明不少公开事件序列任务**主要靠统计构成就能做**，在这些数据上比较序列模型说服力有限。

## 改进思路

把正样本从“同一用户的任意两段”改成“同一用户时间相邻的两段”，并把间隔很久的片段当作弱负样本，就能在保留身份的同时鼓励模型感知变化。这是调研地图提出的设想，尚无实验支持，应与原版做单因素对照。

## 注意

一项后续工作（[arXiv:2603.15713](https://arxiv.org/html/2603.15713v1)）用探针测 CoLES 表示：类别信息的 R² 约 0.82，时间动态只有约 0.33。预测流失或衰减时需要补上动态目标。

## 在谱系中的位置

属于 [自监督三大范式](../00-foundations/ssl-paradigms.md) 的对比分支；动态信息可由 [TAPES](tapes.md) 的变化类目标补充。

## 自测

1. 用户上个月突然不活跃了，CoLES 的训练目标会鼓励还是压制这个信号？
2. 为什么负样本优先选“目前离得最近的他人”？
3. 用 CoLES 嵌入预测流失，结果只比人工特征略好。先检查什么？

<details>
<summary>参考答案</summary>

1. 压制。变化前后的片段都来自同一用户，目标要求它们相近，于是模型倾向忽略这个变化。
2. 离得远的负样本损失已经为 0，不产生梯度。最近的他人才是当前表示分不清的，训练信号集中在这里。
3. 先用探针看嵌入里有没有近期变化的信息，再与随机编码器比较。若缺少动态信息，应补充预测未来的目标，或把近期统计量直接拼进下游模型。

</details>

## 参考资料

- CoLES：[arXiv:2002.08232](https://arxiv.org/pdf/2002.08232)
- MLEM：[arXiv:2401.15935](https://arxiv.org/html/2401.15935v4)
- 官方工具库：[pytorch-lifestream](https://github.com/pytorch-lifestream/pytorch-lifestream)
- 对 CoLES 表示的探针分析：[arXiv:2603.15713](https://arxiv.org/html/2603.15713v1)

---

上一篇：[OneRec 与 PinRec](generative-rec.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[用户模型的规模规律](scaling-laws.md)
