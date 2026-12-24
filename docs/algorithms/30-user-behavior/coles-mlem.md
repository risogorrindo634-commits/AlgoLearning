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

事件编码器把类别特征做嵌入、数值特征做批归一化，拼接成事件向量；序列编码器是 GRU，取最后状态并归一化到单位长度。论文试过 LSTM 和 Transformer，差别不大。

### 3. 损失

```math
L=\begin{cases}\tfrac12d^2 & \text{同一用户}\\ \tfrac12\max(0,\rho-d)^2 & \text{不同用户}\end{cases}
```

$\rho$ 是间隔（论文多用 0.5）。不同用户只要离得够远就不再推，避免把所有人无限推散。负样本用难例挖掘最好：优先选目前离得最近的不同用户。

**为什么只差一个间隔就能防止坍缩**。只有拉近项时，把所有人映射到同一点就能得到零损失。推远项在 $d<\rho$ 时的梯度大小为 $\rho-d$，越近推得越重； $d\ge\rho$ 后梯度为零。于是平衡状态是：同一用户缩成小团，团与团之间至少隔开约 $\rho$。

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
