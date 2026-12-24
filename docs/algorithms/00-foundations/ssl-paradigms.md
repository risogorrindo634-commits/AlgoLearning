# 自监督三大范式：对比、重建、潜空间预测

> **一句话**：没有标签时，用数据自己出题。三种范式的区别在于“题目的答案是什么”。

- 家族：基础构件
- 时间：2018 – 2023
- 原文：[SimCLR arXiv:2002.05709](https://arxiv.org/abs/2002.05709) · [MAE arXiv:2111.06377](https://arxiv.org/abs/2111.06377) · [I-JEPA arXiv:2301.08243](https://arxiv.org/abs/2301.08243)

## 要解决什么问题

标签少而贵，原始数据多而便宜。自监督先用原始数据训练编码器，再用少量标签微调或接一个线性分类器。

关键问题不是“有没有用”，而是这道题**逼着模型学会了什么，又允许它忽略什么**。题目允许忽略的信息，表示里通常就没有。选题就是在选择保留哪些信息。

## 图解

```mermaid
flowchart TB
    D["无标签数据"] --> C1["对比学习"]
    D --> R1["掩码重建"]
    D --> J1["潜空间预测 JEPA"]
    C1 --> C2["同源的两个视图拉近<br/>不同源的推远"]
    C2 --> C3["擅长：稳定身份<br/>风险：丢掉变化信息"]
    R1 --> R2["遮住一部分<br/>还原原始数值"]
    R2 --> R3["擅长：保留细节<br/>风险：学噪声、走捷径"]
    J1 --> J2["遮住一部分<br/>预测它的潜表示"]
    J2 --> J3["擅长：抽象状态<br/>风险：表示坍塌"]
```

## 范式一：对比学习

### InfoNCE 损失

一批 $N$ 个样本，各产生两个视图。对样本 $i$，正样本是自己的另一个视图，其余都是负样本：

```math
L_i=-\log\frac{\exp(z_i\cdot z_i^+/\tau)}{\sum_{j=1}^N\exp(z_i\cdot z_j^+/\tau)}
```

这是一道 $N$ 选 1 的分类题：从一批候选里认出哪一个与自己同源。

### 它到底在优化什么

把对数拆开，得到两股力量：

```math
L_i=\underbrace{-\,z_i\cdot z_i^+/\tau}_{\text{对齐：同源靠近}}+\underbrace{\log\sum_j\exp(z_i\cdot z_j^+/\tau)}_{\text{均匀：整体散开}}
```

Wang 与 Isola 证明，负样本趋于无穷时，这两项分别衡量正样本的距离，以及表示在球面上的均匀程度。只有第一项，所有点会缩到一处；第二项阻止了这件事。

另一个角度来自信息论： $I(z;z^+)\ge\log N-L$。损失最低为 0，所以它最多只能证明 $\log N$ 的互信息。这解释了为什么对比学习喜欢大批量。

### 温度的作用

对负样本相似度 $s_j$ 的梯度正比于 $\exp(s_j/\tau)$。 $\tau$ 小，几乎所有推力都给了最相似的负样本； $\tau$ 大，推力平均分配。太小会放大假负样本的危害，常用范围是 0.05 到 0.5。

[▶ 动图：对比学习与坍塌](../../demos/ssl-contrastive.html)

操作建议：

1. 默认设置播放一遍，8 对点先合拢，再均匀铺满圆周。
2. 取消“使用负样本”。损失降到 0，但点停在原来的一侧，没有散开。**损失更低，表示更差。**
3. 把温度从 0.1 调到 1，观察最终的损失和铺开的速度。

### 决定成败的是“什么算正样本”

| 正样本的定义 | 模型学会忽略 | 适合 | 不适合 |
| --- | --- | --- | --- |
| 同一用户的任意两段时间 | 时间变化 | 识别用户类型 | **流失预警** |
| 同一用户的相邻两段 | 短期波动 | 近期状态 | 长期身份 |
| 同一段的两种随机遮挡 | 局部缺失 | 通用 | – |

[CoLES](../30-user-behavior/coles-mlem.md) 使用第一种，所以擅长人口属性，不擅长捕捉用户正在变化。另一个常见问题是假负样本：两个行为几乎相同的用户会被强行推开。

## 范式二：掩码重建

遮住一部分输入，让模型还原原始数值：

```math
L=\frac{1}{|M|}\sum_{i\in M}\lVert\hat x_i-x_i\rVert^2
```

### 题目难度决定学到什么

如果被遮的点用左右邻居插值就能答对，模型就没有必要理解规律。

[▶ 动图：掩码方式与题目难度](../../demos/ssl-masking.html)

动图用直线插值来答题。遮 40% 时，随机单点的插值误差只有 0.15，成块遮挡为 1.59（1 表示和猜均值一样差）。所以时间序列通常按块遮挡。

### MAE 的两个设计

- **高遮蔽率**。图像冗余大，遮 75% 最好。论文里遮蔽率从 10% 提高到 75%，线性探针准确率从 54.6% 升到 73.5%。
- **非对称编解码**。编码器只处理可见部分，占位符只进入轻量的解码器。把占位符放进编码器，线性探针从 73.5% 跌到 59.6%，因为真实数据里从来没有占位符。编码器只处理四分之一的 Token，训练也快了几倍。

### 它的弱点

损失按数值误差计算，数值大、方差大的部分主导训练，哪怕那只是噪声。模型会花大量容量去猜不可预测的细节。用户数据里大量的零也会让模型靠“全部预测为零”得到低损失。

## 范式三：潜空间预测（JEPA）

不预测原始数值，而预测被遮部分的**表示**：

```math
L=\big\lVert g(f_\theta(x_{\text{可见}}),\,\text{位置})-\mathrm{sg}\big(f_{\bar\theta}(x)_{\text{被遮}}\big)\big\rVert^2
```

$f_\theta$ 是编码器， $g$ 是预测器， $f_{\bar\theta}$ 是目标编码器，参数由 $f_\theta$ 的滑动平均得到， $\mathrm{sg}$ 表示停止梯度。目标编码器可以丢掉不可预测的噪声，于是模型不必在噪声上浪费容量。

I-JEPA 中两个关键的消融：

- 目标要在编码**之后**取。若在目标编码器的输入处就遮住，准确率从 67.3% 跌到 56.1%，因为目标失去了整体语境。
- 同样的模型改为预测像素，1% 标签下的准确率从 66.9% 降到 40.7%。

### 坍塌：为什么会发生

答案也由网络产生，于是存在平凡解：对任何输入都输出同一个常数，损失恰好为 0。重建没有这个问题，因为答案是固定的原始数据。

| 类型 | 表现 | 怎么发现 |
| --- | --- | --- |
| 完全坍塌 | 所有样本输出相同 | 表示的标准差接近 0 |
| 维度坍塌 | 只用了少数几个方向 | 有效秩远小于维度 |

有效秩的算法：对中心化的表示做奇异值分解， $p_i=\sigma_i/\sum\sigma$，再取 $\exp(-\sum p_i\ln p_i)$。它不受整体缩放影响，所以**标准差和有效秩要一起看**。

| 防坍塌手段 | 代表 | 原理 | 代价 |
| --- | --- | --- | --- |
| 负样本 | SimCLR | 互相排斥 | 大批量，假负样本 |
| 停止梯度加滑动平均 | BYOL、I-JEPA | 坍塌仍是解，但训练动态通常走不到那里 | 缺少保证，损失不能用来判断好坏 |
| 协方差约束 | VICReg | 每维方差不低于 1，维度间不相关 | 多几个系数 |
| 码本加熵约束 | [MTS-JEPA](../40-self-supervised/mts-jepa.md) | 强制使用不同的码 | 多几个系数 |
| 约束整体分布 | [LeJEPA](../40-self-supervised/lejepa.md) | 逼近各向同性高斯 | 批量要足够 |

[▶ 动图：JEPA 与坍塌](../../demos/ssl-jepa.html)

1. 第一种方式里，两边的编码器都接受梯度。预测误差从 0.666 一路降到 0.001，看起来非常成功，可是三类用户缩成了一点。**只看损失曲线发现不了坍塌**，必须同时监控表示的标准差。
2. 停止梯度加滑动平均：误差停在约 0.10，标准差保持在 1 左右，三类用户分得开。
3. 方差约束：效果相近，但防坍塌来自损失本身，不依赖训练动态。
4. 学习率调大，第一种方式坍塌得更快。

## 手算例子：温度与难度

批内 3 个样本， $z_1$ 与三个候选的相似度为 $[0.9,0.1,0.0]$，正样本是第一个。

- $\tau=1$：概率 $\approx[0.539,0.242,0.219]$，损失 0.618。
- $\tau=0.1$：概率 $\approx[0.9995,\dots]$，损失约 0.0005，这道题已经“满分”，梯度几乎为零。

如果第二个候选的相似度是 0.85， $\tau=0.1$ 时损失变为 $\ln(1+e^{-0.5})\approx0.474$。温度低时，学习信号几乎全部来自这种难分的负样本。

## 从零实现：同一编码器，三种题目

构造一批用户，每人有固定的作息周期（**身份**，4 类），还有近期是否下滑（**状态**，2 类）。三种方法使用相同的编码器和训练步数，之后冻结编码器，用 300 个带标签样本训练线性分类器。

```python
import copy, torch, torch.nn as nn, torch.nn.functional as F
T, D = 64, 32

def users(b):
    """每个用户有固定的作息周期（身份）和近期状态（最后 1/4 是否下滑）。"""
    per = torch.randint(0, 4, (b,)); down = torch.rand(b) < .5; t = torch.arange(T); w = torch.tensor([5., 7., 10., 14.])[per]
    x = torch.sin(6.283*(t/w[:, None] + torch.rand(b, 1))) + .5*torch.randn(b, T); x[:, -16:] -= .5*down[:, None]
    return x, per, down.long()

class Enc(nn.Module):
    """每 4 步一个 Token；可以只编码一部分 Token。"""
    def __init__(self):
        super().__init__(); self.e, self.p = nn.Linear(4, D), nn.Parameter(torch.randn(T//4, D)*.02)
        self.t = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 4, 2*D, 0., batch_first=True, norm_first=True), 2, enable_nested_tensor=False); self.n = nn.LayerNorm(D)
    def forward(self, x, keep=None):
        z = self.e(x.view(len(x), -1, 4)) + self.p; z = z if keep is None else z.gather(1, keep[..., None].expand(-1, -1, D)); return self.n(self.t(z))

def pick(z, i): return z.gather(1, i[..., None].expand(-1, -1, z.shape[-1]))
def split(b, m): p = torch.rand(b, T//4).argsort(1); return p[:, m:], p[:, :m]          # 可见位置，被遮位置
def crop(x):                                                                            # 对比学习的视图：随机遮掉一半 Token
    return split(len(x), 8)[0]

def pretrain(kind, steps=700):
    torch.manual_seed(0); enc = Enc(); head = nn.Sequential(nn.Linear(D, 2*D), nn.GELU(), nn.Linear(2*D, 4 if kind == "重建" else D)); q = nn.Parameter(torch.randn(T//4, D)*.02); dec = nn.TransformerEncoderLayer(D, 4, 2*D, 0., batch_first=True, norm_first=True)
    tgt = copy.deepcopy(enc); opt = torch.optim.AdamW([*enc.parameters(), *head.parameters(), q, *dec.parameters()], 1e-3)
    for _ in range(steps if kind != "随机" else 0):
        x, _, _ = users(128); vis, hid = split(128, 10)
        if kind == "对比":
            a, b = (F.normalize(head(enc(x, crop(x)).mean(1)), dim=1) for _ in range(2)); l = F.cross_entropy(a @ b.T/.2, torch.arange(128))
        else:
            h = enc(x, vis); o = head(dec(torch.cat([h + q[vis], q[hid]], 1))[:, vis.shape[1]:])
            with torch.no_grad(): y = pick(x.view(128, -1, 4), hid) if kind == "重建" else pick(tgt(x), hid)
            l = F.mse_loss(o, y)
        opt.zero_grad(); l.backward(); opt.step()
        with torch.no_grad():
            for u, v in zip(tgt.parameters(), enc.parameters()): u.lerp_(v, .01)
    return enc

def probe(enc, which, n=300):
    torch.manual_seed(7); tr, te = users(n), users(3000)
    with torch.no_grad(): h, ht = enc(tr[0]).mean(1), enc(te[0]).mean(1)
    mu, sd = h.mean(0), h.std(0) + 1e-6; h, ht = (h-mu)/sd, (ht-mu)/sd; y, yt = tr[which], te[which]; l = nn.Linear(D, 4 if which == 1 else 2); o = torch.optim.Adam(l.parameters(), .03, weight_decay=1e-2)
    for _ in range(300): s = F.cross_entropy(l(h), y); o.zero_grad(); s.backward(); o.step()
    return (l(ht).argmax(1) == yt).float().mean().item()
if __name__ == "__main__":
    for kind in ("随机", "对比", "重建", "JEPA"):
        e = pretrain(kind)
        with torch.no_grad(): sd = e(users(500)[0]).mean(1).std(0).mean().item()
        print(f"{kind:5s} 身份（4 类周期） {probe(e, 1):.3f}   近期下滑 {probe(e, 2):.3f}   表示标准差 {sd:.3f}")
```

| 预训练方式 | 身份（随机水平 0.25） | 近期下滑（随机水平 0.5） |
| --- | --- | --- |
| 随机编码器 | 0.744 | 0.789 |
| 对比 | 0.838 | 0.787 |
| 重建 | **0.909** | 0.803 |
| JEPA | 0.855 | 0.805 |

怎样读这张表：

- **随机编码器的分数已经很高**。没有这一行，就会把 0.8 误认为预训练的功劳。
- 三种方法都提高了身份识别，重建在这个任务上最好。周期本来就写在数值里，还原数值自然会学到它。
- “近期下滑”几乎没有提高。没有一种题目明确要求关注它。
- 这只是一个小型演示，单个随机种子，不同机器上的数值会有约 0.01 的浮动。换一种数据，排名完全可能改变。

## 什么时候值得做

[arXiv:2605.19462](https://arxiv.org/html/2605.19462) 在时间序列上做了同预算对照。下表是“自监督胜过不预训练”的比例：

| 任务 | 线性探针 | 微调 |
| --- | --- | --- |
| 异常检测 | 54%–94%（因指标而异） | 60%–69% |
| 分类 | 46% | 67% |
| 预测 | 18% | 9% |

预训练不保证有用。决定之前，按下面的顺序检查：

1. **无标签数据是否远多于有标签数据**。两者一样多时，直接监督训练通常更好。
2. **题目要求的信息是否就是下游需要的**。流失预测需要变化信息，不要用“同一用户任意两段”作正样本。
3. **设两个对照**：同结构从头监督训练；冻结的随机编码器加线性探针。
4. **多跑几个种子**，超过种子波动的提升才算数。
5. **先试 2 到 4 层的浅模型**。该论文里 2 层在预测任务上胜过 8 层。

## 三种范式怎么选

| 你的情况 | 首选 | 理由 |
| --- | --- | --- |
| 需要稳定的用户向量做检索、聚类 | 对比 | 表示直接可用余弦相似度比较 |
| 信号干净、数值本身重要 | 重建 | 实现最简单，不会坍塌 |
| 数据噪声大、想要抽象状态 | JEPA | 不必拟合噪声，但要监控坍塌 |
| 下游就是预测未来 | 预测未来的自回归目标 | 题目与下游一致，先于以上三种尝试 |

## 注意

1. **预训练也会泄漏**。预训练数据若包含测试期，表示里已经有未来的分布信息，切分必须先于预训练。
2. **损失下降不代表表示变好**。JEPA 尤其如此，必须定期跑探针。
3. **线性探针与微调的结论可能相反**。重建类方法的探针分数常偏低，微调后却很好。按最终用法来评测。

## 在谱系中的位置

对比分支见 [CoLES 与 MLEM](../30-user-behavior/coles-mlem.md)，重建分支见 [TimeMAE](../40-self-supervised/timemae.md) 与 [TimeDART](../40-self-supervised/timedart.md)。JEPA 分支见 [T-JEPA](../40-self-supervised/t-jepa.md)、[MTS-JEPA 与按间隔条件化的 T-JEPA](../40-self-supervised/mts-jepa.md)、[LeJEPA 与 SIGReg](../40-self-supervised/lejepa.md) 和 [LeWorldModel](../50-world-models/leworldmodel.md)。

## 自测

1. 为什么重建任务没有“输出常数就能满分”的问题，而 JEPA 有？
2. 某对比模型把批量从 64 加到 4096，准确率明显提高。给出一个解释。
3. 你要预测用户下个月是否流失，同事建议用“同一用户的任意两段互为正样本”预训练。你担心什么？

<details>
<summary>参考答案</summary>

1. 重建的答案是固定的原始数据，输出常数对不上。JEPA 的答案也由网络产生，网络可以把题目和答案一起变成常数。
2. 候选更多，题目更难，遇到难分负样本的机会也更多。从信息论看，可证明的互信息上限 $\log N$ 也随之提高。
3. 这个定义要求“活跃时的他”和“快流失时的他”表示相同，恰好抹掉了流失信号。应改用相邻片段，或改用预测未来的目标。

</details>

## 参考资料

- SimCLR：[arXiv:2002.05709](https://arxiv.org/abs/2002.05709)
- InfoNCE 的来源 CPC：[arXiv:1807.03748](https://arxiv.org/abs/1807.03748)
- 对齐与均匀性：[arXiv:2005.10242](https://arxiv.org/abs/2005.10242)
- MAE：[arXiv:2111.06377](https://arxiv.org/abs/2111.06377)
- I-JEPA：[arXiv:2301.08243](https://arxiv.org/abs/2301.08243)，代码 [facebookresearch/ijepa](https://github.com/facebookresearch/ijepa)
- BYOL：[arXiv:2006.07733](https://arxiv.org/abs/2006.07733)
- VICReg：[arXiv:2105.04906](https://arxiv.org/abs/2105.04906)
- 维度坍塌的分析：[arXiv:2110.09348](https://arxiv.org/abs/2110.09348)
- 时间序列上的同预算对照：[arXiv:2605.19462](https://arxiv.org/html/2605.19462)

---

上一篇：[BatchEnsemble](batchensemble.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[PatchTST](../10-time-series/patchtst.md)
