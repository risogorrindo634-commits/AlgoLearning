# 时序分类的预训练模型：MOMENT、MantisV2 与 TS2TabPFN

> **一句话**：先让模型在大量无标签序列上学会“看懂形状”，面对新任务时冻结它，只用少量标签训练一个简单分类头，甚至完全不训练。

- 家族：时间序列
- 时间：MOMENT 2024；Mantis 2025；MantisV2 与 TS2TabPFN 2026
- 原文：[MOMENT](https://arxiv.org/abs/2402.03885) · [MantisV2](https://arxiv.org/abs/2602.17868) · [TS2TabPFN](https://arxiv.org/abs/2608.04174)

[MiniRocket](minirocket.md) 用固定卷积提取特征，完全不看别的数据。这一篇讲另一条路：从别的数据里学会怎样提取特征。

| 模型 | 预训练的题目 | 预训练数据 | 新任务上怎么用 |
| --- | --- | --- | --- |
| MOMENT | 遮住 30% 的块，还原数值 | 约 1300 万条真实序列 | 冻结编码器，接 SVM |
| MantisV2 | 认出同一条序列的两个裁剪 | 200 万条**合成**序列 | 冻结编码器，接简单分类器 |
| TS2TabPFN | 序列部分不预训练，分类部分用 TabPFN | 合成表格（TabPFN 自带） | 卷积特征当作一行表格，前向一次 |

## 要解决什么问题

分类任务的标签通常很少。几十条样本不够从头训练一个深度模型，而时间序列又不像图像那样有公认的大型预训练集。于是有三个问题要回答：

1. 用什么题目预训练，学到的表示才对**分类**有用？
2. 没有足够的真实数据怎么办？
3. 分类头也需要训练和调参，能不能省掉？

## 第一条路：MOMENT，遮住再还原

输入固定为 512 步，每 8 步切成一块，共 64 块。先做[可逆归一化](../60-optimization-transfer/revin-san.md)，随机遮住 30% 的块，换成可学习的 `[MASK]` 向量，再用 T5 式的编码器还原：

```math
\mathcal L=\frac{1}{|M|}\sum_{i\in M}\lVert\hat x_i-x_i\rVert^2
```

多变量序列按通道拆开，各自独立编码。

[▶ 动图：遮住几块，靠上下文还原](../../demos/tsfm-mask.html)

1. 默认遮住 4 块。周期在其余部分清晰可见，误差约 0.1，其中噪声占 0.04，谁也还原不了。
2. 把噪声调大，误差的下限随之上升。模型把力气花在了猜噪声上，而分类并不需要它。
3. 把遮住比例调到 0.8，剩下的部分看不清规律，误差升到 0.21。

第 2 点是重建类方法的共同弱点：**还原得好，不等于分得开**。

## 第二条路：Mantis，认出自己

Mantis 改用对比学习。对每条序列做两次随机裁剪（去掉 0 到 20%，再拉伸回原长），两个版本的向量应该互相认出：

```math
\mathcal L=-\log\frac{\exp(\mathrm{sim}(a_i,b_i)/\tau)}{\sum_j\exp(\mathrm{sim}(a_i,b_j)/\tau)},\qquad\tau=0.1
```

分母里的其他序列都是反例。模型不需要还原数值，只需要抓住“换个裁剪仍然不变、又能与别人区分”的东西，也就是形状。

[▶ 动图：把同一条序列的两个裁剪拉到一起](../../demos/tsfm-contrast.html)

1. 播放。起初向量挤在一起，右边的概率分散；训练后对角线变亮，8 条都能认对，向量也均匀摊开。
2. 把“裁剪造成的偏差”调到 1.5。同一条的两个版本起点离得很远，拉近需要更多步。
3. 把温度调到 1，对角线始终不够亮。温度低时，模型才会用力推开最相似的反例。

### MantisV2 做了三处改动

1. **只用合成数据预训练**。合成数据由随机的因果图生成（方法名为 CauKer）。同为 10 万条时，合成数据在 UCR 上的准确率是 78.81%，真实数据是 78.29%；189 万条真实数据是 79.21%。合成数据还有一个好处：不会与评测集重叠。
2. **结构微调**：更长的卷积核（41），加入旋转位置编码、SwiGLU 等。类别向量与其余 Token 的平均拼接后使用，准确率再提高 0.8%。
3. **用中间层而不是最后一层**。最后几层越来越专注于预训练题目，中间层更通用。MOMENT 大约第 10 层之后就不再提升，只取前 10 层还能把参数从 3.41 亿降到 1.61 亿。

第 3 点只在**冻结**编码器时成立。如果打算微调，论文建议更新全部层。

## 第三条路：TS2TabPFN，把训练集当作参考资料

这条路把问题拆成两半，各用现成的最强工具：

1. 用 [MultiRocket](minirocket.md) 一类的固定卷积把每条序列变成一行特征。
2. 把训练集和测试集拼成一张表，交给 [TabPFN](../20-tabular/tabpfn.md) 2.5，一次前向得到答案。

[▶ 动图：把训练集当成参考资料来读](../../demos/tsfm-context.html)

1. 播放。新样本与每个带标签的点比较相似度，连线越粗，发言权越大。全程没有更新任何参数。
2. 把每类标签从 8 条减到 1 条，准确率降到 70%。参考资料太少，偶然性变大。
3. 把“注意力宽度”调到 0.1，只听最近的邻居，准确率从 89% 降到 78%。这里调宽没有坏处，换一份数据就未必了。TabPFN 的价值就在于，“怎样算相似”已在大量合成表格上学好，不用手调。

## 图解

```mermaid
flowchart LR
    subgraph P["预训练，只做一次"]
        A["大量无标签序列<br/>真实或合成"] --> B["遮挡还原<br/>MOMENT"]
        A --> C["裁剪对比<br/>Mantis"]
    end
    X["少量有标签序列"] --> E["冻结的编码器<br/>取中间层"]
    B -.->|"权重"| E
    C -.->|"权重"| E
    E --> H["岭回归、SVM<br/>或随机森林"] --> Y["类别"]
    X --> R["固定卷积特征"] --> T["TabPFN<br/>上下文学习"] --> Y
```

## 手算例子：温度的作用

某条序列与自己的另一裁剪相似度 0.9，与两条别的序列是 0.2 和 0.1。

- $\tau=0.1$：分数为 $e^9,e^2,e^1$，认对的概率 $8103/(8103+7.4+2.7)=0.999$，损失 0.001。
- $\tau=1$：分数为 $e^{0.9},e^{0.2},e^{0.1}$，概率 $2.46/(2.46+1.22+1.11)=0.514$，损失 0.665。

同样的相似度，高温下损失仍然很大，梯度会继续平均地推开所有反例；低温下已经满意，只在有很像的反例时才用力。

## 从零实现

用 2 万条合成序列预训练一个 7 万参数的小编码器，下游是与预训练无关的三分类：短促抖动、缓慢隆起、二者都没有。

```python
import itertools, sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import RidgeClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
L, P, d = 96, 8, 64

def synth(n, seed):                                                      # 无标签预训练数据：随机周期、趋势、脉冲、局部振荡、随机游走的混合，不含下游任务的样本
    r = np.random.default_rng(seed); t = np.arange(L); X = r.normal(size=(n, L)) * r.uniform(.05, 1, (n, 1))
    for x in X:
        for _ in range(r.integers(1, 4)):
            a, c, w = r.normal() * 2, r.uniform(0, L), r.uniform(2, 30); k = r.integers(5)
            x += [a * np.sin(2 * np.pi * t / r.uniform(3, 60) + r.uniform(0, 6)), a * (t - c) / L, a * np.exp(-((t - c) / w) ** 2), a * np.sin(2 * np.pi * t / r.uniform(2, 12)) * (abs(t - c) < w), a * r.normal(size=L).cumsum() / 8][k]
    return torch.tensor(X, dtype=torch.float32)

norm = lambda x: (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-5)
class Encoder(nn.Module):
    def __init__(self): super().__init__(); self.e = nn.Linear(P, d); self.p = nn.Parameter(torch.randn(L // P, d) * .02); self.mask = nn.Parameter(torch.zeros(d)); self.net = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, 0., batch_first=True, norm_first=True), 2, enable_nested_tensor=False); self.out = nn.Linear(d, P); self.proj = nn.Linear(d, d)
    def forward(self, x, m=None): z = self.e(norm(x).reshape(len(x), -1, P)); z = z if m is None else torch.where(m[..., None], self.mask, z); return self.net(z + self.p)

def crop(x):                                                            # 随机裁掉 0–20%，再拉伸回原长（Mantis 的增强）
    n = len(x); keep = 1 - .2 * torch.rand(n, 1); s = torch.rand(n, 1) * (1 - keep); q = (s + keep * torch.linspace(0, 1, L)) * (L - 1); i = q.floor().long().clamp(max=L - 2); f = q - i; return x.gather(1, i) * (1 - f) + x.gather(1, i + 1) * f

def pretrain(kind, X, steps=1200):
    torch.manual_seed(0); m = Encoder(); opt = torch.optim.AdamW(m.parameters(), 1e-3)
    for s in range(steps if kind != "random" else 0):
        x = X[torch.randint(0, len(X), (128,))]
        if kind == "mask": M = torch.rand(len(x), L // P) < .3; l = ((m.out(m(x, M)) - norm(x).reshape(len(x), -1, P))[M] ** 2).mean()                                       # MOMENT：遮 30% 的块，还原数值
        else: a, b = (F.normalize(m.proj(m(crop(x)).mean(1)), dim=1) for _ in range(2)); l = F.cross_entropy(a @ b.T / .1, torch.arange(len(x)))                            # Mantis：认出同一条序列的两个裁剪
        opt.zero_grad(); l.backward(); opt.step(); opt.param_groups[0]["lr"] = 1e-3 * (1 - s / steps)
    return m.eval()

def embed(m, X):
    with torch.no_grad(): return m(torch.tensor(X, dtype=torch.float32)).mean(1).numpy()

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


def data(n, seed):                                                      # 下游任务：短促抖动、缓慢隆起、二者都没有；位置随机
    r = np.random.default_rng(seed); y = r.integers(0, 3, n); t = np.arange(L); X = r.normal(size=(n, L)) * .6; w = L // 8
    for i in range(n):
        c = r.uniform(w, L - w); X[i] += [1.6 * np.cos(np.pi * (t - round(c))) * (abs(t - c) <= w), 1.6 * np.exp(-((t - c) / (w / 1.5)) ** 2), 0 * t][y[i]]
    return X + r.normal(size=(n, 1)) * 2, y

if __name__ == "__main__":
    pre = synth(20000, 0); Xt, yt = data(2000, 1); enc = {n: pretrain(k, pre) for n, k in {"随机编码器": "random", "遮挡重建": "mask", "裁剪对比": "contrast"}.items()}; print("编码器参数", sum(p.numel() for p in enc["遮挡重建"].parameters()))
    ridge = lambda: make_pipeline(StandardScaler(), RidgeClassifierCV(np.logspace(-3, 5, 12))); rf = lambda: RandomForestClassifier(300, random_state=0)
    for n in (30, 100, 400):
        res = {}
        for seed in range(3):
            X, y = data(n, 10 + seed); mr = MiniRocket(2000).fit(X); E = {"原始数值": (X, Xt), **{k: (embed(m, X), embed(m, Xt)) for k, m in enc.items()}, "MiniRocket": (mr.transform(X), mr.transform(Xt))}
            E["对比 + MiniRocket"] = tuple(np.hstack([a, b]) for a, b in zip(E["裁剪对比"], E["MiniRocket"]))
            for k, (a, b) in E.items(): res.setdefault(k, []).append([f().fit(a, y).score(b, yt) for f in (ridge, rf)])
        print(f"每次 {n} 条标签  " + "  ".join(f"{k} {np.mean(v, 0)[0]:.3f}/{np.mean(v, 0)[1]:.3f}" for k, v in res.items()) + "   (线性头/随机森林头)", flush=True)
```

单线程 CPU 上约 4 分钟。测试准确率，斜线前后分别是线性头和随机森林头，三次抽样平均：

| 特征 | 30 条标签 | 100 条 | 400 条 |
| --- | --- | --- | --- |
| 原始数值 | 0.366 / 0.372 | 0.418 / 0.421 | 0.505 / 0.627 |
| 随机编码器 | 0.826 / 0.655 | 0.954 / 0.805 | 0.975 / 0.884 |
| 遮挡重建 | 0.838 / 0.730 | 0.950 / 0.905 | 0.971 / 0.928 |
| 裁剪对比 | **0.971 / 0.973** | 0.982 / 0.986 | 0.992 / 0.989 |
| MiniRocket | 0.939 / 0.924 | 0.972 / 0.982 | 0.988 / 0.997 |
| 对比 + MiniRocket | 0.962 / 0.971 | **0.985 / 0.995** | **0.994 / 0.998** |

- **题目选对，比预训练本身更重要**。遮挡重建配线性头，与随机编码器几乎没有差别；裁剪对比只用 30 条标签就达到 0.97。
- **随机编码器是很强的对照**。没有这一行，很容易误以为重建预训练起了大作用。
- **标签越多，预训练的优势越小**。400 条时，MiniRocket 已经追平。

这里的下游任务只看形状、不看位置，恰好合乎裁剪对比的假设。若类别取决于“事件发生在开头还是结尾”，裁剪会把线索抹掉。

## 实验结论

- **MOMENT**：在 91 个 UCR 数据集上，冻结编码器加 SVM，平均准确率 0.794。专门在每个数据集上训练的 TS2Vec 是 0.851，ResNet 是 0.825。
- **MantisV2**：在 UCR 和 UEA 上优于其他预训练模型。在人体动作识别类数据上，平均准确率 0.756，MOMENT 0.679，Chronos-2 0.685。用于**预测**的大模型，拿来做分类并不占优。
- **TS2TabPFN**：134 个数据集上平均准确率 0.8627，最强但很慢的 HIVE-COTE 2 为 0.8674，差异不显著（p = 0.669）；胜过 Rocket（0.8439）。端到端快 2.3 到 98 倍。

三篇的数据集范围和协议各不相同，不能跨篇比较准确率。

## 用在流失预测时

1. **先跑不需要预训练的版本**：MiniRocket 特征加统计特征，交给提升树或 TabPFN。这就是 TS2TabPFN 的思路，半天就能得到基线。
2. **面板只有 12 步时，不宜直接套用**。MOMENT 和 Mantis 把输入拉伸到 512 步，12 个点被插值成一条光滑曲线，“看懂形状”的能力用不上。
3. **标签真的少吗**？流失标签随时间自动产生，常有几十万条。预训练的优势主要在标签稀缺的新业务、新市场。

## 注意

1. 归一化会抹掉绝对水平，MOMENT 作者也承认它分不清只差一个上下平移的序列。水平重要时要另外拼上均值。
2. 多变量序列按通道独立编码，通道之间的关系只能靠分类头学。
3. TabPFN 的显存随样本数平方增长。TS2TabPFN 论文因此排除了 24 个较大的数据集。
4. 检查预训练语料是否包含你的评测集。初代 Mantis 的语料就与 UCR 有部分重叠。

## 在谱系中的位置

[MiniRocket 与 Hydra](minirocket.md) 的后续，把“固定特征”换成“预训练特征”。遮挡重建与 [TimeMAE](../40-self-supervised/timemae.md) 同源，三种预训练题目的异同见[自监督三大范式](../00-foundations/ssl-paradigms.md)。TS2TabPFN 把时间序列与 [TabPFN](../20-tabular/tabpfn.md) 接到了一起。用于预测的预训练模型见 [Chronos](chronos.md) 和 [TimesFM](timesfm.md)。

## 自测

1. 为什么裁剪对比学到的表示更适合分类？
2. 为什么冻结使用时，中间层可能比最后一层好？
3. 什么样的分类任务会让裁剪增强适得其反？

<details>
<summary>参考答案</summary>

1. 它只要求保留“裁剪前后不变、又能区分不同序列”的信息，自然忽略噪声。重建则要为每个数值负责，包括与类别无关的部分。
2. 最后几层直接服务于预训练的输出，学到的是题目专用的细节。中间层保留的信息更一般。
3. 类别取决于时间位置、绝对时长或首尾状态的任务，例如“最近一周是否停用”。裁剪恰好把这些信息当作可以丢弃的变化。

</details>

## 参考资料

- MOMENT：[arXiv:2402.03885](https://arxiv.org/html/2402.03885v3)
- 初代 Mantis：[arXiv:2502.15637](https://arxiv.org/abs/2502.15637)
- MantisV2：[arXiv:2602.17868](https://arxiv.org/html/2602.17868v1)，测试时集成等后半部分没有读到
- TS2TabPFN：[arXiv:2608.04174](https://arxiv.org/pdf/2608.04174)

---

上一篇：[MiniRocket 与 Hydra](minirocket.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[DLinear](dlinear.md)
