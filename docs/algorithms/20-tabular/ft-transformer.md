# FT-Transformer：把每一列变成一个 Token

> **一句话**：给每个特征一个自己的方向向量，把一行表格变成一句话，再用标准 Transformer 学特征之间的关系。

- 家族：表格学习
- 时间：2021，NeurIPS 2021
- 原文：[Revisiting Deep Learning Models for Tabular Data](https://arxiv.org/abs/2106.11959)

这篇论文有两个贡献：提出 FT-Transformer，以及做了一次认真调参的公平比较。后者确立了今天表格深度学习的基本共识：**深度模型与提升树没有绝对的赢家**。

## 要解决什么问题

MLP 的第一层把所有列加权混在一起。想表达“只有高级套餐用户的活跃天数才重要”，需要后面很多神经元拼凑。注意力可以直接让“活跃天数”这一列去看“套餐”这一列。

但 Transformer 要的是一串向量，表格给的是一行数字。第一个问题就是：一个标量怎样变成 Token？

## 推导

### 第一步：特征分词器

```math
T_j=b_j+x_jW_j\quad(\text{数值列}),\qquad T_j=b_j+W_j[c_j]\quad(\text{类别列})
```

每个数值列有自己的方向 $W_j\in\mathbb R^d$，数值大小决定沿这个方向走多远。类别列查表。 $b_j$ 是这一列的“底色”。

**偏置为什么必要？** 当 $x_j=0$（标准化之后正好是平均值）时， $x_jW_j=0$。没有偏置，这个 Token 变成零向量，模型连“这是哪一列”都不知道。论文去掉偏置后，California 房价误差从 0.459 升到 0.470。

[▶ 动图：每一列都有自己的方向和自己的底色](../../demos/ftt-token.html)

1. 默认活跃天数为 0（标准化后）。勾选偏置时，Token 仍有内容。
2. 取消“使用偏置”，第一行整行变成 0，这一列消失了。
3. 拖动消费金额，Token 沿固定方向伸缩；切换套餐类型，则跳到另一个向量。

### 第二步：[CLS] 与 Transformer

在最前面放一个可学习的 `[CLS]`，经过若干层标准块，最后只用它做预测：

```math
\hat y=\mathrm{Linear}(\mathrm{ReLU}(\mathrm{LayerNorm}(T_{[\mathrm{CLS}]})))
```

结构上有两处细节：采用前置归一化，并且**去掉第一层注意力前的归一化**，论文发现这样更容易优化。前馈网络使用 ReGLU。没有位置编码，因为列没有先后。

[▶ 动图：两层注意力：先让列互相看，再汇总给 CLS](../../demos/ftt-attn.html)

1. 播放。第一层列与列交换信息，活跃天数去看套餐类型；第二层 `[CLS]` 汇总。
2. 把活跃天数从 1 调到 6，`[CLS]` 对它的注意力从约 0.47 降到 0.27。重要性**随这一行的数值变化**。
3. 图中打分是手工设定的示意，不是训练结果。

### 第三步：从注意力读重要性

把各层、各头里 `[CLS]` 那一行平均，得到每列的重要性，只需一次前向：

```math
p=\frac1{n_{\text{层}}n_{\text{头}}}\sum_{l,h}p_{l,h}
```

论文以置换检验为准，它的秩相关是 0.81，计算更贵的积分梯度是 0.84。两者接近，但都只是相关性，不能当作因果。

## 图解

```mermaid
flowchart LR
    N["数值列<br/>数值 × 方向 + 偏置"] --> T["一串 Token"]
    C["类别列<br/>查表 + 偏置"] --> T
    K["[CLS]"] --> T
    T --> B1["第 1 块<br/>去掉第一个归一化"]
    B1 --> B2["第 2…L 块<br/>注意力 + ReGLU"]
    B2 --> O["只取 [CLS]<br/>输出预测"]
```

## 代价：列数的平方

[▶ 动图：FT-Transformer 的计算量随列数平方增长](../../demos/ftt-cost.html)

1. 从 10 列到 1000 列，默认配置的乘法次数从 MLP 的 19 倍升到 1968 倍。
2. 1000 列、一批 512 行时，仅保存注意力图就要 45.9 GB 显存。
3. 减小 Token 维度可以缩小投影和前馈的开销，但注意力图的大小只由列数和头数决定。

论文自己也指出，列很多时需要用近似注意力，或把 FT-Transformer 蒸馏成更小的模型。

## 手算例子

$d=2$，活跃天数 $W=[1,0],b=[0.1,0.5]$，消费 $W=[0,1],b=[0.3,0.2]$。

| 用户 | 活跃（标准化） | 消费（标准化） | Token 1 | Token 2 |
| --- | --- | --- | --- | --- |
| 甲 | 0 | 2 | $[0.1,0.5]$ | $[0.3,2.2]$ |
| 乙 | −1 | 0 | $[-0.9,0.5]$ | $[0.3,0.2]$ |

甲的活跃天数恰好为平均值，Token 仍是 $[0.1,0.5]$，能与别的列区分。去掉偏置则是 $[0,0]$。

## 从零实现

标签由“平滑规律”和“台阶规律”混合而成，比较三类模型各自擅长什么。10 列中只有前 4 列数值和第 1 个类别有用。

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingRegressor

class Tokenizer(nn.Module):                                             # 数值列：x_j·w_j + b_j；类别列：查表 + b_j；最前面放 [CLS]
    def __init__(self, num, cats, d, bias=True):
        super().__init__(); self.w = nn.Parameter(torch.empty(num, d).uniform_(-d**-.5, d**-.5)); self.b = nn.Parameter(torch.empty(num + len(cats), d).uniform_(-d**-.5, d**-.5)) if bias else None
        self.off = torch.tensor([0, *np.cumsum(cats)[:-1]]) if cats else None; self.E = nn.Embedding(sum(cats) or 1, d); self.cls = nn.Parameter(torch.randn(d) * d**-.5)
    def forward(self, x, c):
        t = x[..., None] * self.w
        if self.off is not None: t = torch.cat([t, self.E(c + self.off)], 1)
        return torch.cat([self.cls.expand(len(x), 1, -1), t if self.b is None else t + self.b], 1)

class Block(nn.Module):
    def __init__(self, d, heads, first):
        super().__init__(); h = int(d * 4 / 3); self.n1 = nn.Identity() if first else nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)      # 第一层去掉注意力前的归一化
        self.att = nn.MultiheadAttention(d, heads, dropout=.1, batch_first=True); self.up, self.down = nn.Linear(d, 2 * h), nn.Linear(h, d)
    def forward(self, x):
        z = self.n1(x); a, self.map = self.att(z, z, z); x = x + a; u, v = self.up(self.n2(x)).chunk(2, -1); return x + self.down(u * F.relu(v))      # ReGLU

class FTT(nn.Module):
    def __init__(self, num, cats, d=32, layers=2, heads=4, bias=True):
        super().__init__(); self.tok = Tokenizer(num, cats, d, bias); self.blocks = nn.ModuleList(Block(d, heads, i == 0) for i in range(layers)); self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, 1))
    def forward(self, x, c):
        t = self.tok(x, c)
        for b in self.blocks: t = b(t)
        return self.head(t[:, 0])[:, 0]                                  # 只用 [CLS] 做预测
    def importance(self, x, c):
        with torch.no_grad(): self(x, c); return torch.stack([b.map[:, 0, 1:] for b in self.blocks]).mean((0, 1))

class MLP(nn.Module):
    def __init__(self, num, cats, h=128): super().__init__(); self.cats = cats; self.f = nn.Sequential(nn.Linear(num + sum(cats), h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))
    def forward(self, x, c): return self.f(torch.cat([x, *[F.one_hot(c[:, i], k).float() for i, k in enumerate(self.cats)]], 1))[:, 0]

CATS = [4, 6]
def data(n, seed, alpha=.5):                                            # alpha=0 平滑规律，alpha=1 台阶规律；8 列数值里只有前 4 列有用
    r = np.random.default_rng(seed); X = r.normal(size=(n, 8)); c = np.stack([r.integers(0, k, n) for k in CATS], 1)
    smooth = np.sin(1.5 * X[:, 0]) + X[:, 1] * X[:, 2] * .8 + .5 * X[:, 3] * (c[:, 0] - 1.5)
    step = 1.5 * (X[:, 0] > .3) * (X[:, 1] > -.2) - 1.2 * (X[:, 2] > .5) + (X[:, 3] > 0) * (c[:, 0] == 2) * 2
    f = (1 - alpha) * smooth / smooth.std() + alpha * step / step.std(); return X, c, f / f.std() + r.normal(size=n) * .3

def fit(m, tr, te, steps=900, lr=2e-3):
    X, c, y = [torch.tensor(v, dtype=torch.long if v.dtype.kind == "i" else torch.float32) for v in tr]; Xt, ct, yt = [torch.tensor(v, dtype=torch.long if v.dtype.kind == "i" else torch.float32) for v in te]
    opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-5)
    for s in range(steps): b = torch.randint(0, len(y), (256,)); l = F.mse_loss(m(X[b], c[b]), y[b]); opt.zero_grad(); l.backward(); opt.step(); opt.param_groups[0]["lr"] = lr * (1 - s / steps)
    m.eval()
    with torch.no_grad(): return F.mse_loss(m(Xt, ct), yt).item() ** .5, m

if __name__ == "__main__":
    for alpha in (0., .5, 1.):
        tr, te = data(5000, 0, alpha), data(4000, 1, alpha); out, nets = [], {}
        g = HistGradientBoostingRegressor(categorical_features=[8, 9], random_state=0).fit(np.c_[tr[0], tr[1]], tr[2]); out.append(("提升树", ((g.predict(np.c_[te[0], te[1]]) - te[2])**2).mean()**.5))
        for n, f in {"MLP": lambda: MLP(8, CATS), "FT-T": lambda: FTT(8, CATS), "FT-T 去偏置": lambda: FTT(8, CATS, bias=False)}.items(): torch.manual_seed(0); e, m = fit(f(), tr, te); out.append((n, e)); nets[n] = m
        print(f"台阶占比 {alpha:.1f} ", "  ".join(f"{n} {e:.3f}" for n, e in out), " 噪声下限 0.300")
        if alpha == .5: imp = nets["FT-T"].importance(torch.tensor(te[0], dtype=torch.float32), torch.tensor(te[1])); print("  [CLS] 注意力", [round(v, 3) for v in imp.tolist()])
```

单线程 CPU 上约 4 分钟。均方根误差（噪声下限 0.300，越低越好）：

| 台阶规律占比 | 提升树 | MLP | FT-Transformer | 去掉偏置 |
| --- | --- | --- | --- | --- |
| 0 | 0.444 | 0.344 | **0.337** | 0.336 |
| 0.5 | 0.373 | 0.428 | **0.354** | 0.369 |
| 1.0 | 0.318 | 0.466 | **0.315** | 0.320 |

- 平滑规律下，提升树明显吃亏；台阶规律下，MLP 明显吃亏。FT-Transformer 在两端都不差，这与论文“适用范围更广”的结论一致。
- 去掉偏置的影响不大，方向也不完全一致，只在后两行略差。
- `[CLS]` 对前 4 个有用数值列的注意力是 0.196、0.139、0.131、0.116，其余各列约 0.06。注意第 1 个类别列其实有用，得到的却只有 0.059。**注意力低不等于没用**：它的信息可能先被其他列取走，再由那些列带给 `[CLS]`。

这里的提升树没有调参，数据也是人造的。这张表说明各自的长处，不是排名。

## 实验结论

- 11 个数据集上，调参后的平均名次：FT-Transformer 1.8，ResNet 3.3，NODE 3.9，MLP 4.8。
- **ResNet 是很强的基线**。论文之前的许多“新结构”并没有胜过认真调参的 ResNet。
- 与提升树相比互有胜负。California 房价上，集成之后的 FT-Transformer 为 0.448，CatBoost 为 0.423。
- 训练时间是 ResNet 的 0.9 到 13.8 倍，列越多越慢。

## 用在用户行为预测时

- 先把 12 周的面板压成几百列统计量再用它，不要把“列 × 周”展开成几千个 Token。
- 列数超过两三百时，优先选 [TabM](tabm.md) 或 [RealMLP](realmlp.md)，它们的成本与列数成正比。
- 如果坚持用注意力，可以按业务把列分组，每组一个 Token，这与 [RankMixer](../30-user-behavior/rankmixer.md) 的切块思路相同。

## 注意

1. $x_jW_j$ 对数值是线性的，难以表达台阶。换成分段线性或周期编码通常有提升，见[数值特征嵌入](numerical-embeddings.md)。
2. 数值列必须先做分位数变换或标准化，否则长尾值会让 Token 的长度失控。
3. 比较时给两边相同的调参预算。这篇论文最重要的教训就是，许多“提升”来自基线没有调好。

## 在谱系中的位置

连接 [Transformer](../00-foundations/transformer.md) 与表格学习的节点。分词器发展为[数值特征嵌入](numerical-embeddings.md)；[T-JEPA](../40-self-supervised/t-jepa.md) 在同样的“一列一个 Token”上做自监督；[FAT](../30-user-behavior/fat.md) 让注意力进一步区分“哪一列看哪一列”；[TabPFN](tabpfn.md) 在列之外再加上行之间的注意力。同一团队后来转向更便宜的 [TabM](tabm.md)。

## 自测

1. 两列的数值相同、含义不同，FT-Transformer 靠什么区分它们？
2. 为什么这里不用位置编码？
3. 某列的 `[CLS]` 注意力很低，可以删掉它吗？

<details>
<summary>参考答案</summary>

1. 每列有自己的 $W_j$ 和 $b_j$，相同的数值落在不同方向、不同起点。
2. 列没有自然顺序，身份已由各自的 $W_j,b_j$ 给出。
3. 不能直接删。它的信息可能在前几层被其他列读走。应当做置换检验，或去掉后重新训练比较。

</details>

## 参考资料

- 论文：[arXiv:2106.11959](https://arxiv.org/pdf/2106.11959)
- 官方代码：[yandex-research/rtdl-revisiting-models](https://github.com/yandex-research/rtdl-revisiting-models)

---

[返回目录](../../../README.md) ｜ 下一篇：[时间漂移下的表格学习](temporal-shift.md)
