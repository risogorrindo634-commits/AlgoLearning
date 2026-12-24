# PatchTST：把时间序列切成“词”

> **一句话**：把相邻的若干时间点打包成一个 Token，并让每个变量各走各的。

- 家族：时间序列
- 时间：ICLR 2023
- 原文：[arXiv:2211.14730](https://arxiv.org/abs/2211.14730)

## 要解决什么问题

单个时间点几乎没有语义，把每个点当 Token 又会让序列过长。多变量混在一起时，噪声大的变量还会干扰别人。

## 图解

```mermaid
flowchart TB
    M["多变量序列<br/>F 个变量"] --> CI["拆成 F 条单变量序列<br/>（通道独立）"]
    CI --> N["实例归一化"]
    N --> P["切 Patch<br/>每段若干时间点"]
    P --> E["线性投影 + 位置编码"]
    E --> T["Transformer 编码器<br/>所有变量共享权重"]
    T --> H["展平 + 线性头"]
    H --> Y["该变量的未来值"]
```

## 四个设计，逐个讲清

### 1. 数据怎样流过模型

以论文默认设置为例：7 个变量，历史 $L=336$，Patch 长度 $P=16$，步长 $S=8$，宽度 $D=128$，预测 $T=96$。

| 步骤 | 形状 | 说明 |
| --- | --- | --- |
| 输入 | $B\times 336\times 7$ | |
| 拆通道 | $(B\cdot7)\times336$ | 变量维并入批次维，这就是“通道独立” |
| 实例归一化 | 同上 | 每条序列减均值、除标准差，并记下来 |
| 末尾补 $S$ 个 | $(B\cdot7)\times344$ | 重复最后一个值，让最近的数据被完整覆盖 |
| 切 Patch | $(B\cdot7)\times42\times16$ | $\lfloor(336-16)/8\rfloor+2=42$ |
| 投影 + 位置编码 | $(B\cdot7)\times42\times128$ | 每个 Patch 成为一个 Token |
| 3 层编码器 | 同上 | 所有变量共享权重，但注意力图各不相同 |
| 展平 + 线性头 | $(B\cdot7)\times96$ | |
| 反归一化 | $B\times96\times7$ | 加回均值和标准差 |

论文名称里的“64 个词”指 $L=512$ 时正好得到 64 个 Patch。

### 2. Patch 带来的三个好处

1. **语义**：单个时刻的值没有意义，一段走势才有“上升”“尖峰”这样的含义。
2. **速度**：Token 数从 $L$ 降到约 $L/S$，注意力代价按平方下降。论文在 Traffic 上把每轮训练从 10040 秒降到 464 秒，约快 22 倍。
3. **能看更长的历史**：同样的算力可以覆盖更长窗口，而长窗口本身就能降低误差。

[▶ 动图：切分 Patch](../../demos/ts-patching.html)

1. 播放默认设置：48 个点切成 8 个 Token，注意力分数从 2304 个降到 64 个。
2. 把步长调到大于 Patch 长度，例如 $P=4,S=16$，说明文字会提示有多少点被跳过。步长不超过 Patch 长度是硬性要求。
3. 把 $P$ 和 $S$ 都调到 16，只剩 4 个 Token，注意力几乎没有结构可学。这正是短历史上用 PatchTST 的困境。

实例归一化也出现在动图第 2 步。它做的事很简单：减去这段历史自己的均值，除以自己的标准差，预测完再乘回来、加回来。模型因此只需要学**形状**，不需要记住每条序列的绝对水平，训练期与测试期水平不同时尤其有用。更完整的讨论见 [RevIN 与 SAN](../60-optimization-transfer/revin-san.md)。

### 3. 通道独立为什么常常更好

直觉上丢掉变量关系应该吃亏，但论文附录 A.7 给出三点解释：

- **适应性**：每个变量有自己的注意力图。混在一起时，周期完全不同的变量被迫共用一套关注模式。
- **数据效率**：混合模型要同时学时间关系和变量关系，需要的数据更多。
- **不易过拟合**：Weather 数据上，混合模型几轮之后测试误差就开始回升，独立模型还在下降。

另一个常被忽略的作用是**样本量放大**：7 个变量等于把训练样本变成 7 倍。

**用参数个数看这笔账**。假设都用线性模型，从 $L$ 步历史预测 $T$ 步，共 $M$ 个变量：

| | 权重个数 | 每条数据贡献的训练样本 |
| --- | --- | --- |
| 通道独立 | $LT$ | $M$ 个 |
| 通道混合 | $M^2LT$ | 1 个 |

平均每个样本要负担的权重相差 $M^3$ 倍。混合模型表达能力更强，偏差更小，但方差大得多。只有当变量间确实存在有用信息，且数据足够多时，它才划算。

[▶ 动图：通道独立与通道混合](../../demos/ts-channel.html)

两种线性模型在浏览器里现场求解：

1. “真实依赖”为 0.2 时，数据加到 640 条，独立仍然领先（0.382 对 0.408）。
2. 调到 0.8，约 160 条之后混合反超，640 条时为 0.278 对 0.394。**通道独立的优势不是定律，取决于依赖强度和数据量**。
3. 依赖调回 0，混合一直落后，因为它只能多学到噪声。
4. 混合的误差在 80 条附近有个鼓包。此时样本数与每个输出的输入个数（72）接近，正是最容易过拟合的位置。

### 4. 历史该给多长

论文里，历史从 24 步加到 720 步，PatchTST 的误差在四个数据集上几乎一路下降（T=96，MSE）：

| 历史 $L$ | 24 | 48 | 96 | 192 | 336 | 720 |
| --- | --- | --- | --- | --- | --- | --- |
| Weather | 0.222 | 0.212 | 0.178 | 0.160 | 0.152 | 0.147 |
| Traffic | 0.766 | 0.671 | 0.477 | 0.401 | 0.367 | 0.365 |
| ETTh1 | 0.464 | 0.410 | 0.393 | 0.382 | 0.375 | 0.376 |

注意最后一列：336 之后，Traffic 几乎不动，ETTh1 已经略微回升。历史不是免费的，用最小二乘可以把代价算清楚。

设真实关系是线性的，噪声方差为 $\sigma^2$，用 $n$ 条样本估计 $L$ 个权重。训练误差与测试误差的期望是：

```math
\mathbb E[\text{训练}]=\sigma^2\Big(1-\frac Ln\Big),\qquad \mathbb E[\text{测试}]=\sigma^2\Big(1+\frac{L}{n-L-1}\Big)
```

第二式在特征服从高斯分布时严格成立。每多一个输入，训练误差就更“好看”一点，测试误差的惩罚项却在变大， $L$ 接近 $n$ 时趋于无穷。所以加长历史有两个相反的作用：看到更多规律（降低 $\sigma^2$），以及多出要估计的权重。Patch 缓解的正是第二项：所有 Patch 共用一个投影矩阵，历史加长时，投影不增加参数。

[▶ 动图：回看窗口要多长](../../demos/ts-lookback.html)

1. 默认 240 条训练样本：误差在 $L=48$ 最低（0.279），加到 144 反而升到 0.430，两条线明显分开。
2. 把样本数拖到 960，最优窗口右移。数据多了，才养得起更长的历史。
3. 取消“84 步的长周期”，再看最优点往左移多少：没有长规律可看时，长历史只剩代价。

### 5. 自监督版本

- 历史 512，Patch 长度 12，**不重叠**。重叠的话，被遮的内容会从邻居那里泄漏。
- 随机遮 40% 的 Patch，填 0，用均方误差重建。
- 之后可以线性探针，也可以先训头再全量微调。

把训练流程写成伪代码，与监督版只差目标：

```text
重复直到收敛：
    取一批序列，变量维并入批次维
    每条序列减均值、除标准差
    切成不重叠的 Patch，得到 N 个长度为 12 的向量
    随机选 40% 的位置，把整个 Patch 置 0           # 位置编码保留，模型知道缺的是哪一段
    z = 编码器(线性投影(Patch) + 位置编码)
    x_hat = 线性层(z)                               # 每个 Token 还原自己的 12 个点
    损失 = 只在被遮的位置上求均方误差
下游：丢掉还原层，换成预测头；先只训头 10 轮，再全部一起训 20 轮
```

## 手算例子

序列 $[1,2,3,4,5,6]$， $P=4$， $S=2$。末尾补 2 个 6，得到 $[1,2,3,4,5,6,6,6]$，切成 $[1,2,3,4]$、 $[3,4,5,6]$、 $[5,6,6,6]$，共 3 个。公式： $\lfloor(6-4)/2\rfloor+2=3$。

## 从零实现

```python
import torch, torch.nn as nn

class PatchTST(nn.Module):
    def __init__(self, L, T, P=16, S=8, d=64, heads=4, layers=2):
        super().__init__()
        self.P, self.S = P, S
        n = (L - P) // S + 2
        self.embed, self.pos = nn.Linear(P, d), nn.Parameter(torch.zeros(n, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2*d, 0.1, "gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(n * d, T)

    def forward(self, x):                                   # x: B, L, C
        B, L, C = x.shape
        x = x.transpose(1, 2).reshape(B * C, L)             # 通道独立
        mu, sd = x.mean(1, keepdim=True), x.std(1, keepdim=True) + 1e-5
        x = (x - mu) / sd
        x = torch.cat([x, x[:, -1:].expand(-1, self.S)], 1).unfold(1, self.P, self.S)
        z = self.enc(self.embed(x) + self.pos)
        y = self.head(z.flatten(1)) * sd + mu
        return y.view(B, C, -1).transpose(1, 2)

x = torch.tensor([[1., 2, 3, 4, 5, 6]])
print(torch.cat([x, x[:, -1:].expand(-1, 2)], 1).unfold(1, 4, 2))
net = PatchTST(336, 96).eval(); x = torch.randn(2, 336, 7); y = net(x)
print(y.shape, net.pos.shape[0])                            # (2, 96, 7), 42 个 Patch
x2 = x.clone(); x2[..., 0] += torch.randn(2, 336)           # 改动变量 0
print(torch.allclose(net(x2)[..., 1:], y[..., 1:], atol=1e-5))  # True：其他变量不受影响
```

## 关键参数实验

上面的代码验证了形状与独立性。下面真正训练一遍，把“切不切 Patch”和“混不混通道”拆开看。数据是 8 个变量，各有自己的相位，带 24 步和 80 步两个周期，外加自相关噪声；前 1000 步训练，后 500 步测试。

```python
import torch, torch.nn as nn, math
torch.set_num_threads(2)

def series(C=8, T=1600, seed=0):
    g = torch.Generator().manual_seed(seed); t = torch.arange(T).float()
    ph = torch.rand(C, 2, generator=g) * 6.28; amp = 0.5 + torch.rand(C, 2, generator=g)
    x = amp[:, :1]*torch.sin(2*math.pi*t/24 + ph[:, :1]) + amp[:, 1:]*torch.sin(2*math.pi*t/80 + ph[:, 1:])
    e = torch.randn(C, T, generator=g); r = torch.zeros(C, T)
    for i in range(1, T): r[:, i] = 0.8*r[:, i-1] + 0.4*e[:, i]
    return (x + r).T                                             # T, C

class Net(nn.Module):
    def __init__(self, L, H, C, P, S, mix, d=32):
        super().__init__(); self.P, self.S, self.mix = P, S, mix
        n = (L - P)//S + 1; k = C if mix else 1                  # 混合：一个 Token 装下所有变量的同一段
        self.emb, self.pos = nn.Linear(P*k, d), nn.Parameter(torch.randn(n, d)*.02)
        lay = nn.TransformerEncoderLayer(d, 4, 2*d, 0.1, "gelu", batch_first=True, norm_first=True)
        self.enc, self.head = nn.TransformerEncoder(lay, 2, enable_nested_tensor=False), nn.Linear(n*d, H*k)
    def forward(self, x):                                        # x: B, L, C
        B, L, C = x.shape; mu, sd = x.mean(1, keepdim=True), x.std(1, keepdim=True) + 1e-5
        z = ((x - mu)/sd).transpose(1, 2).unfold(2, self.P, self.S)          # B, C, n, P
        z = z.transpose(1, 2).flatten(2) if self.mix else z.flatten(0, 1)
        y = self.head(self.enc(self.emb(z) + self.pos).flatten(1))
        y = y.view(B, -1, C) if self.mix else y.view(B, C, -1).transpose(1, 2)
        return y*sd + mu

X, H = series(), 24
def run(L=96, P=16, S=8, mix=False, seed=0):
    torch.manual_seed(seed); net = Net(L, H, 8, P, S, mix); opt = torch.optim.AdamW(net.parameters(), 2e-3)
    W = lambda i: (torch.stack([X[j:j+L] for j in i]), torch.stack([X[j+L:j+L+H] for j in i]))
    for _ in range(250):
        x, y = W(torch.randint(0, 1000 - L - H, (16,)).tolist())
        loss = (net(x) - y).pow(2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); x, y = W(range(1100 - L, 1600 - H - L, 6))
    with torch.no_grad(): return round(loss.item(), 3), round((net(x) - y).pow(2).mean().item(), 3)

print("通道独立 (训练, 测试)", run()); print("通道混合 (训练, 测试)", run(mix=True))
for L in (24, 48, 192): print(f"历史 {L}", run(L=L, P=8, S=8))    # 其余各行改参数即可复现
```

三个随机种子的平均（测试误差的波动在 0.02 以内）：

| 设置 | 训练 MSE | 测试 MSE |
| --- | --- | --- |
| Patch + 通道独立 | 0.541 | **0.612** |
| 逐点 + 通道独立 | 0.530 | 0.624 |
| Patch + 通道混合 | 0.233 | 0.797 |
| 逐点 + 通道混合 | 0.126 | 0.889 |

混合模型把训练误差压到不足一半，测试误差反而高出三成，这就是上一节“权重多 $M^2$ 倍、样本少 $M$ 倍”的实际后果。这里的 8 个变量互不相关，混合只能学到巧合；真有依赖时结论会改变，见上面的通道动图。

两个旋钮各自的影响：

| Patch 长度（ $S=P/2$） | 4 | 16 | 32 | 48 | | 历史 $L$ | 24 | 48 | 96 | 192 | 336 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 测试 MSE | 0.624 | 0.612 | 0.606 | 0.603 | | 测试 MSE | 1.798 | 0.942 | 0.609 | **0.577** | 0.583 |

- **Patch 长度不敏感**：从 4 到 48 只差 3%。论文在 2 到 40 之间扫描，结论也是变化很小，8 或 16 通常就好。选它主要看速度。
- **历史长度极敏感**：24 步看不到 80 步的周期，误差是 192 步的三倍。336 步训练误差更低，测试误差却回升。

## 常用实现里的细节

对照 NeuralForecast 3.4 的 `patchtst.py`，有几处与上面的手写版不同，迁移结果时容易踩坑：

| 细节 | 库里的默认值 | 影响 |
| --- | --- | --- |
| 归一化减什么 | `revin_subtract_last=True`，减**最后一个值**而不是均值 | 水平漂移时更稳，但最后一点若是异常值，整段预测会跟着平移 |
| 残差注意力 | `res_attention=True` | 上一层的注意力分数会加到这一层，属于论文正文没有强调的改动 |
| 归一化层 | `batch_normalization=False`，即 LayerNorm | 不同实现的选择不一致，复现论文数字时先核对这一项 |
| 学习率 | `1e-4`，训练 5000 步 | 比多数小模型保守，数据少时要配合早停 |

## 实验结论

- 与当时最好的 Transformer 基线相比，PatchTST/64 的 MSE 平均降低约 21.0%，MAE 降低 16.7%。
- 消融中，Patch 和通道独立单独使用都有帮助，两者一起用在大数据集上最好。
- 读这些数字要留意：对比的基线多用较短的历史窗口，窗口变长本身也贡献了一部分提升。后来 [TimeMixer](timemixer.md) 统一把历史设为 96，差距就小得多。

**消融表**（历史 336， $T=96$，MSE）。最后一列说明实例归一化也有贡献，但不是主因：

| 数据集 | 完整 | 去掉实例归一化 |
| --- | --- | --- |
| Weather | **0.152** | 0.156 |
| Traffic | **0.367** | 0.425 |

通道独立不是 PatchTST 专属的技巧。论文附录把它加到别的模型上，Weather（ $T=96$）的结果是：Informer 从 0.300 降到 0.174，Autoformer 从 0.266 降到 0.227，FEDformer 从 0.217 降到 0.214。原模型越容易过拟合，收益越大。

另外，论文提到在大数据集上，如果只做通道独立而不切 Patch，48GB 显存的 A40 即使批次为 1 也会溢出。两个设计因此不只是各自有用，**Patch 是通道独立能跑起来的前提**。

## 什么时候用，什么时候别用

| 情形 | 建议 |
| --- | --- |
| 历史长、单变量规律强 | 首选基线 |
| 变量之间强耦合 | 考虑 [iTransformer](itransformer.md) 或分组注意力 |
| 历史只有十几步 | 减小 $P$、使用重叠切分，或直接用逐点 Token |
| 数值大多为 0 的计数 | 实例归一化会把极少数非零放大，要谨慎 |

## 注意

通道独立抗噪，但完全放弃了变量之间的联动。变量强耦合时要另想办法。公式里的 +2 来自论文在序列末尾补一段再切分。

## 在谱系中的位置

相反的选择是 [iTransformer](itransformer.md)。Patch 思想被 [TimesFM](timesfm.md)、[Moirai](moirai.md)、[Chronos 系列](chronos.md)、[Toto 2.0](toto.md) 普遍继承。

## 自测

1. 历史只有 12 步、Patch 长度取 4，模型实际能看到几个 Token？这会带来什么问题？
2. 某数据集上通道混合的训练误差更低、测试误差更高，说明了什么？
3. 通道独立时，各变量共用权重，为什么还能处理周期不同的变量？

<details>
<summary>参考答案</summary>

1. 不重叠切分时只有 3 个（论文的末尾补齐会再多一个）。Token 太少，注意力几乎没有可学的时间结构，短历史要用更小的 Patch 或重叠切分。
2. 说明它用多出的权重拟合了训练集里变量之间的偶然关系。可以增加数据、加强正则，或改用分组、低秩的跨变量结构。
3. 权重共用，但注意力分数由输入算出。不同周期的变量会产生不同的注意力图，相当于按内容选择不同的计算路径。

</details>

## 参考资料

- 论文：[arXiv:2211.14730](https://arxiv.org/pdf/2211.14730)。默认参数见附录，通道独立分析见 A.7。
- 官方代码：[yuqinie98/PatchTST](https://github.com/yuqinie98/PatchTST)
- 统一框架下的实现，便于和其他模型对比：[thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library)

---

上一篇：[自监督三大范式](../00-foundations/ssl-paradigms.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[iTransformer](itransformer.md)
