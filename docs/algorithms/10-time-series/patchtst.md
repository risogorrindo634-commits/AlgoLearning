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

### 4. 自监督版本

- 历史 512，Patch 长度 12，**不重叠**。重叠的话，被遮的内容会从邻居那里泄漏。
- 随机遮 40% 的 Patch，填 0，用均方误差重建。
- 之后可以线性探针，也可以先训头再全量微调。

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

## 实验结论

- 与当时最好的 Transformer 基线相比，PatchTST/64 的 MSE 平均降低约 21.0%，MAE 降低 16.7%。
- 消融中，Patch 和通道独立单独使用都有帮助，两者一起用在大数据集上最好。
- 读这些数字要留意：对比的基线多用较短的历史窗口，窗口变长本身也贡献了一部分提升。后来 [TimeMixer](timemixer.md) 统一把历史设为 96，差距就小得多。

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
