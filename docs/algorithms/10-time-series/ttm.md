# TTM：轻量级预训练混合器

> **一句话**：不用注意力，只用小型 MLP 混合器，百万级参数也能做零样本和少样本预测。

- 家族：时间序列
- 时间：NeurIPS 2024
- 原文：[arXiv:2401.03955](https://arxiv.org/abs/2401.03955)

## 要解决什么问题

时序大模型动辄数亿参数，部署贵。公开时序数据的分辨率又参差不齐，小模型不容易从中学到通用规律。

## 图解

```mermaid
flowchart TB
    X["不同分辨率的序列"] --> R["分辨率前缀<br/>告诉模型是分钟还是小时"]
    X --> P["切 Patch"]
    R --> B
    P --> B["骨干：TSMixer 块<br/>自适应 Patch 长度"]
    B --> D["轻量解码器<br/>可在微调时混合通道"]
    D --> H["预测头"]
    H --> EM["外生变量混合器<br/>（微调时接入）"]
    EM --> Y["未来预测"]
```

## 四个设计，逐个讲清

### 1. TSMixer 块：三个方向的 MLP

输入形状是 $C\times N\times D$（变量、Patch、特征）。混合器依次做：

| 方向 | 作用 | 类比 |
| --- | --- | --- |
| Patch 间混合 | 沿 $N$ 做 MLP，学时间关系 | 代替时间注意力 |
| 特征混合 | 沿 $D$ 做 MLP | 相当于 FFN |
| 通道混合 | 沿 $C$ 做 MLP，学变量关系 | 预训练时关闭，微调时可打开 |

每一步都带一个门控注意力：用 Softmax 给各特征打分再相乘，压低不重要的特征，代价只有一个线性层。

**MLP 混合与注意力差在哪里**。沿时间方向，两者都是“用一个 $N\times N$ 的矩阵重新组合各段”：

| | 组合矩阵 | 代价 |
| --- | --- | --- |
| 注意力 | $\mathrm{softmax}(QK^\top/\sqrt d)$，随输入变化 | $O(N^2d)$，另需 Q、K、V 投影 |
| MLP 混合 | 固定的可学习权重 | $O(N^2d)$ 的一次矩阵乘法，没有投影与 Softmax |

时间序列里“看 24 步之前”这种关系通常与内容无关，固定矩阵就够用，这是小模型能成立的原因。代价是 $N$ 必须固定，历史长度一变就要换一个模型。

### 2. 自适应 Patch：越深看得越细

骨干有 3 级，第 $i$ 级把 Token 重排，Patch 数乘以 $K_i=2^{L-i}$，特征宽度除以 $K_i$，混合之后再还原。 $L=3$ 时因子依次为 4、2、1。总元素数不变，因此几乎不增加计算，却让不同层看到不同粗细的时间粒度。

[▶ 动图：自适应 Patch 重排](../../demos/ts-adaptive.html)

颜色表示数字原来属于哪个 Patch。重排前后 64 个数一个不多、一个不少，只是“谁和谁排在同一行”变了。 $K=4$ 时时间单元有 16 个，混合器因此能分辨一个 Patch 内部的先后。

### 3. 对付分辨率差异

- **多分辨率采样**：把 4 秒一次的数据降采样成每分钟、每小时等多个版本，扩充预训练数据。论文消融中这项把零样本效果提升了 37%，是贡献最大的一项。
- **分辨率前缀**：每种分辨率对应一个可学习向量，作为额外 Token 拼在前面。同样是 24 步一个周期，小时级意味着一天，5 分钟级只有两小时，前缀消除了这种歧义。

[▶ 动图：多分辨率采样与分辨率前缀](../../demos/ts-resolution.html)

1. 前 4 步把同一条序列降采样成 2、4、8 倍粗的版本。同样 32 点的历史，能覆盖的时间越来越长。
2. 最后一步混合训练两种规律不同的数据。历史 12 步时，周期型数据没有前缀误差为 0.279，有前缀为 0.081。
3. 把历史调到 6 步，不足一个周期，前缀也救不了；调到 36 步，差距缩小，因为长历史本身就能透露是哪种数据。**前缀在历史短的时候最值钱。**

### 4. 微调时怎么接入多变量和外生变量

1. 骨干冻结，它在预训练时没有学过变量关系。
2. 打开解码器里的通道混合，学习目标变量之间的关系。解码器只有骨干的 10%–20% 大。
3. 外生变量的未来值若已知，先用真实值替换预测值，再用步长为 1 的小窗口混合，修正目标变量的预测。

## 手算例子

8 个 Patch、特征宽 16，第一级因子 $K=4$：重排成 32 个 Patch、每个宽 4，混合后再拼回 $8\times16$。元素总数始终是 128，但时间轴的可分辨单元多了 4 倍。

## 从零实现

```python
import torch, torch.nn as nn

class Mix(nn.Module):
    """沿最后一维做 MLP，并带门控注意力。"""
    def __init__(self, n):
        super().__init__()
        self.norm, self.gate = nn.LayerNorm(n), nn.Linear(n, n)
        self.mlp = nn.Sequential(nn.Linear(n, 2*n), nn.GELU(), nn.Linear(2*n, n))
    def forward(self, x):
        h = self.mlp(self.norm(x))
        return x + h * self.gate(h).softmax(-1)

class AdaptiveBlock(nn.Module):
    def __init__(self, N, D, K):
        super().__init__()
        self.K, self.time, self.feat = K, Mix(N * K), Mix(D // K)
    def forward(self, x):                                   # B, N, D
        B, N, D = x.shape
        x = x.reshape(B, N * self.K, D // self.K)           # 切得更细
        x = self.time(x.transpose(1, 2)).transpose(1, 2)    # Patch 之间
        return self.feat(x).reshape(B, N, D)                # 特征之间，再还原

class TinyTTM(nn.Module):
    def __init__(self, L=512, T=96, P=64, D=64, n_res=5, levels=3):
        super().__init__()
        self.P, N = P, L // P + 1                           # 多出的 1 个是分辨率前缀
        self.embed, self.res = nn.Linear(P, D), nn.Embedding(n_res, D)
        self.blocks = nn.Sequential(*[AdaptiveBlock(N, D, 2**(levels-1-i)) for i in range(levels)])
        self.head = nn.Linear(N * D, T)
    def forward(self, x, res):
        mu, sd = x.mean(1, keepdim=True), x.std(1, keepdim=True) + 1e-5
        z = self.embed(((x - mu) / sd).unfold(1, self.P, self.P))
        z = torch.cat([self.res(res)[:, None], z], 1)
        return self.head(self.blocks(z).flatten(1)) * sd + mu

net = TinyTTM(); y = net(torch.randn(3, 512), torch.tensor([0, 1, 2]))
print(y.shape, f"{sum(p.numel() for p in net.parameters()):,} 个参数")
```

## 实验结论

| 版本 | 参数 | 历史长度 | Patch |
| --- | --- | --- | --- |
| TTM-Base | 约 100 万 | 512 | 64 |
| TTM-Enhanced | 约 400 万 | 1024 | 128 |
| TTM-Advanced | 约 500 万 | 1536 | 128 |

- 预训练约 10 亿样本，6 张 A100 用时 24–30 小时。
- 论文报告的零样本 MSE：Advanced 比 Moirai 低 4%–10%，比 TimesFM 低 19%；Base 比 Chronos 低 17%–32%。
- 这些对手都是 2024 年的早期版本，新一代的 [Chronos-2](chronos.md)、[Toto 2.0](toto.md) 需要另行比较。
- 数据从 2.5 亿增到 10 亿只再提升 6%，而加入多分辨率采样提升 37%。**数据的多样性比数量更重要。**

## 对比

| | TTM | 时序大模型 |
| --- | --- | --- |
| 参数 | 100 万–500 万 | 数千万到数十亿 |
| 历史和预测长度 | 每组配置单独训练 | 基本任意 |
| CPU 推理 | 可行 | 通常较慢 |
| 不确定性 | 点预测为主 | 多数给分位数或分布 |

## 注意

它是面向固定上下文和预测长度训练的一组小模型，灵活性不如通用大模型。

## 在谱系中的位置

与 [TimeMixer](timemixer.md) 同属 MLP 路线；它提供了“结构合适时小模型也够用”的反例，可对照 [用户模型的规模规律](../30-user-behavior/scaling-laws.md)。

## 自测

1. 分辨率前缀去掉以后，模型还能从什么线索猜出数据是小时级还是天级？
2. 为什么预训练时按通道独立处理，微调时才打开通道混合？
3. TTM 的历史长度固定为 512，手头只有 200 步怎么办？

<details>
<summary>参考答案</summary>

1. 只能从波形的周期长度推测，例如 24 步一循环可能是小时级。历史很短时往往猜不出来。
2. 不同数据集的变量个数和含义都不同，学不到通用的变量关系。具体到一个下游数据集，变量才固定下来，这时再学。
3. 可以在前面补齐，但归一化统计量会受影响，最好用掩码排除补齐部分，或选用更短历史的版本。

</details>

## 参考资料

- 论文：[arXiv:2401.03955](https://arxiv.org/pdf/2401.03955)
- 官方代码与模型：[ibm-granite/granite-tsfm](https://github.com/ibm-granite/granite-tsfm)
- 前身 TSMixer（KDD 2023）：[arXiv:2306.09364](https://arxiv.org/abs/2306.09364)

---

上一篇：[TimeXer](timexer.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[Moirai](moirai.md)
