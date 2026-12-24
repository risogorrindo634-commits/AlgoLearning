# TimesFM：时序版 GPT

> **一句话**：用只有解码器的 Transformer 逐段续写时间序列，一次写出比输入段更长的一段。

- 家族：时间序列
- 时间：ICML 2024；3.0 于 2026
- 原文：[arXiv:2310.10688](https://arxiv.org/abs/2310.10688) · [3.0 模型页](https://huggingface.co/google/timesfm-3.0-pytorch)

## 要解决什么问题

逐点自回归要走很多步，误差会层层累积。

## 图解

```mermaid
flowchart TB
    X["历史序列"] --> N["归一化"]
    N --> P["输入 Patch<br/>每段 32 点"]
    P --> D["因果 Transformer 解码器"]
    D --> O["输出 Patch<br/>一次给出 128 点"]
    O --> Q{"够长了吗"}
    Q -->|"不够"| B["接回历史末尾"]
    B --> P
    Q -->|"够了"| Y["最终预测"]
```

## 逐步拆解

### 1. 训练：每个位置都是一道题

输入切成 32 点一段。因果 Transformer 的第 $j$ 个位置看到前 $j$ 段，要预测紧随其后的 128 点：

```math
L = \frac1N\sum_{j=1}^{N}\mathrm{MSE}\big(\hat y_{32j+1:32j+128},\ y_{32j+1:32j+128}\big)
```

一条序列一次前向就产生 $N$ 道不同历史长度的题目，这是解码器式训练省数据的原因。

注意一个细节：第 $j$ 段的输出目标与第 $j+1$ 段的输入有重叠。因为有因果掩码，这不构成泄漏，只是同一段未来被多道题反复考察，每次可见的历史不同。

### 2. 怎样支持任意历史长度

只按段训练，模型只见过 32、64、96……这些长度。论文的办法是：每条序列随机抽 $r\in[0,31]$，遮掉第一段的前 $r$ 个点。这样 1 到最大长度之间的每种情况都会出现。

[▶ 动图：一条序列，出很多道题](../../demos/ts-decoder.html)

1. 播放一遍，蓝色历史逐题变长，橙色目标紧随其后。
2. 下方统计训练中出现过的历史长度，默认只有 7 种，全是 8 的倍数。勾选“随机遮掉开头”，变为 56 种，每个长度都有。
3. 把输出段拉长到 24，题目数从 7 道减到 6 道。输出越长，能出的完整题目越少。

### 3. 推理：续写

预测长度 $H$ 超过 128 时，把预测接回历史，再走一步，总共 $\lceil H/128\rceil$ 步。

**误差为什么会累积**。设真实序列为 $x_{t+1}=\phi x_t+\varepsilon$，学到的系数是 $\hat\phi=\phi+\delta$。逐步续写 $h$ 次的预测是 $\hat\phi^hx_t$，与最优预测的偏差为：

```math
(\hat\phi^h-\phi^h)x_t\approx h\,\phi^{h-1}\delta\,x_t
```

单步的小偏差 $\delta$ 被放大约 $h$ 倍（再乘上衰减项）。直接预测第 $h$ 步则单独学一个系数，它的估计误差不经过 $h$ 次相乘。反过来，若单步模型完全正确，续写更省数据。这就是“迭代预测”与“直接预测”的经典取舍，TimesFM 的长输出段是折中：段内直接预测，段间才迭代。

[▶ 动图：续写与误差累积](../../demos/ts-autoregressive.html)

同一批数据拟合的线性模型，预测 64 点。输出段为 1、8、16、32、64 时，误差分别为 0.472、0.449、0.431、0.416、0.417。输出段越长误差越低，到 32 之后不再有收益。差距约 12%，不算悬殊，因为这里训练数据充足。

### 4. 数据构成

| 来源 | 规模 | 提供什么 |
| --- | --- | --- |
| 维基百科浏览量 | 约 3000 亿点 | 大量带日、周、年周期的真实序列 |
| Google Trends | 约 5 亿点 | 热度趋势 |
| 合成数据 | 300 万条 | 趋势、ARMA、季节、阶跃 |
| 公开数据集 | – | 补充其他领域 |

真实与合成按 8 : 2 混合。去掉合成数据后，15 分钟级的数据集明显变差，因为真实语料里缺这种频率；小时级几乎不受影响。

### 5. 版本变化

| 版本 | 已知变化 |
| --- | --- |
| 1.0（论文） | 2 亿参数，20 层，宽 1280，点预测 |
| 3.0（模型页） | 约 3 亿参数，输入段 32、输出段 64，变量注意力、连续块掩码、迭代 RevIN，9 个分位数 |

3.0 由只处理单变量转为多变量，说明“单变量加自回归”并不是这条路线的终点。

## 手算例子

预测 512 点：

| 输出段长度 | 前向次数 | 第 512 点依赖几次自己的预测 |
| --- | --- | --- |
| 1 | 512 | 511 |
| 32 | 16 | 15 |
| 128 | 4 | 3 |
| 512 | 1 | 0 |

如果每次回填都引入 1% 的相对误差并逐次累乘，511 次约放大 $1.01^{511}\approx161$ 倍，3 次只有约 1.03 倍。真实误差不会这样简单累乘，但量级差异说明了长输出段的价值。

## 从零实现

```python
import torch, torch.nn as nn

class TinyTimesFM(nn.Module):
    def __init__(self, p=8, h=16, d=64, layers=2, max_patch=64):
        super().__init__()
        self.p, self.h = p, h
        self.inp, self.pos = nn.Linear(2*p, d), nn.Embedding(max_patch, d)   # 数值 + 缺失标记
        layer = nn.TransformerEncoderLayer(d, 4, 2*d, 0.0, "gelu", batch_first=True, norm_first=True)
        self.dec = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, h)
    def forward(self, x, mask=None):                    # x: B, N*p
        mask = torch.zeros_like(x) if mask is None else mask
        z = torch.cat([(x*(1-mask)).unfold(1, self.p, self.p), mask.unfold(1, self.p, self.p)], -1)
        n = z.shape[1]
        z = self.inp(z) + self.pos(torch.arange(n))
        return self.out(self.dec(z, mask=nn.Transformer.generate_square_subsequent_mask(n)))
    @torch.no_grad()
    def forecast(self, x, H):
        steps = 0
        while steps * self.h < H:
            x = torch.cat([x, self(x[:, -64:])[:, -1]], 1); steps += 1   # 只看最近 64 点，续写一段
        return x[:, -steps*self.h:][:, :H], steps

def data(n, L):
    t = torch.arange(L).float(); per = torch.randint(8, 25, (n, 1)); ph = torch.rand(n, 1)
    return torch.sin(2*torch.pi*(t/per + ph))

torch.manual_seed(0); net = TinyTimesFM(); opt = torch.optim.Adam(net.parameters(), 2e-3); N = 8
for _ in range(700):
    s = data(128, N*8 + 16); x = s[:, :N*8]
    r = torch.randint(0, 8, (128, 1)); mask = (torch.arange(N*8) < r).float()
    target = torch.stack([s[:, 8*(j+1):8*(j+1)+16] for j in range(N)], 1)    # 每个位置一道题
    loss = (net(x, mask) - target)[:, 2:].pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
s = data(200, 64 + 48); pred, steps = net.forecast(s[:, :64], 48)
print("前向次数", steps)
print("各段误差", [round((pred - s[:, 64:])[:, i:i+16].pow(2).mean().item(), 4) for i in (0, 16, 32)])
```

三段误差依次增大，可以直接看到续写造成的累积。

## 实验结论

- 在 512 步的 ETT 任务上，输出段从 8 增加到 128，误差单调下降。
- 输入段取 16 或 32 最好。太短时语义不足，太长时有效训练样本变少。
- 零样本在 Monash 上与专门训练的 N-BEATS 处于同一显著性水平。注意是“不输”，不是“碾压”。
- 用 10% 的 ETT 数据微调后，误差比 GPT4TS 低 3%–18%。

## 自回归与一次输出

| | 自回归续写 | 一次输出整段 |
| --- | --- | --- |
| 代表 | TimesFM 1.0、Chronos 1 | [Toto 2.0](toto.md)、[TiRex](tirex.md)、[Chronos-2](chronos.md) |
| 长度灵活性 | 任意 | 任意，但超出训练范围会变差 |
| 误差累积 | 有 | 无 |
| 段与段的不确定性 | 需要采样多条路径 | 直接给出每点分位数，但没有联合分布 |

## 注意

图中是 1.0 的设定。3.0 模型页写明改为 32 点输入段、64 点输出段，约 3 亿参数，并加入变量注意力与连续块掩码，页面没有解释细节。

## 在谱系中的位置

自回归的替代方案见 [Toto 2.0](toto.md) 2.0 与 [TiRex](tirex.md) 的连续块掩码。

## 自测

1. 输出段是不是越长越好？极端情况下会退化成什么？
2. 输出段 128、预测 200 点，要几次前向？多出来的部分怎么办？
3. 因果掩码去掉会怎样？

<details>
<summary>参考答案</summary>

1. 不是。输出越长，每一段越难预测。极端情况是一次输出全部未来，变成固定长度的直接多步预测，失去灵活性。
2. 2 次，共得到 256 点，截掉最后 56 点。
3. 每个位置能直接看到后面的输入段，也就是自己的答案，训练误差迅速接近 0，推理时完全失效。

</details>

## 参考资料

- 论文：[arXiv:2310.10688](https://arxiv.org/pdf/2310.10688)
- 官方代码：[google-research/timesfm](https://github.com/google-research/timesfm)
- 3.0 介绍：[Google Research 博客](https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/)、[模型页](https://huggingface.co/google/timesfm-3.0-pytorch)

---

上一篇：[Moirai](moirai.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[Chronos 系列](chronos.md)
