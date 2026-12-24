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
|| 3.0（模型页与源码） | 约 3 亿参数，输入段 32、输出段 64，变量注意力、连续块掩码、迭代 RevIN，9 个分位数 ||

3.0 由只处理单变量转为多变量，说明“单变量加自回归”并不是这条路线的终点。

### 6. 3.0 的推理流程，从源码里读出来的

3.0 没有论文。下面的内容来自官方包 `timesfm` 3.0.2 的 `timesfm3/torch/model.py`，按执行顺序整理：

```text
1. 历史左侧补齐到 32 的倍数；对每条序列拟合一条直线
   若去掉直线后，标准差小于原来的 0.5 倍，就减掉这条直线，预测完再加回来
2. 历史切成 32 点一段；未来也切段，数值填 0，标记为“被遮住”
3. 每一段用“从开头到本段为止”的均值和标准差归一化（因果的滚动 RevIN）
4. 每个 Token 的输入 = 本段 32 点 + 向后 64 点里已知的协变量 + 两者的缺失标记
5. 每层先沿时间做因果注意力，再沿变量做注意力，共 20 层
6. 每个 Token 输出后面 64 点的 9 个分位数
7. 迭代修正未来各段的均值与标准差，再反归一化
8. 相邻 Token 的输出重叠 32 点，重叠处线性过渡，拼成整条预测
```

第 1、7、8 步是论文里没有、又容易忽略的部分，逐个解释。

**第 1 步：什么时候去趋势**。去掉直线后标准差小于一半，等价于直线解释了超过 $1-0.5^2=75\%$ 的方差，即 $R^2>0.75$。只有趋势占主导时才动手，避免把一段普通的上升误当成永久趋势。

**第 7 步：为什么统计量要跟着预测更新**。设序列沿直线上涨 $y_t=t$，用 $[0,T]$ 的全部历史做归一化，均值是 $T/2$，标准差是 $T/\sqrt{12}$，下一个点归一化后为：

```math
\frac{T-T/2}{T/\sqrt{12}}=\sqrt3\approx1.73
```

它与 $T$ 无关。也就是说，**只要统计量一直更新，持续上涨的序列在模型眼里永远停在同一个位置**，训练时见过一次就够了。如果统计量冻结在最后一段历史，第 $h$ 段的目标会随 $h$ 线性增大，很快超出训练范围。未来的真实值当然拿不到，所以 3.0 用自己预测的中位数去更新统计量，逐段向前推。骨干仍然只前向一次，迭代只发生在几个标量上，几乎不增加代价。

[▶ 动图：迭代 RevIN](../../demos/ts-iter-revin.html)

1. 橙点（冻结统计量）从 2.10 一路涨到 4.83，蓝点（更新统计量）始终在 1.85 到 2.10 之间。
2. 把“每段上涨多少”调到 0，两者重合。没有趋势就不需要这一步。
3. 把“模型输出偏低”调到 20%：写回的预测偏低，后面的统计量跟着偏低。它省掉了网络的重复前向，但**没有完全消除误差传播**。

**第 8 步：多预测一截再拼接**。每个 Token 输出 64 点，却只前进 32 点。重叠处的权重从 1 线性降到 0，前一段逐渐让位给后一段。

[▶ 动图：重叠预测的拼接](../../demos/ts-stitch.html)

1. 默认设置下，直接首尾相接在接缝处平均多跳 0.34，线性过渡只有 0.02。
2. 再看均方误差：0.070 对 0.079，过渡并没有更准。它解决的是连续性，不要当成提高精度的手段。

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

## 关键参数实验

用同样的小模型，扫描三个旋钮：是否随机遮头、输出段多长、输入段多长。

```python
import torch, torch.nn as nn
torch.set_num_threads(2)
def data(n, L):
    t = torch.arange(L).float(); per = 8 + 17*torch.rand(n, 1)
    return torch.sin(2*torch.pi*(t/per + torch.rand(n, 1))) + 0.1*torch.randn(n, L)
class Net(nn.Module):
    def __init__(s, p, h, d=64):
        super().__init__(); s.p, s.h = p, h; s.i, s.pos, s.o = nn.Linear(2*p, d), nn.Embedding(64, d), nn.Linear(d, h)
        lay = nn.TransformerEncoderLayer(d, 4, 2*d, 0., "gelu", batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(lay, 2, enable_nested_tensor=False)
    def forward(s, x, m):
        z = torch.cat([(x*(1-m)).unfold(1, s.p, s.p), m.unfold(1, s.p, s.p)], -1); n = z.shape[1]
        return s.o(s.enc(s.i(z) + s.pos(torch.arange(n)), mask=nn.Transformer.generate_square_subsequent_mask(n)))
def fit(p=8, h=16, rand=True, L=64):
    torch.manual_seed(0); net = Net(p, h); opt = torch.optim.Adam(net.parameters(), 2e-3)
    for _ in range(700):
        s = data(96, L + h); r = torch.randint(0, p, (96, 1)) if rand else torch.zeros(96, 1); m = (torch.arange(L) < r).float()
        y = torch.stack([s[:, p*(j+1):p*(j+1)+h] for j in range(L//p)], 1)
        l = (net(s[:, :L], m) - y).pow(2).mean(); opt.zero_grad(); l.backward(); opt.step()
    return net
@torch.no_grad()
def test(net, c, H=48, L=64):                                  # 只给最近 c 个点，预测 H 步
    torch.manual_seed(3); s = data(800, L + H); pad = (-c) % net.p; x = torch.cat([torch.zeros(800, pad), s[:, L-c:L]], 1)
    m = (torch.arange(c + pad) < pad).float().expand_as(x); y = []
    while sum(v.shape[1] for v in y) < H:
        o = net(x, m)[:, -1]; y.append(o); x = torch.cat([x, o], 1)[:, -L:]; m = torch.cat([m, torch.zeros_like(o)], 1)[:, -L:]
    return round((torch.cat(y, 1)[:, :H] - s[:, L:]).pow(2).mean().item(), 3)
a, b = fit(), fit(rand=False)
for c in (8, 12, 20, 32, 36, 64): print(f"历史 {c} 点：随机遮头 {test(a, c, 16)}，不遮 {test(b, c, 16)}")
for h in (4, 16, 48): print(f"输出段 {h}：预测 48 步的误差 {test(fit(h=h), 64)}")
for p in (4, 16): print(f"输入段 {p}：{test(fit(p=p), 64)}")
```

**随机遮头**（训练时每段 8 点，预测 16 步，噪声下限 0.01）：

| 测试时的历史长度 | 8 | 12 | 16 | 20 | 27 | 32 | 36 | 64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 随机遮头 | 0.187 | **0.058** | 0.046 | **0.027** | **0.022** | 0.023 | **0.020** | 0.018 |
| 不遮 | **0.083** | 0.292 | **0.030** | 0.094 | 0.053 | **0.020** | 0.035 | 0.017 |

不遮的模型在 8 的倍数上略好，在其他长度上误差高出 2 到 5 倍，因为左侧补齐的零它从没见过。遮头用一点点整数倍处的精度，换来了所有长度都可用。

**输出段与输入段**（预测 48 步）：

| 输出段 | 4 | 8 | 16 | 32 | 48 | | 输入段 | 2 | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MSE | 0.072 | 0.043 | **0.032** | 0.040 | 0.033 | | MSE | 0.038 | **0.028** | 0.032 | 0.055 | 0.070 |

- 输出段从 4 加到 16，误差降一半以上，再长就没有稳定的收益，与上面动图的结论相同。论文在 ETT 上测到的是到 128 仍单调下降。
- 输入段过长时变差，因为训练题目的数量是 $64/p$， $p=32$ 时每条序列只剩 2 道题。论文把 $p=16$ 和 $p=32$ 并列为最好，最后选 32，理由是训练快一倍。

## 实验结论

- 在 512 步的 ETT 任务上，输出段从 8 增加到 128，误差单调下降。
- 输入段取 16 或 32 最好。太短时语义不足，太长时有效训练样本变少。
- 零样本在 Monash 上与专门训练的 N-BEATS 处于同一显著性水平。注意是“不输”，不是“碾压”。
- 用 10% 的 ETT 数据微调后，误差比 GPT4TS 低 3%–18%。

**规模与代价**：论文训练了 1700 万、7000 万、2 亿三种参数量，误差随算力单调下降；2 亿参数的版本在 16 个 TPUv5e 核上约需 2 天。输入段 32、输出段 128，最长历史 512；周级数据的训练历史降到 256，月级及更粗的降到 64，因为真实序列没有那么长。

**零样本成绩的读法**（缩放 MAE 的几何平均，越低越好）：

| 基准 | TimesFM 零样本 | 对照 |
| --- | --- | --- |
| Monash，18 个数据集 | **0.685** | N-BEATS 0.701，llmtime 0.972 |
| Darts，8 条序列 | 0.577 | llmtime **0.488**，ARIMA 0.522 |
| ETT，8 个任务的平均 MAE | 0.36 | PatchTST 0.37，llmtime 0.45 |

Darts 只有 8 条序列，TimesFM 排在 ARIMA 之后，论文说差距在统计误差之内。序列少、周期清楚时，经典方法仍然值得先试。

## 自回归与一次输出

| | 自回归续写 | 一次输出整段 |
| --- | --- | --- |
| 代表 | TimesFM 1.0、Chronos 1 | [Toto 2.0](toto.md)、[TiRex](tirex.md)、[Chronos-2](chronos.md) |
| 长度灵活性 | 任意 | 任意，但超出训练范围会变差 |
| 误差累积 | 有 | 无 |
| 段与段的不确定性 | 需要采样多条路径 | 直接给出每点分位数，但没有联合分布 |

## 注意

图中是 1.0 的设定。3.0 的结构细节来自官方源码，训练数据和消融没有公开，所以无法判断每个改动各贡献多少。1.0 论文自己列出的局限是：只有点预测、不支持协变量、预训练成本高而很少调参。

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
