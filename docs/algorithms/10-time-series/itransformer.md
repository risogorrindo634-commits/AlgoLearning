# iTransformer：把变量当成 Token

> **一句话**：把坐标轴倒过来，一个变量的整段历史是一个 Token，注意力用来看变量之间的关系。

- 家族：时间序列
- 时间：ICLR 2024
- 原文：[arXiv:2310.06625](https://arxiv.org/abs/2310.06625)

## 要解决什么问题

传统做法把同一时刻的所有变量揉成一个 Token，含义不同的量被混在一起，注意力图也难以解释。

## 图解

```mermaid
flowchart TB
    X["输入：T 个时刻 × F 个变量"] --> INV["转置"]
    INV --> V1["变量 1 的整段历史"] --> E1["Token 1"]
    INV --> V2["变量 2 的整段历史"] --> E2["Token 2"]
    INV --> VF["变量 F 的整段历史"] --> EF["Token F"]
    E1 & E2 & EF --> A["变量间自注意力<br/>谁和谁相关"]
    A --> F["FFN<br/>逐变量提炼时间模式"]
    F --> Y["每个变量各自输出未来"]
```

## 换个方向，职责全变

### 1. 同样的组件，换了作用对象

iTransformer 没有发明新模块，只是把输入转置。各组件的职责随之改变：

| 组件 | 传统时序 Transformer | iTransformer |
| --- | --- | --- |
| Token | 某一时刻的所有变量 | 某一变量的整段历史 |
| 注意力 | 时刻与时刻 | 变量与变量 |
| FFN | 加工一个时刻 | 从一条序列里提炼时间特征 |
| LayerNorm | 把同一时刻的不同变量归一，会混淆量纲 | 在每个变量内部归一，相当于处理非平稳 |
| 位置编码 | 必须有 | 不需要，时间顺序由线性层各输入位的权重承担 |

第四行常被忽略：传统做法在归一化时把温度和气压放在一起算均值，这本身就在引入噪声。

### 2. 计算过程

```math
h_n^{(0)} = \mathrm{Linear}(X_{:,n}), \quad
H^{(l+1)} = \mathrm{TrmBlock}(H^{(l)}), \quad
\hat Y_{:,n} = \mathrm{Linear}(h_n^{(L)})
```

$X_{:,n}$ 是第 $n$ 个变量长度为 $T$ 的历史。注意力分数矩阵的形状是 $N\times N$， $N$ 是变量数。论文验证了浅层注意力图接近历史序列的相关性，深层逐渐接近未来序列的相关性。

**为什么注意力图会像相关系数矩阵**。设每个变量的历史已归一化为均值 0、方差 1 的向量 $\tilde x_m$。若先忽略可学习的投影，变量 $m$ 与 $n$ 的内积是：

```math
\frac1T\tilde x_m^\top\tilde x_n=\frac1T\sum_t\tilde x_{m,t}\tilde x_{n,t}=\mathrm{corr}(x_m,x_n)
```

即皮尔逊相关系数。加上投影 $W_Q,W_K$ 后，变成 $\tilde x_m^\top W_QW_K^\top\tilde x_n$，也就是“先对两条序列各做一次可学习的变换，再算相关”。变换可以是平移，因此它有能力发现错位的关系，只是需要数据来学。

[▶ 动图：倒置 Token](../../demos/ts-inverted.html)

1. 播放到最后一步，“登录”与“时长”的内积为 0.93，与“投诉”为 −0.87。
2. 把“付费滞后消息几周”从 0 调到 2，两者的内积从 0.96 跌到接近 0。数据里的关系没有变弱，只是同周对齐的内积看不见它。

### 3. 两个附带的好处

- **可以只用部分变量训练**。Token 个数可变，每个批次随机抽一部分变量，推理时用全部变量，内存大幅下降，误差相近。
- **可以用到没见过的变量上**。只用 20% 的变量训练，直接预测其余变量，误差增加小于通道独立的 Transformer。

### 4. 它的软肋

- 单变量时注意力只剩一个 Token，模型退化成堆叠的线性预测器，论文自己也指出了这一点。
- 一条线性层把 $T$ 步压成向量， $T$ 固定，局部模式（比如一个尖峰出现在哪天）不容易表达。
- 注意力是 $O(N^2)$。Traffic 有 862 个变量，此时可能比按时间做注意力更慢。

[▶ 动图：三种 Token 的代价](../../demos/ts-token-cost.html)

切换四种数据比较代价。用户周面板（12 周 × 346 列）里，变量 Token 每层要算约 12 万个分数，Patch 加通道独立只要 3114 个。Traffic 有 862 个变量，倒置后的代价也比按时刻做注意力更高。选 Token 时先问“要发现哪种关系”，再看能否负担。

## 手算例子

3 天、2 个变量： $`X=\begin{bmatrix}1&10\\2&20\\3&30\end{bmatrix}`$。

- 传统 Token：3 个，分别是 $[1,10],[2,20],[3,30]$。
- 倒置 Token：2 个，分别是 $[1,2,3]$ 和 $[10,20,30]$。

归一化后两个倒置 Token 完全相同，注意力立刻能看出它们同步变化。传统 Token 要跨 3 个时刻才能推断出这一点。

## 从零实现

```python
import torch, torch.nn as nn

class ITransformer(nn.Module):
    def __init__(self, L, T, d=64, heads=4, layers=2):
        super().__init__()
        self.embed = nn.Linear(L, d)                        # 整段历史 -> 一个 Token
        layer = nn.TransformerEncoderLayer(d, heads, 2*d, 0.1, "gelu", batch_first=True)
        self.enc, self.head = nn.TransformerEncoder(layer, layers), nn.Linear(d, T)

    def forward(self, x):                                   # x: B, L, N
        mu, sd = x.mean(1, keepdim=True), x.std(1, keepdim=True) + 1e-5
        z = self.embed(((x - mu) / sd).transpose(1, 2))     # B, N, d
        return self.head(self.enc(z)).transpose(1, 2) * sd + mu

torch.manual_seed(0)
net = ITransformer(96, 24).eval(); x = torch.randn(2, 96, 7); y = net(x)
perm = torch.randperm(7)
print(torch.allclose(net(x[..., perm]), y[..., perm], atol=1e-5))   # True：与变量顺序无关
print(net(torch.randn(2, 96, 50)).shape)                            # 变量数可以改变

# 需要跨变量信息的任务：变量 1 的未来等于变量 0 的过去
def batch(n=256):
    a = torch.randn(n, 24); b = torch.randn(n, 24)
    return torch.stack([a, b], -1), a                       # 预测 b 的未来 = a
net = ITransformer(24, 24); opt = torch.optim.Adam(net.parameters(), 2e-3)
for _ in range(400):
    x, y = batch(); loss = (net(x)[..., 1] - y).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
print("误差", round(loss.item(), 3), "（只看自己时最低约为 1.0）")
```

最后的小实验是通道独立模型**原理上做不到**的任务：变量 1 的未来完全由变量 0 决定。

## 实验结论

历史统一为 96，四个预测长度取平均的 MSE：

| 数据集 | 变量数 | iTransformer | PatchTST |
| --- | --- | --- | --- |
| Traffic | 862 | **0.428** | 0.481 |
| ECL | 321 | **0.178** | 0.216 |
| Solar | 137 | **0.233** | 0.270 |
| Weather | 21 | 0.258 | 0.259 |

变量越多、关联越强，优势越明显；Weather 只有 21 个变量，几乎打平。这个趋势比单个数字更值得记住。（ECL 的 PatchTST 数字取自 TimeMixer 论文同设置的表格。）

## 用在用户行为宽表上

一个用户 12 周、346 列的面板，正好对应 $L=12$、 $N=346$。每一列的 12 周轨迹压成一个 Token，再让列与列交互，注意力规模是 $346^2$，远小于把格子全部展平后的 $4152^2$。代价是用一个线性层处理 12 步历史，若要逐周自回归预训练，还需要改造成因果形式。

## 注意

时间顺序被压进一次线性映射，细粒度的时间动态较弱。变量数很大时，F×F 注意力同样昂贵。

## 在谱系中的位置

与 [PatchTST](patchtst.md) 正好互补；[TimeXer](timexer.md) 尝试把两种 Token 放在同一个模型里。

## 自测

1. 如果打乱变量的排列顺序，iTransformer 的预测会变吗？
2. 为什么 iTransformer 不加位置编码，却没有丢掉时间顺序？
3. 变量数从 7 增加到 862，注意力的计算量变为多少倍？

<details>
<summary>参考答案</summary>

1. 不会改变每个变量自己的预测，只是输出顺序跟着变。它没有给变量加位置编码，注意力对顺序不敏感。
2. 每个时刻对应线性层的一个固定输入位，不同位置有不同权重，顺序由权重区分。变量之间本来就没有顺序，所以 Token 不需要位置。
3. 按平方增长，约 $(862/7)^2\approx15000$ 倍。可以训练时随机抽变量，或改用稀疏、低秩注意力。

</details>

## 参考资料

- 论文：[arXiv:2310.06625](https://arxiv.org/pdf/2310.06625)。组件职责见第 3 节，消融见表 3，变量泛化见 4.2 节。
- 官方代码：[thuml/iTransformer](https://github.com/thuml/iTransformer)

---

上一篇：[PatchTST](patchtst.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TimeMixer](timemixer.md)
