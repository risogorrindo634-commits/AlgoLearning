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

[▶ 动图：归一化沿着哪个方向做](../../demos/ts-layernorm.html)

1. 第 2 步沿时刻归一化：气压的数值永远最大，减均值后它恒等于 1.41，另外两个恒为 −0.7 左右，波动只剩千分之几。**模型看到的几乎是常数**。
2. 第 3 步沿变量归一化：三条曲线回到同一量级，第 20 步的抬升清楚可见。
3. 把“变化”切到只有气温升高，结论不变。问题不在于变化是否同步，而在于量纲不同的数不该放在一起求均值。

论文的数据事先做过全局标准化，量纲差异没有动图里这么极端。但只要各变量随后的水平发生漂移，同样的混淆就会出现。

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

**跨变量注意力究竟换来了什么**。最简单的情形： $k$ 个变量共享同一条看不见的主线 $f$，各自带独立噪声，即 $x_i=f+\varepsilon_i$， $\mathrm{Var}(\varepsilon_i)=\sigma^2$。只看自己，对 $f$ 的观测方差是 $\sigma^2$。若注意力能认出同组的变量并平均，方差降为：

```math
\mathrm{Var}\Big(\frac1k\sum_{i=1}^k x_i-f\Big)=\frac{\sigma^2}{k}
```

认人靠的是上面的相关系数：同组的内积约为 $\frac{\mathrm{Var}(f)}{\mathrm{Var}(f)+\sigma^2}$，异组约为 0，softmax 把权重集中到同组。这个过程没有用到变量编号，所以对没见过的变量同样有效。代价也写在式子里：如果没有同伴（ $k=1$），注意力仍要给无关变量分一点权重，等于额外引入噪声。下面的实验会同时看到这两面。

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

## 关键参数实验

24 个变量分成 4 组，组内共享一条主线，各自加噪声，目标是预测主线的未来 12 步。比较三种 Token：每个时刻一个（传统做法）、每个变量一个但互不交流（通道独立）、每个变量一个且互相注意（iTransformer）。

```python
import torch, torch.nn as nn
torch.set_num_threads(2)
L, H, G, K = 48, 12, 4, 6                                   # 4 组、每组 6 个变量
def batch(n, k=K):
    f = torch.randn(n, G, L + H + 20).cumsum(-1)
    f = f - nn.functional.avg_pool1d(f, 41, 1, 20, count_include_pad=False)          # 去掉漂移，留下几十步的起伏
    f = f[..., 10:-10] / f.std(-1, keepdim=True)
    f = f.repeat_interleave(k, 1); x = f + 0.8*torch.randn_like(f)       # 每个变量 = 主线 + 自己的噪声
    return x[..., :L].transpose(1, 2), f[..., L:].transpose(1, 2)

class Net(nn.Module):
    def __init__(self, kind, N, d=48):
        super().__init__(); self.kind = kind; t = kind == "时刻"
        lay = nn.TransformerEncoderLayer(d, 4, 2*d, 0., "gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(lay, 2, enable_nested_tensor=False)
        self.emb, self.head = nn.Linear(N if t else L, d), nn.Linear(L*d if t else d, N*H if t else H)
        self.pos = nn.Parameter(torch.zeros(L, d))
    def forward(self, x):                                   # x: B, L, N
        B, _, N = x.shape
        if self.kind == "时刻": return self.head(self.enc(self.emb(x) + self.pos).flatten(1)).view(B, H, N)
        z = self.emb(x.transpose(1, 2))
        z = self.enc(z.flatten(0, 1)[:, None]).view(B, N, -1) if self.kind == "独立" else self.enc(z)
        return self.head(z).transpose(1, 2)

def fit(kind):
    torch.manual_seed(0); net = Net(kind, G*K); opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(500):
        x, y = batch(64); loss = (net(x) - y).pow(2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()
@torch.no_grad()
def test(net, k=K, perm=False):
    torch.manual_seed(99); x, y = batch(500, k)
    if perm: p = torch.randperm(x.shape[-1]); x, y = x[..., p], y[..., p]
    return round((net(x) - y).pow(2).mean().item(), 3)

nets = {k: fit(k) for k in ("时刻", "独立", "变量")}
for k, n in nets.items(): print(k, "正常", test(n), "打乱变量顺序", test(n, perm=True))
for k in (1, 2, 4, 12): print(f"测试时每组 {k} 个变量：变量 Token {test(nets['变量'], k)}，通道独立 {test(nets['独立'], k)}")
```

| Token | 正常 | 测试时打乱变量顺序 |
| --- | --- | --- |
| 时刻 | 0.596 | 0.818 |
| 变量，互不交流 | 0.640 | 0.640 |
| 变量，互相注意 | **0.595** | **0.595** |

时刻 Token 也学会了合并同组变量，但它把“第几列属于哪一组”写死在了投影矩阵里。列的顺序一变，误差立刻恶化到最差。变量 Token 靠内容认人，不受影响。

训练时每组固定 6 个变量，测试时改变个数：

| 每组变量数 | 1 | 2 | 4 | 6 | 12 |
| --- | --- | --- | --- | --- | --- |
| iTransformer | 0.664 | 0.635 | 0.602 | 0.595 | **0.584** |
| 通道独立 | **0.636** | 0.640 | 0.637 | 0.640 | 0.640 |

同伴越多，误差越低，而且不用重新训练，与 $\sigma^2/k$ 的方向一致。没有同伴时则输给通道独立，这就是推导里说的代价。**先画一张相关系数热图，再决定要不要跨变量注意力**，比直接换模型更省事。

## 实验结论

历史统一为 96，四个预测长度取平均的 MSE：

| 数据集 | 变量数 | iTransformer | PatchTST |
| --- | --- | --- | --- |
| Traffic | 862 | **0.428** | 0.481 |
| ECL | 321 | **0.178** | 0.216 |
| Solar | 137 | **0.233** | 0.270 |
| Weather | 21 | 0.258 | 0.259 |

变量越多、关联越强，优势越明显；Weather 只有 21 个变量，几乎打平。这个趋势比单个数字更值得记住。（ECL 的 PatchTST 数字取自 TimeMixer 论文同设置的表格。）

**把注意力和 FFN 拆开换位置**（四个预测长度的平均 MSE，论文表 3）：

| 变量方向 | 时间方向 | ECL | Traffic | Weather | Solar |
| --- | --- | --- | --- | --- | --- |
| 注意力 | FFN（iTransformer） | **0.178** | **0.428** | 0.258 | **0.233** |
| 注意力 | 注意力 | 0.193 | 0.913 | 0.255 | 0.261 |
| FFN | 注意力（接近传统做法） | 0.202 | 0.863 | 0.258 | 0.285 |
| FFN | FFN | 0.182 | 0.599 | **0.248** | 0.269 |
| 注意力 | 无 | 0.193 | 0.461 | 0.265 | 0.261 |
| 无 | FFN | 0.189 | 0.456 | 0.261 | 0.258 |

- 时间方向只要用注意力，Traffic 就崩到 0.86 以上。时间方向更需要的是逐变量的 FFN。
- “无 / FFN”这一行其实就是通道独立的 MLP，它只比完整模型差 1%–11%。**大部分功劳来自“整段历史压成一个 Token”**，跨变量注意力是在此之上的增量。
- Weather 上全 FFN 反而最好，与变量少、依赖弱的直觉一致。

**倒置可以套在别的注意力上**：把 Reformer、Informer、Flowformer、Flashformer 倒过来用，平均 MSE 分别降低 36.1%、28.5%、16.8%、32.2%，原版 Transformer 降低 38.9%。这说明收益来自换轴，而不是某种特定的注意力。

## 用在用户行为宽表上

一个用户 12 周、346 列的面板，正好对应 $L=12$、 $N=346$。每一列的 12 周轨迹压成一个 Token，再让列与列交互，注意力规模是 $346^2$，远小于把格子全部展平后的 $4152^2$。代价是用一个线性层处理 12 步历史，若要逐周自回归预训练，还需要改造成因果形式。

## 使用前先看这几条

- **学习率要重调**：论文附录指出，变量多的数据集（ECL、Traffic）对学习率最敏感，层数和宽度并不是越大越好。
- **变量极多时抽样训练**：每个批次只用 20% 的变量，论文在 ECL、Traffic、Solar 上精度基本不变，显存大幅下降；推理时仍用全部变量。
- **库里的默认规模偏大**：NeuralForecast 的默认是宽 512、FFN 2048、2 层。用户面板只有十几步历史，宽 32 到 64 通常足够。
- **没有显式的趋势处理**：输入先做实例归一化，预测完再还原，漂移剧烈时要配合 [RevIN 与 SAN](../60-optimization-transfer/revin-san.md) 一类的方法。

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
