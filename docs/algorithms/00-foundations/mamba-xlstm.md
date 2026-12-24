# Mamba 与 xLSTM：不用注意力，怎样记住长历史

> **一句话**：注意力要保存全部历史，循环网络只留一个固定大小的状态。Mamba 让每个输入自己决定“写入还是跳过”，xLSTM 给老的 LSTM 换上指数门和矩阵记忆。

- 家族：基础构件
- 时间：Mamba 2023；xLSTM 2024
- 原文：[Mamba](https://arxiv.org/abs/2312.00752) · [xLSTM](https://arxiv.org/abs/2405.04517)

## 要解决什么问题

一位用户有 $T$ 条行为。每来一条新行为：

- **注意力**要与全部历史比较一次，计算量随 $T$ 增长，还要保存所有历史的键和值。
- **循环网络**只更新一个固定大小的状态，代价不变。

循环网络便宜，难点是**固定大小的状态该留下什么**。早期状态空间模型用固定的规则遗忘，对所有输入一视同仁；LSTM 虽有门，但容量小，又不能并行训练。

## 推导：Mamba

### 第一步：连续时间的状态

状态空间模型从一个微分方程出发：

```math
\frac{dh(t)}{dt}=A\,h(t)+B\,x(t),\qquad y(t)=C\,h(t)
```

$A$ 为负时，状态像漏水的桶：没有输入就逐渐衰减。

### 第二步：离散化，步长决定记多久

假设输入在一小段时间 $\Delta$ 内不变，方程有精确解：

```math
h_t=e^{\Delta A}h_{t-1}+A^{-1}(e^{\Delta A}-1)B\,x_t
```

取 $A=-1$， $B=1$，就是 $h_t=e^{-\Delta}h_{t-1}+(1-e^{-\Delta})x_t$。 $\Delta$ **同时控制忘掉多少旧的、写入多少新的**。

[▶ 动图：记忆像水桶：漏得多快，由步长决定](../../demos/ssm-decay.html)

1. 播放。大步长（1）紧跟输入，每 0.7 步忘掉一半；小步长（0.05）每 13.9 步忘掉一半，变化平缓。
2. 把小步长调到 0.01，半衰期变成 69.3 步，但它几乎什么也没写进去。
3. 固定步长只能二选一：反应快就记不久，记得久就写不进。

实际模型里每个通道有多个状态，衰减速度各不相同，可以同时保留快慢不同的记忆。

### 第三步：选择性，让输入决定步长

Mamba 的关键改动：

```math
\Delta_t=\mathrm{softplus}(W_\Delta x_t+b),\qquad B_t=W_Bx_t,\qquad C_t=W_Cx_t
```

$A$ 仍是固定参数。遇到重要输入， $\Delta_t$ 变大，状态被改写；遇到无关输入， $\Delta_t\to0$，于是 $e^{\Delta A}\to1$，状态原样保留，**相当于这个输入不存在**。

[▶ 动图：选择性：无关的输入，直接跳过](../../demos/ssm-select.html)

1. 播放。第 6 步是重要数值 0.90，之后全是噪声。固定步长最后记成 0.12，选择性步长记成 0.83。
2. 调整固定步长：0.02 时得 0.02，1.5 时得 0.45，都不对。
3. 把“识别重要输入的把握”降到 0.5，只记住 0.33；降到 0，与固定步长完全相同。**选择性有用的前提，是能从当前输入看出它是否重要**。

### 第四步：怎样算得快

参数随时间变化之后，不能再用卷积一次算完。但更新仍然是 $h_t=a_th_{t-1}+u_t$ 这种线性形式，可以用并行扫描在对数深度内完成。论文再配合针对显卡缓存的写法。本文的代码按顺序循环，只为说明原理。

## 推导：xLSTM

### 第一步：LSTM 的两个瓶颈

LSTM 的记忆更新是 $c_t=f_tc_{t-1}+i_tz_t$，门由 sigmoid 给出，最大是 1。于是：

- 一个新信息再重要，写入强度也不超过 1，**很难压过**已经累积很大的旧记忆。
- 记忆只是一个向量，**容量小**。

### 第二步：sLSTM，指数门加归一

把输入门换成 $i_t=e^{\tilde i_t}$，可以任意大；再记录权重总和 $n_t$，读出时相除：

```math
c_t=f_tc_{t-1}+i_tz_t,\qquad n_t=f_tn_{t-1}+i_t,\qquad h_t=o_t\,\frac{c_t}{n_t}
```

$c_t/n_t$ 是所有历史输入的**加权平均**。某一步的 $i_t$ 特别大，平均值就几乎等于那一步，旧内容立刻被取代。指数可能溢出，所以另设一个量 $m_t$，把两边同时除以同一个大数，结果不变。

### 第三步：mLSTM，记忆变成矩阵

```math
C_t=f_tC_{t-1}+i_t\,v_tk_t^\top,\qquad h_t=o_t\odot\frac{C_tq_t}{\max(|n_t^\top q_t|,1)}
```

写入“值 × 键”，用查询去取。它不使用上一步的输出 $h_{t-1}$，因此可以并行训练。这与 [线性注意力](linear-attention-deltanet.md) 的记忆表是同一种东西，多了指数门。

[▶ 动图：矩阵记忆：用键写进去，用键读出来](../../demos/ssm-matrix.html)

1. 播放。写入 5 对，全部读一遍，平均 98% 的符号正确。
2. 写入 8 对，降到 84%；16 对降到 77%。键互相重叠，读一个会带出别的。
3. 勾选“键之间尽量垂直”，8 对时恢复到 100%。8 维空间最多容纳 8 个互相垂直的键，**容量由维度决定**。
4. 写 16 对，把保留比例调到 0.7，平均只剩 63%：早写入的已经淡去。

### 第四步：混合使用

xLSTM 把两种块按比例堆叠。mLSTM 可并行、容量大；sLSTM 必须顺序计算，但擅长需要逐步推演状态的任务。

## 图解

```mermaid
flowchart TB
    Q{"历史怎样保存"} -->|"全部留下"| A["注意力<br/>代价随长度增长"]
    Q -->|"固定大小的状态"| R["循环"]
    R --> S["状态空间<br/>固定步长"] -->|"步长由输入决定"| M["Mamba"]
    R --> L["LSTM"] -->|"指数门 + 归一"| SL["sLSTM"]
    L -->|"矩阵记忆"| ML["mLSTM"]
    LA["线性注意力"] -.->|"同一种记忆表"| ML
    SL --> X["xLSTM"]
    ML --> X
```

## 手算例子

**选择性**。 $A=-1,B=1$，旧状态 0.9，新输入 −0.5。

- $\Delta=0.01$：保留 0.990，写入 0.010，新状态 $0.891-0.005=0.886$，几乎没变。
- $\Delta=3$：保留 0.050，写入 0.950，新状态 $0.045-0.475=-0.430$，几乎被改写。

**指数门**（遗忘门取 1）。旧输入 0.2 的权重 $e^0=1$，新输入 0.9 的 $\tilde i=3$，权重 20.1。

- $c=0.2+18.1=18.3$， $n=21.1$，读出 0.867，接近新输入。
- sigmoid 门最多是 1， $c$ 最多为 $0.2+0.9=1.1$，两者混在一起。

## 从零实现

```python
import sys, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1); L, V = 64, 8                                       # 序列长 64；8 种内容

def task(kind, n, g):
    """选择性记忆：大量无关内容里夹着 4 个带标记的，最后按顺序说出来。键值回忆：每一步给一对键值，配对每次都不同，最后问其中一个键。"""
    x = torch.randint(0, V, (n, L), generator=g); m = torch.zeros(n, L, dtype=torch.long)
    if kind == "选择性记忆": p = torch.rand(n, L - 4, generator=g).argsort(1)[:, :4].sort(1).values; m.scatter_(1, p, 1); y = x.gather(1, p); x[:, -4:] = 0; m[:, -4:] = 2; return x + V * m, y
    P = int(kind.split()[1]); k = torch.rand(n, 32, generator=g).argsort(1)[:, :P]; v = torch.randint(0, V, (n, P), generator=g); q = torch.randint(0, P, (n, 1), generator=g); return torch.stack([torch.cat([k, k.gather(1, q)], 1), torch.cat([v + 32, torch.full((n, 1), 40)], 1)], -1), v.gather(1, q)   # 32 种键
class SSM(nn.Module):
    """h_t = exp(ΔA) h_{t-1} + ΔB x_t。selective 时 Δ、B、C 由当前输入决定，否则是固定参数。"""
    def __init__(s, d, sel, N=8): super().__init__(); s.sel, s.N = sel, N; s.A = nn.Parameter(torch.arange(1, N + 1).float().log().repeat(d, 1)); s.D = nn.Linear(d, d); s.BC = nn.Linear(d, 2 * N); s.b, s.c = nn.Parameter(torch.randn(d, N) * .3), nn.Parameter(torch.randn(d, N) * .3); nn.init.uniform_(s.D.bias, math.log(math.expm1(.01)), math.log(math.expm1(.3)))
    def forward(s, x):
        D = F.softplus(s.D(x) if s.sel else s.D.bias.expand_as(x)); A = -s.A.exp(); B, C = s.BC(x).chunk(2, -1); h = 0; o = []
        for t in range(x.shape[1]):
            Bt, Ct = (B[:, t, None], C[:, t, None]) if s.sel else (s.b, s.c); dA = D[:, t, :, None] * A; h = dA.exp() * h + D[:, t, :, None] * Bt * x[:, t, :, None]; o.append((h * Ct).sum(-1))
        return torch.stack(o, 1)
class LSTM(nn.Module):
    """expo=True 是 sLSTM：输入门用指数，另设 n 做归一、m 防止溢出。"""
    def __init__(s, d, expo): super().__init__(); s.e = expo; s.w, s.r = nn.Linear(d, 4 * d), nn.Linear(d, 4 * d, bias=False)
    def forward(s, x):
        B, T, d = x.shape; h = c = x.new_zeros(B, d); n, m = x.new_ones(B, d), x.new_zeros(B, d); o = []; W = s.w(x)
        for t in range(T):
            z, i, f, q = (W[:, t] + s.r(h)).chunk(4, -1); z = z.tanh()
            if s.e: lf = F.logsigmoid(f + 2); m2 = torch.maximum(lf + m, i); a, b = (i - m2).exp(), (lf + m - m2).exp(); c = b * c + a * z; n = b * n + a; m = m2; h = q.sigmoid() * c / n
            else: c = torch.sigmoid(f + 2) * c + i.sigmoid() * z; h = q.sigmoid() * c.tanh()
            o.append(h)
        return torch.stack(o, 1)
class MLSTM(nn.Module):
    """记忆是矩阵：写入“值 × 键”，读出时用查询去乘。没有隐状态回流，因此可以并行。论文读出时还要归一，这里只用 m 防止溢出。"""
    def __init__(s, d, H=2): super().__init__(); s.H = H; s.p = nn.Linear(d, 3 * d); s.g = nn.Linear(d, 2 * H + d)
    def forward(s, x):
        B, T, d = x.shape; q, k, v = s.p(x).view(B, T, 3, s.H, -1).unbind(2); g = s.g(x); li, lf, og = g[..., :s.H], F.logsigmoid(g[..., s.H:2 * s.H] + 3), torch.sigmoid(g[..., 2 * s.H:]); C, m = 0., x.new_full((B, s.H), -1e9); o = []; ks = k.shape[-1]
        for t in range(T): m2 = torch.maximum(lf[:, t] + m, li[:, t]); a, b = (li[:, t] - m2).exp()[..., None], (lf[:, t] + m - m2).exp()[..., None]; C = b[..., None] * C + a[..., None] * v[:, t, :, :, None] * k[:, t, :, None]; m = m2; o.append((C @ (q[:, t] / ks ** .5)[..., None])[..., 0].flatten(1))
        return torch.stack(o, 1) * og
class Attn(nn.Module):
    def __init__(s, d): super().__init__(); s.a = nn.MultiheadAttention(d, 4, batch_first=True)
    def forward(s, x): T = x.shape[1]; return s.a(x, x, x, attn_mask=torch.triu(torch.ones(T, T, dtype=torch.bool), 1), need_weights=False)[0]
MIX = {"LSTM": lambda d: LSTM(d, False), "sLSTM（指数门）": lambda d: LSTM(d, True), "mLSTM（矩阵记忆）": MLSTM, "固定 SSM": lambda d: SSM(d, False), "选择性 SSM（Mamba）": lambda d: SSM(d, True), "注意力": Attn}
class Net(nn.Module):
    def __init__(s, mix, nv, d=48): super().__init__(); s.e = nn.Embedding(nv, d); s.p = nn.Embedding(L, d); s.m = nn.ModuleList([mix(d) for _ in range(2)]); s.f = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) for _ in range(2)]); s.n = nn.ModuleList([nn.LayerNorm(d) for _ in range(2)]); s.o = nn.Linear(d, V)
    def forward(s, x, k):
        h = (s.e(x) if x.dim() == 2 else s.e(x).sum(2)) + s.p(torch.arange(x.shape[1]))
        for n, m, f in zip(s.n, s.m, s.f): h = h + m(n(h)); h = h + f(h)
        return s.o(h[:, -k:])
def run(name, kind, seed, steps):
    torch.manual_seed(seed); m = Net(MIX[name], 26 if kind == "选择性记忆" else 41); opt = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=1e-2); g = torch.Generator().manual_seed(seed + 1); acc = {}
    for i in range(steps):
        for q in opt.param_groups: q["lr"] = 3e-3 * min(1, i / 50, 2.02 - 2 * i / steps)
        x, y = task(kind, 64, g); L_ = F.cross_entropy(m(x, y.shape[1]).flatten(0, 1), y.flatten()); opt.zero_grad(); L_.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
    with torch.no_grad(): x, y = task(kind, 2000, torch.Generator().manual_seed(9)); return (m(x, y.shape[1]).argmax(-1) == y).float().mean().item(), sum(p.numel() for p in m.parameters())
if __name__ == "__main__":
    for kind, steps in {"a": [("选择性记忆", 800)], "b": [("键值回忆 8 对", 2000), ("键值回忆 24 对", 2000)]}[sys.argv[1]]:
        for name in MIX: R = [run(name, kind, s, steps) for s in range(2)]; print(f"[{kind}] {name:16s} 参数 {R[0][1]:6d}  准确率 {np.mean([r[0] for r in R]):.3f}（{' / '.join(f'{r[0]:.3f}' for r in R)}）  瞎猜 0.125", flush=True)
```

单线程 CPU 上共约 1 小时，可用参数 a、b 分别运行。两个任务，每个模型两层、宽 48，2 个随机种子：

- **选择性记忆**（长 64）：60 个内容里有 4 个带标记，最后按顺序说出这 4 个。
- **键值回忆**：每一步给出一对“键 → 值”，配对每次都不同，最后给一个键，说出对应的值。分 8 对和 24 对两种。

瞎猜都是 0.125。

| 模型 | 参数 | 选择性记忆 | 键值回忆，8 对 | 键值回忆，24 对 |
| --- | --- | --- | --- | --- |
| LSTM | 61064 | 0.995 | 0.460 | 0.237 |
| sLSTM（指数门） | 61064 | 0.999 | 0.909 | 0.252 |
| mLSTM（矩阵记忆） | 43024 | 0.998 | 1.000 | 0.999 |
| 固定 SSM | 32392 | 0.550 | 0.339 | 0.239 |
| 选择性 SSM（Mamba） | 32392 | 0.994 | 0.995 | 0.946 |
| 注意力 | 42632 | 0.999 | 1.000 | 1.000 |

- **选择性是关键**。同样的结构和参数量，步长固定的状态空间模型在选择性记忆上只有 0.550，由输入决定后是 0.994。
- **固定 SSM 在键值回忆上等于没学会**。0.339 和 0.239 与 LSTM 在 24 对时接近，只相当于记住“出现过哪些值”，没有记住配对。
- **指数门有用，但向量记忆容量有限**。8 对时 sLSTM 0.909，LSTM 只有 0.460；到 24 对，sLSTM 也掉到 0.252。
- **矩阵记忆容量大得多**，24 对仍有 0.999，与注意力相同。
- **Mamba 在 24 对时是 0.946**，每个通道有 8 个状态，加上两层叠加，容量比 LSTM 大，但已开始出错。
- 这些是合成的小任务，只说明机制。注意力在这里全部接近满分，它的缺点是长序列的代价，而这组实验没有测量速度。

## 实验结论

- **Mamba 的记忆测试**：论文的选择性复制任务准确率 99.8%。归纳任务上，在长 256 的序列上训练，能外推到约一百万长。
- **语言模型**：论文平均多项选择准确率，14 亿参数 59.7，同规模的 Pythia 为 55.2；28 亿参数 63.3 对 59.1。
- **哪个改动最重要**：语言模型困惑度，都不选择时 10.93；只让 $\Delta$ 随输入变化 9.81；只让 $B$ 变 10.15；只让 $C$ 变 9.98；三者都变 8.71。**步长的贡献最大**。
- 对连续的音频信号，选择性不一定有益，论文自己也指出了这一点。
- **xLSTM**：在 SlimPajama 上训练 150 亿词元，困惑度 xLSTM 13.43，Mamba 13.70，Llama 14.25。从普通 LSTM 起步的消融里，加指数门之后困惑度降到 17.70，再加矩阵记忆降到 13.48。
- 规模变大之后差距缩小：13 亿参数、3000 亿词元时，困惑度为 8.89，对手是 9.14 和 9.44；下游任务平均准确率 58.48，对手最好 58.41，**几乎没有差别**。
- 代价：sLSTM 无法并行；论文承认 mLSTM 的实现仍比 FlashAttention 慢约 4 倍。

## 用在流失预测时

1. 行为流很长、又要在每条新行为到来时实时更新用户状态，循环类模型最合适：只存一个状态，不必重读历史。
2. 历史只有几十到几百条时，注意力的代价不是问题，[SASRec](../30-user-behavior/sasrec.md) 一类更简单。
3. 用户事件之间的时间间隔不等。 $\Delta$ 天然可以乘上真实的时间间隔，思路与 [不规则时间](../10-time-series/irregular-time.md) 一文相同；这是本文的建议，Mamba 论文没有这样做。

## 注意

1. 固定大小的状态一定会忘。需要精确找回很久以前的某一条记录时，注意力或检索更可靠。
2. $\Delta$ 的初始化决定初始的记忆长度，要按序列长度设置。
3. 自己写的顺序循环比官方实现慢得多，不能拿它的速度来评价算法。

## 在谱系中的位置

它与 [线性注意力与 Gated DeltaNet](linear-attention-deltanet.md) 解决同一个问题：那里的办法是改写记忆表中冲突的条目，Mamba 是控制写入的力度。[TiRex](../10-time-series/tirex.md) 把 xLSTM 用到时间序列预测。对照是 [Transformer](transformer.md)。

## 自测

1. Mamba 的 $\Delta_t$ 接近 0 时，为什么等于跳过当前输入？
2. sLSTM 为什么一定要除以 $n_t$？
3. 两种模型的状态都固定大小，为什么 mLSTM 更适合键值回忆？

<details>
<summary>参考答案</summary>

1. 保留系数 $e^{\Delta A}\to1$，写入系数 $\to0$，状态原样传到下一步。
2. 指数门没有上限，不归一数值会越来越大。相除之后得到加权平均，数值范围稳定，同时允许新输入压过旧内容。
3. 矩阵记忆以键为地址写入，能同时保存多对，读出时用查询定位。向量记忆只能把所有内容叠在一起。

</details>

## 参考资料

- Mamba：[arXiv:2312.00752](https://arxiv.org/pdf/2312.00752)
- xLSTM：[arXiv:2405.04517](https://arxiv.org/pdf/2405.04517)

---

上一篇：[线性注意力与 Gated DeltaNet](linear-attention-deltanet.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[BatchEnsemble](batchensemble.md)
