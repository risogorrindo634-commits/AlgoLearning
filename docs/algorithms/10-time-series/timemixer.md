# TimeMixer：多尺度分解再混合

> **一句话**：把同一条序列看成粗细不同的几个版本，季节从细到粗传，趋势从粗到细传。

- 家族：时间序列
- 时间：ICLR 2024
- 原文：[arXiv:2405.14616](https://arxiv.org/abs/2405.14616)

## 要解决什么问题

细粒度看得到周期波动，粗粒度看得到长期走向，单一尺度很难兼顾。

## 图解

```mermaid
flowchart TB
    X["原始序列"] --> S0["细尺度"]
    X --> S1["中尺度<br/>（平均下采样）"]
    X --> S2["粗尺度"]
    S0 & S1 & S2 --> D["每个尺度分解为<br/>季节项 + 趋势项"]
    D --> SE["季节项混合<br/>细 → 粗"]
    D --> TR["趋势项混合<br/>粗 → 细"]
    SE & TR --> P["PDM：过去信息混合<br/>可堆叠多层"]
    P --> F["FMM：每个尺度各出一个预测<br/>再相加"]
    F --> Y["未来预测"]
```

## 逐步拆解

### 1. 造出多个尺度

对历史 $x$ 做 $M$ 次平均池化，每次长度减半，得到 $x_0$（原始）、 $x_1$、……、 $x_M$（最粗）。历史 96、 $M=3$ 时，长度依次是 96、48、24、12。

**平均池化到底去掉了什么**。把 $k$ 个相邻点平均，独立噪声的方差变为原来的 $1/k$，周期为 $p$ 的正弦则乘上一个系数：

```math
\left|\frac{\sin(\pi k/p)}{k\sin(\pi/p)}\right|
```

以 $p=24$ 为例， $k=2$ 时为 0.99，几乎不变； $k=8$ 时约 0.83； $k=24$ 时恰好为 0，日周期完全消失。所以每个尺度天然只保留比自己采样间隔更慢的成分，“粗尺度看趋势”不是比喻，而是低通滤波的必然结果。

### 2. 分解

每个尺度用移动平均拆成两部分：趋势 $t_m=\text{MovingAvg}(x_m)$，季节 $s_m=x_m-t_m$。这一步没有可学习参数。论文也试过用傅里叶变换来分解，效果更差。

**窗口该取多长**。移动平均与上面的池化是同一个算子，长度为 $k$ 时，周期 $p$ 的波动保留 $\left|\frac{\sin(\pi k/p)}{k\sin(\pi/p)}\right|$。 $k$ 是 $p$ 的整数倍时恰好为 0，季节被完整剔除； $k$ 太短则漏进趋势，太长又会把趋势本身的弯折抹平。

[▶ 动图：移动平均的窗口怎么选](../../demos/ts-decomp-window.html)

1. 默认周期 24：窗口从 1 加到 25，残留比例从 100% 降到几乎 0，趋势误差同步降到最低。
2. 把周期改成 12：残留比例在窗口 13 和 25 处都接近 0，整数个周期都行。改成 36，默认的 25 就不够长了。Autoformer 与 TimeMixer 的常用默认值 25，是为小时级数据的日周期准备的，换数据时要跟着主周期改。
3. 把“趋势弯曲程度”调到 3，长窗口开始抹平弯折，误差不降反升。

### 3. PDM：两个相反的传递方向

```math
\begin{aligned}
s_m &\leftarrow s_m + \text{Down}(s_{m-1}), & m&=1\to M &&\text{（细到粗）}\\
t_m &\leftarrow t_m + \text{Up}(t_{m+1}), & m&=M-1\to 0 &&\text{（粗到细）}
\end{aligned}
```

`Down` 和 `Up` 都是沿**时间轴**的两层线性网络加 GELU，负责把一种长度映射成另一种长度。

- 大周期由小周期组成，例如一周的规律由每天的规律拼成，所以季节信息从细往粗汇总。
- 细尺度的趋势混着噪声，粗尺度的趋势更干净，所以趋势信息从粗往细指导。

[▶ 动图：多尺度分解](../../demos/ts-multiscale.html)

1. 播放到第 3 步，用移动平均提取的趋势与真实趋势比较，误差从细到粗为 0.59、0.30、0.24、0.26。最细的尺度最不可靠，所以趋势由粗向细传。
2. 第 4 步看季节项：细尺度保留完整波形，粗尺度几乎只剩零头，所以季节由细向粗传。
3. 把噪声调到 0，细尺度的趋势误差仍然不小：5 步的窗口没有覆盖 12 步的周期，季节漏进了趋势。**移动平均的窗口应当与周期匹配**。

### 4. FMM：每个尺度各自预测再相加

每个尺度有自己的线性预测器，把自己的长度映射到未来长度 $F$，所有结果求和。细尺度负责短期波动，粗尺度负责整体走势，互相补充。

[▶ 动图：每个尺度各出一份预测](../../demos/ts-mixer-forecast.html)

1. 数据的快周期是 8 步。每 16 步、每 8 步取一点时看不见它，误差停在 0.82 左右；加入每 4 步的尺度，降到 0.66；加入每 2 步的尺度，降到 0.51。
2. 再加入原始尺度，误差反而升到 0.74。48 个带噪声的输入只有 60 条训练数据，开始过拟合。
3. 把训练条数调到 400，加入最细尺度带来的损害只剩一点（0.386 升到 0.404）。

动图用的是逐级拟合残差的线性模型，TimeMixer 是联合训练的非线性网络，两者共同的道理是：**每个尺度都有自己擅长的频段，也有自己的过拟合风险**。

## 手算例子

$x=[2,4,6,8]$。

- 下采样一次： $[3,7]$。
- 若粗尺度预测未来两步均为 8（只看得到大方向），细尺度预测修正量 $[-1,+1]$，相加得到 $[7,9]$。

实际训练时各尺度的分工由数据决定，不会这么整齐，但作用方式相同。

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

def moving_avg(x, k=5):                                 # x: B, L
    return F.avg_pool1d(F.pad(x[:, None], (k//2, k//2), mode="replicate"), k, 1)[:, 0]

class TimeMixer(nn.Module):
    """单变量简化版：一层 PDM 加 FMM。"""
    def __init__(self, L, T, M=3):
        super().__init__()
        self.lens = [L // 2**m for m in range(M + 1)]
        mlp = lambda a, b: nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Linear(b, b))
        self.down = nn.ModuleList(mlp(self.lens[m-1], self.lens[m]) for m in range(1, M+1))
        self.up = nn.ModuleList(mlp(self.lens[m+1], self.lens[m]) for m in range(M))
        self.pred = nn.ModuleList(nn.Linear(l, T) for l in self.lens)

    def forward(self, x, parts=False):
        mu, sd = x.mean(1, keepdim=True), x.std(1, keepdim=True) + 1e-5
        xs = [(x - mu) / sd]
        for _ in self.lens[1:]:
            xs.append(F.avg_pool1d(xs[-1][:, None], 2)[:, 0])
        t = [moving_avg(v) for v in xs]; s = [v - w for v, w in zip(xs, t)]
        for m, f in enumerate(self.down, 1): s[m] = s[m] + f(s[m-1])           # 细 -> 粗
        for m in reversed(range(len(self.up))): t[m] = t[m] + self.up[m](t[m+1])  # 粗 -> 细
        ys = [p(a + b) for p, a, b in zip(self.pred, s, t)]
        return ys if parts else sum(ys) * sd + mu

def data(n):
    t = torch.arange(120.); ph = torch.rand(n, 1) * 24
    return torch.sin(2*torch.pi*(t+ph)/24) + 0.02*torch.randn(n, 1)*t + 0.1*torch.randn(n, 120)

torch.manual_seed(0); net = TimeMixer(96, 24); opt = torch.optim.Adam(net.parameters(), 1e-3)
for _ in range(600):
    d = data(128); loss = F.mse_loss(net(d[:, :96]), d[:, 96:]); opt.zero_grad(); loss.backward(); opt.step()
d = data(1000)
print("TimeMixer", F.mse_loss(net(d[:, :96]), d[:, 96:]).item())
print("重复昨天 ", F.mse_loss(d[:, 72:96], d[:, 96:]).item())
```

## 关键参数实验

论文说“细到粗传季节、粗到细传趋势”是最好的方向。我们在两种合成数据上检验：一种是慢变化与日波动**相加**，另一种是慢变化决定日波动的**幅度**，即相乘。

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(2)
def mavg(x, k): return F.avg_pool1d(F.pad(x[:, None], (k//2, k//2), mode="replicate"), k, 1)[:, 0]

class Mixer(nn.Module):
    def __init__(s, L=96, T=24, M=3, k=25, season="细到粗", trend="粗到细", fmm=True):
        super().__init__(); s.M, s.k, s.season, s.trend, s.fmm = M, k, season, trend, fmm
        n = [L // 2**m for m in range(M + 1)]
        mlp = lambda a, b: nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Linear(b, b))
        s.f = nn.ModuleDict({w: nn.ModuleList([mlp(n[m], n[m+1]) if d == "细到粗" else mlp(n[m+1], n[m]) for m in range(M)])
                             for w, d in (("s", season), ("t", trend)) if d})
        s.pred = nn.ModuleList(nn.Linear(a, T) for a in n)
    def mix(s, v, w, d):
        if d == "细到粗":
            for m in range(s.M): v[m+1] = v[m+1] + s.f[w][m](v[m])              # 传下去的是已经混合过的结果
        elif d == "粗到细":
            for m in reversed(range(s.M)): v[m] = v[m] + s.f[w][m](v[m+1])
        return v
    def forward(s, x):
        mu, sd = x.mean(1, keepdim=True), x.std(1, keepdim=True) + 1e-5; xs = [(x - mu)/sd]
        for _ in range(s.M): xs.append(F.avg_pool1d(xs[-1][:, None], 2)[:, 0])
        t = [mavg(v, min(s.k, v.shape[1]//2*2 - 1)) for v in xs]
        se = s.mix([a - b for a, b in zip(xs, t)], "s", s.season); t = s.mix(t, "t", s.trend)
        ys = [p(a + b) for p, a, b in zip(s.pred, se, t)]
        return (sum(ys) if s.fmm else ys[0]) * sd + mu

def make(n, seed, kind):
    torch.manual_seed(seed); t = torch.arange(120.); r = lambda: torch.rand(n, 1)
    slow = torch.sin(2*torch.pi*(t/(100 + 100*r()) + r()))                       # 慢变化
    amp = 1 if kind == "相加" else 1 + torch.tanh(3*slow)                        # 相乘：慢变化决定日波动的幅度
    return amp*torch.sin(2*torch.pi*(t/24 + r())) + slow + 0.4*torch.randn(n, 120)

def run(kind, n, seed=0, **k):
    tr, te = make(n, 1, kind), make(2000, 2, kind); torch.manual_seed(seed)
    net = Mixer(**k); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    for _ in range(800):
        d = tr[torch.randint(0, n, (64,))]; loss = F.mse_loss(net(d[:, :96]), d[:, 96:]); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return round(F.mse_loss(net(te[:, :96]), te[:, 96:]).item(), 3)

for name, k in (("完整", {}), ("方向对调", dict(season="粗到细", trend="细到粗")), ("不混合", dict(season=None, trend=None))):
    print(name, [run(kind, n, **k) for kind, n in (("相加", 400), ("相乘", 400), ("相乘", 4000))])
```

三个种子平均的测试 MSE：

| 版本 | 相加，400 条 | 相乘，400 条 | 相乘，4000 条 |
| --- | --- | --- | --- |
| 完整 | 0.399 | 0.519 | 0.362 |
| 两个方向对调 | 0.302 | **0.426** | **0.314** |
| 不混合 | 0.301 | 0.554 | 0.502 |
| 去掉季节混合 | 0.300 | 0.465 | 0.412 |
| 去掉趋势混合 | 0.406 | 0.536 | 0.366 |
| 只用最细尺度预测 | **0.291** | 0.457 | 0.398 |
| $M=0$，只剩一个线性层 | 0.295 | 0.543 | 0.501 |

这张表与论文的结论**不完全一致**，值得仔细看：

- **数据可加时，多尺度混合有害**。最优预测本来就是线性的， $M=0$ 的单个线性层已经够用，混合网络多出的参数只会过拟合。
- **数据相乘时，混合才有价值**：不混合 0.502，完整 0.362。幅度信息在慢变化里，波形在日波动里，要靠非线性把两者相乘，这是逐尺度的线性头做不到的。
- **方向没有普适的优劣**。我们的数据上对调更好，因为“慢变化决定日波动的幅度”恰好需要把粗尺度的信息送给季节项。论文在自己的数据集上得到相反的结果。把方向当成要在验证集上选的超参数，比当成定律更稳妥。

## 实验结论

- 历史统一为 96 时，Weather 的 MSE 为 0.240（PatchTST 0.265），Solar 为 0.216（PatchTST 0.287），ECL 为 0.182（PatchTST 0.216）。
- 各模型都做完超参搜索后差距缩小，例如 Weather 是 0.222 对 0.241。
- 消融（M4 数据集 SMAPE，越低越好）：

| 版本 | SMAPE |
| --- | --- |
| 完整模型 | **11.723** |
| 不做分解 | 11.975 |
| 去掉整个 PDM | 12.468 |
| 去掉 FMM | 12.503 |
| 去掉趋势混合 | 12.911 |
| 两个方向对调 | 13.012 |
| 去掉季节混合 | 13.051 |

M4 上方向对调后比完全不混合还差。但把论文同一张表的另外两个数据集也列出来，图景更复杂：

| 版本 | PEMS04（MAE） | ETTm1（MSE） |
| --- | --- | --- |
| 完整模型 | **19.21** | **0.390** |
| 不做分解，只从细到粗混合 | 21.51 | 0.395 |
| 去掉整个 PDM | 24.87 | 0.405 |
| 去掉 FMM | 21.67 | 0.402 |
| 去掉季节混合 | 24.49 | 0.411 |
| 两个方向对调 | 22.27 | 0.412 |

PEMS04 上，方向对调（22.27）明显好于不混合（24.87）；ETTm1 上各版本只差 1%–6%。可以确定的是完整模型在三个数据集上都最好，至于每个部件贡献多少，要看数据。

**速度是它更稳固的优势**。历史从 192 加到 3072 时，TimeMixer 的显存从 1003 MiB 增到 1411 MiB，每步从 0.007 秒增到 0.016 秒；PatchTST 从 1919 MiB 增到 16119 MiB，从 0.018 秒增到 0.094 秒。

## 关键参数怎么设

| 参数 | 论文的设置 | 说明 |
| --- | --- | --- |
| 尺度数 $M$ | 长期预测 3，短期预测 1 | 预测越长，粗尺度越有用；历史必须够长，每加一个尺度就减半 |
| 层数 | 长期 2，PEMS 5，M4 为 4 | 论文以 2 层作为精度与速度的折中 |
| 宽度 | 多数为 16 或 32，PEMS 与 Solar 为 128 | 参数集中在时间轴的线性层，宽度可以很小 |
| 分解窗口 | 常用实现默认 25 | 应与数据的主周期匹配，见上面的动图 |
| 学习率 | 长期 $10^{-2}$，PEMS $10^{-3}$ | 明显高于 Transformer 类模型 |

论文附录承认的局限：线性混合层的参数随历史长度增长，历史很长时会变大；只研究了时间方向的混合；没有理论上的最优性分析。

## 对比

| | TimeMixer | [PatchTST](patchtst.md) | [TTM](ttm.md) |
| --- | --- | --- | --- |
| 多尺度 | 显式多条序列 | 只有一种 Patch 大小 | 逐层改变 Patch 粒度 |
| 先验 | 趋势与季节可加 | 几乎没有 | 几乎没有 |
| 是否预训练通用 | 否 | 可以自监督 | 是 |

历史只有 12 步时，三次减半后只剩 1 步，多尺度没有意义，最多用两个尺度。

## 注意

整个模型基本由 MLP 构成，速度快。但趋势与季节的分解方式是预设的，历史很短时尺度层数会受限。

## 在谱系中的位置

同样走轻量 MLP 路线的是 [TTM](ttm.md)。

## 自测

1. 为什么趋势要从粗往细传，而不是反过来？
2. 历史 96 步、日周期 24 步，下采样 5 次还合适吗？
3. 消融里“两个方向对调”比去掉整个 PDM 还差，怎样理解？

<details>
<summary>参考答案</summary>

1. 趋势是宏观信息，粗尺度噪声小、看得更清楚，用它指导细尺度更可靠。细尺度的趋势混有大量波动。
2. 不合适。第 5 次后只剩 3 个点，每点覆盖 32 步，已经超过一个周期，既看不见周期，也没有足够的点描述趋势。
3. 对调后，细尺度的噪声被送进粗尺度的趋势，粗尺度残缺的周期又去改写细尺度的季节，等于主动注入错误信息。完全不混合至少不会互相污染。

</details>

## 参考资料

- 论文：[arXiv:2405.14616](https://arxiv.org/pdf/2405.14616)。混合公式见式 4、5，消融见表 5。
- 官方代码：[kwuking/TimeMixer](https://github.com/kwuking/TimeMixer)
- 分解方法的来源 Autoformer：[arXiv:2106.13008](https://arxiv.org/abs/2106.13008)

---

上一篇：[iTransformer](itransformer.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TimeXer](timexer.md)
