# DLinear：一层线性，检验你是否真的需要 Transformer

> **一句话**：把历史拆成趋势和季节，各用一个线性层直接写出未来，就胜过了当时的一批长期预测 Transformer。

- 家族：时间序列
- 时间：2022，AAAI 2023
- 原文：[arXiv:2205.13504](https://arxiv.org/abs/2205.13504)

## 要解决什么问题

2020 到 2022 年，Informer、Autoformer、FEDformer 等模型不断刷新长期预测的成绩。这篇论文提出两个质疑：

1. 自注意力对顺序不敏感，靠位置编码勉强补上。而时间序列的单个点没有含义，**信息几乎全在顺序里**。
2. 这些论文的基线大多是一步一步滚动预测的，误差会累积。Transformer 一次输出全部未来。那么提升来自 Transformer，还是来自“一次输出”？

检验办法很直接：构造一个最简单的“一次输出”模型。

## 推导

### 第一步：一个矩阵

历史 $x\in\mathbb R^L$，未来 $\hat y\in\mathbb R^H$：

```math
\hat y=Wx,\qquad W\in\mathbb R^{H\times L}
```

$W$ 的第 $h$ 行就是“预测未来第 $h$ 步时，每个历史时刻各抄多少”。所有变量共用这个矩阵，变量之间不交流。

### 第二步：DLinear，先拆再预测

```math
t=\mathrm{MovingAvg}(x),\qquad s=x-t,\qquad \hat y=W_tt+W_ss
```

滑动窗口为 25，两端用边缘值补齐。

[▶ 动图：DLinear 的一次预测](../../demos/dlin-decomp.html)

1. 播放，依次看滑动平均、剩余的季节部分、两部分各自的预测、相加后的结果。误差 0.078，照抄昨天是 0.107。
2. 把滑动窗口从 3 调到 49，误差分别是 0.077 和 0.078，几乎没变。

第二点并非偶然。滑动平均本身就是一个矩阵 $M$，所以

```math
W_tMx+W_s(I-M)x=\big[W_tM+W_s(I-M)\big]x
```

DLinear **能表达的函数与单个线性层完全相同**，拆分没有增加表达能力。它改变的是训练：两个矩阵各自负责一种频率，梯度下降走的路径不同，在趋势明显的数据上更容易学好。

### 第三步：NLinear，减去最后一个值

```math
\hat y=W(x-x_L)+x_L
```

训练和测试的整体水平不同时，直接用 $Wx$ 会产生偏差。减去最后一个值，等于只学“相对现在变化多少”。这是 [RevIN](../60-optimization-transfer/revin-san.md) 最简单的形式。

### 权重可以直接读

[▶ 动图：把权重画出来，就是一份“抄哪几个小时”的清单](../../demos/dlin-weights.html)

1. 播放，目标从未来第 1 小时移到第 24 小时。
2. 橙色柱子是与目标同一钟点的历史时刻，权重合计从 0.28 升到 0.86。离现在越远，越依赖周期。
3. 把“水平漂移”从 0 调到 0.2，全部权重的合计从 0.46 升到 0.87。水平稳定时，模型会把预测往平均值收缩；水平会漂移时，它必须跟着历史的水平走，权重合计就要接近 1。

## 历史越长越好吗

一个合格的时序模型，看到更长的历史应当预测得更准。论文发现线性模型确实如此，而多数 Transformer 的误差不变甚至上升，说明它们没有真正利用长历史。

但线性模型也不是无条件受益，因为参数量与窗口长度成正比：

[▶ 动图：历史看得越长越好吗](../../demos/dlin-window.html)

1. 默认 2000 条训练样本。周期是 48，窗口从 24 加到 48，误差从 0.517 骤降到 0.327：终于看到了一个完整周期。
2. 继续加长到 144，测试误差反而回到 0.416，训练误差仍在下降。这是过拟合。
3. 把样本数降到 400，最好的窗口仍是 48，但 144 步时训练误差只有 0.174，测试误差是 0.425，过拟合更明显。

## 图解

```mermaid
flowchart LR
    X["历史 L 步"] --> M["滑动平均<br/>趋势"]
    X --> S["减去趋势<br/>季节"]
    M --> A["线性层 L → H"]
    S --> B["线性层 L → H"]
    A --> P["相加"]
    B --> P
    P --> Y["未来 H 步<br/>一次输出"]
```

## 手算例子

周期为 2 的序列，历史 $[1,3,1,3]$，未来应为 $[1,3]$。令

```math
W=\begin{bmatrix}0&0&1&0\\0&0&0&1\end{bmatrix}
```

$Wx=[1,3]$，正确。矩阵学到的就是“抄两步之前”。

若测试时整体抬高 10，历史 $[11,13,11,13]$， $Wx=[11,13]$ 仍然正确，因为每行之和为 1。但若学到的行和是 0.9，就会得到 $[9.9,11.7]$。NLinear 减去最后一个值 13，得 $[-2,0,-2,0]$，乘 0.9 再加回 13，得 $[11.2,13]$，误差小得多。

## 从零实现

数据含日周期、周周期和缓慢漂移，用 96 步预测 48 步。

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); T, H = 96, 48

def series(n=6000, seed=0):                                             # 日周期 24、周周期 168，加缓慢漂移的水平
    r = np.random.default_rng(seed); t = np.arange(n); level = np.cumsum(r.normal(size=n)) * .03
    return torch.tensor(np.sin(2*np.pi*t/24) * (1 + .5*np.sin(2*np.pi*t/168)) + .4*np.sin(2*np.pi*t/12 + 1) + level + r.normal(size=n) * .3, dtype=torch.float32)

def windows(x, L): return x.unfold(0, L + H, 1).split([L, H], 1)

class DLinear(nn.Module):
    def __init__(self, L, k=25): super().__init__(); self.k = k; self.trend, self.season = nn.Linear(L, H), nn.Linear(L, H)
    def forward(self, x):
        p = (self.k - 1) // 2; t = F.avg_pool1d(F.pad(x[:, None], (p, p), mode="replicate"), self.k, 1)[:, 0]     # 两端复制，再滑动平均
        return self.trend(t) + self.season(x - t)

class NLinear(nn.Module):
    def __init__(self, L): super().__init__(); self.f = nn.Linear(L, H)
    def forward(self, x): last = x[:, -1:]; return self.f(x - last) + last

class PointTransformer(nn.Module):                                      # 每个时刻一个 Token，未来用占位符一次输出
    def __init__(self, L, d=32): super().__init__(); self.e = nn.Linear(1, d); self.p = nn.Parameter(torch.randn(L + H, d) * .02); self.net = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 64, .1, batch_first=True, norm_first=True), 2, enable_nested_tensor=False); self.o = nn.Linear(d, 1)
    def forward(self, x): z = self.e(F.pad(x, (0, H))[..., None]) + self.p; return self.o(self.net(z)[:, -H:])[..., 0]

x = series(); a, b = 4200, 4800; mu, sd = x[:a].mean(), x[:a].std(); x = (x - mu) / sd
def fit(make, L, steps=600, lr=3e-3, shuffle=False):
    torch.manual_seed(0); (X, Y), (Xt, Yt) = windows(x[:a], L), windows(x[b - L:], L); m = make(L); opt = torch.optim.Adam(m.parameters(), lr)
    for s in range(steps): i = torch.randint(0, len(X), (64,)); l = F.mse_loss(m(X[i]), Y[i]); opt.zero_grad(); l.backward(); opt.step(); opt.param_groups[0]["lr"] = lr * (1 - s / steps)
    m.eval()
    with torch.no_grad(): return F.mse_loss(m(Xt), Yt).item(), F.mse_loss(m(Xt[:, torch.randperm(L)]), Yt).item()

if __name__ == "__main__":
    X, Y = windows(x[b - T:], T); print(f"重复昨天 {F.mse_loss(X[:, -24:].repeat(1, 2), Y):.3f}")
    for n, f in {"Linear": lambda L: nn.Linear(L, H), "DLinear": DLinear, "NLinear": NLinear, "逐点 Transformer": PointTransformer}.items():
        e, s = fit(f, T, steps=600 if n[0] != "逐" else 500); print(f"{n:16s} 参数 {sum(p.numel() for p in f(T).parameters()):6d}  测试误差 {e:.3f}  打乱历史顺序后 {s:.3f}")
    print("DLinear 随回看窗口", {L: round(fit(DLinear, L)[0], 3) for L in (24, 48, 96, 192, 336)})
    # 闭式解：DLinear 与 Linear 的函数族相同
    X, Y = windows(x[:a], T); one = torch.ones(len(X), 1); W = torch.linalg.lstsq(torch.cat([X, one], 1), Y).solution
    p = 12; M = torch.stack([F.avg_pool1d(F.pad(e[None, None], (p, p), mode="replicate"), 25, 1)[0, 0] for e in torch.eye(T)], 1)     # 滑动平均写成矩阵
    D = DLinear(T); q = torch.randn(5, T); A = D.trend.weight @ M + D.season.weight @ (torch.eye(T) - M)
    print("DLinear 合并成一个矩阵后的最大差异", (D(q) - (q @ A.T + D.trend.bias + D.season.bias)).abs().max().item())
    Xt, Yt = windows(x[b - T:], T); print(f"最小二乘闭式解的测试误差 {F.mse_loss(torch.cat([Xt, torch.ones(len(Xt), 1)], 1) @ W, Yt):.3f}")
```

单线程 CPU 上约 4 分钟。均方误差：

| 模型 | 参数 | 误差 | 打乱历史顺序后 |
| --- | --- | --- | --- |
| 重复昨天 | 0 | 0.198 | |
| Linear | 4,656 | 0.105 | 0.909 |
| DLinear | 9,312 | **0.102** | 0.745 |
| NLinear | 4,656 | 0.106 | 0.858 |
| 逐点 Transformer | 21,793 | 0.474 | 0.502 |

- 线性模型一旦被打乱顺序就崩溃，说明它们**依赖顺序**。Transformer 几乎不受影响，说明它在这里没有学到顺序。
- 这里的 Transformer 只训练了 500 步，没有调参，**不能证明 Transformer 做不好预测**，只演示论文的诊断方法。
- 三个线性模型差别很小，直接用最小二乘求解也是 0.101。DLinear 合并成单个矩阵后，输出最大只差 6e-7。
- 回看 24、48、96、192、336 步的误差是 0.147、0.141、0.102、0.084、0.086。超过一周（168 步）之后不再改善。

## 实验结论

预测 96 步的均方误差：

| 数据 | DLinear | FEDformer |
| --- | --- | --- |
| 用电量 | **0.140** | 0.193 |
| 交通 | **0.410** | 0.587 |
| 汇率 | **0.081** | 0.148 |
| ETTh1 | **0.375** | 0.376 |

打乱历史后，FEDformer 在汇率上从 0.161 到 0.160，几乎不变；线性模型从 0.080 升到 0.133。

**后来怎样**：[PatchTST](patchtst.md) 把相邻时刻合成 Patch、改用更长的历史，重新超过了线性模型；[iTransformer](itransformer.md) 改让变量之间做注意力。这篇论文没有终结 Transformer，但迫使后来者说清楚注意力用在哪里、为什么有用。

## 用在用户行为预测时

- 面板只有 12 周时，每列一个 $1\times12$ 的线性权重，就是最便宜的“时间聚合器”。它应当是任何序列编码器的对照组。
- 借用打乱诊断：把 12 周的顺序随机打乱再评估，若 AUC 几乎不变，模型并没有使用时间信息，只用了总量。
- 权重可以直接画出来给业务方看：哪一周最重要。

## 注意

1. 线性模型不能表达“如果……就……”。促销、节假日这类条件效应需要[外生变量](timexer.md)或非线性模型。
2. 所有变量共用一个矩阵。周期不同的变量放在一起会互相妥协。
3. 比较时必须让基线也使用长窗口。固定短窗口会低估线性模型。

## 在谱系中的位置

时间序列一族的**标尺**。[TimeMixer](timemixer.md) 延续了“分解加线性”的思路并扩展到多种粒度，[TTM](ttm.md) 用类似的小网络做预训练，[PatchTST](patchtst.md) 是对它最直接的回应。

## 自测

1. DLinear 与单个线性层的表达能力相同，为什么训练结果仍可能不同？
2. 打乱输入后误差不变，能说明模型很稳健吗？
3. 回看窗口从 48 加到 144，训练误差下降而测试误差上升，应该怎么办？

<details>
<summary>参考答案</summary>

1. 参数化不同，梯度下降的路径和隐含的偏好就不同。在有限步数和有限样本下会停在不同的解。
2. 不能。对依赖顺序的任务，这说明模型根本没用到顺序。它可能只记住了均值。
3. 增加训练样本，加正则，或把窗口限制在一两个完整周期内。

</details>

## 参考资料

- 论文：[arXiv:2205.13504](https://arxiv.org/pdf/2205.13504)
- 官方代码：[cure-lab/LTSF-Linear](https://github.com/cure-lab/LTSF-Linear)

---

上一篇：[MiniRocket 与 Hydra](minirocket.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[PatchTST](patchtst.md)
