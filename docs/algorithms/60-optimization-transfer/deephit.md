# DeepHit：预测“什么时候发生”

> **一句话**：直接输出事件在每个时间格发生的概率，并正确利用“到观察结束还没发生”的样本。

- 家族：优化、漂移与迁移
- 时间：AAAI 2018
- 原文：[代码与论文信息](https://github.com/chl8856/DeepHit)

## 要解决什么问题

把流失做成二分类会丢掉时间信息。还没流失的用户也不能当成“永远不会流失”。

## 图解

```mermaid
flowchart LR
    X["用户特征"] --> SH["共享网络"]
    SH --> C1["事件一专属网络<br/>例：流失"]
    SH --> C2["事件二专属网络<br/>例：降档"]
    X -.->|"残差连接"| C1
    X -.-> C2
    C1 & C2 --> SM["统一 Softmax<br/>时间格 × 事件类型"]
    SM --> L1["似然损失<br/>已发生：命中的格子<br/>未发生：剩余的概率"]
    SM --> L2["排序损失<br/>先发生的人风险应更高"]
```

## 概率表、似然与排序

### 1. 数据长什么样

每位用户记录三样东西：特征 $x$、最后观察到的时间 $s$、以及结局 $k$。 $k=0$ 表示**删失**：到 $s$ 为止还没发生，之后不知道。

删失不是缺失，它带有信息：“至少撑过了 $s$”。处理不当会产生方向明确的偏差。

### 2. 直接输出概率表

传统的 Cox 模型假设不同用户的风险比不随时间改变。DeepHit 不作这种假设，直接输出一张“时间格 × 事件类型”的概率表，全部格子做一次 Softmax，总和为 1。累计发生率由表格累加得到：

```math
F_k(t\mid x)=\sum_{s\le t}p(s,k\mid x),\qquad S(t\mid x)=1-\sum_kF_k(t\mid x)
```

多种结局放在同一个 Softmax 里，体现了**竞争风险**：先降档的人与先流失的人互相排斥。实现时最好多留一格表示“观察期之后”，否则模型被迫认为所有人都会在期限内发生事件。

### 3. 似然损失

```math
L_1=-\sum_{i:\,k_i\neq0}\log p(s_i,k_i\mid x_i)-\sum_{i:\,k_i=0}\log S(s_i\mid x_i)
```

已发生的人要求命中准确的格子。删失的人只要求剩余概率大，并不指定落在哪一格。对 Softmax 之前的分数 $z_t$ 求导，可以看得更清楚：

```math
\text{已发生：}\ \frac{\partial L}{\partial z_t}=p_t-\mathbf 1[t=s],\qquad
\text{删失：}\ \frac{\partial L}{\partial z_t}=p_t-\frac{p_t\,\mathbf 1[t>s]}{S(s)}
```

删失样本把概率按现有比例分给 $s$ 之后的格子，相当于用模型当前的判断来补全未知部分。这与期望最大化算法的思路一致。

[▶ 动图：流失的人记一格，没流失的人记一片](../../demos/opt-deephit.html)

1. 播放默认设置。10 人中 5 人已流失，另有 3 人在第 3 月离场、2 人观察满 8 个月。正确处理得到 8 个月内流失率 68%。
2. 选“直接删掉”，变成 100%。剩下的全是流失的人，模型以为所有人都会流失。
3. 选“当作永不流失”，变成 50%。中途离场者之后的风险被当成 0。
4. 把离场月份调到 8，正确处理也得到 50%。没有人中途离场时，两种做法没有区别。**删失越早，差别越大**。

### 4. 排序损失

```math
L_2=\alpha\sum_{i,j:\ k_i\neq0,\ s_i<s_j}\exp\Big(-\frac{F(s_i\mid x_i)-F(s_i\mid x_j)}{\sigma}\Big)
```

若甲在 $s_i$ 时流失，而乙此时还在，就希望此刻甲的累计风险高于乙。它直接针对一致性指数（C 指数）优化。

排序损失不关心概率的绝对大小，因此可能破坏校准。

[▶ 动图：排序项会扭曲概率](../../demos/opt-rank.html)

1. 把 $\alpha$ 调到 0，三类用户的累计流失率准确还原为 22%、47%、77%。
2. 回到 $\alpha=1$、 $\sigma=0.1$，变成 41%、49%、57%。顺序不变，差距却被**压拢**了。
3. 原因在指数：低风险的人偶尔也会先流失，这种逆序对的惩罚随差距指数增长，模型宁可缩小差距。
4. $\sigma$ 调到 1，惩罚接近线性，变成 19%、47%、81%，略微推开。 $\sigma$ 与 $\alpha$ 要一起调，并始终检查校准。

**差距为什么被压拢，可以算出来**。设甲类用户通常比乙类先流失，但有比例 $q$ 的用户对顺序相反。两类的累计风险差为 $\delta$ 时，平均惩罚是

```math
(1-q)\,e^{-\delta/\sigma}+q\,e^{\delta/\sigma}\quad\Rightarrow\quad\delta^\star=\frac{\sigma}{2}\ln\frac{1-q}{q}
```

$\sigma=0.1$、 $q=0.2$ 时， $\delta^\star=0.07$，与真实差距是 0.25 还是 0.05 都无关。**排序项有自己偏好的差距，由 $\sigma$ 决定，不由数据的概率决定。** $\alpha$ 越大，模型就越靠近它。

### 5. 时间格切多细

每多切一刀，每格的人数就少一份。格内有 $m$ 人仍在、风险为 $h$ 时，风险估计的标准误是 $\sqrt{h(1-h)/m}$。格子太粗，又会把集中发生的流失摊平到整格。

[▶ 动图：时间格切多细](../../demos/opt-bins.html)

1. 默认是每 12 个月续费时集中流失、300 人。切 2 格时完全看不到续费月的陡降，月流失率误差 0.058；24 格时最准，0.022。
2. 用户数降到 50，最好的格数降到 12；加到 2000，48 格最好。
3. 规律换成“越来越容易走”，3 到 4 格就够了。风险变化平缓时，细格只会带来噪声。

格子的边界要**对准业务节点**，例如续费日。对准之后，不必切得很细也能看清。

## 手算例子

三个时间格加一格“之后”，某用户的输出为 $(0.1,0.2,0.3,0.4)$：

- 在第 2 格流失：损失 $-\ln0.2=1.609$。
- 观察到第 2 格末仍未流失：剩余概率 $0.3+0.4=0.7$，损失 $-\ln0.7=0.357$。
- 若误当成“永不流失”：损失 $-\ln0.4=0.916$，会不合理地把第 3 格的概率也压低。

再看排序。甲在第 1 格流失，此时累计风险为 0.1；乙仍在，此时累计风险为 0.3。 $\sigma=0.1$ 时惩罚为 $\exp(0.2/0.1)=7.39$。若甲为 0.3、乙为 0.1，惩罚只有 0.135。

## 从零实现

```python
import torch, torch.nn as nn

T = 12
def data(n, seed):
    """第 t 月的流失概率随 x0 升高；观察期随机结束。返回：特征、时间格、是否流失、真实生存曲线。"""
    g = torch.Generator().manual_seed(seed); x = torch.randn(n, 4, generator=g); t = torch.arange(1, T+1)
    h = torch.sigmoid(-3 + x[:, :1] + .8*x[:, 1:2]*(t/T))                                     # 每月风险
    S = (1 - h).cumprod(1); u = torch.rand(n, 1, generator=g); ev = (S > u).sum(1)            # ev = T 表示全程未流失
    c = torch.randint(1, T+1, (n,), generator=g); e = ev < c; return x, torch.where(e, ev, c-1), e, S
def loss(z, t, e, alpha, sig=.1):
    p = z.softmax(1); F = p.cumsum(1); i = torch.arange(len(z))                               # 最后一格：观察期之后
    ll = torch.where(e, p[i, t], 1 - F[i, t]).clamp_min(1e-7).log().mean()                    # 流失：命中格；删失：剩余概率
    Fi = F[i, t][:, None]; Fj = F[:, t].T; A = (e[:, None] & (t[:, None] < t[None])).float()  # i 先流失，此刻 j 仍在
    return -ll + alpha*(A*torch.exp(-(Fi - Fj)/sig)).sum()/A.sum().clamp_min(1)
def fit(mode, alpha=0.):
    x, t, e, _ = data(3000, 0)
    if mode == "删掉删失样本": x, t, e = x[e], t[e], e[e]
    if mode == "删失当作不流失": t, e = torch.where(e, t, torch.tensor(T)), torch.ones_like(e)
    torch.manual_seed(0); f = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, T+1)); o = torch.optim.Adam(f.parameters(), 3e-3, weight_decay=1e-4)
    for _ in range(800): i = torch.randint(0, len(x), (256,)); l = loss(f(x[i]), t[i], e[i], alpha); o.zero_grad(); l.backward(); o.step()
    x, t, e, S = data(4000, 1)
    with torch.no_grad(): F = f(x).softmax(1).cumsum(1)[:, :T]
    i = torch.arange(len(x)); A = e[:, None] & (t[:, None] < t[None]); c = (F[i, t][:, None] > F[:, t].T)[A].float().mean()
    print(f"{mode}{'＋排序损失' if alpha else ''}\t12 月累计流失率：预测 {F[:, -1].mean():.3f}  真实 {(1 - S[:, -1]).mean():.3f}\t曲线误差 {((1 - F) - S).abs().mean():.3f}\tC 指数 {c:.3f}")

z = torch.log(torch.tensor([[.1, .2, .3, .4]])); T0 = torch.tensor([1])
print("手算：流失 -ln 0.2 =", round(loss(z, T0, torch.tensor([True]), 0.).item(), 3), " 删失 -ln 0.7 =", round(loss(z, T0, torch.tensor([False]), 0.).item(), 3))
for m in ("正确处理删失", "删掉删失样本", "删失当作不流失"): fit(m)
fit("正确处理删失", 1.)
```

| 做法 | 12 月累计流失率（真实 0.485） | 曲线误差 | C 指数 |
| --- | --- | --- | --- |
| 正确处理删失 | 0.517 | 0.034 | 0.744 |
| 删掉删失样本 | 1.000 | 0.434 | 0.646 |
| 删失当作不流失 | 0.329 | 0.066 | 0.741 |
| 正确处理并加排序损失 | 0.517 | 0.114 | 0.739 |

有两点值得注意。把删失当作不流失时，C 指数几乎不受影响，概率却严重偏低，**只看 C 指数发现不了这个错误**。加入排序损失后，这里的 C 指数没有提高，曲线误差反而变成 3 倍多。似然已经能把顺序学好时，不必再加排序项。

## 关键参数实验

数据与上一节相同。新增一种情况：风险越高的人越早中断观察，也就是删失与风险有关。

```python
import torch, torch.nn as nn
def data(n, seed, T=12, dep=0.):                              # dep>0：风险越高的人越早中断观察（删失与风险有关）
    g = torch.Generator().manual_seed(seed); x = torch.randn(n, 4, generator=g); t = torch.arange(1, T + 1)/T; h = 1 - (1 - torch.sigmoid(-3 + x[:, :1] + .8*x[:, 1:2]*t))**(12/T); S = (1 - h).cumprod(1); ev = (S > torch.rand(n, 1, generator=g)).sum(1)
    u = torch.rand(n, generator=g); c = 1 + (u**torch.exp(dep*x[:, 0])*T).long().clamp_max(T - 1); e = ev < c; return x, torch.where(e, ev, c - 1), e, S
def loss(z, t, e, alpha, sig):
    p = z.softmax(1); F = p.cumsum(1); i = torch.arange(len(z)); ll = torch.where(e, p[i, t], 1 - F[i, t]).clamp_min(1e-7).log().mean()
    if not alpha: return -ll
    Fi, Fj = F[i, t][:, None], F[:, t].T; A = (e[:, None] & (t[:, None] < t[None])).float(); return -ll + alpha*(A*torch.exp(-(Fi - Fj)/sig)).sum()/A.sum().clamp_min(1)
def run(seed, alpha=0., sig=.1, T=12, n=3000, dep=0., hide=False, steps=800):      # hide：模型看不到决定删失的那个特征
    x, t, e, _ = data(n, 10*seed, T, dep); see = torch.tensor([0. if hide else 1., 1, 1, 1]); x = x*see; torch.manual_seed(seed); f = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, T + 1)); o = torch.optim.Adam(f.parameters(), 3e-3, weight_decay=1e-4)
    for _ in range(steps): i = torch.randint(0, n, (256,)); l = loss(f(x[i]), t[i], e[i], alpha, sig); o.zero_grad(); l.backward(); o.step()
    x, t, e, S = data(3000, 10*seed + 1, T); x = x*see
    with torch.no_grad(): F = f(x).softmax(1).cumsum(1)[:, :T]
    i = torch.arange(len(x)); A = e[:, None] & (t[:, None] < t[None]); a, b = F[i, t][:, None], F[:, t].T; return F[:, -1].mean().item(), (1 - S[:, -1]).mean().item(), ((1 - F) - S).abs().mean().item(), ((a > b).float() + .5*(a == b).float())[A].mean().item()
print("设置  预测累计流失率  真实  曲线误差  C 指数")
for name, o in {"只用似然": {}, "α=1，σ=0.1": dict(alpha=1.), "α=1，σ=0.5": dict(alpha=1., sig=.5), "4 格": dict(T=4), "高风险者早中断，特征看得到": dict(dep=2.), "高风险者早中断，特征看不到": dict(dep=2., hide=True)}.items(): print(name, [round(v, 3) for v in run(0, **o)])
```

3 个随机种子平均。前两列应当相等，曲线误差越低越好：

| 设置 | 预测的累计流失率 | 真实 | 曲线误差 | C 指数 |
| --- | --- | --- | --- | --- |
| **只用似然， $\alpha=0$** | 0.494 | 0.488 | **0.032** | 0.746 |
| $\alpha=0.1$， $\sigma=0.1$ | 0.497 | 0.488 | 0.065 | 0.742 |
| $\alpha=1$， $\sigma=0.1$ | 0.500 | 0.488 | 0.101 | 0.740 |
| $\alpha=10$， $\sigma=0.1$ | 0.682 | 0.488 | 0.146 | 0.736 |
| $\alpha=1$， $\sigma=0.05$ | 0.510 | 0.488 | 0.133 | 0.734 |
| $\alpha=1$， $\sigma=0.5$ | 0.503 | 0.488 | 0.043 | **0.748** |
| 300 人， $\alpha=0$ | 0.483 | 0.488 | 0.109 | 0.687 |
| 300 人，切 48 格 | 0.670 | 0.487 | 0.155 | 0.631 |
| 3000 人，切 48 格 | 0.511 | 0.487 | 0.034 | 0.737 |

删失与风险有关时：

| 设置 | 预测的累计流失率 | 真实 |
| --- | --- | --- |
| 模型看得到造成删失的特征 | 0.492 | 0.488 |
| 看不到，删失与它无关 | 0.488 | 0.488 |
| 看不到，高风险的人更早中断 | **0.347** | 0.488 |
| 看不到，高风险的人更晚中断 | 0.599 | 0.488 |

怎么读：

- **排序项的代价由 $\sigma$ 控制**。 $\sigma$ 为 0.05、0.1、0.5 时，曲线误差依次是 0.133、0.101、0.043，与上面的推导一致。C 指数最多只高 0.002。
- **数据少时不能切得太细**。300 人切 48 格，累计流失率从 0.488 高估到 0.670。每格几乎没有人，Softmax 又必须给每格分一点概率。
- **删失可以与风险有关，只要模型看得到那个原因**。看得到时没有偏差（0.492）。看不到时低估到 0.347，因为最危险的人在流失之前就离开了数据。实践中应当把“为什么停止观察”的线索尽量做成特征。
- C 指数对最后这种偏差毫无反应，看不到特征的几行都在 0.53 到 0.54 之间。

## 评估要看两方面

| 指标 | 回答什么 | 注意 |
| --- | --- | --- |
| 时间依赖的 C 指数 | 谁先流失排得对不对 | 与概率的绝对值无关 |
| 逆删失概率加权的 Brier 分数 | 概率准不准 | 删失很重时权重不稳定 |
| 校准曲线 | 说 30% 的人里是否真有 30% 流失 | 用 Kaplan–Meier 估计实际比例 |

### 论文里的数字：排序最好，校准最差

原论文的一致性指数，越高越好：

| 模型 | SEER 心血管 | SEER 乳腺癌 | UNOS | METABRIC |
| --- | --- | --- | --- | --- |
| Cox 类 | 0.672 | 0.639 | 0.566 | 0.648 |
| 随机生存森林 | | | 0.575 | 0.672 |
| DeepHit，没有排序损失 | 0.674 | 0.736 | 0.573 | 0.646 |
| **DeepHit** | **0.684** | **0.752** | **0.589** | **0.691** |

排序损失在四列上都有提升，与小实验不同。原论文**只报告了一致性指数，没有报告校准**。后来的 Cox-Time 论文在 KKBox 音乐订阅流失数据上补上了这一面：

| 模型 | 一致性指数（越高越好） | 综合 Brier 分数（越低越好） |
| --- | --- | --- |
| 线性 Cox | 0.816 | 0.127 |
| DeepSurv | 0.841 | 0.111 |
| 随机生存森林 | 0.870 | 0.111 |
| Cox-Time | 0.861 | **0.107** |
| DeepHit | **0.888** | 0.147 |

- **DeepHit 排序第一，概率却最差，连线性 Cox 都不如**。作者的解释是超参数按一致性指数挑选，结果几乎只剩排序损失。
- 所以选法取决于用途：只要一份“先联系谁”的名单，DeepHit 合适；要算预期损失或设定阈值，就应减小排序项，或另做校准。
- 原论文的网络：共享层 1 层，每种事件各 2 层，并把原始特征再接入一次；丢弃率 0.6，每格 1 个月。

## 用在流失预测上

1. **先定义事件**。连续多少天不活跃算流失，必须在建模前确定，并且不能用到预测时点之后的信息。
2. **删失要与风险无关**。如果因为用户快流失才停止记录，上面的似然不再正确，需要专门建模。
3. **时间格**可以不等宽：近期细、远期粗，让每格都有足够的事件。
4. 样本较少时先用 Cox 或带时间特征的逐月逻辑回归作基线。

## 注意

时间格越细，每格的样本越少。要确认“没观察到”确实是没发生，而不是数据缺失。

## 在谱系中的位置

可作为 [TAPES](../30-user-behavior/tapes.md) 之外的另一类密集辅助目标；时间衰减的另一种表达见 [时间间隔编码与目标解耦（TIN / TdPE）](../30-user-behavior/time-interval.md)。

## 自测

1. 把所有删失样本直接删掉，会让估计的流失风险偏高还是偏低？
2. 两个模型的 C 指数相同，其中一个的预测概率整体偏低一半。用来决定“给风险最高的 1000 人打电话”，会有差别吗？
3. 为什么 Softmax 之外要多留一格“观察期之后”？

<details>
<summary>参考答案</summary>

1. 偏高。删失样本多是坚持到最后没流失的人，删掉他们，剩下的多是已流失的人。
2. 只按排序选人没有差别。但若要按“预期损失是否超过通话成本”来决定打给多少人，就必须使用校准好的概率。
3. 没有这一格，所有概率只能分到期限内，等于假设每个人都会在期限内发生事件，低风险用户的风险会被系统性高估。

</details>

## 参考资料

- 作者代码与论文信息（AAAI 2018）：[chl8856/DeepHit](https://github.com/chl8856/DeepHit)
- 用神经网络扩展 Cox 模型，附 pycox 软件包：[arXiv:1907.00825](https://arxiv.org/abs/1907.00825)
- 深度生存分析入门专著，含竞争风险与评估指标：[arXiv:2410.01086](https://arxiv.org/abs/2410.01086)

---

上一篇：[Local Redundancy](local-redundancy.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[生存分析](survival-analysis.md)
