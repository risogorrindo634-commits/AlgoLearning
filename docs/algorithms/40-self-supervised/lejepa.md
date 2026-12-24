# LeJEPA 与 SIGReg：有理论保证的防坍塌

> **一句话**：直接要求表示服从标准高斯分布，坍塌自然不可能发生，也就不需要 EMA 和停止梯度。

- 家族：自监督
- 时间：2025-11
- 原文：[arXiv:2511.08544](https://arxiv.org/abs/2511.08544)

## 要解决什么问题

以往的 JEPA 靠教师网络、停止梯度等技巧防坍塌，调参脆弱，也说不清为什么有效。

## 图解

```mermaid
flowchart TB
    X["同一样本的不同视图"] --> E["同一个编码器"]
    E --> Z["一批表示 Z"]
    Z --> P["预测损失<br/>各视图表示一致"]
    Z --> D["随机抽 M 个方向<br/>投影成一维"]
    D --> T["每个方向检验<br/>像不像标准正态"]
    T --> S["SIGReg 损失"]
    P --> L["总损失<br/>只有一个权衡系数"]
    S --> L
```

## 从“防坍缩”到“指定分布”

### 1. 为什么目标是各向同性高斯

论文问：不知道下游任务时，表示应当服从什么分布？在线性探针和近邻探针的设定下，它证明各向同性高斯使最坏情况的预测风险最小。直观上，如果某些方向方差很小，依赖那些方向的下游任务就很难学。

**线性探针下的推导**。设表示的协方差矩阵特征值为 $\lambda_1,\dots,\lambda_d$，总和固定为 $d$。带岭惩罚的线性探针要预测沿某个方向的信号，该方向的收缩误差与 $\frac{\gamma}{\lambda_k+\gamma}$ 有关， $\lambda_k$ 越小误差越大。下游任务可能依赖任何方向，最坏情况由最小的 $\lambda_k$ 决定。总和固定时，要让最小值最大，只能令所有 $\lambda_k=1$，也就是各向同性。

方差相同的分布有很多种，为什么是高斯？论文对近邻探针和核探针做了类似分析：偏差项中含有密度的变化率，在协方差固定的条件下，各向同性高斯使这一项最小。

### 2. 为什么用切片

直接检验 1024 维分布是否为高斯，需要的样本量极大。Cramér–Wold 定理指出：一个高维分布是标准高斯，当且仅当它在**每个方向**上的投影都是 1 维标准高斯。于是每步随机抽约 1024 个方向，只做 1 维检验。

[▶ 动图：SIGReg 怎样发现分布不对](../../demos/ssl-slices.html)

1. 播放默认的“坍缩到一条线”。0° 方向的统计量只有 3.9，最差的方向是 92.2，13 个方向看完才知道问题在哪。
2. 切到“标准高斯”，所有方向平均 0.4，只剩抽样噪声。
3. 切到“两团”。它的均值为 0、方差接近 1，但横向投影是双峰，统计量 26.3。只约束均值和方差的方法会放过它。

### 3. Epps–Pulley 检验

比较经验特征函数与标准高斯特征函数：

```math
EP=N\int\big|\hat\varphi(t)-e^{-t^2/2}\big|^2w(t)\,dt,\qquad \hat\varphi(t)=\frac1N\sum_ne^{it z_n}
```

用 17 个点在 $[-5,5]$ 上做梯形积分即可。选它而不选矩匹配或排序检验，是因为它的梯度有界、不需要排序、可以多卡并行求平均。小批量偏差为 $O(1/N)$，批大小 128 以上就够用。

**梯度为什么有界**。记 $\hat\varphi$ 的实部为 $C(t)$、虚部为 $S(t)$，对单个样本 $z_n$ 求导：

```math
\frac{\partial EP}{\partial z_n}=2\int w(t)\,t\,\Big[S(t)\cos(tz_n)-\big(C(t)-e^{-t^2/2}\big)\sin(tz_n)\Big]dt
```

正弦和余弦都不超过 1，所以无论 $z_n$ 多大，梯度都有上限。对比四阶矩约束，它的梯度含 $z_n^3$，一个离群样本就能主导整批更新。

[▶ 动图：检验怎样看出不像高斯](../../demos/ssl-ep.html)

1. 默认是两团数据，均值 0、标准差已接近 1，统计量却有 3.55。推力把两团拉开又填满中间，统计量降到 0。
2. 把积分范围从 ±5 缩到 ±1，同一份数据的统计量只剩 0.04。 $t$ 小的地方只反映均值和方差，**形状信息在 $t$ 较大处**。
3. 换成“几乎坍缩”，统计量从 12.91 降到 0，坍缩时推力最大，正好在最需要的时候起作用。
4. 换成“一个离群点”，统计量降到 0.02 时，标准差仍有 1.51。推力有上限，离群点回来得很慢。这是梯度有界的代价。

**小批量为什么会有偏差**。设表示已经完全是标准高斯，经验特征函数仍有抽样误差：

```math
\mathbb E\,\big|\hat\varphi(t)-e^{-t^2/2}\big|^2=\frac{1-e^{-t^2}}{N}
```

乘上 $N$ 再按标准高斯密度加权积分，得到 $1-\tfrac{1}{\sqrt3}\approx0.42$，与批大小无关。前面切片动图里“标准高斯平均 0.4”就是这个底线，统计量降到它附近就不必再降。由于底线是常数，而真正的偏离会随 $N$ 放大，**批越大，信号与底线之比越高**。

**切片少一点为什么也够**。每一步都重新抽方向。这一步漏掉的坏方向，后面的步会补上，相当于把几千个方向摊到时间上。论文的实验里，每步重抽 16 个方向，胜过固定不变的几千个方向。

### 4. 完整损失

```math
L=\frac{\lambda}{V}\sum_v\mathrm{SIGReg}(Z_v)+(1-\lambda)\,L_{pred}
```

预测损失是各视图表示与全局视图均值之间的距离。默认 2 个全局视图、6–8 个局部视图， $\lambda=0.05$。没有教师网络，没有停止梯度，也没有预测头。

[▶ 动图：拉近同一样本，撑开整体分布](../../demos/ssl-lejepa.html)

1. 播放默认的 $\lambda=0.05$。编码器对真实特征的权重从 0.76 升到 1.11，对视图噪声的权重从 0.61 降到 0.08，全程没有教师网络。
2. 选 $\lambda=0$，预测损失降到 0，标准差也降到 0。损失完美，表示无用。
3. 选 $\lambda=0.3$，噪声权重回升到 0.41；选 0.95，噪声权重 0.89 反超真实特征。撑开的力量过强时，噪声也能用来凑高斯。

## 手算例子

1 维情形，在 $t=1$ 处比较（标准高斯为 $e^{-0.5}=0.607$）：

| 样本 | $\hat\varphi(1)$ | 与目标的差 |
| --- | --- | --- |
| 全部坍缩到 0 | 1 | 0.393 |
| 一半 +1、一半 −1 | $\cos1=0.540$ | 0.066 |
| 标准高斯 | 约 0.607 | 约 0 |

第二组的均值为 0、方差为 1，只匹配前两阶矩的方法会认为它完全合格，特征函数能看出差别。

## 从零实现

```python
import math, torch, torch.nn as nn, torch.nn.functional as F

def sigreg(z, M=256, knots=17):
    """z: N,d。随机切片 + Epps-Pulley 检验。"""
    A = F.normalize(torch.randn(z.shape[1], M), dim=0); t = torch.linspace(-5, 5, knots); g = torch.exp(-t**2/2)
    x = (z @ A)[..., None]*t; err = (x.cos().mean(0) - g)**2 + x.sin().mean(0)**2      # 实部与虚部
    return len(z)*torch.trapezoid(err*g, t, dim=-1).mean()

torch.manual_seed(0); N = 512; n = torch.randn(N, 16)
sgn = torch.randint(0, 2, (N, 1)).float()*2 - 1
for name, z in (("标准高斯", n), ("坍缩到一点", n*0), ("只有一维有变化", torch.cat([n[:, :1], n[:, 1:]*.01], 1)), ("方差过大", 3*n)): print(name, round(sigreg(z).item(), 2))
print("一维二值分布", round(sigreg(sgn, 1).item(), 2), " 一维高斯", round(sigreg(n[:, :1], 1).item(), 2))

def erank(h): s = torch.linalg.svdvals(h - h.mean(0)); p = s/s.sum().clamp_min(1e-9); return torch.exp(-(p*(p + 1e-12).log()).sum()).item()
torch.manual_seed(1); W = torch.randn(4, 32)
def views(b, V=4): u = torch.randn(b, 4); return u, torch.stack([torch.tanh(u @ W) + .5*torch.randn(b, 32) for _ in range(V)])   # 同一样本的 V 个带噪视图
def train(lam):
    torch.manual_seed(0); f = nn.Sequential(nn.Linear(32, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 8)); opt = torch.optim.AdamW(f.parameters(), 1e-3)
    for _ in range(500):
        _, x = views(256); z = f(x); c = z[:2].mean(0)                          # 前两个作全局视图
        l = lam*sum(sigreg(v, 64) for v in z)/len(z) + (1-lam)*(z - c).pow(2).mean(); opt.zero_grad(); l.backward(); opt.step()
    u, x = views(4000, 1)
    with torch.no_grad(): h = f(x[0])
    X = torch.cat([h, torch.ones(4000, 1)], 1); w = torch.linalg.lstsq(X[:2000], u[:2000]).solution
    return f"标准差 {h.std(0).mean():.3f}  有效秩 {erank(h):.1f}/8  潜在因素 R² {1 - ((X[2000:] @ w - u[2000:])**2).mean():.3f}"
print("λ = 0.05 ", train(.05)); print("λ = 0    ", train(0.))
```

没有 SIGReg 时，表示标准差只剩约 0.001，潜在因素几乎读不出来。有效秩仍接近 8，是因为它不受整体缩放影响，剩下的只是微小噪声。加上它之后，不需要教师网络或停止梯度也能稳定训练。

## 关键参数实验

32 维观测由 4 个潜在因素生成，每个视图加独立噪声。另有 3% 的样本属于一个稀有群体，带一个固定偏移，用来检查“强行变成高斯会不会压平少数人”。

```python
import torch, torch.nn as nn, torch.nn.functional as F
def sigreg(z, M, lim=5., knots=17): A = F.normalize(torch.randn(z.shape[1], M), dim=0); t = torch.linspace(-lim, lim, knots); g = torch.exp(-t**2/2); x = (z @ A)[..., None]*t; return len(z)*torch.trapezoid(((x.cos().mean(0) - g)**2 + x.sin().mean(0)**2)*g, t, dim=-1).mean()
def moments(z): c = z - z.mean(0); C = c.T @ c/len(z); return z.mean(0).pow(2).sum() + (C - torch.eye(z.shape[1])).pow(2).sum()        # 对照：只匹配均值与协方差
torch.manual_seed(1); W = torch.randn(4, 32); R = torch.randn(32)*1.2
def views(b, V, rare=.03):                                   # 4 个潜在因素；3% 的样本属于一个稀有群体，多一个固定偏移
    u = torch.randn(b, 4); r = (torch.rand(b) < rare).float(); return u, r, torch.stack([torch.tanh(u @ W) + r[:, None]*R*.5 + .8*torch.randn(b, 32) for _ in range(V)])
def auc(p, y): r = p.argsort().argsort().float() + 1; n1 = y.sum(); return ((r[y > 0].sum() - n1*(n1 + 1)/2)/(n1*(len(y) - n1))).item()
def run(seed, lam=.05, M=64, B=256, V=4, lim=5., reg="sig", d=8, steps=400):
    torch.manual_seed(seed); f = nn.Sequential(nn.Linear(32, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, d)); opt = torch.optim.AdamW(f.parameters(), 1e-3); fixed = None
    for _ in range(steps):
        _, _, x = views(B, V); z = f(x); c = z[:2].mean(0); s = sum((sigreg(v, M, lim) if reg == "sig" else B*moments(v)*.05) for v in z)/V; l = lam*s + (1 - lam)*(z - c).pow(2).mean(); opt.zero_grad(); l.backward(); opt.step()
    u, r, x = views(12000, 1)
    with torch.no_grad(): h = f(x[0])
    X = torch.cat([h + .02*torch.randn_like(h), torch.ones(12000, 1)], 1); n = 3000; sol = lambda y: torch.linalg.solve(X[:n].T @ X[:n] + torch.eye(d + 1), X[:n].T @ y[:n]); return 1 - ((X[n:] @ sol(u) - u[n:])**2).mean().item(), auc(X[n:] @ sol(r[:, None])[:, 0], r[n:]), h.std(0).mean().item()
print("设置  潜在因素 R²  稀有群体 AUC  标准差")
for name, o in {"默认 λ=0.05": {}, "λ=0": dict(lam=0.), "λ=0.01": dict(lam=.01), "λ=0.9": dict(lam=.9), "4 个切片": dict(M=4), "积分范围 ±1": dict(lim=1.), "输出 4 维": dict(d=4)}.items(): print(name, [round(v, 3) for v in run(0, **o)])
```

3 个随机种子平均：

| 设置 | 潜在因素 R² | 稀有群体 AUC | 标准差 |
| --- | --- | --- | --- |
| **默认： $\lambda=0.05$，64 切片，批 256，4 视图** | 0.783 | 0.995 | 0.954 |
| $\lambda=0$ | 0.000 | 0.493 | 0.001 |
| $\lambda=0.001$ | 0.782 | 0.667 | 0.561 |
| $\lambda=0.01$ | 0.785 | 0.781 | 0.856 |
| $\lambda=0.3$ | 0.750 | 0.985 | 0.992 |
| $\lambda=0.9$ | 0.729 | 0.973 | 1.004 |
| 4 个切片 | 0.779 | 0.995 | 0.934 |
| 512 个切片 | 0.785 | 0.997 | 0.953 |
| 批 32 | 0.786 | 0.772 | 0.779 |
| 批 1024 | 0.770 | 0.994 | 0.978 |
| 2 个视图 | 0.775 | 0.994 | 0.964 |
| 8 个视图 | 0.788 | 0.993 | 0.949 |
| 积分范围 ±1 | 0.784 | 0.681 | 0.870 |
| 只匹配均值与协方差 | 0.777 | 0.995 | 0.970 |
| 输出 4 维 | 0.786 | 0.699 | 0.923 |
| 输出 32 维 | 0.784 | 0.997 | 0.944 |

怎么读：

- **系数只要不是 0 就不坍缩**， $\lambda$ 从 0.001 到 0.3，潜在因素的 R² 都在 0.75 以上。
- **切片数几乎不影响结果**，4 个与 512 个只差 0.006，印证了“每步重抽即可”。
- **稀有群体的表现与直觉相反**。约束弱（ $\lambda$ 小、批小、积分范围窄）时，稀有群体反而读不出来。它只占 3%，对预测损失贡献很小，弱约束下编码器不会专门留出一个方向给它。约束强时，每个方向都必须有足够的方差，多出来的维度才被用来装它。
- 维度必须有富余。输出 4 维恰好装满 4 个潜在因素，稀有群体就被挤掉了，AUC 只剩 0.699。
- 只匹配均值与协方差与完整检验一样好。这里的数据本来就接近高斯，看不出差别。

## 实验结论

- ImageNet 线性探针：ViT-L 77.1%，ViT-H/14 约 79%。
- 训练损失与下游准确率的相关性约 85%，经简单换算最高约 99%。于是可以**不用标签**就挑选检查点，这在 EMA 类方法里做不到。
- $\lambda$、视图数、批大小在较宽范围内变化，结果都稳定。
- 有强化学习研究也从另一个角度支持各向同性高斯表示：在目标不断变化时更稳定。

### 论文里的参数敏感性

ImageNet-1k，ViT-L/14，训练 100 个周期的线性探针准确率：

| 参数 | 取值与结果 |
| --- | --- |
| 积分范围 | ±1 为 71.8–72.9，±3 为 74.0–75.0，±5 为 73.7–74.8 |
| 全局视图数 | 1 个为 53.1–69.0，2 个为 72.3–74.2 |
| 批大小 | 128 / 256 / 512 / 1024 为 72.20 / 74.15 / 74.72 / 74.07 |
| 投影头设置 | 73.7–75.7 |

- **全局视图至少要 2 个**，这是最敏感的一项。只有 1 个时，预测目标就是它自己，拉近项失去意义。
- 积分范围 ±1 差约 2 个百分点，与小实验方向一致。
- 用训练损失挑检查点时，与准确率的秩相关约 85%；再乘上 $\lambda^{\alpha}$ 的修正（ $\alpha$ 约 0.4）约 99%。跨不同 $\lambda$ 比较时必须做这一步修正。
- 它不是每项都最好。少样本迁移的平均准确率，LeJEPA ViT-L 为 29.55 / 60.95 / 79.48，I-JEPA ViT-H 训练 300 个周期为 32.05 / 62.92 / 80.70，后者更高，但模型更大、训练更久。

## 在用户数据上的顾虑

用户群体常呈长尾和多簇，例如少量高付费用户。强行要求整体为高斯，是否会把稀有群体压平？上面的小实验给出了相反的结果：约束太弱、输出维度太少时，稀有群体才读不出来。但那里的稀有群体只有一个简单偏移，真实数据未必如此。建议从 $\lambda=0.05$ 起步，输出维度留有富余，并单独检查稀有群体的探针效果。各视图的构造也要谨慎：对用户序列来说，随机掩码或不同时间窗口比加噪更合理。

## 注意

公式是示意写法，T 是 Epps–Pulley 正态性检验统计量。各向同性高斯是对表示的偏好，具体下游是否受益仍要实验。批量太小时检验不稳定。

## 在谱系中的位置

[LeWorldModel](../50-world-models/leworldmodel.md) 直接使用它。对照 [T-JEPA](t-jepa.md)、[MTS-JEPA 与按间隔条件化的 T-JEPA](mts-jepa.md) 的 EMA 方案。

## 自测

1. 只要求“每个维度方差为 1”，能防止所有维度学成同一个东西吗？
2. 为什么每一步都要重新抽随机方向，而不是固定一组？
3. 两组表示的训练损失相同，能不能据此认为下游效果相同？

<details>
<summary>参考答案</summary>

1. 不能。所有维度可以完全相同却各自方差为 1。随机方向投影会发现它们高度相关，不像各向同性高斯。
2. 固定方向会留下检验不到的死角，编码器可能在这些方向上坍缩。每步重抽，长期来看覆盖所有方向，而每步的计算量不变。
3. 不能一概而论。论文报告的是同一方法内损失与准确率高度相关，适合用来挑检查点；换了数据、视图构造或结构后，损失不再可比。

</details>

## 参考资料

- 论文：[arXiv:2511.08544](https://arxiv.org/abs/2511.08544)
- 官方代码：[rbalestr-lab/lejepa](https://github.com/rbalestr-lab/lejepa)
- 非平稳环境下的各向同性高斯表示：[arXiv:2602.19373](https://arxiv.org/abs/2602.19373)
- 前身 VICReg：[arXiv:2105.04906](https://arxiv.org/abs/2105.04906)

---

上一篇：[MTS-JEPA 与按间隔条件化的 T-JEPA](mts-jepa.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[HL-Gauss](../50-world-models/hl-gauss.md)
