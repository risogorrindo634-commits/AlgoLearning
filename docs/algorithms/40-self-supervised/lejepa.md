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

## 实验结论

- ImageNet 线性探针：ViT-L 77.1%，ViT-H/14 约 79%。
- 训练损失与下游准确率的相关性约 85%，经简单换算最高约 99%。于是可以**不用标签**就挑选检查点，这在 EMA 类方法里做不到。
- $\lambda$、视图数、批大小在较宽范围内变化，结果都稳定。
- 有强化学习研究也从另一个角度支持各向同性高斯表示：在目标不断变化时更稳定。

## 在用户数据上的顾虑

用户群体常呈长尾和多簇，例如少量高付费用户。强行要求整体为高斯，可能把稀有群体压平。建议从 $\lambda=0.01$–$0.05$ 起步，并单独检查稀有群体的探针效果。各视图的构造也要谨慎：对用户序列来说，随机掩码或不同时间窗口比加噪更合理。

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
