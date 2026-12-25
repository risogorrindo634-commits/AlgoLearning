# ESMM 与 PCGrad：样本空间对不上、梯度打架怎么办

> **一句话**：ESMM 用“点击且转化 = 点击 × 转化”绕开看不到的标签；PCGrad 在两个任务的梯度方向相反时，削掉互相抵消的部分。

- 家族：优化、漂移与迁移
- 时间：ESMM 2018；PCGrad 2020
- 原文：[ESMM](https://arxiv.org/abs/1804.07931) · [PCGrad](https://arxiv.org/abs/2001.06782)

[MMoE 与 PLE](multi-task-experts.md) 从**结构**上协调多个任务。这一篇讲另外两个层面：**在哪些样本上算损失**，以及**梯度怎样合并**。

## 第一部分：ESMM

### 要解决什么问题

想预测“点击之后会不会购买”。没点击的人，买不买无从知道。传统做法只用点击过的样本训练，却要给所有曝光打分，有两个毛病：

- **样本选择偏差**：愿意点的人往往本来就更愿意买，训练人群与打分人群不同。
- **数据稀疏**：论文的公开数据里，点击样本只有曝光的约 4%。

[▶ 动图：只看点击过的人，会高估转化率](../../demos/mtl-funnel.html)

1. 第二步只用点击样本，平均转化率是 42.4%，而全部曝光的真实值是 24.5%。
2. 第三步把没点击的当作不转化，得到 8.5%，又大大偏低。
3. 把“点击与转化的关联”调到 0，第二步的偏差消失。偏差来自两者的关联，不是来自样本少。

流失场景有同样的结构：只有**接受了优惠**的人才看得到优惠是否有效，只有**打开过通知**的人才知道内容是否吸引他。

### 推导

设 $y$ 表示点击， $z$ 表示转化：

```math
\underbrace{p(y=1,z=1\mid x)}_{\text{点击且转化}}=\underbrace{p(y=1\mid x)}_{\text{点击率}}\times\underbrace{p(z=1\mid y=1,x)}_{\text{转化率}}
```

左边和第一项在**全部曝光**上都有明确标签。没点击，就一定没有“点击且转化”。于是只对这两项算损失：

```math
L=\sum_i\ell\big(y_i,\hat p_{\text{点}}\big)+\sum_i\ell\big(y_iz_i,\ \hat p_{\text{点}}\times\hat p_{\text{转}}\big)
```

转化率 $\hat p_{\text{转}}$ 没有自己的损失，作为中间量被学出来。两个子网络共享向量表，稀疏的转化任务还能借用点击数据学到的表示。

**为什么不直接相除**？先分别估两个概率再相除，分母很小时数值不稳定，结果还可能大于 1。乘法形式天然落在 0 到 1 之间。

**没点击的样本告诉了转化率什么**？对转化分数 $v$ 求导，标签为 0 时：

```math
\frac{\partial L}{\partial v}=\frac{\hat p_{\text{点}}\,\hat p_{\text{转}}(1-\hat p_{\text{转}})}{1-\hat p_{\text{点}}\hat p_{\text{转}}}
```

梯度与 $\hat p_{\text{点}}$ 大致成正比。本来就不太可能点的人没有转化，几乎不说明问题；很可能点的人没有转化，才是有力的证据。这正是“当作负例”做不到的。

## 第二部分：PCGrad

### 要解决什么问题

两个任务共享参数，各自给出梯度 $g_1,g_2$。论文指出三件事同时发生时最糟：方向相反、大小悬殊、地形弯曲。此时一步更新可能让某个任务变差。

### 做法

若 $g_1\cdot g_2<0$，就把 $g_1$ 投影到 $g_2$ 的垂直方向：

```math
g_1\leftarrow g_1-\frac{g_1\cdot g_2}{\lVert g_2\rVert^2}g_2
```

$g_2$ 同样处理（用原始的 $g_1$），最后相加。多个任务时按随机顺序逐个投影。不冲突时什么都不做。

[▶ 动图：梯度手术：削掉互相抵消的那一截](../../demos/mtl-project.html)

1. 默认夹角 130°，任务二更长。直接相加后，沿任务一方向前进 −0.29，任务一变差。
2. 投影后分别前进 0.59 和 1.17，两个任务都不会变差。
3. 夹角小于 90° 时没有任何改动；正好 180° 时什么也不剩，停在原地。

[▶ 动图：量级悬殊时，三种走法](../../demos/mtl-path.html)

1. 任务二的损失放大 20 倍。直接相加几乎走到任务二的最低点，误差 2.94 / 0.02。
2. PCGrad 停在 0.10 / 0.85，那里两个梯度方向正好相反。它的落点取决于起点和路径，不代表最佳折中。
3. 按量级归一得到 0.21 / 0.71。**如果问题只是大小悬殊，除以量级就够了，不需要投影**。

### 理论保证的边界

凸问题、两个任务、步长足够小时，PCGrad 收敛到最优点，或者收敛到两个梯度正好相反的点。后者是一个可能的停滞点。它并不保证比直接相加更好；论文给出的更好条件，要求冲突足够强、曲率足够大、步长足够大。

## 图解

```mermaid
flowchart TB
    X["全部曝光"] --> E["共享向量表"]
    E --> C["点击网络"] --> PC["点击率"]
    E --> V["转化网络"] --> PV["转化率<br/>没有直接的损失"]
    PC --> M["相乘"]
    PV --> M
    PC --> L1["点击损失"]
    M --> L2["点击且转化损失"]
    L1 --> G{"共享部分的梯度<br/>方向相反吗"}
    L2 --> G
    G -->|"是"| P["PCGrad：先投影再相加"]
    G -->|"否"| S["直接相加"]
```

## 手算例子

**ESMM**。某样本没有点击，模型预测点击率 0.1，转化率 0.1。

- 当作“没有转化”的负例：转化分数的梯度是 $0.1$。
- ESMM： $\frac{0.1\times0.1\times0.9}{1-0.01}=0.0091$，只有前者的十一分之一。
- 若预测点击率是 0.9，ESMM 的梯度变成 $\frac{0.9\times0.1\times0.9}{1-0.09}=0.089$，几乎等同于一个真正的负例。

**PCGrad**。 $g_1=[1,0]$， $g_2=[-3,3]$，内积 $-3$。

- $g_1'=[1,0]+\frac{3}{18}[-3,3]=[0.5,0.5]$
- $g_2'=[-3,3]+\frac{3}{1}[1,0]=[0,3]$
- 相加得 $[0.5,3.5]$。直接相加是 $[-2,3]$，任务一会倒退。

## 从零实现

### ESMM

400 位用户、300 件商品，30 万次曝光，点击约 1.9 万次。点击偏好与转化偏好的相关系数为 0.8。因为是模拟，我们知道每次曝光的真实转化率，可以在全部曝光上评估。

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
U, I = 400, 300

def world(seed=0):                                                      # 每个用户、商品有隐含偏好。点击偏好与转化偏好的相关系数为 0.8
    g = torch.Generator().manual_seed(seed); a, b, c, d = (torch.randn(n, 6, generator=g) for n in (U, I, U, I)); c = .8 * a + .6 * c; d = .8 * b + .6 * d; return a, b, c, d
W = world()
def sample(n, seed):
    g = torch.Generator().manual_seed(seed); u, i = torch.randint(0, U, (n,), generator=g), torch.randint(0, I, (n,), generator=g); a, b, c, d = W
    p, q = torch.sigmoid((a[u] * b[i]).sum(1) * .8 - 4.), torch.sigmoid((c[u] * d[i]).sum(1) * .8 - 2.); click = torch.rand(n, generator=g) < p; buy = torch.rand(n, generator=g) < q
    return u, i, click.float(), (click & buy).float(), q                                                  # 只有点击之后才看得到是否转化；q 是真实转化率，仅用于评估

class Net(nn.Module):
    def __init__(self, share=True, d=12):
        super().__init__(); self.e = nn.ModuleList(nn.ModuleList([nn.Embedding(U, d), nn.Embedding(I, d)]) for _ in range(1 if share else 2)); self.t = nn.ModuleList(nn.Sequential(nn.Linear(3 * d, 48), nn.ReLU(), nn.Linear(48, 1)) for _ in range(2))
        [nn.init.normal_(m.weight, std=.1) for e in self.e for m in e]
    def forward(self, u, i): o = []; [o.append(t(torch.cat([(a := self.e[k % len(self.e)][0](u)), (b := self.e[k % len(self.e)][1](i)), a * b], 1))[:, 0]) for k, t in enumerate(self.t)]; return o           # [点击分数, 转化分数]

def loss(kind, c, v, click, buy):
    bce = F.binary_cross_entropy_with_logits; pc, pv = torch.sigmoid(c), torch.sigmoid(v); on = click > 0
    if kind == "只用点击样本": return bce(v[on], buy[on])
    if kind == "未点击当负例": return bce(v, buy)
    if kind == "点击加转化多任务": return bce(c, click) + bce(v[on], buy[on])
    return bce(c, click) + F.binary_cross_entropy((pc * pv).clamp(1e-7, 1 - 1e-7), buy)                   # ESMM：两个损失都在全部曝光上算

if __name__ == "__main__":
    tr, te = sample(300000, 1), sample(100000, 2); u, i, click, buy, q = tr; r = torch.Generator().manual_seed(3); truth = (torch.rand(len(te[4]), generator=r) < te[4]).float().numpy(); on = te[2].numpy() > 0
    print(f"曝光 {len(u)}  点击 {int(click.sum())}  转化 {int(buy.sum())}  点击人群的真实转化率 {q[click > 0].mean():.3f}  全部曝光 {q.mean():.3f}")
    print(f"上限：真实转化率的 AUC  全部曝光 {roc_auc_score(truth, te[4]):.3f}  点击样本 {roc_auc_score(truth[on], te[4][on]):.3f}")
    for kind, share in (("只用点击样本", True), ("未点击当负例", True), ("点击加转化多任务", True), ("ESMM 不共享表示", False), ("ESMM", True)):
        out = []
        for seed in range(2):
            torch.manual_seed(seed); m = Net(share); opt = torch.optim.Adam(m.parameters(), 2e-3, weight_decay=1e-5)
            for s in range(1500): b = torch.randint(0, len(u), (2048,)); c, v = m(u[b], i[b]); l = loss(kind, c, v, click[b], buy[b]); opt.zero_grad(); l.backward(); opt.step()
            with torch.no_grad(): c, v = m(te[0], te[1]); pv = torch.sigmoid(v); out.append((roc_auc_score(truth, v), roc_auc_score(truth[on], v[on]), pv.mean().item(), roc_auc_score(te[3], torch.sigmoid(c) * pv)))
        o = np.mean(out, 0); print(f"{kind:12s} 转化率 AUC：全部曝光 {o[0]:.3f}  点击样本 {o[1]:.3f}  平均预测 {o[2]:.3f}" + (f"  点击且转化 AUC {o[3]:.3f}" if "多任务" in kind or "ESMM" in kind else ""), flush=True)
```

单线程 CPU 上约 2 分钟。转化率 AUC（理论上限约 0.85）：

| 方法 | 全部曝光 | 只看点击样本 | 平均预测（真实 0.210） | 点击且转化 AUC |
| --- | --- | --- | --- | --- |
| 只用点击样本 | 0.567 | 0.670 | 0.353 | |
| 未点击当负例 | 0.567 | 0.674 | 0.028 | |
| 点击加转化多任务 | 0.572 | 0.673 | 0.347 | 0.735 |
| ESMM，不共享表示 | 0.579 | 0.675 | 0.363 | 0.773 |
| ESMM | **0.587** | 0.674 | 0.332 | **0.802** |

- 在“全部曝光”上，ESMM 的转化率 AUC 只高出约 0.02。真正明显的是最后一列：**按“点击且转化”排序时，从 0.735 升到 0.802**。如果业务最终要的是总转化，这一列才是目标。
- 如果只在点击样本上评测，几种方法看不出差别。**离线评测本身也带着选择偏差**。
- 平均预测 0.332 仍远高于 0.210。ESMM 减轻了偏差，没有消除它。

### PCGrad

两个任务部分要求相反，任务二的损失可放大 30 倍，网络宽度可以调小以加剧竞争。

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

def surgery(G, gen):                                                    # G：每行一个任务的梯度。只有夹角超过 90° 才投影
    out = G.clone()
    for i in range(len(G)):
        for j in torch.randperm(len(G), generator=gen).tolist():
            d = out[i] @ G[j]
            if i != j and d < 0: out[i] -= d / (G[j] @ G[j]) * G[j]
    return out.sum(0)

def data(n, seed, conflict):                                           # 两个任务：量级相差 s 倍，部分输入上要求相反
    r = np.random.default_rng(seed); X = r.normal(size=(n, 16)).astype(np.float32); a = np.sin(2 * X[:, 0]) + X[:, 1]; b = np.sin(2 * X[:, 2]) + X[:, 3]
    return torch.tensor(X), torch.tensor(np.stack([a + b, (1 - conflict) * b - conflict * a], 1) + r.normal(size=(n, 2)) * .2, dtype=torch.float32)

def fit(kind, tr, te, scale, width, steps=1500):
    out, neg = [], []
    for seed in range(4):
        torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed); body = nn.Sequential(nn.Linear(16, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU()); head = nn.Linear(width, 2); P = [*body.parameters()]; opt = torch.optim.Adam([*P, *head.parameters()], 3e-3); s = torch.tensor([1., scale])
        for t in range(steps):
            i = torch.randint(0, len(tr[0]), (128,)); L = ((head(body(tr[0][i])) - tr[1][i])**2).mean(0) * s; opt.zero_grad()
            if kind == "单任务": L = L[[seed % 2]]
            if kind == "PCGrad" or t % 25 == 0:
                G = torch.stack([torch.cat([g.flatten() for g in torch.autograd.grad(l, P, retain_graph=True)]) for l in L]); neg.append(float(len(G) > 1 and G[0] @ G[1] < 0))
            (L / L.detach()).sum().backward() if kind == "按损失归一" else L.sum().backward()
            if kind == "PCGrad":
                g, k = surgery(G, gen), 0
                for p in P: p.grad = g[k:k + p.numel()].view_as(p).clone(); k += p.numel()
            opt.step(); opt.param_groups[0]["lr"] = 3e-3 * (1 - t / steps)
        with torch.no_grad(): out.append(((head(body(te[0])) - te[1])**2).mean(0).numpy())
    return np.array(out), np.mean(neg)

if __name__ == "__main__":
    G = torch.tensor([[1., 0.], [-3., 3.]]); print("两个梯度相加", G.sum(0).tolist(), " PCGrad", surgery(G, torch.Generator().manual_seed(0)).tolist())
    tr, te = data(3000, 0, .5), data(5000, 1, .5)
    for scale, width in ((1., 64), (30., 64), (30., 8)):
        for k in ("直接相加", "按损失归一", "PCGrad"): e, neg = fit(k, tr, te, scale, width); e = e.mean(0); print(f"任务二损失×{scale:<4.0f} 宽度 {width:2d}  {k:8s} 任务一 {e[0]:.3f}  任务二 {e[1]:.3f}  梯度冲突的步数 {neg:.0%}", flush=True)
```

单线程 CPU 上约 2 分钟。均方误差（任务一 / 任务二）：

| 设置 | 直接相加 | 按损失归一 | PCGrad |
| --- | --- | --- | --- |
| 量级相同，宽 64 | 0.137 / 0.068 | 0.133 / 0.071 | 0.135 / 0.067 |
| 相差 30 倍，宽 64 | 0.181 / 0.078 | **0.133 / 0.071** | 0.175 / 0.078 |
| 相差 30 倍，宽 8 | 0.660 / **0.157** | **0.602** / 0.180 | 0.720 / 0.196 |

- **PCGrad 在这里没有带来好处**，窄网络上还更差。三成到八成的训练步存在梯度冲突，说明有冲突不等于需要处理。
- **按损失归一解决了量级悬殊**，而且几乎没有额外成本。

## 实验结论

- **ESMM**，公开数据，转化率 AUC：只用点击样本 66.00，把两者相除 67.56，ESMM 68.56。点击且转化 AUC：62.07、63.62、65.32。
- **PCGrad**：机器人多任务上，10 个任务全部学会，50 个任务学会约 70%；CIFAR-100 的 20 个任务上，与路由网络结合为 77.5%，不用时 74.7%。
- **反面证据**：2022 年的[《为直接相加辩护》](https://arxiv.org/abs/2201.04122)在加上常规正则后重新比较，发现没有哪种专门的梯度方法显著胜过直接相加。例如 CelebA 上是 0.9090 对 0.9093，而 PCGrad 每轮慢约 35 倍。

所以建议的顺序是：先让各任务的损失量级相当，再调权重和正则，仍有明显冲突时再考虑结构（PLE）或梯度方法。

## 用在流失预测时

“触达 → 打开 → 续费”是标准的 ESMM 链条，可以用触达全体训练“打开”和“打开且续费”。但请注意，它回答的是“打开的人里谁会续费”，**不是**“发了通知是否让人续费”。后者是因果问题，见[增量建模](../70-decision/uplift-metalearners.md)。

## 注意

1. ESMM 的损失只约束乘积。它假设给定特征后没有未观测的共同原因，否则转化率仍有偏差。
2. 转化可能延迟发生，近期的“未转化”不一定是真负例。
3. PCGrad 需要对每个任务单独反向传播，任务多时开销成倍增加。

## 在谱系中的位置

[MMoE 与 PLE](multi-task-experts.md) 的互补部分。样本选择偏差的更一般处理，是[增量建模](../70-decision/uplift-metalearners.md)和[因果森林](../70-decision/causal-forest-dragonnet.md)中的倾向得分。损失量级的归一与 [RevIN](revin-san.md) 对输入做的事相似。

## 自测

1. ESMM 没有直接监督转化率，为什么仍能学到它？
2. 夹角 100° 和 170°，PCGrad 各保留了多少原来的前进幅度（只看任务一，两者等长）？
3. 发现八成的训练步有梯度冲突，应该立刻换用 PCGrad 吗？

<details>
<summary>参考答案</summary>

1. 点击率由自己的标签确定，乘积由“点击且转化”确定，两者固定之后，转化率就被间接确定了。前提是点击率不接近 0。
2. $g_1'$ 沿 $g_1$ 方向的分量是 $1-\cos^2\theta=\sin^2\theta$。100° 时为 0.97，170° 时为 0.03。冲突越强，被削掉的越多。
3. 不必。先检查损失量级和权重。冲突在共享网络里很常见，直接相加也能到达合理的折中。

</details>

## 参考资料

- ESMM：[arXiv:1804.07931](https://arxiv.org/pdf/1804.07931)
- PCGrad：[arXiv:2001.06782](https://arxiv.org/pdf/2001.06782)
- 《In Defense of the Unitary Scalarization》：[arXiv:2201.04122](https://arxiv.org/pdf/2201.04122)

---

上一篇：[MMoE 与 PLE](multi-task-experts.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[Group DRO 与 Tent](group-dro-tent.md)
