# LoRA：只训练两个瘦矩阵

> **一句话**：把预训练好的大矩阵冻住，旁边加一个“瘦矩阵 × 扁矩阵”的旁路，只训练这条旁路。参数不到原来的 1%，换业务时只换旁路。

- 家族：迁移与优化
- 时间：2021
- 原文：[LoRA](https://arxiv.org/abs/2106.09685)

## 要解决什么问题

有了一个在全体用户上预训练的大模型，现在要用到十个业务上。每个业务全部微调一遍，会遇到三个问题：

1. **存储**：十份完整模型。GPT-3 一份就有 350 GB。
2. **训练显存**：每个参数都要存梯度和优化器状态，是推理时的好几倍。
3. **样本少**：小业务只有几百条标签，却放开了全部参数。

只训练最后的输出头，便宜但往往不够。LoRA 想要两者之间的一点：能改动中间层，又只用很少的参数。

## 推导

### 第一步：微调到底改了什么

微调之后的权重可以写成旧权重加一个改动：

```math
W=W_0+\Delta W,\qquad W_0\in\mathbb R^{d_{\text{out}}\times d_{\text{in}}}
```

论文的假设是： $\Delta W$ 虽然有 $d_{\text{out}}\times d_{\text{in}}$ 个数，真正重要的方向却很少，也就是**低秩**。预训练模型已经学到大多数有用的特征，适应新任务只是把少数方向加强或减弱。

### 第二步：直接按低秩来写

```math
h=W_0x+\frac{\alpha}{r}\,B\,A\,x,\qquad A\in\mathbb R^{r\times d_{\text{in}}},\quad B\in\mathbb R^{d_{\text{out}}\times r}
```

$W_0$ 不更新，只训练 $A$ 和 $B$。参数从 $d_{\text{out}}d_{\text{in}}$ 变成 $r(d_{\text{out}}+d_{\text{in}})$。 $d=512$、 $r=8$ 时是原来的 3.1%。

[▶ 动图：两个瘦矩阵，拼出一次改动](../../demos/lora-rank.html)

1. 播放。真正的改动有 3 个方向。第 1 对列和行之后还剩 47%，第 2 对之后剩 12%，第 4 对之后剩 1%。
2. 把“真正的方向数”调到 12，4 对只能做到剩 16%。**低秩是假设，不是定理**。
3. 把秩调到 10，参数 320 个，已经超过完整矩阵的 256 个。

### 第三步：怎样开始

$A$ 随机初始化， $B$ 从 **0** 开始。于是一开始 $BA=0$，模型与原来完全相同，训练从旧模型出发，不会一上来就被随机改动破坏。

两个不能同时为 0。对 $B$ 的梯度含有 $Ax$，对 $A$ 的梯度含有 $B$，都为 0 就永远不动。

系数 $\alpha/r$ 让更换 $r$ 时不必重新调学习率。

### 第四步：上线时合并

训练结束后算出 $W=W_0+\frac\alpha rBA$，就是一个普通矩阵，**推理没有任何额外开销**。换业务时，减去旧的 $BA$，再加上新的。

[▶ 动图：一个底座，许多个小插件](../../demos/lora-swap.html)

1. 播放。12 个业务各存一份需要 37.7 百万参数，一个底座加 12 个插件只要 4.33 百万。
2. 宽度调到 2048，一个插件只占 0.8%。**模型越宽越划算**。
3. 宽度调到 64，插件占到 25%。小模型用 LoRA 意义不大。

### 第五步：为什么可能比全部微调更好

[▶ 动图：数据少的时候，改得少反而好](../../demos/lora-forget.html)

1. 播放。50 条样本，40 个权重。全部放开时，训练误差一直下降，新用户上的误差停在 3.18；只放开 4 个方向，误差是 0.28。
2. 样本加到 400，差距缩小到 0.24 对 0.02。
3. 只放开 2 个方向，误差 1.36，因为需要改的有 3 个。

动图替模型事先选好了正确的方向，条件偏理想。LoRA 要自己找方向，优势没有这么大，看下面的实验。

## 图解

```mermaid
flowchart LR
    X["输入 x"] --> W["W₀<br/>冻结"] --> P(("＋"))
    X --> A["A：压到 r 维<br/>可训练"] --> B["B：还原<br/>从 0 开始"] -->|"× α/r"| P
    P --> H["输出"]
    B -.->|"上线前合并"| M["W₀ + (α/r)·B·A<br/>一个普通矩阵"]
```

## 手算例子

$W_0$ 是 2×2 单位矩阵， $r=1$， $\alpha=1$， $A=[1,\,-1]$， $B=[0.5,\,0]^\top$，输入 $x=[3,1]^\top$。

1. $Ax=3-1=2$。
2. $B(Ax)=[1.0,\,0]^\top$。
3. $h=[3,1]+[1,0]=[4,1]$。

合并后的矩阵是

```math
W_0+BA=\begin{bmatrix}1.5&-0.5\\0&1\end{bmatrix},\qquad W x=[4.5-0.5,\ 1]=[4,\,1]
```

两种算法结果相同。

## 从零实现

```python
import copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1); D, W, K = 40, 128, 16

class LoRA(nn.Module):
    """原来的权重冻结，只训练两个瘦矩阵：W0 x + (α/r)·B A x。B 从 0 开始，所以一开始与原模型完全相同。"""
    def __init__(s, base, r, alpha=8): super().__init__(); s.base = base; s.A = nn.Parameter(torch.randn(r, base.in_features) / r ** .5); s.B = nn.Parameter(torch.zeros(base.out_features, r)); s.c = alpha / r
    def forward(s, x): return s.base(x) + s.c * (x @ s.A.T) @ s.B.T
    def merged(s): m = copy.deepcopy(s.base); m.weight.data += s.c * s.B.data @ s.A.data; return m
def net(out): return nn.Sequential(nn.Linear(D, W), nn.ReLU(), nn.Linear(W, W), nn.ReLU(), nn.Linear(W, out))

class World:
    """老业务有 16 个目标，由同一个“老师”网络产生。新业务的老师：第一层权重加一个改动，改动的大小是原权重的一半；再换一个输出头。"""
    def __init__(s, change, seed=0):
        g = torch.Generator().manual_seed(seed); s.W1 = torch.randn(32, D, generator=g) / D ** .5 * 1.5; s.W2 = torch.randn(32, 32, generator=g) / 32 ** .5 * 1.5; s.H = torch.randn(K, 32, generator=g) / 32 ** .5; s.h = torch.randn(1, 32, generator=g) / 32 ** .5 * 2
        d = torch.randn(32, 2, generator=g) @ torch.randn(2, D, generator=g) if change == "低秩" else torch.randn(32, D, generator=g); s.V1 = s.W1 + .5 * d / d.norm() * s.W1.norm()
    def old(s, n, seed): g = torch.Generator().manual_seed(seed); x = torch.randn(n, D, generator=g); return x, F.relu(F.relu(x @ s.W1.T) @ s.W2.T) @ s.H.T
    def new(s, n, seed): g = torch.Generator().manual_seed(seed); x = torch.randn(n, D, generator=g); y = (F.relu(F.relu(x @ s.V1.T) @ s.W2.T) @ s.h.T)[:, 0]; return x, (y - s.mu) / s.sd + .3 * torch.randn(n, generator=g)
    def ready(s): s.mu, s.sd = 0., 1.; _, y = s.new(20000, 5); s.mu, s.sd = y.mean(), y.std(); return s
def fit(m, X, Y, Xv, Yv, lr, steps, wd=0.):
    P = [p for p in m.parameters() if p.requires_grad]; opt = torch.optim.AdamW(P, lr, weight_decay=wd); best = (9e9, None)
    for i in range(steps):
        for q in opt.param_groups: q["lr"] = lr * (1.02 - i / steps)
        b = torch.randint(0, len(X), (min(128, len(X)),)); l = F.mse_loss(m(X[b]).squeeze(-1), Y[b]); opt.zero_grad(); l.backward(); opt.step()
        if i % 50 == 49:
            with torch.no_grad(): v = F.mse_loss(m(Xv).squeeze(-1), Yv).item()
            if v < best[0]: best = (v, copy.deepcopy(m.state_dict()))
    m.load_state_dict(best[1]); return best[0]
def adapt(base, how, r):
    m = copy.deepcopy(base); m[4] = nn.Linear(W, 1)
    if how == "从头训练": return net(1)
    if how != "全部微调":
        for l in (m[0], m[2]): [p.requires_grad_(False) for p in l.parameters()]
        if how == "LoRA": m[0], m[2] = LoRA(m[0], r), LoRA(m[2], r)
    return m
if __name__ == "__main__":
    for change in ("低秩", "满秩"):
        w = World(change).ready(); torch.manual_seed(0); base = net(K); X, Y = w.old(60000, 1); Xv, Yv = w.old(2000, 2); print(f"[新业务的改动：{change}] 预训练误差 {fit(base, X, Y, Xv, Yv, 2e-3, 4000) / Yv.var().item():.3f}（占方差的比例）", flush=True); Xt, Yt = w.new(10000, 9); f = lambda m: (F.mse_loss(m(Xt).squeeze(-1), Yt).item() - .09)
        for n in (200, 2000, 20000):
            print(f"  {n} 条新标签（可解释方差之外的误差，越低越好）")
            for how, r in (("从头训练", 0), ("只训练输出头", 0), ("LoRA", 1), ("LoRA", 2), ("LoRA", 4), ("LoRA", 8), ("LoRA", 32), ("全部微调", 0)):
                E = []
                for s in range(3):
                    X, Y = w.new(n, 100 + s); v = max(n // 5, 40); best = (9e9, None)
                    for lr in (3e-4, 1e-3, 3e-3, 1e-2):                                # 每种做法各自用验证集挑学习率
                        torch.manual_seed(s); m = adapt(base, how, r); e = fit(m, X[v:], Y[v:], X[:v], Y[:v], lr, 1000)
                        if e < best[0]: best = (e, m)
                    with torch.no_grad(): E.append(f(best[1]))
                m = best[1]; ex = ""
                if how == "全部微调": d = torch.linalg.svdvals(m[0].weight.data - base[0].weight.data) ** 2; ex = f"  第一层改动的能量：前 2 个方向 {d[:2].sum() / d.sum():.2f}，前 8 个 {d[:8].sum() / d.sum():.2f}"
                if how == "LoRA" and r == 8:
                    q = copy.deepcopy(m); q[0], q[2] = m[0].merged(), m[2].merged()
                    with torch.no_grad(): ex = f"  合并后输出的最大差异 {(q(Xt) - m(Xt)).abs().max():.1e}"
                print(f"    {how + (f' r={r}' if r else ''):10s} 训练参数 {sum(p.numel() for p in m.parameters() if p.requires_grad):6d}  误差 {np.mean(E):.3f} ± {np.std(E):.3f}{ex}", flush=True)
```

先在有 16 个目标的“老业务”上用 6 万条数据预训练，再迁移到新业务。新业务对第一层权重的真实改动有两种：只有 2 个方向的**低秩**改动，和所有方向都变的**满秩**改动。3 个随机种子，每种做法各自用验证集挑学习率，单线程 CPU 约 20 分钟。

表中是新用户上的误差，已减去无法预测的噪声，越低越好。

**新业务的真实改动是低秩**

| 做法 | 训练参数 | 200 条 | 2000 条 | 20000 条 |
| --- | --- | --- | --- | --- |
| 从头训练 | 21889 | 0.522 ± 0.026 | 0.203 ± 0.006 | 0.077 ± 0.002 |
| 只训练输出头 | 129 | 0.409 ± 0.014 | 0.295 ± 0.001 | 0.283 ± 0.001 |
| LoRA， $r=1$ | 553 | 0.643 ± 0.090 | 0.114 ± 0.047 | 0.107 ± 0.063 |
| LoRA， $r=2$ | 977 | 0.629 ± 0.051 | 0.091 ± 0.008 | 0.017 ± 0.018 |
| LoRA， $r=4$ | 1825 | 0.592 ± 0.047 | 0.104 ± 0.013 | **0.006** ± 0.001 |
| LoRA， $r=8$ | 3521 | 0.440 ± 0.017 | 0.105 ± 0.005 | 0.009 ± 0.000 |
| LoRA， $r=32$ | 13697 | **0.314** ± 0.011 | **0.077** ± 0.004 | 0.013 ± 0.000 |
| 全部微调 | 21889 | 0.366 ± 0.038 | 0.105 ± 0.006 | 0.025 ± 0.000 |

**新业务的真实改动是满秩**

| 做法 | 训练参数 | 200 条 | 2000 条 | 20000 条 |
| --- | --- | --- | --- | --- |
| 从头训练 | 21889 | 0.642 ± 0.015 | 0.277 ± 0.009 | 0.104 ± 0.002 |
| 只训练输出头 | 129 | **0.323** ± 0.020 | 0.256 ± 0.004 | 0.243 ± 0.001 |
| LoRA， $r=1$ | 553 | 0.703 ± 0.135 | 0.263 ± 0.036 | 0.191 ± 0.029 |
| LoRA， $r=2$ | 977 | 0.631 ± 0.088 | 0.227 ± 0.011 | 0.135 ± 0.004 |
| LoRA， $r=4$ | 1825 | 0.569 ± 0.043 | 0.230 ± 0.007 | 0.102 ± 0.002 |
| LoRA， $r=8$ | 3521 | 0.462 ± 0.037 | 0.212 ± 0.012 | 0.072 ± 0.002 |
| LoRA， $r=32$ | 13697 | 0.351 ± 0.006 | 0.153 ± 0.010 | **0.025** ± 0.002 |
| 全部微调 | 21889 | 0.382 ± 0.020 | **0.149** ± 0.006 | 0.030 ± 0.001 |

- **假设成立时，小秩最好**。真实改动只有 2 个方向、有 2 万条标签时， $r=4$ 的误差 0.006，全部微调是 0.025，训练的参数只有它的 1/12。
- **假设不成立时，小秩学不到**。改动是满秩、2 万条时， $r=2$ 仍有 0.135， $r=32$ 才到 0.025。
- **标签极少时，小秩反而不好**。200 条时 $r=1$ 到 $r=4$ 都不如只训练输出头，波动也大。前面动图里“改得少反而好”的前提是方向已经选对，而这里 200 条不足以找到正确的方向。
- **改动很大一部分集中在少数方向，但并非全部**。低秩情形、2 万条时，全部微调对第一层的改动，前 2 个方向占 52% 的能量，前 8 个占 69%。真实需要的只有 2 个，其余来自噪声和训练过程。
- **合并没有损失**，合并前后输出最多相差百万分之二。
- **秩没有万能的取值**。先试 4、8、16，用验证集挑，并与只训练头、全部微调各比一次。

## 实验结论

- **小模型**：RoBERTa-base 在 GLUE 上，LoRA 用 30 万参数得到 87.2，全部微调用 1.25 亿参数得到 86.4。
- **GPT-3**：MNLI 准确率 91.7 对 89.5，WikiSQL 73.4 到 74.0 对 73.8，SAMSum 53.8 对 52.0。**与全部微调持平或略好**。
- **秩取多少**：GPT-3 上，WikiSQL 从 $r=1$ 的 73.4 到 $r=8$ 的 73.8，再到 $r=64$ 的 73.5，很早就饱和。
- **成本**：训练显存从 1.2 TB 降到 350 GB，保存的文件从 350 GB 降到 35 MB。
- **少样本**：MNLI 只给 100 条时，63.8 对 60.2。
- **与适配器相比**：在网络里串联小模块的方法也很省参数，但不能合并，批大小为 1 时延迟增加 20% 到 30%。

论文只在注意力层加 LoRA，没有系统研究前馈层。

## 用在流失预测时

1. 先在全部用户上预训练一个行为编码器，每个地区或产品线各训练一份 LoRA。新业务几百条标签就能开始，回滚也只要换掉一个小文件。
2. 与 [先训练头再微调](lp-ft.md) 可以组合：先单独训练输出头，再打开 LoRA。两者都在避免一开始就破坏旧特征。
3. 树模型、宽度只有几十的小网络，直接重新训练更简单。
4. 不同地区的数据格式、量级差别很大时，改动未必低秩。用满秩微调做一次对照，看奇异值下降得快不快。

## 注意

1. 冻结底座之后，底座的偏差也保留了下来。
2. 合并之后，同一批请求不能同时服务不同业务。要混合服务，就保留旁路，不合并。
3. 底座一旦更新，全部插件都要重新训练。
4. 少动参数不等于不会遗忘，合并后的模型在老业务上的表现也要检查。

## 在谱系中的位置

它与 [LP-FT](lp-ft.md) 都在回答“怎样微调而不毁掉预训练”，LP-FT 管顺序，LoRA 管自由度。[BatchEnsemble](../00-foundations/batchensemble.md) 与 [TabM](../20-tabular/tabm.md) 用秩 1 的改动做集成，形式相近，目的不同：那里是要许多个不同的模型。把大模型压小的另一条路是[知识蒸馏](distillation.md)。

## 自测

1. $A$ 和 $B$ 都初始化为 0 会怎样？
2. 为什么适配器有额外延迟，LoRA 没有？
3. 全部微调一定包含 LoRA 能到达的所有解，为什么 LoRA 有时反而更好？

<details>
<summary>参考答案</summary>

1. 两者的梯度都乘着对方，全为 0，永远学不动。
2. 适配器是串在中间的非线性模块，没法并进原来的矩阵。LoRA 是并联的线性旁路，可以直接加进去。
3. 能到达不等于会到达。样本少时，全部微调会用多余的自由度去拟合噪声，限制在低秩里相当于正则化。

</details>

## 参考资料

- LoRA：[arXiv:2106.09685](https://arxiv.org/pdf/2106.09685)

---

上一篇：[LP-FT](lp-ft.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[知识蒸馏](distillation.md)
