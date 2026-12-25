# Muon：让权重矩阵的每个方向都动起来

> **一句话**：Adam 逐个参数调整步长，Muon 把整个权重矩阵的更新“拉圆”，让强方向和弱方向走同样远。它在表格网络上的平均名次很好，但并非处处更优。

- 家族：优化与迁移
- 时间：Muon 2024；表格优化器评测 2026
- 原文：[Muon（Keller Jordan 等）](https://kellerjordan.github.io/posts/muon/) · [表格深度学习的优化器评测](https://arxiv.org/abs/2604.15297)

## 要解决什么问题

表格网络的论文大多比较结构，优化器几乎都默认用 AdamW。2026 年的评测换了一个角度：**固定网络，只换优化器**，差别有多大？结论是有稳定的小幅提升，而且 Muon 的平均名次最好。

要理解原因，先看权重矩阵的更新长什么样。训练中，梯度矩阵往往只有少数几个方向很强，其余方向很弱。直接按梯度更新，弱方向几乎不动，而它们可能正好对应少见但有用的规律。

## 推导

### 第一步：把矩阵拆成方向和强度

任何更新矩阵都能写成奇异值分解：

```math
G=U\,\mathrm{diag}(s_1,s_2,\dots)\,V^\top
```

$U,V$ 是方向， $s_i$ 是每个方向的强度。普通梯度下降沿第 $i$ 个方向走的距离正比于 $s_i$。

### 第二步：把强度全部设为 1

Muon 的更新是

```math
W\leftarrow W-\eta\,UV^\top
```

方向保留，强度抹平。它也有明确的含义：在“更新矩阵的最大奇异值不超过 $\eta$”的限制下， $-\eta UV^\top$ 是让损失下降最快的一步。

### 第三步：与 Adam 差在哪里

Adam 逐个元素除以自己的历史幅度，第一步近似于取符号。看一个例子，梯度的两个方向强度是 3 和 0.1，而且方向与坐标轴成 45 度：

```math
G=\begin{bmatrix}1.55&1.45\\1.45&1.55\end{bmatrix}
\quad\Rightarrow\quad
\text{Adam}\approx\begin{bmatrix}1&1\\1&1\end{bmatrix},\qquad
\text{Muon}=\begin{bmatrix}1&0\\0&1\end{bmatrix}
```

Adam 的结果奇异值是 2 和 0，**弱方向完全消失了**。Muon 两个方向都是 1。当方向恰好与坐标轴对齐时，Adam 也能分开调整，两者相近。

[▶ 动图：狭长的山谷里，三种走法](../../demos/muon-valley.html)

1. 播放。两个方向的陡峭程度差 50 倍，夹角 45 度。40 步后误差：普通梯度 0.26，Adam 0.43，Muon 0.00。
2. 夹角调到 0，Adam 降到 0.05，因为方向与坐标轴对齐了。
3. 陡峭程度之比调到 1，普通梯度就能到 0。
4. **梯度噪声调到 0.5**，Muon 变成 0.45，比普通梯度的 0.35 更差。弱方向上主要是噪声，拉到同样强等于放大噪声。

### 第四步：不做奇异值分解，怎样得到结果

每步都分解一次太慢。Muon 用一个多项式反复作用（牛顿-舒尔茨迭代）：

```math
X\leftarrow 3.4445\,X-4.775\,XX^\top X+2.0315\,(XX^\top)^2X
```

每次作用都只改变奇异值： $s\to3.4445s-4.775s^3+2.0315s^5$，方向不变。先把 $X$ 除以自身的范数，使 $s\le1$，迭代 5 次即可。系数不追求精确收敛到 1，只求让很小的 $s$ 尽快变大，所以结果在 0.7 到 1.2 之间波动。

[▶ 动图：把椭圆拉成圆：正交化做了什么](../../demos/muon-orth.html)

1. 播放。椭圆两轴是 1.00 和 0.100，第一次迭代后变成 0.70 和 0.338，第二次之后已接近圆。
2. 短轴比例调到 0.02，6 次后仍能拉到 1.119。
3. 比例调到 1，本来就是圆，也会在 0.71 到 1.1 之间摆动，这是系数的取舍。

### 第五步：完整的更新

1. 动量： $M\leftarrow\beta M+G$，常用 $\beta=0.95$。
2. 对 $G+\beta M$ 做上面的迭代，得到 $O$。
3. 更新： $W\leftarrow W-\eta\,O$，再加权重衰减。

**只用于隐藏层的二维权重**。偏置、归一化参数、嵌入和输出层仍用 AdamW。

### 第六步：同一篇评测里的另一个赢家

权重的指数滑动平均（EMA）不改变训练，只在旁边维护一份平均后的权重用来预测：

```math
\bar W\leftarrow\beta\bar W+(1-\beta)W
```

[▶ 动图：把最近的权重平均一下](../../demos/muon-ema.html)

1. 播放。后半程离最优值的平均距离，原始权重 0.42，滑动平均 0.15。
2. 把学习率降到 0.1，原始权重也只有 0.23，平均的好处变小。
3. 保留比例调到 0.99，滑动平均反而是 0.73，因为 200 步里还没忘掉起点。**训练步数少时，保留比例不能太高**。

## 图解

```mermaid
flowchart LR
    G["梯度矩阵"] --> M["动量"] --> N["除以范数"] --> O["多项式迭代 5 次<br/>奇异值拉到 1 附近"] --> W["更新隐藏层权重"]
    G2["偏置、输出层的梯度"] --> A["AdamW"] --> W2["更新其余参数"]
    W --> E["可选：滑动平均后用于预测"]
    W2 --> E
```

## 手算例子

一个方向的奇异值 $s=0.1$，迭代：

- 第一次： $0.3445-0.0048+0.00002=0.340$。
- 第二次： $1.170-0.187+0.009=0.992$。

两次就从 0.1 到接近 1。若 $s=0.001$，每次约放大 3.44 倍，5 次后为 0.47，放大了约 470 倍。**原本几乎不存在的方向也会被放大**，这既是优点，也是噪声的来源。

## 从零实现

```python
import sys, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)

def orthogonalize(G, steps=5):
    """牛顿-舒尔茨迭代：把 G = U S Vᵀ 变成约等于 U Vᵀ，奇异值都推到 1 附近，不必做 SVD。"""
    X = G if G.shape[0] >= G.shape[1] else G.T; X = X / (X.norm() + 1e-7); a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps): A = X.T @ X; X = X @ (a * torch.eye(len(A)) + b * A + c * A @ A)
    return X if G.shape[0] >= G.shape[1] else X.T
class Muon(torch.optim.Optimizer):                                          # 只管隐藏层的二维权重；偏置和输出层仍用 AdamW
    def __init__(s, ps, lr=.01, beta=.95, wd=.01): super().__init__(ps, dict(lr=lr, beta=beta, wd=wd))
    @torch.no_grad()
    def step(s):
        for g in s.param_groups:
            for p in g["params"]:
                m = s.state[p].setdefault("m", torch.zeros_like(p)); m.mul_(g["beta"]).add_(p.grad); u = orthogonalize(p.grad + g["beta"] * m)     # Nesterov 动量
                p.mul_(1 - g["lr"] * g["wd"]).add_(u, alpha=-g["lr"] * max(1, p.shape[0] / p.shape[1]) ** .5)

def tasks():
    from sklearn.datasets import load_digits, load_breast_cancer, load_diabetes
    r = np.random.default_rng(0); n = 6000; X = r.normal(size=(n, 20)); Q = np.linalg.qr(r.normal(size=(20, 20)))[0]; XC = X @ (Q * np.logspace(0, -2, 20)) @ Q.T    # 特征高度相关
    sm = np.sin(X[:, 0] * 2) + X[:, 1] * X[:, 2] + np.abs(X[:, 3]); st = (X[:, 0] > 0) * 1. + (X[:, 1] > .5) * (X[:, 2] < 0) * 2 - (np.abs(X[:, 3]) > 1); lo = (X @ Q[:, :3]); lat = np.tanh(lo[:, 0] * 2) + lo[:, 1] * lo[:, 2]
    z = lambda v, s=.3: (v - v.mean()) / v.std() + s * r.normal(size=n)
    out = {"平滑函数": (X, z(sm)), "阶梯函数": (X, z(st)), "相关特征": (XC, z(sm)), "隐藏的三个方向": (X, z(lat)), "高噪声": (X, z(sm, 2.))}
    for nm, f in (("手写数字", load_digits), ("乳腺癌", load_breast_cancer), ("糖尿病", load_diabetes)): d = f(); out[nm] = (d.data, d.target)
    return out
def mlp(d, k, w=192): return nn.Sequential(nn.Linear(d, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, k))
def run(X, y, opt, lr, seed, ema=False, epochs=50):
    r = np.random.default_rng(seed); n = len(X); cls = y.dtype.kind == "i"; i = r.permutation(n); a, b = int(.64 * n), int(.8 * n); mu, sd = X[i[:a]].mean(0), X[i[:a]].std(0) + 1e-6; X = torch.tensor((X - mu) / sd, dtype=torch.float32)
    if cls: y, k = torch.tensor(y), int(y.max()) + 1
    else: y, k = torch.tensor((y - y[i[:a]].mean()) / y[i[:a]].std(), dtype=torch.float32), 1
    loss = (lambda o, t: F.cross_entropy(o, t)) if cls else (lambda o, t: F.mse_loss(o[:, 0], t)); score = (lambda o, t: (o.argmax(1) == t).float().mean().item()) if cls else (lambda o, t: 1 - F.mse_loss(o[:, 0], t).item() / t.var().item())
    torch.manual_seed(seed); m = mlp(X.shape[1], k); em = copy.deepcopy(m); hid = [m[j].weight for j in (0, 2, 4)]; rest = [p for p in m.parameters() if not any(p is h for h in hid)]
    O = [torch.optim.AdamW(m.parameters(), lr, weight_decay=.01)] if opt == "AdamW" else [Muon(hid, lr), torch.optim.AdamW(rest, 1e-3, weight_decay=.01)] if opt == "Muon" else [torch.optim.SGD(m.parameters(), lr, .9)]
    best, bad, early = (-9, 0), 0, 0.; tr = i[:a].copy(); bs = 256 if a > 2000 else 64
    for ep in range(epochs):
        r.shuffle(tr)
        for s in range(0, a - bs + 1, bs):
            j = tr[s:s + bs]; L = loss(m(X[j]), y[j]); [o.zero_grad() for o in O]; L.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); [o.step() for o in O]
            if ema: [p.lerp_(q, .01) for p, q in zip([*map(lambda v: v.data, em.parameters())], [*map(lambda v: v.data, m.parameters())])]
        with torch.no_grad(): e = em if ema else m; v = score(e(X[i[a:b]]), y[i[a:b]])
        if ep == 2: early = score(e(X[i[b:]]).detach(), y[i[b:]])
        if v > best[0]: best, bad = (v, score(e(X[i[b:]]).detach(), y[i[b:]])), 0
        elif (bad := bad + 1) >= 10: break
    return *best, early
if __name__ == "__main__":
    G = torch.randn(64, 8) @ torch.randn(8, 32) + .05 * torch.randn(64, 32); f = lambda M: " ".join(f"{v:.2f}" for v in torch.linalg.svdvals(M)[[0, 3, 7, 8, 20, 31]]); print("奇异值（第 1、4、8、9、21、32 个） 处理前", f(G / G.norm()), " 处理后", f(orthogonalize(G)))
    grid = {"SGD": (.03, .1), "AdamW": (1e-3, 3e-3, 1e-2), "Muon": (1e-3, 3e-3, 1e-2)}
    for nm, (X, y) in tasks().items():
        out = []
        for lab, opt, ema in (("SGD 动量", "SGD", False), ("AdamW", "AdamW", False), ("AdamW + EMA", "AdamW", True), ("Muon", "Muon", False)):
            R = {lr: [run(X, y, opt, lr, s, ema) for s in range(3)] for lr in grid[opt]}; lr = max(R, key=lambda q: np.mean([v[0] for v in R[q]])); T = [t[1] for t in R[lr]]; out.append(f"{lab} {np.mean(T):.3f} ± {np.std(T):.3f}（3 轮时 {np.mean([t[2] for t in R[lr]]):.3f}）")
        print(f"{nm:8s} " + "  ".join(out), flush=True)
```

单线程 CPU 上约 9 分钟。每个优化器在验证集上选学习率，最多 50 轮，带早停，3 个随机种子。前五个任务是人造数据（6000 行、20 列），后三个是 scikit-learn 自带的小数据。回归报告 R²，分类报告准确率：

| 任务 | SGD 动量 | AdamW | AdamW + EMA | Muon |
| --- | --- | --- | --- | --- |
| 平滑函数 | **0.838 ± 0.010** | 0.829 ± 0.014 | **0.838 ± 0.011** | 0.806 ± 0.023 |
| 阶梯函数 | 0.687 ± 0.015 | 0.704 ± 0.035 | **0.728 ± 0.022** | 0.583 ± 0.026 |
| 相关特征 | 0.338 ± 0.016 | 0.328 ± 0.036 | **0.368 ± 0.028** | 0.300 ± 0.025 |
| 隐藏的三个方向 | **0.881 ± 0.007** | 0.879 ± 0.001 | 0.880 ± 0.001 | 0.860 ± 0.008 |
| 高噪声 | 0.075 ± 0.018 | 0.086 ± 0.006 | **0.088 ± 0.005** | 0.083 ± 0.020 |
| 手写数字 | 0.971 ± 0.007 | 0.977 ± 0.007 | 0.978 ± 0.005 | **0.981 ± 0.008** |
| 乳腺癌 | 0.965 ± 0.007 | 0.965 ± 0.012 | **0.971 ± 0.004** | 0.962 ± 0.011 |
| 糖尿病 | 0.383 ± 0.032 | 0.373 ± 0.052 | 0.387 ± 0.034 | **0.410 ± 0.008** |

- **Muon 没有复现论文里的平均优势**：8 个任务里只有手写数字和糖尿病排第一，领先幅度都在种子波动之内；五个人造任务上全部低于 AdamW，阶梯函数上差距最大，0.583 对 0.704。
- **EMA 最省心**：8 个任务都不低于 AdamW，阶梯函数上从 0.704 提高到 0.728。
- **训练初期不能用 EMA 的结果**。只训 3 轮时，平滑函数上 EMA 只有 0.091，AdamW 已有 0.696。
- 三个可能的原因，这里没有逐一验证：数据小；人造任务只有几个列有用，其余方向都是噪声；学习率只试了 3 档，没有衰减，而论文每种优化器搜索 100 次。
- 代码第一行输出验证了正交化：一个以 8 个方向为主的矩阵，归一化后第 1 与第 8 个奇异值是 0.49 和 0.18，处理后是 1.20 和 1.13。但几乎为 0 的第 9 个也变成 1.13，第 32 个变成 0.50。**噪声方向同样被拉高了**。

## 实验结论

- **论文的规模**：17 个数据集，15 种优化器，每种用 100 次搜索调参，再跑 10 个种子。
- **普通 MLP**：平均名次 Muon 1.7，AdamW + EMA 1.8，Schedule-Free 1.8，SGD 3.9。Muon 相对 AdamW 平均提高 0.32%，17 个数据集里 12 胜 3 平 2 负。EMA 平均提高 0.66%，12 胜 4 平 1 负。
- **换成 TabM，优势消失**：带数值嵌入的 TabM 上，AdamW 的名次 2.17 反而最好，EMA 2.21，Muon 2.57。TabM 本身就是集成，已经得到了部分相同的好处。
- **代价**：MLP 上每次训练时间是 AdamW 的 2.98 倍，TabM 上是 1.18 倍。
- 论文没有解释 Muon 为什么有效，更新公式也是引用 Jordan 等人的工作。上面的几何解释来自 Muon 的定义，不是这篇评测的结论。

## 用在流失预测时

1. 先调好 AdamW 的学习率和权重衰减，再加 EMA。它几乎不增加成本，也不改变训练。
2. 使用普通 MLP 且数据量较大时，可以把 Muon 当作一次搜索选项，**连同学习率一起重调**。
3. 已经在用 [TabM](../20-tabular/tabm.md) 或提升树集成，不必优先尝试。
4. 流失标签噪声大，正好是弱方向多为噪声的情形，一定要用验证集确认。

## 注意

1. Muon 的学习率含义与 AdamW 不同：它决定每个方向走多远，不受梯度大小影响，因此不能直接沿用。
2. 权重衰减对 Muon 更重要，因为更新幅度不会随梯度减小而自动变小，还应配合学习率衰减。
3. 比较优化器时，每种都要单独调参。用 AdamW 的参数跑 Muon，得到的结论没有意义。

## 在谱系中的位置

[Toto 2.0](../10-time-series/toto.md) 用的 NorMuon 和 [TabICL](../20-tabular/tabicl.md) 用的 Muon 都属于这一类。与 [RealMLP](../20-tabular/realmlp.md) 的看法一致：训练细节的收益，常常不亚于换结构。训练久了学不动的问题见 [可塑性丧失](plasticity.md)。

## 自测

1. 梯度方向与坐标轴对齐时，Muon 相对 Adam 还有优势吗？
2. 为什么输出层通常不用 Muon？
3. 标签噪声很大时，Muon 可能出现什么问题？

<details>
<summary>参考答案</summary>

1. 优势很小。此时 Adam 逐元素的调整等同于逐方向的调整。
2. 输出层一维很小（类别数或 1），奇异值很少，拉平几乎没有意义。单输出时就是一个向量，正交化等于只做归一化，会丢掉梯度大小的信息。
3. 弱方向主要是噪声，被放大到与真实信号同样的步长，容易过拟合。应减小学习率、加强早停，或退回 AdamW。

</details>

## 参考资料

- 表格深度学习的优化器评测：[arXiv:2604.15297](https://arxiv.org/pdf/2604.15297)
- Muon：[Keller Jordan 的说明](https://kellerjordan.github.io/posts/muon/)

---

上一篇：[Group DRO 与 Tent](group-dro-tent.md) ｜ [返回目录](../../../README.md)
