# BatchEnsemble：共享权重的集成

> **一句话**：多个模型共用一个大权重矩阵，每个成员只多带两根小向量，就能得到近似集成的效果。

- 家族：基础构件
- 时间：ICLR 2020
- 原文：[arXiv:2002.06715](https://arxiv.org/abs/2002.06715)

## 要解决什么问题

训练 $k$ 个独立网络再平均，几乎总能提高精度，也能给出更可靠的不确定性，但存储和计算都乘以 $k$。能不能只付一个网络多一点点的代价？要回答它，先要弄清集成的好处究竟从哪里来。

## 集成为什么有效

### 方差公式

设每个成员的误差为 $e_i$，均值 0，方差 $\sigma^2$，两两相关系数 $\rho$。平均后的误差方差为：

```math
\mathrm{Var}\Big(\frac1k\sum_ie_i\Big)=\frac{1}{k^2}\Big[k\sigma^2+k(k-1)\rho\sigma^2\Big]=\rho\,\sigma^2+\frac{1-\rho}{k}\,\sigma^2
```

- $k\to\infty$ 时，第二项消失，**第一项 $\rho\sigma^2$ 永远留下**。
- $\rho=1$（成员完全相同）时，平均没有任何作用。

所以提高集成效果有两条路：让单个成员更准（减小 $\sigma^2$），或让成员更不同（减小 $\rho$）。两者经常冲突。

[▶ 动图：集成为什么有效](../../demos/ensemble-variance.html)

把 $\rho$ 调到 0，再调到 0.8，对比下方曲线。 $\rho=0.8$ 时，从 1 个加到 16 个成员，方差只从 1 降到约 0.81，大部分计算都浪费了。

### 平方误差下的保证

对平方误差，还有一个不需要任何假设的恒等式（Krogh 与 Vedelsby，1995）， $\bar f$ 为成员平均：

```math
\underbrace{(\bar f-y)^2}_{\text{集成误差}}=\underbrace{\frac1k\sum_i(f_i-y)^2}_{\text{成员平均误差}}-\underbrace{\frac1k\sum_i(f_i-\bar f)^2}_{\text{成员分歧}}
```

分歧不可能为负，所以集成**一定不差于成员的平均水平**，但可能不如最好的那个成员。

### 差异从哪里来

| 来源 | 例子 | 强度 |
| --- | --- | --- |
| 不同数据 | Bagging | 中等，但每个成员少看数据 |
| 不同初始化 | Deep Ensembles | 强。网络收敛到不同的解 |
| 不同子网络 | Dropout | 较弱 |
| 不同扰动向量 | **BatchEnsemble** | 介于中间 |

## 秩 1 技巧

### 定义

第 $i$ 个成员的权重是共享矩阵逐元素乘上一个秩 1 矩阵：

```math
\overline W_i=W\odot(s_ir_i^\top)
```

### 不用真的构造它

逐元素展开第 $a$ 个输出：

```math
(\overline W_ix)_a=\sum_bW_{ab}\,s_a\,r_b\,x_b=s_a\sum_bW_{ab}(r_bx_b)
```

也就是

```math
\overline W_ix=s_i\odot\big(W(r_i\odot x)\big)
```

先缩放输入，过共享矩阵，再缩放输出。 $k$ 个成员的输入可以叠成一个大批次，只做**一次**矩阵乘法。

[▶ 动图：BatchEnsemble 秩 1 技巧](../../demos/batchensemble-rank1.html)

### 为什么恰好是秩 1

秩 1 矩阵是唯一能把“对权重的扰动”拆成“对输入和输出的缩放”的形式。秩 2 需要两次前向再相加，成本翻倍。这个选择是效率决定的，表达力有限是它的代价。

它和 LoRA 的区别：LoRA 是 $W+BA$，加法；这里是 $W\odot sr^\top$，乘法。乘法扰动只能放大、缩小或翻转已有的连接，不能凭空造出 $W$ 里不存在的连接。

## 图解

```mermaid
flowchart LR
    X["输入 x"] --> R1["⊙ r₁"]
    X --> R2["⊙ r₂"]
    X --> Rk["⊙ r_k"]
    R1 --> W["共享权重 W"]
    R2 --> W
    Rk --> W
    W --> S1["⊙ s₁"] --> Y1["成员 1 输出"]
    W --> S2["⊙ s₂"] --> Y2["成员 2 输出"]
    W --> Sk["⊙ s_k"] --> Yk["成员 k 输出"]
    Y1 & Y2 & Yk --> A["平均"]
```

## 手算例子

$`W=\begin{bmatrix}1&2\\3&4\end{bmatrix}`$， $x=[1,1]$， $r=[1,-1]$， $s=[-1,1]$。

1. $r\odot x=[1,-1]$
2. $W[1,-1]^\top=[-1,-1]$
3. 乘 $s$ 得 $[1,-1]$

直接法： $`W\odot(sr^\top)=\begin{bmatrix}-1&2\\3&-4\end{bmatrix}`$，乘 $x$ 得 $[1,-1]$，结果相同。

参数量：输入输出各 512 维时， $W$ 有约 26 万个参数，每多一个成员只多 1024 个，约 0.4%。

## 训练细节

- **初始化**： $r,s$ 取随机 $\pm1$。符号翻转不改变数值大小，却让每个成员从一开始就看到不同的“镜像”。若全部初始化为 1，成员之间没有差异，梯度也相同，会始终保持一致。
- **共享 $W$ 的梯度**：所有成员的梯度在 $W$ 上汇总， $W$ 学到的是对各种镜像都有用的特征，因而兼有正则化作用。
- **数据分配**：原论文把一个批次切成 $k$ 份，每个成员只看一份，因此总步数要增加约 50%。[TabM](../20-tabular/tabm.md) 则让每个成员看独立抽取的完整批次。
- **损失必须分别计算再相加**，不能先平均预测再算损失。后者会让成员合作去拟合同一个目标，失去各自独立的预测能力。
- **权重衰减**： $r,s$ 通常不做衰减，否则会被拉向 0，关闭整个神经元。

[▶ 动图：成员数与初始化](../../demos/batchensemble-params.html)

1. 默认的随机 $\pm1$ 初始化，成员从第 0 步就不同，训练后仍在没有数据的中间段保持分歧。
2. 切换到“全取 1”，所有细线重合成一条，训练到底也不会分开。这直接说明**初始化是 BatchEnsemble 的必要条件，不是细节**。
3. 切换到独立网络，参数更多，分歧也更自由。
4. 把 $k$ 从 1 增加到 8，平均线越来越稳，但增加到后面收益递减。

单次小实验的误差高低受中间空白段影响很大，这里只看成员是否分得开。

## 从零实现，并测量相关系数

用同一个小回归任务比较三种方案，除了误差，还直接测出成员误差的相关系数 $\rho$。

```python
import torch, torch.nn as nn, torch.nn.functional as F
sign = lambda *s: torch.randint(0, 2, s).float()*2 - 1

class Layer(nn.Module):
    """mode: be 共享 W 加秩 1 向量；deep 每个成员独立的 W。"""
    def __init__(self, a, b, k, mode):
        super().__init__(); self.mode = mode; self.W = nn.Parameter(torch.randn(*((k,) if mode == "deep" else ()), a, b)/a**.5); self.b = nn.Parameter(torch.zeros(k, b))
        if mode == "be": self.r, self.s = nn.Parameter(sign(k, a)), nn.Parameter(sign(k, b))
    def forward(self, x):                                                    # x: k, B, a
        if self.mode == "deep": return torch.einsum("kba,kac->kbc", x, self.W) + self.b[:, None]
        return ((x*self.r[:, None]) @ self.W)*self.s[:, None] + self.b[:, None]
def net(k, mode, w=128): return nn.Sequential(Layer(10, w, k, mode), nn.ReLU(), Layer(w, w, k, mode), nn.ReLU(), Layer(w, 1, k, mode))

f = lambda x: (3*x[:, 0]).sin() + x[:, 1]*x[:, 2] + (x[:, 3] > 0).float()
def run(k, mode, seed):
    torch.manual_seed(100 + seed); X = torch.rand(600, 10)*2 - 1; y = f(X) + .3*torch.randn(600); Xt = torch.rand(3000, 10)*2 - 1; yt = f(Xt)
    torch.manual_seed(seed); m = net(k, mode); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2); best = None
    for ep in range(60):
        idx = torch.stack([torch.randperm(600) for _ in range(k)])           # 每个成员自己的数据顺序
        for i in range(0, 600, 60):
            b = idx[:, i:i+60]; l = F.mse_loss(m(X[b])[..., 0], y[b]); opt.zero_grad(); (l*k).backward(); opt.step()
    with torch.no_grad(): P = m(Xt.expand(k, -1, -1))[..., 0]
    E = P - yt; mse = lambda e: e.pow(2).mean().item(); C = torch.corrcoef(E) if k > 1 else torch.ones(1, 1); rho = ((C.sum() - k)/(k*(k-1))).item() if k > 1 else 1.
    return mse(E), mse(E.mean(0)), rho, sum(p.numel() for p in m.parameters())
for name, k, mode in (("单模型", 1, "deep"), ("BatchEnsemble k=8", 8, "be"), ("独立集成 k=8", 8, "deep")):
    r = torch.tensor([run(k, mode, s) for s in range(4)]).mean(0); print(f"{name:18s} 单个成员 {r[0]:.4f}  平均后 {r[1]:.4f}  误差相关系数 {r[2]:.2f}  参数 {int(r[3]):,}")
```

4 个随机种子的平均：

| | 单个成员误差 | 平均后误差 | $\rho$ | 参数 |
| --- | --- | --- | --- | --- |
| 单模型 | 0.263 | 0.263 | – | 18,049 |
| BatchEnsemble， $k=8$ | 0.227 | **0.160** | 0.67 | 24,032 |
| 独立集成， $k=8$ | 0.250 | 0.208 | 0.81 | 144,392 |

BatchEnsemble 只多了三分之一的参数，误差降低约 39%，在这个任务上甚至胜过独立集成。**不要把这个结论推广**：数据只有 600 条且噪声大，所有模型都在过拟合，共享权重的正则化作用被放大了。下面论文在图像任务上的结果相反。

也可以用方差公式核对：独立集成 $0.25\times(0.81+0.19/8)=0.208$，与实测一致。

## 论文结果

ResNet-32，4 个成员：

| 方法 | CIFAR-10 | CIFAR-100 | 额外参数 |
| --- | --- | --- | --- |
| 单模型 | 95.31 | 78.32 | 0 |
| MC Dropout | 95.72 | 78.89 | 0 |
| BatchEnsemble | 95.94 | 80.32 | 约 10% |
| 独立集成 | **96.30** | **81.02** | 300% |

它拿到了独立集成的大部分收益，但没有全部拿到。论文归因于秩 1 扰动表达力有限，成员不如独立训练的模型那么不同。

论文还把它用于**终身学习**：学第一个任务时训练 $W$，之后冻结 $W$，每个新任务只学一对 $r,s$，因此不会遗忘旧任务。

## 与其他省钱方案对比

| | 参数 | 训练成本 | 推理成本 | 成员差异来源 |
| --- | --- | --- | --- | --- |
| 独立集成 | $k$ 倍 | $k$ 倍 | $k$ 倍 | 初始化、数据顺序 |
| MC Dropout | 1 倍 | 1 倍 | $k$ 倍 | 随机丢弃 |
| 快照集成 | $k$ 倍 | 1 倍 | $k$ 倍 | 训练轨迹上的不同时刻 |
| 权重平均（SWA） | 1 倍 | 约 1 倍 | 1 倍 | 平均的是权重，不是预测 |
| **BatchEnsemble** | 约 1 倍 | 一次前向，批量放大 $k$ 倍 | 同左 | 秩 1 缩放 |

## 注意

1. **参数省了，计算没有省**。前向计算和激活显存仍随 $k$ 增长，只是可以并行。延迟敏感时要实测。
2. **先测 $\rho$ 再决定 $k$**。用验证集误差算相关系数，代入公式就能预测再加成员值不值得。
3. **分类任务平均概率，而不是平均 logits**，两者含义不同，校准表现也不同。
4. **提升树也是相加，但机制不同**：[GBDT](gbdt.md) 后一棵依赖前一棵，减小的是偏差；这里的成员并列，减小的是方差。

## 在谱系中的位置

直接后继是 [TabM](../20-tabular/tabm.md)，它把这个想法搬到表格 MLP，并改了初始化方式。与它对照的顺序集成是 [GBDT](gbdt.md)。

## 自测

1. 如果所有 $r,s$ 都初始化成 1，成员之间还会产生差异吗？
2. $\rho=0.5$ 时，成员从 4 个加到 8 个，方差降低多少？
3. 为什么损失要对每个成员分别计算？

<details>
<summary>参考答案</summary>

1. 若每个成员看到的数据也相同，就不会：输入、权重、梯度都相同，成员始终一样。若数据不同，会产生少量差异，但远弱于随机符号。
2. 从 $0.5+0.5/4=0.625$ 降到 $0.5+0.5/8=0.5625$，只降 10%。
3. 先平均再算损失，只要求平均值正确，成员可以互相抵消错误，变成一个大网络。分别计算才能保证每个成员本身就是合格的模型。

</details>

## 参考资料

- Wen、Tran、Ba：[arXiv:2002.06715](https://arxiv.org/abs/2002.06715)
- Deep Ensembles：[arXiv:1612.01474](https://arxiv.org/abs/1612.01474)
- 从损失地形解释集成的多样性：[arXiv:1912.02757](https://arxiv.org/abs/1912.02757)
- Krogh 与 Vedelsby，1995，分歧分解：[NeurIPS 论文页](https://papers.nips.cc/paper/1994/hash/b8c37e33defde51cf91e1e03e51657da-Abstract.html)
- 表格方向的后续：[TabM 官方代码](https://github.com/yandex-research/tabm)

---

上一篇：[线性注意力与 Gated DeltaNet](linear-attention-deltanet.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[自监督三大范式](ssl-paradigms.md)
