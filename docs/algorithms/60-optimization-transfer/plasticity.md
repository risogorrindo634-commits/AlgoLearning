# 可塑性丧失与 Shrink-and-Perturb

> **一句话**：网络训练久了会“学不动”新东西，把权重缩小一点、掺一点新随机数，可以恢复活力。

- 家族：优化、漂移与迁移
- 时间：2019 – 2024
- 原文：[Nature 2024 论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11338828/) · [Lyle 等 arXiv:2402.18762](https://arxiv.org/html/2402.18762v1) · [Shrink-and-Perturb arXiv:1910.08475](https://arxiv.org/abs/1910.08475)

## 要解决什么问题

预训练后再微调，有时反而不如从零开始。原因之一是网络失去了继续学习的能力。

## 图解

```mermaid
flowchart TB
    T["长时间或分阶段训练"] --> S1["部分神经元不再激活"]
    T --> S2["权重范数越来越大"]
    T --> S3["表示的有效维度下降"]
    S1 & S2 & S3 --> L["可塑性丧失<br/>新任务学得慢、学不好"]
    L --> F["Shrink-and-Perturb"]
    F --> F1["收缩：旧权重 × λ"]
    F --> F2["扰动：加入少量新初始化"]
    F1 & F2 --> R["保留大部分知识<br/>恢复学习能力"]
```

## 学不动的原因与恢复办法

### 1. 现象：任务没变难，网络学不动了

Nature 2024 的实验把 ImageNet 拆成一串二分类任务。标准反向传播在早期任务上能达到约 88%，到第 2000 个任务时，已经接近线性模型的水平。任务难度始终相同，变化的是网络自身。

这与**灾难性遗忘**是两回事：遗忘是丢掉旧知识，可塑性丧失是学不会新知识。

[▶ 动图：一个网络连续学 40 个任务](../../demos/opt-plastic.html)

1. 播放默认设置。什么都不做时，最近 5 个任务的准确率从 89% 降到 33%，随机猜是 25%。收缩扰动保持在 97%。
2. 同时看另外两张图：死神经元从 18% 升到 52%，权重范数持续增大。
3. 换成 L2 正则，准确率为 61%，有帮助但不够。每次重置可以到 100%，代价是旧知识全部丢失。
4. 换不同的学习率，下降都会发生。

### 2. 三种常见的内部变化

**死神经元**。ReLU 单元的输出是 $\max(0,w^\top x+b)$。若对所有输入都有 $w^\top x+b<0$，输出恒为 0，梯度也恒为 0：

```math
\frac{\partial L}{\partial w}=\frac{\partial L}{\partial a}\cdot\mathbf 1[w^\top x+b>0]\cdot x=0
```

没有梯度就永远无法复活。Nature 的实验中，800 个任务后最多有 25% 的单元死亡。

**权重范数增大**。同样大小的更新 $\Delta w$，相对改变量是 $\|\Delta w\|/\|w\|$。权重越大，走一步造成的变化越小。Softmax 前的数值变大后，输出过分自信，梯度也随之变小。

**有效秩下降**。不同单元的输出变得相似，能表达的方向减少，新任务可用的特征不够。

这几种变化常常同时出现，但没有哪一个能单独解释全部现象。Lyle 等人的分析也表明，只解决其中一种往往不够，层归一化配合 L2 是较稳妥的组合。

### 3. Shrink-and-Perturb

```math
\theta\leftarrow\lambda\,\theta+\eta,\qquad \eta\ \text{取自新的随机初始化（缩小后的）}
```

- **收缩**让权重范数回到较小的范围，并降低过分的自信。所有层同时缩小 $\lambda$ 倍时，ReLU 网络各单元的相对关系不变，所以分类边界大体保留。
- **扰动**给死神经元一个重新激活的机会，并打破单元之间的相似。

只收缩不扰动，死神经元缩小后仍然是死的。两步各解决一个问题。

[▶ 动图：λ 是一个取舍旋钮](../../demos/opt-sp.html)

1. 播放默认设置，噪声系数 0.4。 $\lambda=1$ 时旧任务 66%、新任务 72%； $\lambda=0.6$ 时 54% 与 87%； $\lambda=0$ 时 24% 与 98%。
2. 噪声系数改成 0，旧知识保留得更多，但 $\lambda=0$ 时所有权重都是 0，完全学不动。
3. 噪声系数改成 1， $\lambda=1$ 时旧任务的准确率只剩 37%。噪声过大等于抹掉知识。

### 4. 另一条路：只重置最没用的单元

持续反向传播（continual backprop）为每个隐藏单元维护一个用途分数，大致是“输出大小 × 流出权重的大小”的滑动平均。每一步只把极少数得分最低、且已经足够老的单元重新初始化，并把它们的流出权重设为 0，因此不会立刻影响输出。

与 Shrink-and-Perturb 相比，它持续、局部地更新，不需要知道任务在什么时候切换。

## 手算例子

某一层一个单元的权重 $w=(-6,-8)$，偏置 0，输入都为正数，所以它是死的。取 $\lambda=0.6$，扰动 $\eta=(5,6)$（为便于计算取得较大）：

1. 收缩： $(-3.6,-4.8)$，范数从 10 降到 6，对正输入仍然是死的。
2. 扰动： $(1.4,1.2)$，对正输入输出为正，恢复了梯度。

实际的噪声小得多，只有本来就接近激活边界的单元会复活，所以常常要多次执行。

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

def net(): return nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 10))
def dead(m, x):                                                      # 对所有输入都不激活的神经元比例
    a = m[1](m[0](x)); b = m[3](m[2](a)); return torch.cat([(a > 0).float().mean(0), (b > 0).float().mean(0)]).eq(0).float().mean().item()

def run(kind, tasks=60, steps=300):
    torch.manual_seed(0); m = net(); acc, D = [], []
    opt = torch.optim.Adam(m.parameters(), 3e-3, weight_decay=0.)
    for t in range(tasks):
        g = torch.Generator().manual_seed(1000 + t); x = torch.randn(256, 20, generator=g)*(.5 + 1.5*torch.rand(20, generator=g)) + torch.randn(20, generator=g); y = torch.randint(0, 10, (256,), generator=g)  # 每个任务都是新的随机标签
        if kind == "每次重置" or (kind == "收缩扰动" and t):
            f = net(); lam = 0. if kind == "每次重置" else .6
            with torch.no_grad():
                for p, q in zip(m.parameters(), f.parameters()): p.copy_(lam*p + (1 if lam == 0 else .4)*q)
            opt = torch.optim.Adam(m.parameters(), 3e-3)
        for _ in range(steps):
            l = F.cross_entropy(m(x), y); l = l + (1e-3*sum(p.pow(2).sum() for p in m.parameters()) if kind == "L2" else 0)
            opt.zero_grad(); l.backward(); opt.step()
        with torch.no_grad(): acc.append((m(x).argmax(1) == y).float().mean().item()); D.append(dead(m, x)); w = sum(p.pow(2).sum() for p in m.parameters()).sqrt().item()
    a = lambda v, i, j: sum(v[i:j])/(j-i)
    print(f"{kind}\t前 5 个任务 {a(acc, 0, 5):.3f}\t最后 5 个 {a(acc, tasks-5, tasks):.3f}\t死神经元 {a(D, tasks-5, tasks):.2f}\t权重范数 {w:.0f}")
for k in ("什么都不做", "L2", "收缩扰动", "每次重置"): run(k)
```

| 做法 | 前 5 个任务 | 最后 5 个任务 | 死神经元 | 权重范数 |
| --- | --- | --- | --- | --- |
| 什么都不做 | 0.974 | 0.140 | 0.50 | 44 |
| L2 | 0.999 | 0.951 | 0.21 | 23 |
| 收缩扰动 | 1.000 | 1.000 | 0.01 | 20 |
| 每次重置 | 1.000 | 1.000 | 0.01 | 20 |

10 类随机猜测为 0.10，所以什么都不做的网络到最后几乎学不会任何东西。这里的任务彼此无关，没有旧知识可以利用，因此重置与收缩扰动一样好。真实场景要另外衡量保留了多少旧知识。

## 实验结论

- **Nature 2024**：L2 正则有明显帮助；Adam、Dropout 和归一化在该设置下反而加重问题。类别递增的 CIFAR-100 上，学到 100 类时，标准做法比从零训练低约 5 个百分点，持续反向传播保持在 76.13%。
- **Shrink-and-Perturb 原文**：先用一半数据训练，再用全部数据继续训练，测试准确率低于从零训练。

| 数据与优化器 | 从零训练 | 热启动 |
| --- | --- | --- |
| CIFAR-10，SGD | 56.2 | 51.7 |
| CIFAR-10，Adam | 78.0 | 74.4 |
| CIFAR-100，SGD | 41.4 | 35.0 |

原文使用 $\lambda=0.6$、噪声标准差 0.01，可以基本消除差距，同时比从零训练更快。

## 预训练没有带来提升时怎样排查

1. 比较三组：从零训练、直接微调、收缩扰动后微调。只有第三组明显好于第二组，才支持“可塑性不足”。
2. 从零训练最好，而收缩扰动没有帮助，更可能是预训练目标与下游无关。
3. 记录死神经元比例、权重范数和训练损失的下降速度。训练损失都降不下去，是可塑性问题；训练损失正常而验证差，是泛化问题。

## 注意

公式是源文档采用的插值写法，原论文写作收缩后加噪声。预训练无效也可能是目标错位造成的，不能一看到负迁移就断定是可塑性问题，应先设对照。

## 在谱系中的位置

诊断工具见 [Local Redundancy](local-redundancy.md)，相反的担忧见 [LP-FT](lp-ft.md)。

## 自测

1. λ=1 和 λ=0 分别对应什么做法？
2. 怎样区分灾难性遗忘与可塑性丧失？
3. 为什么只收缩不扰动不够？

<details>
<summary>参考答案</summary>

1. λ=1 是普通微调，完全保留预训练权重。λ=0 是从零训练，完全丢掉预训练。
2. 测旧任务的准确率下降是遗忘；在新任务上连训练损失都难以降低，是可塑性丧失。两者可以同时发生，也可以只发生一种。
3. 收缩能降低权重范数，但对全部输入都不激活的单元，缩小之后符号不变，仍然不激活。需要加入新的随机成分，才可能重新越过激活边界。

</details>

## 参考资料

- Nature 2024 论文：[PMC11338828](https://pmc.ncbi.nlm.nih.gov/articles/PMC11338828/)
- 对应代码：[shibhansh/loss-of-plasticity](https://github.com/shibhansh/loss-of-plasticity)
- Shrink-and-Perturb：[arXiv:1910.08475](https://arxiv.org/abs/1910.08475)
- Lyle 等，拆解可塑性丧失的原因：[arXiv:2402.18762](https://arxiv.org/abs/2402.18762)

---

上一篇：[LP-FT](lp-ft.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[Local Redundancy](local-redundancy.md)
