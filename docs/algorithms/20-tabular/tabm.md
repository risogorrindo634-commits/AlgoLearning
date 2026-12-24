# TabM：一个网络里的 32 个 MLP

> **一句话**：一次前向给出 k 份预测，各自算损失，推理时取平均。

- 家族：表格学习
- 时间：ICLR 2025
- 原文：[arXiv:2410.24210](https://arxiv.org/html/2410.24210)

## 要解决什么问题

提升树强在“多个弱模型相加”。单个 MLP 只有一份预测，容易过拟合且方差大，而训练 32 个 MLP 又太贵。

## 图解

```mermaid
flowchart TB
    X["一行特征"] --> C["复制 k 份（默认 32）"]
    C --> R["第一层适配器 R<br/>随机 ±1，制造差异"]
    R --> W["共享 MLP 主干<br/>其余适配器初始为 1"]
    W --> H1["预测 1"]
    W --> H2["预测 2"]
    W --> Hk["预测 k"]
    H1 --> L1["损失 1"]
    H2 --> L2["损失 2"]
    Hk --> Lk["损失 k"]
    L1 & L2 & Lk --> TR["训练：损失取平均"]
    H1 & H2 & Hk --> INF["推理：预测取平均"]
```

## 它怎样把集成塞进一个网络

### 1. 三个版本的演变

| 版本 | 适配器 | 初始化 | 结果 |
| --- | --- | --- | --- |
| TabM-naive | 每层都有 $r,s$，共 $3N$ 组（含偏置） | 全部随机 $\pm1$ | 已经不错 |
| TabM-mini | 只留最前面一个 $R$ | 随机 $\pm1$ | 略好于 naive |
| **TabM** | $3N$ 组都保留 | 只有第一个随机，其余从 1 开始 | 最好 |

mini 比 naive 参数更少却更好，说明在每一层都随机扰动会互相干扰。真正起作用的是**在特征第一次混合之前**，把 $k$ 份输入映射到不同的空间。TabM 起步时等于 mini，之后其余适配器再慢慢学出差异。

### 2. 一次前向的形状

输入 $B\times d$，复制成 $B\times k\times d$，经过共享主干仍是 $B\times k\times d'$，最后 $k$ 个**互不共享**的输出头给出 $B\times k$ 个预测。

### 3. 为什么分别算损失

设两个成员的 logit 是 $z_1,z_2$，标签为 1。

- 先平均再算损失：两者收到**同样**的梯度 $\sigma(\bar z)-1$。只要平均值对了，谁都不必再学。
- 分别算损失：各自收到 $\sigma(z_i)-1$，每个成员都必须独立答对，因此走出不同的解法。

[▶ 动图：两种损失的梯度](../../demos/tab-tabm-grad.html)

1. 起点 $z=(3,-1)$，成员 1 答对，成员 2 答错。先平均时，轨迹沿 45° 直线移动，30 步后两人的差距仍是 4.00。
2. 分别算损失时，成员 2 先被单独拉回来，30 步后两人都有 96% 以上的把握。
3. 把两个起点设成相同，两条轨迹重合。损失的写法只在成员有分歧时才起作用，这也说明**随机初始化的差异是前提**。

### 4. 为什么能抗过拟合

论文观察到，每个成员单独看都在过拟合，它们的平均却没有。这正是 [BatchEnsemble](../00-foundations/batchensemble.md) 一文中方差公式的体现。共享权重还起到正则作用： $W$ 要同时服务 32 个成员，很难迎合某一个成员的偶然噪声。论文还测到， $k$ 从 1 增到 32，不激活的神经元比例从约 0.29 降到 0.14。

[▶ 动图：TabM 的成员数](../../demos/tab-tabm.html)

120 个带噪声的样本，在浏览器里现场训练：

1. 默认 8 个成员，训练到第 300 步，单个成员的测试损失是 1.345，平均之后是 0.766。两者的差就是集成的收益。
2. 成员数设为 1，最低测试损失 0.634，之后一路涨到 1.420。8 个成员的最低点是 0.478。
3. 16 个成员最低点为 0.484，与 8 个相近，参数却从 2552 增加到 3888。收益很快饱和。
4. 勾选“先平均再算损失”，单个成员的损失高达 3.766，拆开后谁都不能独立工作。它训练到底的平均损失为 0.633，比分别算更稳，但最低点 0.511 更差。这个玩具例子没有完全支持“分别算总是更好”，判断要看早停后的最低点。

## 手算例子

$z_1=3,z_2=-1$，标签 1。

| 方式 | 成员 1 梯度 | 成员 2 梯度 |
| --- | --- | --- |
| 先平均（ $\bar z=1$） | $(0.731-1)/2=-0.134$ | $-0.134$ |
| 分别算 | $(0.953-1)/2=-0.024$ | $(0.269-1)/2=-0.366$ |

分别算时，答错的成员 2 得到强烈的纠正，已经答对的成员 1 基本不动。

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

class EnsLinear(nn.Module):
    """共享 W；r、s、b 每个成员一份。"""
    def __init__(self, a, b, k, first=False):
        super().__init__()
        self.W = nn.Parameter(torch.randn(b, a) / a**.5)
        self.r = nn.Parameter(torch.randint(0, 2, (k, a)).float()*2 - 1 if first else torch.ones(k, a))
        self.s, self.b = nn.Parameter(torch.ones(k, b)), nn.Parameter(torch.zeros(k, b))
    def forward(self, x): return ((x*self.r) @ self.W.T)*self.s + self.b

class TabM(nn.Module):
    def __init__(self, d, h=64, k=32, p=0.1):
        super().__init__()
        self.k, self.l1, self.l2 = k, EnsLinear(d, h, k, first=True), EnsLinear(h, h, k)
        self.heads, self.bias, self.p = nn.Parameter(torch.randn(k, h)/h**.5), nn.Parameter(torch.zeros(k)), p
    def forward(self, x):
        z = x[:, None].expand(-1, self.k, -1)
        for l in (self.l1, self.l2): z = F.dropout(F.relu(l(z)), self.p, self.training)
        return (z * self.heads).sum(-1) + self.bias             # B, k

def run(k, mean_first=False, seed=0):
    torch.manual_seed(100); X = torch.randn(4400, 20)
    logit = 2*(X[:, 0] > 0).float()*X[:, 1] + X[:, 2]*X[:, 3] - (X[:, 4].abs() > 1).float()
    y = (torch.sigmoid(1.5*logit) > torch.rand(4400)).float()   # 带噪声的标签
    torch.manual_seed(seed); m = TabM(20, k=k); opt = torch.optim.AdamW(m.parameters(), 3e-3, weight_decay=1e-3)
    best = 9.
    for step in range(400):
        i = torch.randint(0, 400, (128,)); z = m(X[i])
        loss = F.binary_cross_entropy_with_logits(z.mean(1), y[i]) if mean_first else \
               F.binary_cross_entropy_with_logits(z, y[i][:, None].expand_as(z))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 10 == 9:
            m.eval()
            with torch.no_grad(): v = F.binary_cross_entropy(m(X[400:]).sigmoid().mean(1), y[400:]).item()
            m.train(); best = min(best, v)
    return best, v

for name, a in (("k=1", (1,)), ("k=32 先平均", (32, True)), ("k=32 分别算损失", (32,))):
    r = torch.tensor([run(*a, seed=s) for s in range(3)]).mean(0)
    print(f"{name:14s} 最佳测试损失 {r[0]:.3f}  训练到底 {r[1]:.3f}")
```

比较“最佳”和“训练到底”两列的差距，可以看出各方法过拟合的程度。这是小型合成数据上的演示，用来理解机制，不代表真实数据上的提升幅度。

## 实验结论

- 论文在 46 个数据集上比较，TabM 是平均表现最好的表格深度模型，与提升树有竞争力。
- 单个最好的成员也不比普通 MLP 强，力量全部来自平均。
- 训练后可以裁剪成员，平均只留 8.8 个也只略差，推理更快。
- 独立基准 [TabArena](https://arxiv.org/pdf/2506.16791) 给出更细的图景：默认和调参后单模型比较时 CatBoost 第一；每个模型再做事后集成后，TabM 等神经网络成为平均最强。该基准只含独立同分布数据，不涉及时间漂移。

## 使用要点

- 早停要看平均预测的分数，不要看单个成员。
- 概率平均和 logit 平均结果略有不同，论文对分类采用概率平均，选定后训练和线上保持一致。
- 与 [数值嵌入](numerical-embeddings.md) 搭配效果更好。
- 移植到时序模型时，可以只在读出层和最后几层使用。底层共享一份时序特征，激活显存就不会放大 $k$ 倍。但要注意，论文的结论是“差异应从最前端引入”，只加在顶层属于新的假设，需要自己做消融。

## 注意

论文发现单独拿出任何一个成员都不比普通 MLP 强，强的是平均结果。k 太大反而可能下降，因为共享权重容纳不下那么多成员。

## 在谱系中的位置

直接来自 [BatchEnsemble](../00-foundations/batchensemble.md)，对手是 [GBDT](../00-foundations/gbdt.md)，常与 [PLE 与 PLR](numerical-embeddings.md) 搭配。

## 自测

1. 如果改成“先平均预测再算损失”，成员之间的多样性会怎样？
2. $k=32$ 时参数量没有增加 32 倍，显存和计算量呢？
3. 为什么随机的 $\pm1$ 只放在第一层？

<details>
<summary>参考答案</summary>

1. 会降低。成员只需要合起来正确，梯度信号变成共享的，各自独立变强的压力消失。
2. 参数大部分共享，增加不多。但每个成员都有自己的激活值，前向计算和激活显存约为 32 倍。它能跑得快，是因为这些计算可以在 GPU 上并行。
3. 特征在第一次混合之前符号不同，各成员就看到了不同的输入空间，后面自然走出不同的路。每一层都加随机扰动会互相干扰，论文中 mini 版参数更少反而更好。

</details>

## 参考资料

- 论文：[arXiv:2410.24210](https://arxiv.org/html/2410.24210)
- 官方代码，单文件实现：[yandex-research/tabm](https://github.com/yandex-research/tabm)
- TabArena 基准：[arXiv:2506.16791](https://arxiv.org/pdf/2506.16791)

---

上一篇：[RealMLP](realmlp.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[ModernNCA](modernnca.md)
