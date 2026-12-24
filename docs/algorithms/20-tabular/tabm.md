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

### 5. 共享权重收到的梯度是什么

第 $e$ 个成员在某一层算的是 $s_e\odot W(r_e\odot x)$，它的有效权重是 $W_e=W\odot(s_er_e^\top)$。设 $G_e=\partial\mathcal L/\partial W_e$，则

```math
\frac{\partial\mathcal L}{\partial W}=\sum_{e=1}^{k}G_e\odot(s_er_e^\top)
```

每个成员先用自己的符号“翻译”梯度，再相加。真正的规律在各成员那里会得到方向一致的翻译结果，于是累加；某个成员碰巧拟合到的噪声，翻译后方向是随机的，于是相互抵消。这就是共享权重带来的正则作用，也解释了为什么完全不共享的版本反而更差。

**为什么 $\pm1$ 就足够产生差异**。取 $d$ 列输入，随机符号共有 $2^d$ 种。对线性模型来说，翻转符号等于换个参数名，毫无区别；但 $W$ 是共享的，同一个 $W$ 面对被翻转的输入，会给出完全不同的组合。例如 $W$ 的某一行算 $x_1+x_2$，另一个成员看到的就是 $x_1-x_2$。同一份权重因此能同时充当很多种特征组合。

### 6. 训练后裁剪

$k$ 个输出头互相独立，训练后可以只留一部分。论文用贪心法：每一步在验证集上加入一个让平均预测最好的成员，直到不再变好。

[▶ 动图：训练后裁剪成员](../../demos/tab-tabm-prune.html)

1. 16 个成员单独看，测试损失平均 0.743，都不如全部平均的 0.657。
2. 贪心挑到 5 个时验证损失最低，测试损失 0.652，与全部成员相当。按编号加入，则要到 8 个以上才接近。
3. 训练步数加到 350，单个成员平均已经恶化到 0.999，全部平均却是 0.610。这正是“个体过拟合，集体没有”。此时裁剪到 6 个会让损失升到 0.634，成员个体越差，越不能少。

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

## 关键参数实验

保持网络大小不变，只改初始化方式和成员数。600 行训练数据，标签带噪声，按验证集取最好的一步。

```python
import torch, torch.nn as nn, torch.nn.functional as F
class Ens(nn.Module):
    def __init__(s, a, b, k, mode, first):
        super().__init__(); sign = lambda *z: torch.randint(0, 2, z).float()*2 - 1; one = torch.ones; s.mode = mode
        s.W = nn.Parameter(torch.randn(*((k,) if mode == "packed" else ()), b, a)*(2/a)**.5)
        rnd = mode == "naive" or (first and mode in ("mini", "tabm"))
        s.r, s.s = nn.Parameter((sign if rnd else one)(k, a)), nn.Parameter((sign if mode == "naive" else one)(k, b)); s.b = nn.Parameter(torch.zeros(k, b))
        if mode == "packed" or (mode == "mini" and not first): s.r.requires_grad = False
        if mode in ("packed", "mini"): s.s.requires_grad = False
    def forward(s, x):
        if s.mode == "packed": return torch.einsum("bki,koi->bko", x, s.W) + s.b
        b = s.b[:1] if s.mode == "mini" else s.b
        return ((x*s.r) @ s.W.T)*s.s + b
class TabM(nn.Module):
    def __init__(s, d, h, k, mode):
        super().__init__(); s.k = k; s.a, s.b = Ens(d, h, k, mode, True), Ens(h, h, k, mode, False)
        s.o, s.c = nn.Parameter(torch.randn(k, h)/h**.5), nn.Parameter(torch.zeros(k))
    def forward(s, x):
        z = x[:, None].expand(-1, s.k, -1)
        for l in (s.a, s.b): z = F.dropout(F.relu(l(z)), .1, s.training)
        return (z*s.o).sum(-1) + s.c
def data(n, seed):
    torch.manual_seed(seed); X = torch.randn(n, 20)
    z = 2*(X[:, 0] > 0).float()*X[:, 1] + X[:, 2]*X[:, 3] - (X[:, 4].abs() > 1).float()
    return X, (torch.sigmoid(1.5*z) > torch.rand(n)).float()
def run(k, mode, h=64, seed=0, n=600, steps=500):
    X, y = data(n + 5000, 100 + seed); torch.manual_seed(seed); m = TabM(20, h, k, mode); opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], 2e-3, weight_decay=1e-3)
    par = sum(p.numel() for p in m.parameters() if p.requires_grad); best = (9,)
    for s in range(steps):
        i = torch.randint(0, n, (128,)); z = m(X[i]); loss = F.binary_cross_entropy_with_logits(z, y[i][:, None].expand_as(z)); opt.zero_grad(); loss.backward(); opt.step()
        if s % 20 == 19:
            m.eval()
            with torch.no_grad(): p = m(X[n:]).sigmoid()
            m.train(); a, b = p[:1000], p[1000:]; ya, yb = y[n:n+1000], y[n+1000:]; bce = F.binary_cross_entropy
            v = bce(a.mean(1), ya).item()
            if v < best[0]: best = (v, bce(b.mean(1), yb).item(), bce(b, yb[:, None].expand_as(b)).item(), b.std(1).mean().item() if k > 1 else 0., par)
    return torch.tensor(best[1:])
print("方案           平均预测  单个成员  成员分歧  参数量")
for name, k, mode in (("单个 MLP", 1, "ones"), ("packed：不共享", 32, "packed"), ("ones：全部从 1 开始", 32, "ones"), ("naive：处处随机", 32, "naive"), ("mini：只留第一组", 32, "mini"), ("TabM", 32, "tabm"), ("TabM k=4", 4, "tabm")):
    a, s, d, p = run(k, mode).tolist(); print(f"{name:14s} {a:.3f} {s:.3f} {d:.3f} {int(p)}")
```

3 个种子平均（代码跑其中 1 个，约 30 秒）。“成员分歧”是各成员预测概率的标准差：

| 方案（宽 64） | 平均预测的损失 | 单个成员的损失 | 成员分歧 | 可训练参数 |
| --- | --- | --- | --- | --- |
| 单个 MLP | 0.640 | 0.640 | 0 | 5,781 |
| packed：32 个互不共享的 MLP | 0.604 | 0.674 | 0.136 | 178,208 |
| 适配器全部从 1 开始 | 0.627 | 0.638 | 0.061 | 18,336 |
| naive：每层都随机 $\pm1$ | 0.525 | 0.576 | 0.123 | 18,336 |
| mini：只留最前面一组 | **0.499** | 0.535 | 0.104 | 12,192 |
| TabM | 0.508 | 0.556 | 0.117 | 18,336 |

| TabM 的成员数 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | --- | --- | --- | --- | --- | --- |
| 平均预测的损失 | 0.597 | 0.569 | 0.538 | 0.522 | 0.508 | 0.499 |

| 宽度 | 1 个成员 | 8 个成员 | 32 个成员 |
| --- | --- | --- | --- |
| 8 | 0.648 | 0.614 | 0.608 |
| 16 | 0.652 | 0.579 | 0.560 |
| 64 | 0.640 | 0.538 | 0.508 |
| 256 | 0.641 | 0.570 | 0.530 |

怎么读：

1. **共享比不共享好得多**。packed 用了约 10 倍参数，损失却是 0.604，而 TabM 是 0.508。论文的结论也是共享权重的版本更好，这里的差距更大，因为数据只有 600 行，正则更值钱。
2. **全部从 1 开始几乎没用**（0.627）。只有输出头不同，分歧只有 0.061。差异必须在特征第一次混合之前引入。
3. 随机的位置越多，分歧越大，但结果并不更好：naive 的分歧高于 mini，损失也更高。论文同样观察到 mini 略好于 naive。
4. 在这个数据上 mini 略胜 TabM，与论文“TabM 最好”的排序不同。两者只差 0.009，而论文是 46 个真实数据集的平均，应以论文为准。
5. 宽 8 的网络，从 8 个成员加到 32 个只改善 0.006，宽 64 时改善 0.030。窄网络的共享权重容纳不下那么多角色，与论文第 5.3 节一致。论文还看到 $k$ 过大时会变差，这个例子里到 64 还没有出现。

## 实验结论

- 论文在 46 个数据集上比较，TabM 是平均表现最好的表格深度模型，与提升树有竞争力。
- 单个最好的成员也不比普通 MLP 强，力量全部来自平均。
- 训练后可以裁剪成员，平均只留 8.8 个也只略差，推理更快。
- 独立基准 [TabArena](https://arxiv.org/pdf/2506.16791) 给出更细的图景：默认和调参后单模型比较时 CatBoost 第一；每个模型再做事后集成后，TabM 等神经网络成为平均最强。该基准只含独立同分布数据，不涉及时间漂移。

### 大数据上的速度

论文在两个较大的工业数据集上报告了均方根误差和训练时间：

| 模型 | Maps Routing | 时间 | Weather | 时间 |
| --- | --- | --- | --- | --- |
| XGBoost | 0.1601 | 28 分钟 | 1.4234 | 10 分钟 |
| MLP | 0.1592 | 15 分钟 | 1.4842 | 15 分钟 |
| FT-Transformer | 0.1594 | 45.5 小时 | 1.4409 | 13.5 小时 |
| TabM 系列中较好者 | 约 0.158 | 约 2 小时起 | 约 1.409 | 约 1.3 小时 |

TabM 的训练时间是 MLP 的 5 到 8 倍左右，注意力模型则是 50 倍以上，TabR 在 Maps Routing 上直接显存不足。最后一行在我读到的文本里排版有错位，因此只写约数。

参数量也很接近：46 个数据集平均，TabM 约 140 万，MLP 约 100 万。

## 常用实现里的细节

以官方包 `tabm` 0.0.3 为准，`TabM.make(...)` 会自动补齐默认值：

- 默认 $k=32$，宽 512，dropout 0.1；没有数值嵌入时 3 层，有嵌入时 2 层。
- 第一组适配器的初始化**取决于有没有数值嵌入**：没有时用随机 $\pm1$，有时改用正态分布。用正态分布时，同一列展开出来的所有维度共用一个随机数，这样被缩放的仍是“一列”，而不是一列里的零散分量。
- 数值嵌入由全部成员共享，成员的差异在嵌入之后才引入。
- 搭配 `PiecewiseLinearEmbeddings` 时，代码强制要求 `version="B"`，否则报错。
- 输入可以是二维（所有成员看同一批样本），也可以是三维（每个成员看不同的批）。论文发现共用一批只有很小的损失，却省下大量数据搬运。用三维输入时，应当给出 $k$ 个完整的批，而不是把一批切成 $k$ 小份。
- 示例的训练设置：AdamW，学习率 $2\times10^{-3}$，批大小 256，连续 16 轮不改善就停止，数值特征先做分位数变换。

| 参数 | 建议起点 | 调整方向 |
| --- | --- | --- |
| $k$ | 32，论文没有调过它 | 推理预算紧时训练后再裁剪，不要一开始就取很小 |
| 宽度 | 512 | 想增大 $k$ 时先增大宽度 |
| 数值嵌入 | PLE，约 48 箱 | 数据量小或列很多时可以不用 |
| 学习率 | $2\times10^{-3}$ | 首先要调的参数 |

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
