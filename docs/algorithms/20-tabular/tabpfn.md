# TabPFN：不训练就能预测的表格模型

> **一句话**：在海量合成表格上学会“看训练集猜测试集”，遇到新表直接前向一次。

- 家族：表格学习
- 时间：2022；v2 发表于 Nature 2025
- 原文：[v1 arXiv:2207.01848](https://arxiv.org/abs/2207.01848) · [2.5 报告](https://storage.googleapis.com/prior-labs-tabpfn-public/reports/TabPFN_2_5_tech_report.pdf)

## 要解决什么问题

小表格样本少，每次从头训练和调参既费时又容易过拟合。

## 图解

```mermaid
flowchart TB
    subgraph PRE["预训练（只做一次）"]
        SCM["随机生成因果结构"] --> SYN["采样出合成表格"]
        SYN --> TASK["切成训练行 / 测试行"]
        TASK --> LEARN["学习预测测试行标签"]
    end
    LEARN --> M["固定权重"]
    subgraph USE["使用"]
        TR["你的训练行 + 标签"] --> F
        TE["你的测试行"] --> F["一次前向"]
    end
    M --> F
    F --> AT["双轴注意力<br/>同行看各列，同列看各行"]
    AT --> Y["预测分布"]
```

## 把“训练”搬到前向里

### 1. 先验数据拟合：它到底学了什么

理想的贝叶斯预测，要对所有可能产生数据的机制 $\phi$ 求平均：

```math
p(y\mid x, D)=\int p(y\mid x,\phi)\,p(\phi\mid D)\,d\phi
```

这个积分通常算不出来。PFN 的想法是：不断从先验里采样机制 $\phi$，生成数据集，训练网络去预测其中被藏起来的标签。可以证明，这样最小化交叉熵得到的网络，逼近的正是上面的积分。所以前向一次就相当于做了一次近似贝叶斯推断。

**为什么最小化交叉熵会得到这个积分**。对固定的 $(x,D)$，网络输出 $q$，期望损失是 $-\mathbb E_{y\sim p(y\mid x,D)}[\log q(y)]$。它在 $q=p(y\mid x,D)$ 时最小，而这里的 $p$ 正是先验生成过程所决定的后验预测分布。网络不需要知道积分怎么算，只要见过足够多由先验生成的题目。

[▶ 动图：先验决定 TabPFN 擅长什么](../../demos/tab-pfn-prior.html)

这里不训练网络，直接用 9000 个候选规律把积分算出来：

1. 播放默认设置。0 行数据时预测接近一条平线；随着数据增加，不符合的候选被淘汰。12 行后，台阶类规律占 90% 的后验，误差降到 0.24。
2. 先验改成“只有台阶”，误差为 0.20。先验越贴近真相，需要的数据越少。
3. 先验改成“只有直线”，误差停在 0.40。**先验里没有的东西，给再多行也学不会**。

### 2. 合成先验

v2 的生成过程大致是：

1. 随机生成一张有向无环图。
2. 每条边是随机函数，例如小型神经网络、决策树、离散化。
3. 根节点注入噪声，沿图传播。
4. 随机挑一些节点作为特征，一个作为目标。
5. 再加入缺失值、无关特征、异常值等。

先验里有什么，模型就擅长什么。加入树状函数，它就能处理台阶；从不出现时间漂移，它就不懂漂移。

[▶ 动图：先验怎样出一道题](../../demos/tab-scm.html)

1. 播放默认题目。3 个根节点产生噪声，沿箭头经过随机函数，得到 9 个变量，其中只公开 5 个。
2. 网络拿到的只有表格，看不到图。它必须自己判断 z2 最有用（相关系数的绝对值 0.94）。
3. 噪声调到 1，同一道题的最大相关系数降到 0.73。先验里混合了各种难度，网络因此学会在规律不明显时给出保守的概率。
4. 题号改成 7，最有用的一列也只有 0.29，还有一列与目标毫无共同来源。见过大量这样的题，网络就学会了忽略无关列。

**为什么用因果图，而不是直接随机生成 $y=f(x)$**。直接生成时各列相互独立，而真实表格的列大多彼此相关，因为它们有共同的来源。因果图天然产生这种相关性，也允许特征是目标的“结果”而不是“原因”。例如预测是否患病时，用药记录就是结果，却很有预测力。

v2 论文给出的具体做法：图用“新节点优先连向热门节点”的方式生长；边上的函数包括小型神经网络（激活函数有 Sigmoid、ReLU、正弦、取模等）、离散化和决策树，每条边再加高斯噪声；最后做非线性扭曲、分桶量化和随机缺失。每个模型大约训练 200 万步，每步 64 张表，共约 **1.3 亿张**合成表，单张最多 2048 行训练样本、160 列。

### 3. 网络结构

- **v1**：一行一个 Token。
- **v2 / 2.5**：一个单元格一个 Token，交替做同行不同列、同列不同行的注意力。
- **3**：改用与 [TabICL](tabicl.md) 相似的两段式，先按列嵌入并汇总成行向量，再做跨行上下文学习。

测试行只看训练行，测试行互相不可见，因此一起预测和逐个预测结果相同。训练行的键值可以缓存，多次预测时不必重算。

| | v1 | v2 | 2.5 | 3 |
| --- | --- | --- | --- | --- |
| Token | 一行一个 | 2 列一组，每行每组一个 | 3 列一组，每行每组一个 | 3 列一组，再汇总成行向量 |
| 层数 | 12 | 12 | 分类 24，回归 18 | 跨行部分默认 24 |
| 行间注意力 | 对行 | 对每一组列分别做 | 同 v2，另加 64 个可学习的“思考行” | 只对行向量，带 QASSMax |
| 类别上限 | 10 | 10 | 10 | 160 |
| 回归 | 无 | 分桶分布 | 分桶分布 | 分桶分布 |

**v2 的一层做什么**。设输入是 $n$ 行、 $g$ 组列、每个 Token 192 维的三维张量：

1. 特征注意力：固定一行， $g$ 个 Token 互相看，代价 $ng^2$。
2. 样本注意力：固定一组列， $n$ 行互相看，但键和值只来自训练行，代价 $n^2g$。
3. 逐 Token 的 MLP。三步之后都有残差和层归一化。

标签也占一列。测试行的标签位置填“未知”，经过多层传递，这个位置最后的向量就是预测的依据。

**回归怎样输出**。网络不输出一个数，而是输出一个直方图。桶的边界取先验中目标值的 1/5000 分位点，让每个桶在先验下概率相同。对桶 $b$ 内的真值 $y$，损失是

```math
-\log p(y)=-\log\frac{q_b}{w_b},\qquad w_b=\text{桶宽}
```

除以桶宽，是为了把“落在桶内的概率”换成“概率密度”。最外侧两个桶换成半正态分布的尾巴，真值再极端也不会得到零概率。有了整个分布，均值、中位数和任意分位数都能直接读出来。

### 4. 能力边界

| 版本 | 官方给出的适用规模 |
| --- | --- |
| v2 | 约 1 万行、500 列，最多 10 类 |
| 2.5 | 约 5 万行、2000 列，最多 10 类；报告中测到 10 万行 |
| 3 | 100 万行 × 200 列，或 10 万行 × 2000 列 |

## 手算例子：PFN 学到了贝叶斯后验

先验：硬币正面概率 $\theta$ 均匀分布。观察到 3 次中 2 次正面，下一次正面的贝叶斯预测是 $\frac{2+1}{3+2}=0.6$，而不是频率 $0.667$。

下面的代码只用“随机生成硬币，预测下一次”来训练，从不告诉网络这个公式，它自己会学到 0.6。

[▶ 动图：PFN 学会贝叶斯公式](../../demos/tab-pfn-bayes.html)

1. 播放训练过程，网络的预测逐渐落到贝叶斯公式上，与频率明显不同。3 次全正时，频率给出 100%，公式 80%，网络 77%。
2. 先验换成“大多接近公平”，同样的观察公式给出 58%，网络 56%。换成“大多极端偏向一面”，公式 92%，网络 91%。权重里存的就是先验。
3. 把观察次数加到 10，三条线彼此靠近。数据越多，先验的影响越小。

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

# 实验一：网络自己学会贝叶斯公式
torch.manual_seed(0); net = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 1))
opt = torch.optim.Adam(net.parameters(), 3e-3)
for _ in range(2500):
    th = torch.rand(1024, 1); n = torch.randint(0, 11, (1024, 1)).float()
    h = torch.binomial(n, th); y = torch.bernoulli(th)
    loss = F.binary_cross_entropy_with_logits(net(torch.cat([h, n], 1)/10), y)
    opt.zero_grad(); loss.backward(); opt.step()
for h, n in ((2, 3), (0, 5), (9, 10)):
    print(f"{n} 次 {h} 正：网络 {net(torch.tensor([[h, n]])/10).sigmoid().item():.3f}  公式 {(h+1)/(n+2):.3f}")

# 实验二：迷你 TabPFN，在随机线性分类任务上预训练，新任务免训练
class MiniPFN(nn.Module):
    def __init__(self, f=4, d=64):
        super().__init__(); self.x, self.y = nn.Linear(f, d), nn.Embedding(3, d)      # 2 = 未知标签
        l = nn.TransformerEncoderLayer(d, 4, 128, 0., "gelu", batch_first=True, norm_first=True)
        self.t, self.o = nn.TransformerEncoder(l, 3, enable_nested_tensor=False), nn.Linear(d, 1)
    def forward(self, X, y, n):                                 # 前 n 行有标签
        lab = y.long().clone(); lab[:, n:] = 2; L = X.shape[1]
        block = torch.zeros(L, L, dtype=torch.bool); block[:, n:] = True              # 谁也不能看测试行
        block.fill_diagonal_(False)
        return self.o(self.t(self.x(X) + self.y(lab), mask=block))[:, n:, 0]

def task(b, L=60):
    X = torch.randn(b, L, 4); w = torch.randn(b, 4, 1); return X, ((X @ w)[..., 0] > 0).float()

m = MiniPFN(); opt = torch.optim.Adam(m.parameters(), 1e-3)
for _ in range(700):
    X, y = task(64); n = int(torch.randint(5, 50, (1,)))
    loss = F.binary_cross_entropy_with_logits(m(X, y, n), y[:, n:]); opt.zero_grad(); loss.backward(); opt.step()
X, y = task(500)
for n in (5, 20, 50): print(f"给 {n} 行样例，新任务准确率 {((m(X, y, n) > 0) == y[:, n:]).float().mean():.3f}")
```

第二个实验中，准确率随样例数增加而上升，而网络权重从未更新。这就是上下文学习。

## 关键实验：先验错了会怎样

用同一个网络，分别只用“随机线性规则”和“随机两层决策树”出题做预训练，再交换考题。

```python
import torch, torch.nn as nn, torch.nn.functional as F
class PFN(nn.Module):
    def __init__(s, f=4, d=64):
        super().__init__(); s.x, s.y = nn.Sequential(nn.Linear(f, d), nn.GELU(), nn.Linear(d, d)), nn.Embedding(3, d)
        s.t, s.o = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, 0., "gelu", batch_first=True, norm_first=True), 3, enable_nested_tensor=False), nn.Linear(d, 1)
    def forward(s, X, y, n):
        lab = y.long().clone(); lab[:, n:] = 2; L = X.shape[1]; B = torch.zeros(L, L, dtype=torch.bool); B[:, n:] = True; B.fill_diagonal_(False)
        return s.o(s.t(s.x(X) + s.y(lab), mask=B))[:, n:, 0]
def linear(b, L):
    X = torch.randn(b, L, 4); w = torch.randn(b, 4, 1); return X, ((X @ w)[..., 0] > 0).float()
def tree(b, L):                                            # 随机挑两列、两个切点，四个叶子随机给标签
    X = torch.randn(b, L, 4); j = torch.rand(b, 4).argsort(1)[:, :2]; c = torch.randn(b, 1, 2)*.6
    s = (X.gather(2, j[:, None].expand(-1, L, -1)) > c).long(); leaf = torch.tensor([[0, 1, 1, 1], [0, 0, 0, 1], [0, 1, 1, 0], [0, 0, 1, 1], [0, 1, 0, 0], [1, 0, 1, 1]])[torch.randint(0, 6, (b,))]
    y = leaf.gather(1, s[..., 0]*2 + s[..., 1]); return X, (y ^ torch.randint(0, 2, (b, 1))).float()
def train(prior, steps=500):                                # 正文表格用 2000 步
    torch.manual_seed(0); m = PFN(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for s in range(steps):
        X, y = prior(48, 60); n = int(torch.randint(5, 50, (1,))); l = F.binary_cross_entropy_with_logits(m(X, y, n), y[:, n:]); opt.zero_grad(); l.backward(); opt.step()
    return m.eval()
ms = {"线性": train(linear), "树": train(tree)}
for name, task in (("线性任务", linear), ("树状任务", tree)):
    torch.manual_seed(9); X, y = task(300, 160)
    with torch.no_grad(): print(name, {f"先验={k}": [round(((m(X, y, n) > 0) == y[:, n:]).float().mean().item(), 3) for n in (10, 30, 60)] for k, m in ms.items()})
```

下表的模型训练 2000 步（代码为节省时间只跑 500 步，数字略低，规律相同），另加两个在每道题上现场训练的对照：

| 考题 | 训练行数 | 先验只有线性 | 先验只有树 | 各出一半 | 逻辑回归 | 决策树（深 3） |
| --- | --- | --- | --- | --- | --- | --- |
| 线性 | 10 | **0.874** | 0.781 | 0.849 | 0.792 | 0.715 |
| 线性 | 30 | **0.947** | 0.867 | 0.933 | 0.917 | 0.788 |
| 线性 | 60 | **0.970** | 0.900 | 0.957 | 0.951 | 0.810 |
| 树状 | 10 | 0.713 | **0.825** | 0.798 | 0.787 | 0.814 |
| 树状 | 30 | 0.812 | 0.915 | 0.886 | 0.848 | **0.924** |
| 树状 | 60 | 0.840 | 0.940 | 0.914 | 0.867 | **0.966** |

怎么读：

1. 先验对了，10 行就能超过现场训练的模型。线性题上是 0.874 对逻辑回归的 0.792，因为它已经知道“答案一定是一条直线”，只需要确定方向。
2. 先验错了，行数越多越吃亏。只学过线性的网络在树状题上，60 行也只有 0.840。这就是动图里“先验里没有的东西学不会”的训练版本。
3. 混合先验在两边都接近各自的专家，代价只有 1 到 3 个百分点。官方先验混入很多种机制，就是在买这份保险。
4. 树状题到 30 行以后，普通决策树反超。我们的网络很小，还不够精确地定位切点。**数据变多后，专门训练的模型会追上来**，这与真实 TabPFN 的优势集中在小数据上是同一个道理。

## 实验结论与解读

- 在 [TabArena](https://arxiv.org/pdf/2506.16791) 上，TabPFNv2 在其适用规模内明显领先，尤其是小数据。
- TabPFN-3 的技术报告称，单次前向在 TabArena 上超过所有其他模型，包括调参加集成的基线；在 10 万到 100 万行的数据上也超过调参 8 小时的提升树。这是**厂商报告**，其中的 Thinking 版本只能通过 API 使用。
- 报告中的大数据回归基准采用了时间切分，这是比早期版本更可信的一点。但你的业务数据是否有类似的漂移，仍需自己测。

### v2 论文里的数字

分数都换算成“最好为 1”：

| | TabPFN 默认 | CatBoost 默认 | TabPFN 调参 | CatBoost 调参 |
| --- | --- | --- | --- | --- |
| 分类（ROC AUC） | **0.939** | 0.752 | **0.952** | 0.822 |
| 回归（均方根误差） | **0.923** | 0.872 | **0.968** | 0.875 |

默认设置平均 2.8 秒给出分类结果，对手调参用了 4 小时，“快 5140 倍”就是这样算出来的。要注意它比的是**训练加调参**的时间。单看预测，1 万行 10 列时 TabPFN 每条约 0.2 秒，CatBoost 约 0.0002 秒，慢 1000 倍。缓存训练行的中间结果后，预测在 CPU 上快约 300 倍，显卡上快约 6 倍。

### 什么时候会失效

第三方论文 [A Closer Look at TabPFN v2](https://arxiv.org/pdf/2502.17361) 专门测了边界之外的情况：

| 场景 | TabPFN v2 | 对照 |
| --- | --- | --- |
| 小到中等规模，261 个数据集 | 25% 的数据集上最好 | ModernNCA 14%，CatBoost 9% |
| 行数 × 列数超过 100 万（平均排名） | 3.97 | CatBoost **1.89**，RealMLP 1.94 |
| 超过 2000 列（平均准确率） | 85.25 | 逻辑回归 **89.36** |

超出规模后，它连逻辑回归都不如。所以“适用规模”不是保守说法，而是真实的能力边界。同一篇还发现，取第 12 层的向量接一个线性分类器（平均排名 2.45），比原来的预测方式（3.12）更好，说明中间表示可以拿来当特征用。

## 使用前的检查

| 问题 | 说明 |
| --- | --- |
| 训练集多大 | 超出适用规模要抽样，或换别的模型 |
| 延迟要求 | 每次预测都要带上训练集上下文，即使有缓存也比小型 MLP 重 |
| 能否接受外部权重 | 注意各版本许可证，有的限制商用 |
| 能否融入单网 | 它自成体系，难以和时序主干端到端训练 |

## 常用实现里的细节

以官方包 `tabpfn` 的源码为准（查阅的是 10.5.0 版）：

- `TabPFNClassifier` 的 `fit` 不更新任何权重，只做预处理并保存训练行。默认情况下每次 `predict` 都会重新计算训练行，所以应当**一次提交一大批测试行**，不要逐条循环调用。延迟敏感时改 `fit_mode` 使用缓存，2.5 的报告给出的代价是每个训练单元格约 6.1 KB 显存。
- 预测是集成的结果：对列顺序、类别编号和预处理方式做不同组合，再取平均。`n_estimators` 就是组合数，默认按列数自动增加，保证每一列至少被用到。
- `softmax_temperature` 默认 0.9，小于 1 会让概率更尖锐。需要准确概率时要在自己的验证集上检查校准。
- 2.5 的内部预处理与 [RealMLP](realmlp.md) 一致：稳健缩放加平滑截断，另有分位数变换的版本。
- 超出规模会直接报错，`ignore_pretraining_limits=True` 可以强行运行，但上一节的结果说明这样做很可能不如提升树。
- 2.5 的报告提供了蒸馏版，可以把预测能力转成一个只适用于当前数据集的 MLP 或树模型，用来解决上线延迟。

TabPFN-3 开放的权重不允许商用，这一点在选型时要先确认。

## 注意

这里没有梯度更新，“学习”发生在前向过程中，所以叫上下文学习。计算量随行数和列数上升，大表受限。

## 在谱系中的位置

[TabICL](tabicl.md) 针对规模问题改了结构。

## 自测

1. 合成数据的生成方式如果和真实业务差别很大，会发生什么？
2. 为什么测试行之间不能互相看见？
3. 把训练行的顺序打乱，预测应当变化吗？

<details>
<summary>参考答案</summary>

1. 模型的先验与真实规律不符，零样本预测会变差，这时微调或换用在本数据上训练的模型更合适。
2. 训练目标是给定训练行时单个测试行的条件分布。若测试行能互相看，预测会随一起提交的其他行而变，既不可复现，也无法逐条上线。
3. 不应当。样本之间没有顺序，网络不加行位置编码，因此对训练行的排列不变。列的顺序则视版本而定，常用多种排列取平均。

</details>

## 参考资料

- v1：[arXiv:2207.01848](https://arxiv.org/abs/2207.01848)；PFN 理论：[arXiv:2112.10510](https://arxiv.org/abs/2112.10510)
- v2：Hollmann 等，Nature 2025：[论文页](https://www.nature.com/articles/s41586-024-08328-6)，[PMC 全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/)
- 2.5：[arXiv:2511.08667](https://arxiv.org/pdf/2511.08667v2)；3：[arXiv:2605.13986](https://arxiv.org/pdf/2605.13986)
- 第三方检验：[A Closer Look at TabPFN v2，arXiv:2502.17361](https://arxiv.org/pdf/2502.17361)
- [TabPFN-3 技术报告](https://storage.googleapis.com/prior-labs-tabpfn-public/reports/TabPFN_3_model_report.pdf)
- 代码：[PriorLabs/TabPFN](https://github.com/PriorLabs/TabPFN)

---

上一篇：[ModernNCA](modernnca.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TabICL](tabicl.md)
