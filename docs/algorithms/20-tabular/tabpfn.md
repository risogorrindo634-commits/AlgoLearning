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

### 3. 网络结构

- **v1**：一行一个 Token。
- **v2 / 2.5**：一个单元格一个 Token，交替做同行不同列、同列不同行的注意力。
- **3**：改用与 [TabICL](tabicl.md) 相似的两段式，先按列嵌入并汇总成行向量，再做跨行上下文学习。

测试行只看训练行，测试行互相不可见，因此一起预测和逐个预测结果相同。训练行的键值可以缓存，多次预测时不必重算。

### 4. 能力边界

| 版本 | 官方给出的适用规模 |
| --- | --- |
| v2 | 约 1 万行、500 列 |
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

## 实验结论与解读

- 在 [TabArena](https://arxiv.org/pdf/2506.16791) 上，TabPFNv2 在其适用规模内明显领先，尤其是小数据。
- TabPFN-3 的技术报告称，单次前向在 TabArena 上超过所有其他模型，包括调参加集成的基线；在 10 万到 100 万行的数据上也超过调参 8 小时的提升树。这是**厂商报告**，其中的 Thinking 版本只能通过 API 使用。
- 报告中的大数据回归基准采用了时间切分，这是比早期版本更可信的一点。但你的业务数据是否有类似的漂移，仍需自己测。

## 使用前的检查

| 问题 | 说明 |
| --- | --- |
| 训练集多大 | 超出适用规模要抽样，或换别的模型 |
| 延迟要求 | 每次预测都要带上训练集上下文，即使有缓存也比小型 MLP 重 |
| 能否接受外部权重 | 注意各版本许可证，有的限制商用 |
| 能否融入单网 | 它自成体系，难以和时序主干端到端训练 |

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
- v2：Hollmann 等，Nature 2025：[论文页](https://www.nature.com/articles/s41586-024-08328-6)
- [TabPFN-3 技术报告](https://storage.googleapis.com/prior-labs-tabpfn-public/reports/TabPFN_3_model_report.pdf)
- 代码：[PriorLabs/TabPFN](https://github.com/PriorLabs/TabPFN)

---

上一篇：[ModernNCA](modernnca.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TabICL](tabicl.md)
