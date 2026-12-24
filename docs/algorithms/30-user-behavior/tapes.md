# TAPES：先挑目标，再联合预测

> **一句话**：不盲目预测所有原始字段，先试出对下游有用的预测目标，再让这些目标一起学。

- 家族：用户行为
- 时间：2026-11
- 原文：[arXiv:2611.04747](https://arxiv.org/html/2611.04747v1)

## 要解决什么问题

预测“下一笔金额”未必有助于判断流失。下游真正需要的往往是“比平时多了还是少了”。

## 图解

```mermaid
flowchart TB
    subgraph SP["目标空间 = 字段 × 算子"]
        F["字段<br/>金额、类别、间隔 …"]
        O["算子<br/>未来值域、相邻变化、偏离历史均值"]
    end
    SP --> C["候选目标集合"]
    C --> T["阶段一：短程试训<br/>冻结后线性探针打分"]
    T --> B["得分最高的目标集"]
    B --> J["阶段二：从头联合预训练"]
    H["历史编码 h"] --> J
    J --> M["K 个潜在情形的混合<br/>情形内各目标独立"]
    M --> FT["丢弃预测头<br/>微调下游任务"]
```

## 选什么来预测，怎样一起预测

### 1. 目标空间：字段乘算子

| 字段类型 | 算子 | 例子 |
| --- | --- | --- |
| 数值 | 下一个值的区间 | 下一笔金额落在哪一档 |
| 数值 | 与相邻事件的变化 | 比上一笔多还是少 |
| 数值 | 偏离历史均值 | 比平时多还是少 |
| 类别 | 直接预测 | 下一个商户类别 |
| 类别 | 状态转移 | 是否换了类别 |
| 类别 | 与已出现值的关系 | 以前有没有见过 |

所有数值结果按训练集分位点离散化，于是全部统一成分类。变换在预训练数据上拟合一次后冻结。

### 2. 为什么“变化”比“原值”更有用

直接预测原值时，最省力的办法是复制用户的平均水平。高消费用户的金额总是高，这个信息很容易学，但下游的行为衰减判断需要的是“偏离了自己的常态”。用算子把个人水平减掉，模型才不得不关注动态。

**原值目标里有多少“白送的分”**。设 $x_{u,t}=\mu_u+\epsilon_{u,t}$，用户水平的方差为 $\sigma_\mu^2$，日常波动为 $\sigma_\epsilon^2$。只要记住 $\mu_u$，就能解释原值方差的 $\sigma_\mu^2/(\sigma_\mu^2+\sigma_\epsilon^2)$。在动图的数据里，这个比例超过 97%。模型几乎不需要关注动态就能得到漂亮的预训练损失。偏离目标 $x_{u,t}-\bar x_u$ 把这一部分减掉，剩下的只有动态。

[▶ 动图：TAPES 的目标算子](../../demos/ub-operators.html)

1. 默认算子是“偏离自己的历史均值”。最后 5 周，下滑用户的平均档位是 0.0，正常用户是 1.9。
2. 换成“原值”，差别变成 1.1 对 1.9，而且主要反映谁的消费水平高。
3. 换成“与上一步的变化”，只有开始下滑的那一周明显，之后变化又接近 0，平均为 1.4 对 2.1。不同算子适合回答不同的问题，这正是要做选择的理由。

### 3. 阶段一：怎样选目标集

1. 从一个参考集合出发，每次替换其中一个目标的字段或算子，得到一批候选集合。
2. 每个候选从**同一个初始化**出发，联合预训练 512 步。
3. 冻结编码器，在另一份数据上拟合线性探针。
4. 在第三份数据上打分，选最高的。

三份数据互不重叠，防止选择过程过拟合。

**为什么不把所有组合都试一遍**。字段乘算子有 $m$ 种，选 $s$ 个的组合有 $\binom ms$ 种，每种都要预训练，算不起。“每次只换一个”把候选数降到至多 $s(m-s)$ 个，论文再限制为最多 8 个。它只在参考集合附近找，参考集合选得太偏，好的组合可能一步走不到。

还有一个容易忽略的问题：从多个候选里挑最高分，最高分本身是偏高的。设各候选的打分误差标准差为 $\sigma$，8 个候选中最大误差的期望约为 $1.42\sigma$。候选越多、预训练越短，越可能选中“运气好”的那个。论文因此把拟合探针和打分的数据分开。每个候选预训练 512 步，探针再训练 128 步。

[▶ 动图：一次替换一个目标](../../demos/ub-target-select.html)

1. “行为衰减”任务、每个候选预训练 512 步：选中 {与上次的变化，偏离均值}，真实水平 0.765，参考集合是 0.690。
2. 预训练减到 64 步，“未来消费额”任务选错了，真实水平 0.725，比什么都不选的参考集合（0.735）还差。
3. 换任务，最好的目标也换。异常交易选中的是 {与上次的变化，以前见过吗}。没有一组目标适合所有任务。

### 4. 阶段二：混合模型表达相关性

如果假设各目标独立，模型无法表达“金额大涨”与“换了商户类别”往往同时发生。混合模型引入 $K$ 个隐藏情形：

```math
p(y_S\mid h)=\sum_{k=1}^K\pi_k(h)\prod_{a\in S}q_{a,k}(y_a\mid h)
```

每个情形内部独立，混合起来就能表达相关。某个目标缺失时，直接从连乘中去掉。实现时用 `logsumexp` 保证数值稳定。默认 $K=2$ 已经够用。

[▶ 动图：混合模型表达相关性](../../demos/ub-mixture.html)

1. 真实相关程度 90%。 $K=2$ 时，负对数似然降到理论下限 1.259，两个情形分别对应“金额升且换商户”和“其他”。
2. $K=1$ 时停在 1.700，“金额升且换商户”被估成 9%，实际是 28%。
3. $K=4$ 没有进一步改善。相关程度调到 0， $K=1$ 就已经足够。

## 手算例子

两个二元目标 A、B，真实分布是各有一半概率同为 1 或同为 0。

- 独立模型：最好只能给出 $P(1,1)=0.5\times0.5=0.25$，平均负对数似然 $\ln4=1.386$。
- $K=2$ 混合：情形一全为 1，情形二全为 0，各占一半， $P(1,1)=0.5$，负对数似然 $\ln2=0.693$。

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

class JointHead(nn.Module):
    """K 个潜在情形的混合；sizes 是每个目标的类别数。"""
    def __init__(self, d, sizes, K=2):
        super().__init__(); self.K, self.pi = K, nn.Linear(d, K); self.q = nn.ModuleList(nn.Linear(d, K*s) for s in sizes)
    def nll(self, h, ys, mask):                                  # ys, mask: B, |S|
        lp = self.pi(h).log_softmax(-1)
        for a, f in enumerate(self.q):
            l = f(h).view(len(h), self.K, -1).log_softmax(-1)
            l = l.gather(-1, ys[:, a, None, None].expand(-1, self.K, 1))[..., 0]
            lp = lp + l * mask[:, a, None]                       # 缺失目标不计入
        return -lp.logsumexp(-1).mean()

def fit(K):
    torch.manual_seed(0); head = JointHead(1, [2, 2], K); opt = torch.optim.Adam(head.parameters(), 0.05)
    for _ in range(400):
        y = torch.randint(0, 2, (512, 1)).expand(-1, 2)
        l = head.nll(torch.ones(512, 1), y, torch.ones(512, 2)); opt.zero_grad(); l.backward(); opt.step()
    return round(l.item(), 3)
print("K=1", fit(1), "  K=2", fit(2))                            # 约 1.386 与 0.693

# 比较预训练目标：下游任务是“近期是否偏离了自己的常态”
def seqs(b, n=20):
    level = torch.randn(b, 1)*3; drop = (torch.rand(b, 1) < 0.5).float()
    x = level + 0.5*torch.randn(b, n + 4); x[:, n-4:] -= 1.0*drop       # 从倒数第 4 步开始下滑，并持续到未来
    return x, drop[:, 0]

def experiment(op):
    torch.manual_seed(0); g, o = nn.GRU(1, 32, batch_first=True), nn.Linear(32, 8)
    ref, _ = seqs(5000)
    target = (lambda x: x[:, 20]) if op == "原值" else (lambda x: x[:, 20] - x[:, :20].mean(1))   # 偏离历史均值
    edges = torch.quantile(target(ref), torch.linspace(0, 1, 9)[1:-1])
    opt = torch.optim.Adam([*g.parameters(), *o.parameters()], 3e-3)
    for _ in range(400):
        x, _ = seqs(256); l = F.cross_entropy(o(g(x[:, :20, None])[1][0]), torch.bucketize(target(x).contiguous(), edges))
        opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad():                                        # 冻结编码器，线性探针
        x, y = seqs(400); h = g(x[:, :20, None])[1][0]; xt, yt = seqs(4000); ht = g(xt[:, :20, None])[1][0]
    p = nn.Linear(32, 1); po = torch.optim.Adam(p.parameters(), 0.02, weight_decay=1e-3)
    for _ in range(400): l = F.binary_cross_entropy_with_logits(p(h)[:, 0], y); po.zero_grad(); l.backward(); po.step()
    return round(((p(ht)[:, 0] > 0) == yt).float().mean().item(), 3)
print("预测原值 ->下游准确率", experiment("原值"), "  预测偏离 ->下游准确率", experiment("偏离"))
```

## 关键参数实验

合成用户有四种性质：水平、趋势、波动、换类别的频率。从同一个初始化出发，用 8 组不同的目标各预训练 150 步，用探针选出一组，再继续训练到 500 步。编码器冻结后，用 400 位有标签用户拟合线性探针。

```python
import torch, torch.nn as nn, torch.nn.functional as F
OPS = ["原值", "与上次之差", "偏离均值", "是否换类别", "以前见过吗"]
def events(n, L=32):                                         # 每位用户：金额序列（水平、趋势、波动）与类别序列（换类别的频率）
    lv, tr, vo, sw = torch.randn(n, 1), torch.randn(n, 1), torch.rand(n, 1), torch.rand(n, 1); a = lv + tr*torch.linspace(-.5, .5, L) + (.1 + vo)*torch.randn(n, L); c = torch.randint(0, 10, (n, L)); keep = torch.rand(n, L) > sw
    for t in range(1, L): c[:, t] = torch.where(keep[:, t], c[:, t - 1], c[:, t])
    return a, c, dict(tr=tr[:, 0], sw=sw[:, 0], vo=vo[:, 0], lv=lv[:, 0])
def target(op, a, c):                                        # 由原始字段现算的事件级目标，只用到当前与以前的事件
    d = torch.zeros_like(a)
    if op == 0: return a
    if op == 1: d[:, 1:] = a[:, 1:] - a[:, :-1]; return d
    if op == 2: return a - a.cumsum(1)/torch.arange(1, a.shape[1] + 1)
    if op == 3: d[:, 1:] = (c[:, 1:] != c[:, :-1]).float(); return d
    s = c[:, :, None] == c[:, None]; return (s & torch.ones(a.shape[1], a.shape[1], dtype=torch.bool).tril(-1)).any(2).float()
class Enc(nn.Module):
    def __init__(s, d=32): super().__init__(); s.i, s.c = nn.Linear(1, d), nn.Embedding(10, d); s.r = nn.GRU(d, d, batch_first=True)
    def forward(s, a, c): return s.r(s.i(a[..., None]) + s.c(c))[0]
def pretrain(m, ops, steps, lr=3e-3):
    h = nn.Linear(32, len(ops)); opt = torch.optim.Adam([*m.parameters(), *h.parameters()], lr)
    for _ in range(steps): a, c, _ = events(128); y = torch.stack([target(o, a, c) for o in ops], -1); l = F.smooth_l1_loss(h(m(a, c))[:, 3:-1], y[:, 4:]); opt.zero_grad(); l.backward(); opt.step()
    return m
def label(z, task): s = {"趋势": z["tr"], "换类别频率": 5*(z["sw"] - .5), "水平与波动": z["lv"] + 3*(z["vo"] - .5)}[task]; return (torch.rand(len(s)) < torch.sigmoid(2*s)).float()
def auc(p, y): r = p.argsort().argsort().float() + 1; n1 = y.sum(); return ((r[y > 0].sum() - n1*(n1 + 1)/2)/(n1*(len(y) - n1))).item()
def probe(m, D, Y, n=400):                                   # 冻结编码器，岭回归探针；前 400 位训练，其余测试
    with torch.no_grad(): H = m(*D)[:, -1]
    H = torch.cat([(H - H[:n].mean(0))/(H[:n].std(0) + 1e-6), torch.ones(len(H), 1)], 1); w = torch.linalg.solve(H[:n].T @ H[:n] + 10*torch.eye(H.shape[1]), H[:n].T @ (Y[:n] - Y[:n].mean())); return auc(H[n:] @ w, Y[n:])
def run(seed):
    torch.manual_seed(seed); base = pretrain(Enc(), [0, 1], 150); import copy; torch.manual_seed(100 + seed); a, c, z = events(4400); out = {}
    sets = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [1, 3], [2, 3], [3, 4]]; ms = [pretrain(copy.deepcopy(base), s, 150) for s in sets]; full = [pretrain(copy.deepcopy(m), s, 350) for m, s in zip(ms, sets)]; al = pretrain(copy.deepcopy(base), [0, 1, 2, 3, 4], 500)
    for t in ("趋势", "换类别频率", "水平与波动"): Y = label(z, t); sh = [probe(m, (a, c), Y) for m in ms]; lo = [probe(m, (a, c), Y) for m in full]; b = max(range(8), key=lambda i: sh[i]); out[t] = [probe(Enc(), (a, c), Y), lo[0], lo[b], max(lo), min(lo), probe(al, (a, c), Y)]; print(seed, t, "选中", [OPS[o] for o in sets[b]], flush=True)
    return out
print("随机编码器  固定参考目标  选出的目标  事后最好  事后最差  五个目标全用")
for task, v in run(0).items(): print(task, [round(x, 3) for x in v])
```

3 个随机种子平均的 AUC：

| 下游任务 | 随机编码器 | 固定参考目标 | **选出的目标** | 事后看最好 | 事后看最差 | 五个目标全用 |
| --- | --- | --- | --- | --- | --- | --- |
| 趋势 | 0.605 | 0.809 | **0.823** | 0.825 | 0.690 | 0.819 |
| 换类别频率 | 0.686 | 0.516 | **0.907** | 0.908 | 0.511 | 0.894 |
| 水平与波动 | 0.762 | 0.861 | **0.877** | 0.877 | 0.774 | 0.840 |

怎么读：

- **目标选错，预训练有害**。换类别频率这个任务，参考目标是金额的原值与变化，预训练之后 0.516，还不如随机编码器的 0.686。模型把类别信息当成无关内容丢掉了。
- **很短的试训练就能选对**，选出的结果与事后最好的几乎相同。
- **不想选，就全都用**。五个目标一起预测，三个任务都不差，但也没有一个最好。没有下游标签可用于选择时，这是稳妥的默认做法。
- 三次实验里，具体选中的组合并不完全一致。得分接近的组合本来就可以互换，不要过度解读选中了哪几个。

## 实验结论

五个公开数据集：

| 数据集 | TAPES | 说明 |
| --- | --- | --- |
| AlfaBattle | 77.38 | 第一 |
| Taobao | 71.03 | 第一 |
| MBD-mini | 79.95 | 第一 |
| Retail X5 | 54.08（Macro-F1） | 第一 |
| Rosbank 流失 | 82.99 | 第二，CoLES 为 83.81 |

AlfaBattle 上的消融：

| 版本 | AUROC |
| --- | --- |
| 完整 | 77.38 |
| 不做选择 | 77.09 |
| 不做联合 | 77.12 |
| 两者都不做 | 76.98 |
| 不预训练 | 75.25 |

解读：从不预训练到最简版本提升 1.73，再加上选择和联合只多 0.40。**先把目标换成有意义的算子，比精细的选择机制更值得优先做。**

另外要注意，流失任务上的赢家是 [CoLES](coles-mlem.md)，“预测变化一定有利于流失判断”并没有在这里得到支持。

### 消融与更多对照

两个数据集上的消融：

| 版本 | AlfaBattle（AUROC） | Retail X5（Macro-F1） |
| --- | --- | --- |
| 不预训练 | 75.25 | 53.18 |
| 固定目标，独立预测 | 76.98 | 53.32 |
| 只做联合 | 77.09 | 53.40 |
| 只做选择 | 77.12 | 53.79 |
| **选择加联合** | **77.38** | **54.08** |

- 在 Retail X5 上，选择的贡献（+0.47）大于预训练本身（+0.14）。哪一步更重要取决于数据集，上面“先换算子更值得”的判断主要适用于 AlfaBattle。
- **与提升树比**，AlfaBattle 上 XGBoost 76.95，领先 0.43；Taobao 上 CatBoost 70.66，领先 0.37；MBD-mini 上 XGBoost 79.33，领先 0.62。有优势，但都不大。
- 换 25 种骨干与数据集的组合，22 种有提升，方法不依赖某个结构。
- 只用 40% 的标签，就超过从零训练用全部标签的结果。
- 默认每个集合 4 个目标， $K=2$，低秩投影的秩为 16。

论文里有几处前后数字对不上，例如同一项提升在两处分别写作 1.51 和 1.16。引用时以表格为准。

## 落地时的注意事项

- 阶段一使用了下游标签，做“纯无标签预训练”的对照实验时要把它算作监督信息。
- 时间任务中，用来选择目标的数据必须早于最终测试期。
- 应把“事件没有发生”也设计为目标，否则沉默用户不会产生任何训练信号。

## 注意

阶段一要用到下游标签，不是纯无监督。论文 AlfaBattle 消融中，完整方法 77.38，去掉选择 77.09，去掉联合预测 77.12，不预训练 75.25，可见主要增益来自预训练目标本身。

## 在谱系中的位置

与 [PinnerFormer](pinnerformer.md) 同属目标设计；对照组是 [CoLES 与 MLEM](coles-mlem.md)。

## 自测

1. K=1 时，这个模型对目标之间的关系做了什么假设？
2. 阶段一只联合预训练 512 步就打分，有什么风险？
3. “没有发生任何事件”怎样变成可以预测的目标？

<details>
<summary>参考答案</summary>

1. 假设给定历史后，各目标相互独立。它们只能通过共享的 h 产生联系。
2. 早期学得快的目标会占便宜，学得慢但最终更有用的目标可能被淘汰。可以对排名靠前的几组再做一次更长的训练来复核。
3. 按固定时间窗构造目标，例如未来 7 天是否有事件、有几次、下一次事件距今多久，而不是只以“下一个事件”为单位。

</details>

## 参考资料

- 论文：[arXiv:2611.04747](https://arxiv.org/html/2611.04747v1)
- 事件序列工具库，含多种基线：[pytorch-lifestream](https://github.com/pytorch-lifestream/pytorch-lifestream)

---

上一篇：[NuFormer](nuformer.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[RankMixer](rankmixer.md)
