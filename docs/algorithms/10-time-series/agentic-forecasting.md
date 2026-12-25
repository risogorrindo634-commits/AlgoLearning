# 智能体做时序预测：不是新网络，而是会调度的分析师

> **一句话**：智能体自己不算预测值，它像一位分析师：看数据、挑方法、做回测、合并结果，再根据文字信息调整。它的好处来自合并与上下文，而不是“总能挑中最好的那个”。

- 家族：时间序列
- 时间：From News to Forecast 2024；TimeCopilot、TimeSeriesScientist、Synapse、TSOrchestra 2025；TimeRouter、TW3Cast 2026
- 原文：[TimeSeriesScientist](https://arxiv.org/abs/2510.01538) · [TimeCopilot](https://arxiv.org/abs/2509.00616) · [Synapse](https://arxiv.org/abs/2511.05460) · [TimeRouter](https://arxiv.org/abs/2606.11625)

2026 年 12 月 23 日的 [GIFT-Eval 榜单](https://tsfm.ai/benchmarks/gift-eval)上，按 MASE 排名的前 11 名全部标为“智能体”，最好的单个预训练模型 Chronos-3 排第 12。这一篇讲清楚它们到底做了什么，以及领先里有多少是真的。

## 要解决什么问题

[Chronos](chronos.md)、[Toto 2.0](toto.md)、[TimesFM](timesfm.md) 这些通用模型已经很强，但有三件事单个模型做不到：

- **没有一个模型处处最好**。有的擅长强周期，有的擅长趋势。
- **不会检查数据**。上个月系统故障留下的一段零值，它会当作规律学进去。
- **读不懂文字**。“下周二开始大促”写在日历上，不在数值里。

人类分析师会处理这三件事，于是有了让语言模型来扮演分析师的想法。

## 推导

### 第一步：把流程拆开

各家的叫法不同，骨架大体相同，可以归为五步：

| 步骤 | 做什么 | 由谁完成 |
| --- | --- | --- |
| 诊断 | 周期、趋势、突变、缺失、异常 | 统计工具计算，智能体解读 |
| 选候选 | 从方法库里挑几种 | 智能体，或一个小分类器 |
| 回测 | 用最近几段历史模拟预测，打分 | 程序 |
| 合并 | 选一个，或加权平均 | 规则、优化器或智能体 |
| 调整与说明 | 结合活动、新闻修正，写出理由 | 智能体 |

**多数方案里，语言模型不直接写预测数字**。它负责决定，数字由工具算出来，这样每一步都可以检查。

[▶ 动图：智能体怎样预测一条序列](../../demos/agf-loop.html)

1. 默认序列在近期突然抬高了一截。智能体从周均值中发现突变，于是只用突变之后的数据回测，选出指数平滑，误差 0.70。
2. 最后两步是关键。日历上写着大促，加上调整后误差是 0.63；取消“告诉智能体有大促”，误差变成 2.00。**换任何数值模型都补不回来**，因为信息不在历史里。
3. 只取消“未来有大促”，也就是日历写错了。误差从 0.63 变成 1.75。文字信息是双刃剑。

### 第二步：为什么要合并，而不是挑第一名

设 $K$ 个方法的误差方差都是 $\sigma^2$，两两相关系数是 $\rho$。简单平均的误差方差为：

```math
\mathrm{Var}(\bar e)=\sigma^2\Big(\rho+\frac{1-\rho}{K}\Big)
```

误差越不相关，平均的好处越大； $\rho$ 接近 1 时，平均没有用。

挑第一名则是另一回事。回测成绩带噪声，挑出来的往往是**运气最好**的，到了未来，运气不会重复。介于两者之间的是按误差加权：

```math
w_k\propto\frac{1}{(\text{回测误差}_k)^p},\qquad\hat y=\sum_kw_k\hat y_k\Big/\sum_kw_k
```

$p=0$ 是简单平均， $p\to\infty$ 就是只挑第一名。

[▶ 动图：挑第一名，还是合起来用](../../demos/agf-select.html)

1. 默认设定下，回测 1 段时，挑第一名的误差 0.68，加权 0.54。加到 12 段，挑第一名降到 0.59，仍追不上加权的 0.52。
2. 把“真实差距”调到 1，挑第一名最好（0.20），简单平均最差（1.03）。差的方法不该混进来。
3. 把“误差的相关程度”调到 0.9，挑第一名（0.58）胜过加权（0.81）。**候选要选想法不同的，同一类模型凑在一起没有意义**。

TimeRouter 把两者结合成一条规则：分类器很有把握、且各模型分歧明显时，只用第一名；否则退回加权平均。

### 第三步：事后诸葛亮的陷阱

很多论文这样论证智能体的潜力：如果每条序列都能事先知道哪个模型最好，误差会低很多，所以有很大空间。这个论证有一个漏洞。

设 $K$ 个方法水平**完全相同**，每次的误差是 $\mu$ 加上独立的噪声。事后取最小：

```math
E\big[\min_k e_k\big]<\mu
```

噪声越大、方法越多，这个差距越大，但它**完全是运气**，没有任何办法提前知道。

[▶ 动图：事后最好的，有多少只是运气](../../demos/agf-oracle.html)

1. 默认各方法水平相同。10 个方法时，看起来有 41% 的改进空间，提前挑能拿到的是 **0%**。
2. 把评测天数从 7 天加到 56 天，虚假的空间缩小到 15%。
3. 把“真实差距”调到 0.3，看起来有 52%，实际能拿到 35%。

2026 年 NeurIPS 研讨会上的[一篇论文](https://neurips.cc/virtual/2026/poster/175114)专门检验了时序模型之间的这个差距，结论是：只含噪声的模拟几乎能重现全部差距；合并胜过挑选；动态仲裁只与中位数集成打平。读到“距离理论上限还有很大空间”时，应先问有没有做这个对照。

### 第四步：文字信息怎样用

From News to Forecast 让一个智能体筛选新闻，把相关新闻和数值一起交给微调过的语言模型；另一个智能体检查误差最大的日子，回头寻找漏掉的新闻，改进筛选规则。电力负荷上的均方根误差：

| 输入 | 误差 |
| --- | --- |
| 只有数值 | 337.10 |
| 数值加未经筛选的新闻 | 407.86 |
| 数值加筛选后的新闻 | **280.39** |

**无关的文字比没有文字更糟**，价值几乎全部来自筛选。反复改进筛选规则也不是一直变好，第 3 轮就比第 2 轮差。

## 图解

```mermaid
flowchart TB
    X["历史数值"] --> D["诊断<br/>周期、趋势、突变"]
    T["文字：日历、公告、新闻"] --> F["筛选相关的"]
    D --> C["选候选方法"]
    C --> B["回测最近几段"]
    B --> G{"有明显的赢家吗"}
    G -->|"有"| P["用第一名"]
    G -->|"没有"| M["按误差加权合并"]
    P --> A["按文字信息调整"]
    M --> A
    F --> A
    A --> O["预测、区间与理由"]
    O -->|"真实值出来后复盘"| D
```

## 手算例子

三个方法预测明天的活跃人数，最近 3 段回测的平均误差是 2、4、4，预测值是 100、110、90。

- 挑第一名：100。
- 简单平均：100。
- 按误差平方倒数加权：权重 $\frac14,\frac1{16},\frac1{16}$，归一化后是 $\frac23,\frac16,\frac16$，得 $66.7+18.3+15=100$。

三种做法结果相同，但**抗风险能力不同**。假设第一名明天出错，预测了 130：挑第一名得 130，加权得 120，平均得 110，中位数得 110。

再看相关性：三个方法方差都是 16， $\rho=0.5$，平均后是 $16\times(0.5+0.5/3)=10.7$； $\rho=0.9$ 时是 $14.9$，几乎没有改善。

## 从零实现

不用语言模型，只实现调度部分，可以看清每一步的真实贡献。1200 条序列，四种类型各占四分之一；6 个简单的预测方法；比较各种用法，并做一次零假设检验。

```python
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
H, P, n = 14, 7, 210                                                       # 每次预测 14 天，周期 7 天
def make(kind, r):
    t = np.arange(n + H); s = r.uniform(1, 4) * np.sin(2 * np.pi * (t + r.integers(7)) / P); e = r.normal(size=n + H)
    if kind == "周期": y = 3 * s + e
    elif kind == "趋势": y = .08 * r.choice([-1, 1]) * t + s + e
    elif kind == "游走": y = np.cumsum(e * .8) + .3 * s
    else: y = s + e + (t > n - r.integers(20, 60)) * r.normal() * 6        # 近期水平突变
    return y
def snaive(x): return np.tile(x[-P:], H // P)
def mean4(x): return np.tile(x[-4 * P:].reshape(4, P).mean(0), H // P)
def last(x): return np.full(H, x[-1])
def drift(x):
    k = len(x) // P * P; w = x[-k:].reshape(-1, P); lv = w.mean(1); b, a = np.polyfit(np.arange(len(lv)), lv, 1); s = (w - lv[:, None])[-8:].mean(0); return np.concatenate([a + b * (len(lv) + i) + s for i in range(H // P)])
def ets(x, a=.3):
    lv, s = x[:P].mean(), x[:P] - x[:P].mean()
    for i in range(P, len(x)): o = lv; lv = a * (x[i] - s[i % P]) + (1 - a) * lv; s[i % P] = .1 * (x[i] - lv) + .9 * s[i % P]
    return np.array([lv + s[(len(x) + h) % P] for h in range(H)])
def ridge(x, L=28): m = x[-L:].mean(); W = win(x, L + H); c = W[:, :L].mean(1, keepdims=True); A, B = W[:, :L] - c, W[:, L:] - c; return (x[-L:] - m) @ np.linalg.solve(A.T @ A + 20 * np.eye(L), A.T @ B) + m
POOL = [snaive, mean4, last, drift, ets, ridge]
def mase(y, f, x): return np.abs(y - f).mean() / np.abs(x[P:] - x[:-P]).mean()

def run(seed, folds=3):
    r = np.random.default_rng(seed); kind = ["周期", "趋势", "游走", "突变"][seed % 4]; y = make(kind, r); x, fut = y[:n], y[n:]
    F = np.array([f(x) for f in POOL]); cv = np.array([[mase(x[n - H * k:][:H], f(x[:n - H * k]), x[:n - H * k]) for f in POOL] for k in range(1, folds + 1)]); return dict(kind=kind, F=F, cv=cv, e=np.array([mase(fut, f, x) for f in F]), y=fut, x=x)

if __name__ == "__main__":
    D = [run(s) for s in range(1200)]; E = np.array([d["e"] for d in D]); sc = lambda f: np.mean([mase(d["y"], f(d), d["x"]) for d in D])
    print("单个方法", "  ".join(f"{f.__name__} {v:.3f}" for f, v in zip(POOL, E.mean(0)))); b = E.mean(0).argmin()
    iw = lambda d, k, p=2: (lambda w: (w[:, None] * d["F"]).sum(0) / w.sum())(1 / d["cv"][:k].mean(0) ** p)
    def gate(d, k=3, m=.15): c = np.sort(d["cv"][:k].mean(0)); return d["F"][d["cv"][:k].mean(0).argmin()] if c[1] / c[0] - 1 > m else iw(d, k)
    print(f"固定用最好的一个 {E[:, b].mean():.3f}  平均 {sc(lambda d: d['F'].mean(0)):.3f}  中位数 {sc(lambda d: np.median(d['F'], 0)):.3f}")
    for k in (1, 2, 3): print(f"回测 {k} 折  逐条挑最好 {sc(lambda d: d['F'][d['cv'][:k].mean(0).argmin()]):.3f}  按误差倒数加权 {sc(lambda d: iw(d, k)):.3f}")
    print(f"有把握才挑，否则加权 {sc(gate):.3f}  事后诸葛亮（逐条取最小） {E.min(1).mean():.3f}")
    sim = []                                                              # 零假设：6 个水平完全相同的方法，误差只差在运气
    r = np.random.default_rng(9)
    for d in D: s = d["F"][b] - d["y"]; q = [np.abs(np.roll(s, r.integers(H)) * r.choice([-1, 1], H) + r.normal(size=H) * s.std() * .5).mean() for _ in range(6)]; sim.append((np.mean(q), np.min(q)))
    sim = np.array(sim).mean(0); print(f"零假设下：平均误差 {sim[0]:.3f}，事后取最小 {sim[1]:.3f}，凭空出现 {1 - sim[1] / sim[0]:.0%} 的“空间”；真实方法池的空间 {1 - E.min(1).mean() / E[:, b].mean():.0%}")
    cc = np.corrcoef(np.concatenate([d["F"] - d["y"] for d in D], 1) / 1.); print("误差两两相关系数的平均", cc[np.triu_indices(6, 1)].mean().round(2))
    for kd in ("周期", "趋势", "游走", "突变"): e = np.array([d["e"] for d in D if d["kind"] == kd]).mean(0); print(kd, "最好的是", POOL[e.argmin()].__name__, e.round(2))
```

约 2 秒。误差是 MASE，越低越好：

| 用法 | 误差 |
| --- | --- |
| 单个方法，从好到差 | 0.867、0.894、1.057、1.140、1.278、2.685 |
| 6 个简单平均 | 1.037 |
| 6 个取中位数 | 0.864 |
| 回测 1 段，挑最好 / 加权 | 0.872 / 0.838 |
| 回测 3 段，挑最好 / 加权 | 0.835 / 0.838 |
| 有把握才挑，否则加权 | **0.831** |
| 事后逐条取最小 | 0.683 |

- 相对固定用最好的方法，最精细的调度只改善 **4%**。而“事后取最小”显示的空间是 21%。
- 零假设检验：即使 6 个方法水平完全相同，事后取最小也会凭空出现 **12%** 的“空间”。
- 只回测 1 段就去挑，比一直用同一个方法还略差。
- 简单平均被一个很差的方法拖累，中位数不受影响，这就是它常被选作默认集成的原因。
- 不同类型的序列，最好的方法确实不同：趋势序列上是“趋势加季节”，突变序列上是指数平滑。这部分差距是真实的。

## 实验结论

- **TimeCopilot**：公开榜单上的成绩来自 Chronos-2、TimesFM、TiRex 三个模型的**中位数集成**，推理花费约 24 美元。语言模型负责交互和解释，不是分数的来源。
- **TimeRouter**：不用语言模型，只用提升树做路由，MASE 0.6765，与语言模型当裁判的 TSOrchestra（0.6768）几乎相同，单模型 Chronos-2 是 0.6978。每条序列只多花 9.9 毫秒，论文里对照的智能体方案是 472.6 毫秒。
- **TW3Cast**：把“每个数据集用哪些模型”固定成一张表，推理时没有任何智能体，2026 年 9 月时在 130 个提交中排第 3。
- **Synapse**：在论文的模型池上，动态加权的 MASE 是 0.719，中位数集成 0.762，最好的单模型 0.728。
- **TimeSeriesScientist**：8 个数据集上，MAE 比次优的语言模型方法低 38.2%。但对手主要是让语言模型直接写数字；论文也承认，短期预测上线性回归有时与它相当。消融显示去掉数据清洗的影响最大，误差上升约 41.8%。
- **TemporalBench**：2775 道题的测试说明，数值预测准不等于看得懂上下文。GPT-4o 直接作答，在零售数据的上下文推理题上正确率只有 2.89%，换成智能体框架 AgentScope 也只有 13.64%。

合起来看：**“智能体”领先的主要来源是多个强模型的组合**，与语言模型是否参与关系不大。语言模型真正不可替代的地方是读文字、处理脏数据、写说明，而这些能力在 GIFT-Eval 这类纯数值榜单上几乎得不到体现。

## 用在流失预测时

1. 先建立两条不用智能体的基线：单个最好的模型、3 个不同类型模型的中位数集成。多数团队到这里就够了。
2. 把钱花在**活动日历**上。版本更新、促销、节假日、故障，这些是历史数值里没有的信息。
3. 回测要用多段，并且每段都严格按时间切分。工具、特征、参数的选择，都不能看到测试段。
4. 让智能体留下记录：看了什么、试了什么、为什么选。结论可以不同，但必须能复查。
5. 每周一次、几十条汇总曲线，适合智能体逐条分析；上百万用户逐个预测，应当用一个训练好的模型。

## 注意

1. **榜单上的“智能体”是自己填写的标签**，涵盖了固定查表、小分类器路由和真正的语言模型智能体，不能混为一谈。
2. 榜单每天变化，并且反复提交会对测试集过拟合。TSOrchestra 用同一个基准的部分数据集训练了智能体，我们没有查到它怎样排除重叠。
3. 语言模型可能在训练语料里见过公开数据的“未来”，用历史事件做评测时要特别小心。
4. 智能体每次运行可能给出不同结果。正式使用时要固定随机种子、模型版本，并设置超出合理范围时的兜底规则。

## 在谱系中的位置

被调度的是 [Chronos](chronos.md)、[TimesFM](timesfm.md)、[Toto 2.0](toto.md)、[TiRex](tirex.md) 等通用模型，合并的道理与 [BatchEnsemble](../00-foundations/batchensemble.md) 相同。[DLinear](dlinear.md) 提醒我们保留简单的基线，这里同样适用。区间是否可信，用[保形预测](../70-decision/conformal-prediction.md)检查。处理已知的未来活动，也可以用专门的模型 [TimeXer](timexer.md)。

## 自测

1. 有 20 个水平相近的模型，为什么“事后最优”会显得特别好？
2. 把同一个模型的 5 种尺寸做集成，效果会怎样？
3. 一个智能体在榜单上比最好的单模型低 3% 误差，怎样判断是不是语言模型的功劳？

<details>
<summary>参考答案</summary>

1. 从 20 个带噪声的数里取最小，噪声越大、个数越多，最小值越低。这反映的是运气，提前无法知道是哪一个。
2. 改进有限。它们的训练数据和结构相同，误差高度相关，平均消不掉共同的错误。
3. 做对照：同样的模型池，换成中位数集成和一个简单的路由器。若结果相近，功劳就属于组合本身。还应重复运行，确认 3% 大于波动。

</details>

## 参考资料

- TimeSeriesScientist：[arXiv:2510.01538](https://arxiv.org/html/2510.01538v2)；TimeCopilot：[arXiv:2509.00616](https://arxiv.org/pdf/2509.00616)
- TimeRouter：[arXiv:2606.11625](https://arxiv.org/html/2606.11625)；TW3Cast：[arXiv:2609.28506](https://arxiv.org/pdf/2609.28506)
- Synapse：[arXiv:2511.05460](https://arxiv.org/html/2511.05460v1)；TSOrchestra：[arXiv:2512.16022](https://arxiv.org/html/2512.16022v1)
- From News to Forecast：[arXiv:2409.17515](https://arxiv.org/pdf/2409.17515v1)；TemporalBench：[arXiv:2602.13272](https://arxiv.org/html/2602.13272v1)
- 仲裁差距主要是噪声：[NeurIPS 2026 研讨会](https://neurips.cc/virtual/2026/poster/175114)，只读了摘要

---

上一篇：[Time-MoE 与 Sundial](time-moe-sundial.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[事件点过程](point-process.md)
