# Sample Age：把样本新旧当作输入

> **一句话**：训练时告诉模型这条样本有多旧，预测时统一填 0，表示“就按现在来”。

- 家族：优化、漂移与迁移
- 时间：RecSys 2016
- 原文：[Google Research 页面](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/)

## 要解决什么问题

训练集横跨很长时间，模型会学到整段时期的平均规律，而线上需要的是当下的规律。

## 图解

```mermaid
flowchart LR
    subgraph TR["训练"]
        S["样本特征"] --> M["模型"]
        AG["样本年龄<br/>= 训练截止 - 样本时间"] --> M
        M --> L["学到规律<br/>如何随时间变化"]
    end
    subgraph IN["推理"]
        X["新样本特征"] --> M2["同一模型"]
        Z["年龄固定为 0"] --> M2
        M2 --> Y["按最新规律预测"]
    end
    L --> M2
```

## 让时间变化有地方可去

### 1. 问题：训练的是平均，上线的是现在

训练窗口横跨几周，某个视频可能只在最近几天走红。模型用整段数据拟合，对每个视频给出的是**窗口内的平均热度**。YouTube 的论文观察到，用户偏爱新内容，而不处理时间的模型给出的是近似平坦的平均值。

写成公式，不含时间的模型在交叉熵下的最优解是

```math
\hat p(y\mid x)=\int p(y\mid x,t)\,\pi(t\mid x)\,dt
```

$\pi(t\mid x)$ 是训练样本的时间分布。我们想要的却是 $p(y\mid x,t=T)$， $T$ 为上线时刻。

### 2. 做法：把时间变成输入

```math
a=T_{\max}-t,\qquad \hat p=f(x,a)
```

训练时 $a$ 是每条样本距训练截止时刻的时长，推理时统一取 $a=0$，或取一个很小的负数，表示预测窗口末尾。

它起作用的机制是**让时间变化有地方可去**。没有 $a$ 时，热度变化只能混进视频本身的参数；有了 $a$，模型可以学到“这个视频在 $a$ 小时有多热”，再在 $a=0$ 处取值。

注意 $a$ 是**样本**的年龄，也就是这条行为发生在多久以前，不是视频上传了多久。两者可以同时作为特征，但含义不同。

[▶ 动图：训练时告诉它多旧，上线时填 0](../../demos/opt-age.html)

1. 播放默认的“最近走红”。不用年龄得到整段平均 0.23，误差 0.350；以年龄为输入并填 0，得到 0.58，误差 0.001。
2. 把推理时填的年龄调到 60，得到 0.10。这等于在问“60 天前会怎样”。忘记填 0 是最常见的上线错误。
3. 走势改成“没有变化”，不用年龄的误差 0.002，用年龄 0.010。没有漂移时，它只多出一点噪声。

### 3. 三种办法的取舍

| 办法 | 用到多少数据 | 能否追上现在 | 主要风险 |
| --- | --- | --- | --- |
| 只用最近的数据 | 少 | 能 | 样本不够，长尾内容尤其明显 |
| 按时间衰减加权 | 有效样本变少 | 大体能 | 半衰期要调，不同内容的最佳值不同 |
| 样本年龄 | 全部 | 能，若曲线学得准 | $a=0$ 在数据边界上，容易学偏 |

样本年龄的优势是不必丢数据，用户偏好这类稳定规律可以从全部历史中学习。弱点是 $a=0$ 恰好处在训练范围的边缘，只有一侧有数据，曲线在这里的误差最大。

[▶ 动图：只看最近，还是看全部并告诉它年龄](../../demos/opt-window.html)

1. 播放默认设置。窗口太短噪声大，太长混进旧规律，8 天时误差最低，为 0.050。用年龄为 0.057，略逊于调好的窗口，但不需要调窗口。
2. 每天曝光数调到 3000，最佳窗口缩短到 2 天。数据越多，越可以只看最近。
3. 走势换成“没有变化”，最佳窗口变成 60 天。**不同内容需要不同的窗口**，而线上只能用一个统一的设置，这正是年龄特征有用的地方。
4. 年龄曲线的段数改成 1，误差升到 0.103，太僵硬追不上变化；改成 20，误差 0.106，太灵活跟着噪声走。

## 手算例子

某视频前 20 天点击率为 0.1，最近 10 天为 0.4，每天曝光相同。

- 不用年龄： $(20\times0.1+10\times0.4)/30=0.2$，低估一半。
- 按半衰期 5 天加权：最近 10 天的权重占 $\frac{1-2^{-2}}{1-2^{-6}}=0.762$，得到 $0.762\times0.4+0.238\times0.1=0.329$。
- 加入年龄且学到了这个台阶：填 0 得到 0.4。

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

DAYS, K = 60, 6; g0 = torch.Generator().manual_seed(3); up = torch.tensor([2., 12., 25., 38., 50., 57.]); taste = torch.randn(K, 4, generator=g0)
def logit(x, day):                                                   # 每个视频在 up 天前后走红，再逐渐冷却
    a = day[:, None] - up; return x @ taste.T*.7 + 3*torch.exp(-a.clamp_min(0)/24 - (-a).clamp_min(0)/12)
def data(n, lo, hi, seed):
    g = torch.Generator().manual_seed(seed); x = torch.randn(n, 4, generator=g); day = lo + (hi-lo)*torch.rand(n, generator=g)
    return x, day, torch.multinomial(logit(x, day).softmax(1), 1, generator=g)[:, 0]
def feat(x, a): return torch.cat([x, 4*a[:, None] - 2], 1)
def fit(kind):
    torch.manual_seed(0); f = nn.Sequential(nn.Linear(5, 64), nn.SiLU(), nn.Linear(64, K)); o = torch.optim.Adam(f.parameters(), 3e-3)
    A = age if kind == "age" else torch.zeros_like(age); I = (day > DAYS - 7).nonzero()[:, 0] if kind == "recent" else torch.arange(len(x)); w = torch.exp(-(DAYS - day)/7) if kind == "weight" else torch.ones(len(x))
    for _ in range(600): i = I[torch.randint(0, len(I), (256,))]; l = (F.cross_entropy(f(feat(x[i], A[i])), y[i], reduction="none")*w[i]).sum()/w[i].sum(); o.zero_grad(); l.backward(); o.step()
    return f
@torch.no_grad()
def ev(f, a): return F.cross_entropy(f(feat(xt, torch.full((len(xt),), a))), yt).item() - F.cross_entropy(logit(xt, dt), yt).item()
for n in (20000, 1000):
    x, day, y = data(n, 0, DAYS, 0); xt, dt, yt = data(20000, DAYS, DAYS + 1, 1); age = (DAYS - day)/DAYS
    print(f"{n} 条样本：与理论最优的交叉熵差距（越小越好）")
    for m, k in (("不用年龄", "none"), ("只用最近 7 天", "recent"), ("按时间衰减加权", "weight")): print(f"  {m}  {ev(fit(k), 0.):.3f}")
    f = fit("age"); print("  加入年龄，推理时填 " + "  ".join(f"{a*DAYS:.0f} 天 {ev(f, a):.3f}" for a in (0., .25, .5, 1.)))
```

| 与理论最优的差距 | 20000 条样本 | 1000 条样本 |
| --- | --- | --- |
| 不用年龄 | 0.490 | 0.654 |
| 只用最近 7 天 | **0.018** | 1.702 |
| 按时间衰减加权 | 0.063 | 0.331 |
| 加入年龄，填 0 天 | 0.150 | **0.330** |
| 加入年龄，填 30 天 | 0.918 | 1.204 |

结论比“加上年龄就好”复杂。数据充足时，只用最近几天最好；数据少时，截短窗口会严重过拟合，年龄与加权才占优。无论哪种情况，都比完全不处理时间好得多，也都不能把推理时的年龄填错。

## 实验结论

- YouTube 的论文展示了一个视频的上传后时间与观看概率：不加样本年龄的模型给出近似平坦的曲线，加上之后与实际分布吻合。
- 离线指标与线上 A/B 结果并不总是一致，论文以线上实验作最终依据。
- 论文没有给出与“截短窗口”或“时间加权”的直接对照，所以不能据此断定样本年龄是最好的办法。

## 使用时要检查什么

1. **推理时确实填了 0**，并且归一化方式与训练一致。
2. **年龄不能泄漏标签**。如果正样本与负样本的时间分布不同，例如负样本只来自最近，模型会靠年龄猜标签。
3. **时间切分评测**：在训练截止之后的数据上测试，不能随机划分。
4. **填 0 与填小正数的结果应接近**。差别很大，说明边界附近的曲线不可靠。
5. 季节性和节假日不是年龄能表达的，要用日历特征。

## 注意

它只能外推到训练截止附近，对突发变化无能为力。源文档把它建议给多窗口训练，属于待验证的假设。

## 在谱系中的位置

与 [LAIN](../30-user-behavior/lain.md) 同为条件化方法；处理漂移的另一条路是 [RevIN 与 SAN](revin-san.md)。

## 自测

1. 如果所有训练样本来自同一天，这个特征还有用吗？
2. 样本年龄与视频上架时长有什么区别？
3. 每天都用最新数据重新训练，还需要样本年龄吗？

<details>
<summary>参考答案</summary>

1. 没有用。年龄是常数，模型无法从中学到任何随时间变化的规律。
2. 样本年龄是这条行为距训练截止时刻多久，上线时恒为 0。上架时长是视频发布了多久，上线时按真实值填。前者校正训练窗口造成的偏差，后者描述内容的新旧。
3. 只要训练窗口仍横跨多天，窗口内的平均就仍落后于现在，它仍可能有用。若窗口已缩短到变化可以忽略，作用就很小。应做对照实验。

</details>

## 参考资料

- 论文（RecSys 2016）：[Google Research 页面](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/)
- 论文 PDF 镜像：[gwern.net](https://www.gwern.net/doc/ai/nn/retrieval/2016-covington.pdf)
- 论文解读：[the morning paper](https://blog.acolyer.org/2016/09/19/deep-neural-networks-for-youtube-recommendations/)

---

上一篇：[延迟反馈](delayed-feedback.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[MMoE 与 PLE](multi-task-experts.md)
