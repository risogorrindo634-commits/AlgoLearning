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

### 4. 边界处到底差多少

用一条直线拟合均匀分布在 $[0,T]$ 上的 $n$ 个点，噪声方差为 $\sigma^2$。在相对位置 $u\in[0,1]$ 处，拟合值的方差是

```math
\operatorname{Var}(\hat y(u))=\frac{\sigma^2}{n}\Big(1+12\,(u-\tfrac12)^2\Big)
```

正中间是 $\sigma^2/n$，两端是它的 4 倍。换成 $p$ 次多项式，端点的方差是 $(p+1)^2\sigma^2/n$，而平均只有 $(p+1)\sigma^2/n$。**模型越灵活，边界越吃亏**，而我们恰好只在边界上使用它。

[▶ 动图：年龄为 0 的地方，恰好最难学准](../../demos/opt-edge.html)

1. 默认设置下，填 0 的平均误差是 0.056，中间年龄只有 0.022，差 2.5 倍。右端的细线明显散开。
2. 填 −6，等于把曲线再外推 6 天，误差升到 0.120。论文说可以填“略小于 0”的数，只能是很小的数。
3. 曝光数加到 300，两处误差都变小，倍数仍是 2.7。**数据再多，边界的相对劣势也不会消失。**
4. 段数加到 20，填 −6 的误差变成 0.369。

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

## 关键参数实验

任务与上一节相同：6 个视频先后走红，预测上线那天用户会点哪一个。这里比较年龄怎样编码、训练窗口多长、推理时填几天。

```python
import torch, torch.nn as nn, torch.nn.functional as F
DAYS, K = 60, 6; g0 = torch.Generator().manual_seed(3); up = torch.tensor([2., 12., 25., 38., 50., 57.]); taste = torch.randn(K, 4, generator=g0)
def logit(x, day): a = day[:, None] - up; return x @ taste.T*.7 + 3*torch.exp(-a.clamp_min(0)/24 - (-a).clamp_min(0)/12)        # 每个视频在 up 天前后走红，再冷却
def data(n, lo, hi, seed): g = torch.Generator().manual_seed(seed); x = torch.randn(n, 4, generator=g); day = lo + (hi - lo)*torch.rand(n, generator=g); return x, day, torch.multinomial(logit(x, day).softmax(1), 1, generator=g)[:, 0]
def enc(a, how):                                              # 年龄怎样进模型：a 以天为单位
    u = a/DAYS
    if how == "linear": return 4*u[:, None] - 2
    if how == "log": return torch.log1p(a.clamp_min(0))[:, None] - 2.5
    if how == "power": return torch.stack([2*u - 1, 4*u**2 - 1.5, 3*u.clamp_min(0).sqrt() - 2], 1)
    return F.one_hot((u*10).long().clamp(0, 9), 10).float()*2                                # 分成 10 桶
def run(seed, n=20000, how="linear", window=60, fill=(0., 7., 30., -7.), hist=False, steps=500):
    x, day, y = data(n, 0, DAYS, 10*seed); I = (day > DAYS - window).nonzero()[:, 0]; age = DAYS - day; none = how == "none"; how = "linear" if none else how; age = age*0 if none else age; torch.manual_seed(seed); f = nn.Sequential(nn.Linear(4 + enc(age[:2], how).shape[1], 64), nn.SiLU(), nn.Linear(64, K)); o = torch.optim.Adam(f.parameters(), 3e-3)
    for _ in range(steps): i = I[torch.randint(0, len(I), (256,))]; l = F.cross_entropy(f(torch.cat([x[i], enc(age[i], how)], 1)), y[i]); o.zero_grad(); l.backward(); o.step()
    xt, dt, yt = data(20000, DAYS, DAYS + 1, 10*seed + 1); base = F.cross_entropy(logit(xt, dt), yt)
    with torch.no_grad(): return [(F.cross_entropy(f(torch.cat([xt, enc(torch.full((len(xt),), v), how)], 1)), yt) - base).item() for v in fill]
for name, o in {"不用年龄": dict(how="none", fill=(0.,)), "线性": {}, "对数": dict(how="log"), "10 个桶": dict(how="bucket"), "只用最近 7 天": dict(how="none", window=7, fill=(0.,)), "1000 条，10 个桶": dict(n=1000, how="bucket"), "1000 条，只用 7 天": dict(n=1000, how="none", window=7, fill=(0.,))}.items(): print(name, "填 0 / 7 / 30 / -7 天：", [round(v, 3) for v in run(0, **o)])
```

3 个随机种子平均，数字是与理论最优的交叉熵差距，越小越好：

| 20000 条样本 | 填 0 天 | 填 7 天 | 填 30 天 | 填 −7 天 |
| --- | --- | --- | --- | --- |
| 不用年龄 | 0.454 | | | |
| 线性年龄 | 0.107 | **0.072** | 0.914 | 0.412 |
| 对数年龄 | 0.473 | 0.180 | 0.627 | 0.473 |
| 年龄加平方与开方 | 0.217 | 0.105 | 0.863 | 0.296 |
| **年龄分 10 个桶** | **0.010** | 0.184 | 0.981 | 0.010 |
| 只用最近 7 天，不用年龄 | 0.021 | | | |
| 只用最近 20 天，不用年龄 | 0.100 | | | |
| 只用最近 20 天，线性年龄 | 0.072 | 0.059 | 1.298 | 0.389 |

| 1000 条样本 | 填 0 天 |
| --- | --- |
| 不用年龄 | 0.539 |
| 线性年龄 | 0.241 |
| 对数年龄 | 0.836 |
| **年龄分 10 个桶** | **0.150** |
| 只用最近 7 天 | 0.936 |

怎么读：

- **编码方式比用不用年龄更重要**。分桶后的误差是 0.010，对数编码却和没用一样差。对数在年龄 0 附近变化最快，那里又没有更新的数据来约束，曲线容易翘起来。
- **分桶为什么好**：最近 6 天共用一个桶，等于“只用最近几天”的平均，而用户偏好仍然从全部 60 天学习。它兼有截短窗口与年龄特征的长处，在 1000 条样本时也最好。代价是桶内的变化看不到，桶宽要与内容的变化速度相称。
- **填 7 天有时比填 0 更准**，线性、对数和多项式都是如此。原因就是上面的边界效应。上线前应当用最近一天的数据，比较填 0 和填几天的差别。
- 加平方与开方在这里变差了。YouTube 在排序模型中给连续特征加这类变换有帮助，但那是普通特征，不需要在边界上取值。

## 实验结论

- YouTube 的论文展示了一个视频的上传后时间与观看概率：不加样本年龄的模型给出近似平坦的曲线，加上之后与实际分布吻合。
- 离线指标与线上 A/B 结果并不总是一致，论文以线上实验作最终依据。
- 论文没有给出与“截短窗口”或“时间加权”的直接对照，所以不能据此断定样本年龄是最好的办法。

### 论文里与时间有关的其他设计

- **预测下一次观看，而不是随机抽一次来预测**。随机抽取会用到之后的行为，离线指标好看，线上更差。
- **每位用户取固定条数的训练样本**，避免少数重度用户主导损失。
- 网络从 0 层加深到 4 层，并逐步加入搜索词、样本年龄和其他特征，离线精度持续上升。论文只画了曲线，没有单独给出样本年龄带来多少提升。
- 排序模型给点击样本按观看时长加权，隐藏层从无到 1024→512→256，加权的错误率从 41.6% 降到 34.6%。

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
