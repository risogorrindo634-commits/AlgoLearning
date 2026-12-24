# 延迟反馈：标签还没到，模型怎么先学起来

> **一句话**：转化可能在几天后才发生，今天的“没转化”不一定是真的没转化。延迟反馈方法先用不完整的标签训练，再用权重纠正由此产生的偏差。

- 家族：优化与迁移
- 时间：DFM 2014；ES-DFM 2020，发表于 AAAI 2021
- 原文：[ES-DFM：Capturing Delayed Feedback in Conversion Rate Prediction via Elapsed-Time Sampling](https://arxiv.org/abs/2012.03245)

## 要解决什么问题

用户今天点了广告，可能三天后才下单。训练今天的模型时面临两难：

- **等标签完整**：要等 30 天，模型学到的是上个月的规律。
- **马上训练**：很多会转化的人被当成负例，预测概率偏低。

[▶ 动图：今天看昨天的转化率，总是偏低](../../demos/delay-wait.html)

1. 播放。真实转化率每天都是 30%，平均延迟 4 天。到第 30 天往回看，昨天的转化率只显示 3.5%。
2. 要看到九成转化，得等 9 天。直接用全部数据训练，平均低估到 26.0%。
3. 把平均延迟调到 10 天，昨天只显示 1.5%，整体低估到 20.5%，要等 23 天。

流失预测同样如此：“30 天不登录”要满 30 天才能确认。

## 推导

### 第一步：先等一小会儿

触达后等待时间 $c$，再把样本送进训练：

- 已经转化，记为正例。
- 还没转化，**先记为负例**。
- 以后真的转化了，**再送进一条正例**。

第二种情况里混进的假负例，就是要纠正的对象。

[▶ 动图：同一个人，先是负例，后来变成正例](../../demos/delay-stream.html)

1. 默认等 1 天。乙和丁先以负例进入，后来又补成正例。数据流里 4 正 4 负，正例占 50%，真实是 67%。
2. 等待改成 0 天，假负例增加到 4 条，正例只占 40%。
3. 等待改成 3 天以上，只剩丁一条假负例，但所有数据都来得更晚。

### 第二步：算出数据流里的比例

对特征为 $x$ 的用户，记真实转化率为 $p$，“会转化，但等待 $c$ 之后才转化”的概率为 $p_{dp}$。每 1 次触达，平均产生 $1+p_{dp}$ 条样本：

```math
q(y{=}1)=\frac{p}{1+p_{dp}},\qquad q(y{=}0)=\frac{1-p+p_{dp}}{1+p_{dp}}
```

正例总数没错，都补齐了。**负例多出了** $p_{dp}$。

### 第三步：用重要性加权换回真实分布

想在分布 $q$ 的样本上得到真实分布的损失，每条样本乘以“真实概率 ÷ 出现概率”：

```math
w_{+}=\frac{p}{q(1)}=1+p_{dp},\qquad
w_{-}=\frac{1-p}{q(0)}=(1+p_{dp})\,p_{rn},\qquad
p_{rn}=\frac{1-p}{1-p+p_{dp}}
```

$p_{rn}$ 是“看到一条负例时，它真的是负例”的概率。

[▶ 动图：给样本加权，把转化率拉回真实值](../../demos/delay-weight.html)

1. 播放。真实转化率 30%，其中一半晚于等待时间。直接训练得到 26.1%。
2. 负例乘以 0.82，再整体乘以 1.15，正好回到 30.0%。
3. 把“对假负例的估计误差”调到 0.5，结果变成 31.8%；调到 −0.5 则是 28.1%。**修正的质量取决于辅助模型**。

### 第四步：两个概率从哪里来

$p_{dp}$ 和 $p_{rn}$ 都不含主模型，由一个辅助网络在**标签已完整的旧数据**上学习两个二分类。训练主模型时，权重不回传梯度。

这里藏着一个假设：旧数据上的延迟规律，现在仍然成立。后面的实验会看到它不成立时的后果。

### 第五步：和其他方法的差别

| 方法 | 做法 | 弱点 |
| --- | --- | --- |
| DFM（2014） | 假设延迟服从指数分布，与转化率一起拟合 | 真实延迟未必是指数分布 |
| FNW、FNC | 立即记负例，之后补正例，再加权或校正 | 等待为 0，假负例最多 |
| FSIW | 用完整数据估计权重，不补正例 | 晚到的正例没有及时进入 |
| **ES-DFM** | 等一小段时间，补正例，再加权 | 等待时间要调 |

等待时间 $c$ 控制取舍： $c=0$ 时与 FNW 的数据流相同； $c$ 很大时，等于等标签完整。

## 图解

```mermaid
flowchart LR
    A["触达"] --> W["等待时间 c"]
    W -->|"已转化"| P["正例"]
    W -->|"未转化"| N["负例<br/>可能是假的"]
    N -.->|"之后转化"| P2["补一条正例"]
    P --> M["主模型<br/>加权训练"]
    N --> M
    P2 --> M
    O["标签已完整的旧数据"] --> H["辅助模型<br/>估计两个概率"] -->|"权重"| M
```

## 手算例子

1000 次触达， $p=0.3$， $p_{dp}=0.15$。

- 到期时：150 条正例，850 条负例，其中 150 条是假的。之后补 150 条正例。
- 数据流共 1150 条，正例 300 条，比例 $300/1150=26.1\%$。
- $p_{rn}=0.7/0.85=0.824$，权重 $w_+=1.15$， $w_-=1.15\times0.824=0.947$。
- 加权后正例 $300\times1.15=345$，负例 $850\times0.947=805$，比例 $345/1150=30\%$。

## 从零实现

```python
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1); DAYS, N, WAIT = 60, 3000, 1.                       # 60 天，每天 3000 次触达；ES-DFM 等 1 天再用

def stream(seed, drift=1.):
    """转化率随时间漂移；转化延迟因人而异，平均几天。"""
    r = np.random.default_rng(seed); X = r.normal(size=(DAYS * N, 6)); t = np.repeat(np.arange(DAYS), N) + r.random(DAYS * N); a = drift * np.sin(2 * np.pi * t / 60)
    z = -1.2 + X[:, 0] * np.cos(a) + X[:, 1] * np.sin(a) + .6 * X[:, 2] * X[:, 3] + .5 * a; p = 1 / (1 + np.exp(-z)); y = r.random(len(p)) < p; d = r.exponential(np.exp(1.2 + .6 * X[:, 4]))
    return torch.tensor(X, dtype=torch.float32), t, np.where(y, d, np.inf), y.astype(np.float32), p
net = lambda k=1: nn.Sequential(nn.Linear(6, 48), nn.ReLU(), nn.Linear(48, 48), nn.ReLU(), nn.Linear(48, k))
bce = lambda o, y, w=1.: (w * F.binary_cross_entropy_with_logits(o, y, reduction="none")).mean()

def day_batches(kind, t, d, y, day):
    """第 day 天结束时，各方法拿到哪些样本、标签是什么。"""
    if kind == "先知": i = np.where((t >= day) & (t < day + 1))[0]; return i, y[i]
    if kind == "等 30 天": i = np.where((t >= day - 30) & (t < day - 29))[0]; return i, (d[i] <= 30).astype(np.float32)
    if kind == "立即当负例": i = np.where((t >= day) & (t < day + 1))[0]; return i, (t[i] + d[i] <= day + 1).astype(np.float32)
    w = 0. if kind == "先当负例，转化后补正例" else WAIT                       # 到期时已转化记 1，否则记 0；之后真的转化了，再补一条正例
    due = np.where((t + w >= day) & (t + w < day + 1))[0]; late = np.where((d > w) & (t + d >= day) & (t + d < day + 1))[0]; return np.concatenate([due, late]), np.concatenate([(d[due] <= w), np.ones(len(late), bool)]).astype(np.float32)

def run(kind, S, seed=0):
    X, t, d, y, p = S; torch.manual_seed(seed); g = np.random.default_rng(seed); m, aux = net(), net(2); opt, oa = torch.optim.Adam(m.parameters(), 2e-3), torch.optim.Adam(aux.parameters(), 2e-3); out = []
    for day in range(DAYS):
        if day >= 30: j = np.where((t >= day) & (t < day + 1))[0]; out.append((torch.sigmoid(m(X[j])[:, 0]).detach().numpy(), j))   # 先预测当天，再用当天到手的数据训练
        if "+ 权重" in kind and day >= 30:                                  # 辅助模型只用 30 天前、标签已完整的样本
            k = np.where((t >= day - 30) & (t < day - 29))[0]; late, neg = (d[k] > WAIT) & (d[k] < 30), ~(d[k] < 30)
            for _ in range(25): b = g.integers(0, len(k), 256); o = aux(X[k[b]]); nb = torch.tensor(~(d[k[b]] <= WAIT)); L = bce(o[:, 0], torch.tensor(late[b], dtype=torch.float32)) + bce(o[:, 1], torch.tensor(neg[b], dtype=torch.float32), nb.float()); oa.zero_grad(); L.backward(); oa.step()
        i, lab = day_batches(kind, t, d, y, day)
        if len(i) < 10: continue
        for _ in range(25):
            b = g.integers(0, len(i), 256); xb, yb = X[i[b]], torch.tensor(lab[b]); o = m(xb)[:, 0]; w = 1.
            if "+ 权重" in kind and day >= 30:
                with torch.no_grad(): dp, rn = torch.sigmoid(aux(xb)).T; w = torch.where(yb == 1, 1 + dp, (1 + dp) * rn)
            L = bce(o, yb, w); opt.zero_grad(); L.backward(); opt.step()
    q, j = np.concatenate([a for a, _ in out]), np.concatenate([b for _, b in out]); s = q.argsort().argsort() + 1; yy = y[j] == 1; q = q.clip(1e-5, 1 - 1e-5)
    return (s[yy].sum() - yy.sum() * (yy.sum() + 1) / 2) / (yy.sum() * (~yy).sum()), -(p[j] * np.log(q) + (1 - p[j]) * np.log(1 - q)).mean(), q.mean(), p[j].mean()
if __name__ == "__main__":
    for drift in (0., 1.5):
        S = stream(0, drift); d = S[2][S[3] == 1]; print(f"[漂移 {drift}] 转化率 {S[3].mean():.3f}；转化者中，1 天内看得到的 {np.mean(d <= 1):.2f}，7 天内 {np.mean(d <= 7):.2f}，30 天内 {np.mean(d <= 30):.3f}")
        for k in ("先知", "等 30 天", "立即当负例", "先当负例，转化后补正例", "等 1 天，再补正例", "等 1 天，再补正例 + 权重"):
            R = np.mean([run(k, stream(s, drift), s) for s in range(3)], 0); print(f"   {k:16s} AUC {R[0]:.4f}  对数损失 {R[1]:.4f}  平均预测 {R[2]:.3f}（真实 {R[3]:.3f}）", flush=True)
```

单线程 CPU 上约 1 分钟。60 天，每天 3000 次触达，转化者中 1 天内能看到的占 28%，7 天内 84%。每天先预测当天，再用当天到手的数据训练，统计后 30 天，3 个随机种子。“先知”能立即看到真实标签，是上限。

**规律不随时间变化**（真实转化率 0.277）：

| 做法 | AUC | 对数损失 | 平均预测 |
| --- | --- | --- | --- |
| 先知 | 0.7620 | 0.4978 | 0.279 |
| 等 30 天 | 0.7486 | 0.5080 | 0.285 |
| 立即当负例，不再更正 | 0.6989 | 0.8877 | 0.043 |
| 先当负例，转化后补正例 | 0.7589 | 0.5267 | 0.201 |
| 等 1 天，再补正例 | 0.7590 | 0.5167 | 0.217 |
| **等 1 天，再补正例 + 权重** | **0.7597** | **0.5002** | **0.272** |

**规律持续漂移**（真实转化率 0.208）：

| 做法 | AUC | 对数损失 | 平均预测 |
| --- | --- | --- | --- |
| 先知 | 0.7655 | 0.4314 | 0.210 |
| 等 30 天 | **0.4948** | 0.6763 | 0.365 |
| 立即当负例，不再更正 | 0.7071 | 0.7191 | 0.032 |
| 先当负例，转化后补正例 | 0.7337 | 0.4582 | 0.169 |
| **等 1 天，再补正例** | **0.7351** | **0.4534** | **0.180** |
| 等 1 天，再补正例 + 权重 | 0.7132 | 0.4649 | 0.239 |

- **规律稳定时，加权把平均预测从 0.217 拉回到 0.272**，对数损失接近先知。AUC 几乎不变，因为假负例主要影响数值，不影响排序。
- **规律漂移时，等 30 天是灾难**，AUC 与乱猜一样。
- **规律漂移时，加权反而有害**。辅助模型只能用 30 天前的数据，它给出的权重是过时的。这是本文最重要的提醒：论文中加权有效，不代表在你的数据上也有效。
- 立即当负例又不更正，平均预测只有真实的六分之一。

## 实验结论

- 论文在 Criteo 数据上的流式评测，AUC 为：ES-DFM 0.8402，直接微调 0.8376，FNW 和 FNC 都是 0.8373，FSIW 0.8290，DFM 0.8132，先知 0.8450。
- 对数损失上差别更大：ES-DFM 0.3924，FNC 0.4382，直接微调 0.4047，先知 0.3868。**主要收益在概率数值，而不是排序**，与上面的实验一致。
- 淘宝数据上，AUC 从直接微调的 0.8842 提高到 0.8895，先知为 0.8949。
- Criteo 上最好的等待时间约 15 分钟，此时已能看到约 35% 的转化。
- 线上实验：转化率提高 0.7%，成交额提高 1.8%。

## 用在流失预测时

1. **先问能不能缩短标签**。用“7 天不登录”代替“30 天不登录”，往往比复杂的修正更有效。
2. 流失和转化方向相反：“已回来”是会晚到的事件，“流失”要等窗口走完。把“回来”当作正例，公式可以直接套用。
3. 不需要每天更新模型，只需要用上最近的数据时，[生存分析](survival-analysis.md)更自然：它直接把没走完的观察期当作删失。
4. 最近样本应占多大权重，见 [Sample Age](sample-age.md)。

## 注意

1. 上线前做一次回放：只用当时能看到的标签训练，再用完整标签评价。直接用完整标签训练的离线结果必然偏乐观。
2. 权重要设上限，并定期检查辅助模型是否过时。
3. 权重只修正给定 $x$ 时的正负比例。晚转化多的用户仍会多出现一次，特征分布略有改变。
4. 同一用户的负例和补充的正例要分在同一个数据集里，否则会泄漏。

## 在谱系中的位置

它解决“标签晚到”，[ESMM](esmm-pcgrad.md) 解决“标签只在一部分人身上有”，[生存分析](survival-analysis.md) 解决“观察中断”。三者都在处理不完整的标签，工具分别是重要性加权、整条链建模和条件概率。

## 自测

1. 为什么补进来的正例数量正确，还是需要给正例加权？
2. 等待时间越长越好吗？
3. 加权后 AUC 没有变化，说明它没用吗？

<details>
<summary>参考答案</summary>

1. 每次触达平均产生 $1+p_{dp}$ 条样本，正例在其中的比例被稀释了。乘以 $1+p_{dp}$ 才能抵消。
2. 不是。等得越久，假负例越少，但数据越旧。规律变化快时应当短一些。
3. 不一定。AUC 只看排序。如果要按概率出价或算预期损失，数值准确同样重要，应看对数损失和校准。

</details>

## 参考资料

- ES-DFM：[arXiv:2012.03245](https://arxiv.org/pdf/2012.03245)

---

上一篇：[生存分析](survival-analysis.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[Sample Age](sample-age.md)
