# Group DRO 与 Tent：平均分很高，某些人却很差

> **一句话**：Group DRO 在训练时盯住表现最差的那一组用户。Tent 在上线后没有标签的情况下，用新数据自己的统计量重新对齐，再让预测更确定。

- 家族：迁移与优化
- 时间：Group DRO 2019；Tent 2020
- 原文：[Group DRO](https://arxiv.org/abs/1911.08731) · [Tent](https://arxiv.org/abs/2006.10726)

## 要解决什么问题

一个流失模型整体准确率 97%。细看之后发现：从自然渠道来、后来流失的用户，只有 60% 判断正确。

原因是训练数据里有**捷径**。活动渠道来的用户大多流失，自然渠道来的大多留存，模型于是用渠道代替了真正的原因。符合这种搭配的人占 95%，平均分很好看；不符合的那 5% 被牺牲。

另一种情况发生在上线之后：某一列换了单位，或新版本改了埋点，输入的分布整体偏移。这时没有新标签，模型却已经不准。

- **Group DRO**：训练时已知分组，想让最差的一组也好。
- **Tent**：上线后只有没有标签的新数据，想让模型自己适应。

## 推导：Group DRO

### 第一步：改变目标

普通训练最小化平均损失，人多的组说了算。Group DRO 最小化**最差一组**的损失：

```math
\min_\theta\ \max_{g}\ \mathbb E_{(x,y)\in g}\big[\ell(\theta;x,y)\big]
```

组可以由“标签 × 可疑属性”组成，例如流失与否 × 来源渠道，共 4 组。

### 第二步：把 max 变成可以训练的权重

每步只取损失最大的组，训练会来回跳。改成给每组一个权重 $q_g$，损失越大，权重上升越快：

```math
q_g\leftarrow\frac{q_g\,e^{\eta\,\ell_g}}{\sum_{g'}q_{g'}e^{\eta\,\ell_{g'}}},\qquad \theta\leftarrow\theta-\text{lr}\cdot\sum_gq_g\nabla\ell_g
```

论文证明，在凸问题上它会收敛到上面那个最差组目标的最优解。

[▶ 动图：哪一组学得最差，就多看哪一组](../../demos/dro-weights.html)

1. 播放。纵轴是渠道，横轴是真正的原因。Group DRO 的分界线接近竖直，也就是不看渠道，最差的一组准确率 75%。
2. 换成“普通训练”。分界线变斜，平均准确率 94%，最差的一组只有 19%。
3. 换成“各组等权”，最差一组 77%，与 Group DRO 相当。
4. 普通训练，把少数组占比调到 0.5，最差一组自动回到 76%。**问题出在比例失衡，不在模型**。

### 第三步：为什么在大网络上常常失效

大网络可以把训练集全部记住，每组的训练损失都接近 0。这时最差组的损失也是 0，**没有东西可以再加权**。少数组只是被背下来，测试时仍然很差。

论文的主要发现是：Group DRO 必须配合**强正则或早停**，不让模型背下训练集，加权才有作用。

### 第四步：小组的误差更不可信

样本越少的组，训练损失与真实损失的差距越大，大致按 $1/\sqrt{n_g}$ 变化。所以在加权时给小组多加一点：

```math
\ell_g\ \rightarrow\ \ell_g+\frac{C}{\sqrt{n_g}}
```

## 推导：Tent

### 第一步：没有标签时，用什么当目标

预测的熵：

```math
H(\hat y)=-\sum_cp_c\log p_c
```

论文观察到，熵低的预测往往更准，数据偏移越大，熵越高。于是把降低熵当作训练目标，不需要标签。

### 第二步：只动归一化层

全部参数一起降熵，模型很容易走向“所有人都预测成同一类”，熵同样为 0。Tent 只调整归一化层：

```math
\hat x=\frac{x-\mu}{\sigma},\qquad x'=\gamma\hat x+\beta
```

- $\mu,\sigma$ 改用**当前这一批新数据**的均值和方差。
- $\gamma,\beta$ 用降熵的梯度来更新，占全部参数不到 1%。

每一批先给出预测，再更新一步，数据只经过一次。

[▶ 动图：上线后数据变了：重新对齐，再降低犹豫](../../demos/tent-shift.html)

1. 播放。数据平移并缩小，旧分界把几乎所有人都判为流失。换统计量之后，分界回到两群人之间；Tent 再让曲线变陡，错误率停在 2%。
2. **大部分改善来自换统计量**，降熵只做微调。
3. 把这一批里流失用户的占比调到 0.9，错误率变成 17%。均值被多数人拉走，分界被推进人群里。

[▶ 动图：只看一小批人，对齐得准吗](../../demos/tent-batch.html)

1. 播放。数据完全没有变化，只是改用每批自己的统计量。每批 16 人，错误率 6%，用训练时的统计量是 4%。
2. 每批 4 人，错误率 21%，另一种是 2%。
3. 每批 64 人、扎堆程度 0.9，错误率 42%。同一类用户集中到来时，对齐会把他们从中间切开。

## 图解

```mermaid
flowchart TB
    subgraph A["训练时，知道分组：Group DRO"]
      D["每组各取一批"] --> L["各组损失"] --> Q["损失大的组<br/>权重按指数上升"] --> U["按权重更新模型"]
      U --> D
      R["强正则或早停"] -.->|"缺了它就失效"| U
    end
    subgraph B["上线后，没有标签：Tent"]
      N["一批新数据"] --> S["换用这一批的均值、方差"] --> P["给出预测"] --> E["计算熵"] --> G["只更新归一化层的缩放和平移"]
      G -->|"下一批"| N
    end
    A -->|"上线"| B
```

## 手算例子

**Group DRO 的一步**。两组， $q=(0.5,0.5)$，损失 $0.2$ 和 $1.2$， $\eta=1$。

- 乘上指数： $0.5\times1.221=0.611$， $0.5\times3.320=1.660$。
- 归一： $q=(0.269,0.731)$。差的一组权重从 0.5 升到 0.73。

**熵**。流失概率 0.6 时，熵是 $-0.6\ln0.6-0.4\ln0.4=0.673$；0.95 时是 0.199。降熵会把 0.6 往 1 推，不管它本来对不对。

## 从零实现

```python
import sys, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
# ---------- a. Group DRO：盯住表现最差的那一组 ----------
def churn(n, seed, minor=.05, bal=False):
    """y 流失；a 是否来自活动渠道。训练集里 95% 的流失用户来自活动渠道，模型容易把渠道当原因。前 4 列是真原因（较弱），5–6 列是渠道（很强），其余 100 列是噪声。"""
    r = np.random.default_rng(seed); y = r.integers(0, 2, n); a = np.where(r.random(n) < (.5 if bal else minor), 1 - y, y); X = r.normal(size=(n, 106)); X[:, :4] += .75 * (2 * y[:, None] - 1); X[:, 4:6] = .5 * X[:, 4:6] + 1.5 * (2 * a[:, None] - 1); return torch.tensor(X, dtype=torch.float32), torch.tensor(y), torch.tensor(2 * y + a)
def mlp(): return nn.Sequential(nn.Linear(106, 64), nn.ReLU(), nn.Linear(64, 2))
def groups(m, D):
    with torch.no_grad(): ok = (m(D[0]).argmax(1) == D[1]).float(); return np.array([ok[D[2] == k].mean().item() for k in range(4)])
def train(D, V, how, wd, seed, steps=3000, early=False, eta=.05, C=0.):
    torch.manual_seed(seed); m = mlp(); opt = torch.optim.SGD(m.parameters(), .05, momentum=.9, weight_decay=wd); n = torch.bincount(D[2], minlength=4).float(); q = torch.ones(4) / 4; best = (-1, None); idx = [torch.where(D[2] == k)[0] for k in range(4)]
    for i in range(steps):
        if how == "普通训练": b = torch.randint(0, len(D[1]), (128,)); l = F.cross_entropy(m(D[0][b]), D[1][b])
        elif how == "删到各组一样多": b = torch.cat([ix[:int(n.min())][torch.randint(0, int(n.min()), (32,))] for ix in idx]); l = F.cross_entropy(m(D[0][b]), D[1][b])
        else:
            b = torch.cat([ix[torch.randint(0, len(ix), (32,))] for ix in idx]); g = F.cross_entropy(m(D[0][b]), D[1][b], reduction="none").view(4, 32).mean(1)
            if how == "Group DRO": adj = g.detach() + C / n.sqrt(); q = q * (eta * adj).exp(); q = q / q.sum(); l = (q * g).sum()                 # 损失大的组，权重成倍上升
            else: l = g.mean()                                                    # 各组等权
        opt.zero_grad(); l.backward(); opt.step()
        if early and i % 25 == 24 and (w := groups(m, V).min()) > best[0]: best = (w, copy.deepcopy(m.state_dict()))
    if early: m.load_state_dict(best[1])
    return m, q
def part_a():
    share = np.array([.475, .025, .025, .475])
    for nm, how, wd, early, C in (("普通训练", "普通训练", 0, 0, 0), ("普通训练，早停", "普通训练", 0, 1, 0), ("各组等权", "各组等权", 0, 0, 0), ("Group DRO", "Group DRO", 0, 0, 0), ("普通训练 + 强正则", "普通训练", .1, 0, 0), ("各组等权 + 强正则", "各组等权", .1, 0, 0), ("Group DRO + 强正则", "Group DRO", .1, 0, 0), ("Group DRO + 强正则 + 小组修正", "Group DRO", .1, 0, 2.), ("各组等权，早停", "各组等权", 0, 1, 0), ("Group DRO，早停", "Group DRO", 0, 1, 0), ("删到各组一样多 + 强正则", "删到各组一样多", .1, 0, 0)):
        R, T, Q = [], [], []
        for s in range(5): D, V, E = churn(2000, s), churn(2000, 100 + s, bal=True), churn(20000, 200 + s, bal=True); m, q = train(D, V, how, wd, s, early=bool(early), C=C); R.append(groups(m, E)); T.append(groups(m, D)); Q.append(q.numpy())
        R, T = np.array(R), np.array(T); print(f"{nm:20s} 平均准确率 {(R @ share).mean():.3f}  最差组 {R.min(1).mean():.3f} ± {R.min(1).std():.3f}  训练集最差组 {T.min(1).mean():.3f}" + (f"  最终组权重 {np.round(np.mean(Q, 0), 2)}" if "DRO" in how else ""), flush=True)
# ---------- b. Tent：上线后没有标签，靠降低预测熵来适应 ----------
G = torch.Generator().manual_seed(1); MU = torch.randn(8, 30, generator=G) * .55; MIX = torch.randn(30, 30, generator=G) * .5 + torch.eye(30)
def seg(n, seed, shift="无", lab=None, far=1.):
    g = torch.Generator().manual_seed(seed); y = torch.randint(0, 8, (n,), generator=g) if lab is None else lab; x = torch.tanh((far * MU[y] + torch.randn(n, 30, generator=g)) @ MIX.T * .5); h = torch.Generator().manual_seed(7); a, b = torch.exp(.7 * torch.randn(30, generator=h)), .7 * torch.randn(30, generator=h)
    if shift in ("口径变化", "口径变化 + 噪声"): x = x * a + b                      # 每列各自换了单位和零点
    if "噪声" in shift: x = x + .5 * torch.randn(n, 30, generator=g)
    if shift == "规律改变": x = x[:, torch.randperm(30, generator=h)[:30]] * .5 + x * .5
    return x, y
def bn_net(): return nn.Sequential(nn.Linear(30, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Linear(128, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Linear(128, 8))
def online(m0, X, Y, B, how, lr=1e-2):
    """数据一批一批到来：先预测，再更新。只动归一化层的缩放和平移。"""
    m = copy.deepcopy(m0); m.train(how != "不适应"); [p.requires_grad_(how == "全部参数") for p in m.parameters()]; P = [p for l in m if isinstance(l, nn.BatchNorm1d) for p in (l.weight, l.bias)]; [p.requires_grad_(True) for p in P]
    for l in m:
        if isinstance(l, nn.BatchNorm1d) and how != "不适应": l.track_running_stats = False; l.running_mean = l.running_var = None                     # 均值和方差改用当前这一批
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr); bad = []
    for a in range(0, len(X) - B + 1, B):
        z = m(X[a:a + B]); bad.append((z.argmax(1) != Y[a:a + B]).float().mean().item())
        if how in ("Tent", "全部参数"): p = z.softmax(1); l = -(p * z.log_softmax(1)).sum(1).mean(); opt.zero_grad(); l.backward(); opt.step()
    return np.mean(bad), np.mean(bad[-len(bad) // 4:])
def source(far=1.):
    X, Y = seg(20000, 0, far=far); torch.manual_seed(0); m = bn_net(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for i in range(3000): b = torch.randint(0, 20000, (128,)); l = F.cross_entropy(m(X[b]), Y[b]); opt.zero_grad(); l.backward(); opt.step()
    return m.eval()
def part_b():
    m = source(); print(f"训练 {sum(p.numel() for p in m.parameters())} 个参数；归一化层只有 512 个")
    for sh in ("无", "口径变化", "口径变化 + 噪声", "规律改变"): X, Y = seg(10000, 5, sh); print(f"[{sh}] 错误率：" + "  ".join(f"{h} {online(m, X, Y, 200, h, 1e-3)[0]:.3f}" for h in ("不适应", "只换统计量", "Tent", "全部参数")), flush=True)
    print("[批大小，口径变化 + 噪声]"); X, Y = seg(10000, 5, "口径变化 + 噪声")
    for B in (200, 50, 16, 8, 4): print(f"  每批 {B:3d}：只换统计量 {online(m, X, Y, B, '只换统计量')[0]:.3f}  Tent {online(m, X, Y, B, 'Tent', 1e-3 * (B / 200) ** .5)[0]:.3f}", flush=True)
    print("[数据按类别排队到来，每批 200]"); lab = torch.sort(torch.randint(0, 8, (10000,), generator=torch.Generator().manual_seed(3))).values
    for sh in ("无", "口径变化 + 噪声"): X, Y = seg(10000, 5, sh, lab); print(f"  {sh}：" + "  ".join(f"{h} {online(m, X, Y, 200, h, 1e-3)[0]:.3f}" for h in ("不适应", "只换统计量", "Tent")), flush=True)
    print("[学习率，口径变化 + 噪声，数据重复 3 遍后最后四分之一的错误率]"); X, Y = seg(10000, 5, "口径变化 + 噪声")
    for lr in (1e-4, 1e-3, 1e-2, 1e-1): print(f"  {lr:g}：{online(m, X.repeat(3, 1), Y.repeat(3), 200, 'Tent', lr)[1]:.3f}", flush=True)
def part_c():
    print("[类别分得越开，降熵越有用；口径变化 + 噪声，学习率 0.005]")
    for far in (1., 1.8, 2.5): m = source(far); X, Y = seg(20000, 5, "口径变化 + 噪声", far=far); X0, Y0 = seg(20000, 5, far=far); print(f"  间距 {far}：没有偏移时 {online(m, X0, Y0, 200, '不适应')[0]:.3f}  " + "  ".join(f"{h} {online(m, X, Y, 200, h, 5e-3)[0]:.3f}" for h in ("不适应", "只换统计量", "Tent")), flush=True)
if __name__ == "__main__": [f() for k, f in (("a", part_a), ("b", part_b), ("c", part_c)) if k in (sys.argv[1:] or "abc")]
```

### Group DRO

训练集 2000 人，95% 符合“活动渠道 = 流失”的搭配。真正的原因有 4 列，较弱；渠道 2 列，很强；另有 100 列噪声。测试时分组统计，平均准确率按训练集的比例计算。5 个随机种子，约 2 分钟。

| 做法 | 平均准确率 | 最差组 | 训练集最差组 |
| --- | --- | --- | --- |
| 普通训练 | 0.970 | 0.620 ± 0.028 | 1.000 |
| 普通训练，早停 | **0.971** | 0.626 ± 0.026 | 0.943 |
| 各组等权 | 0.967 | 0.683 ± 0.026 | 1.000 |
| Group DRO | 0.967 | 0.679 ± 0.026 | 1.000 |
| 普通训练 + 强正则 | **0.971** | 0.458 ± 0.034 | 0.548 |
| 各组等权 + 强正则 | 0.940 | 0.856 ± 0.020 | 0.948 |
| Group DRO + 强正则 | 0.947 | 0.834 ± 0.025 | 0.957 |
| Group DRO + 强正则 + 小组修正 | 0.884 | **0.876** ± 0.017 | 0.886 |
| 各组等权，早停 | 0.943 | 0.859 ± 0.011 | 0.948 |
| Group DRO，早停 | 0.944 | 0.855 ± 0.012 | 0.951 |
| 删到各组一样多 + 强正则 | 0.904 | 0.870 ± 0.018 | 0.898 |

- **不加正则时，Group DRO 只有 0.679**，与各组等权的 0.683 相同。训练集上最差组已经是 1.000，网络把 50 个少数用户背了下来，与论文的结论一致。
- **加上强正则才有大的提升**。普通训练加强正则反而更差，因为正则让它更依赖最省力的捷径。
- **Group DRO 没有胜过简单的各组等权**。加强正则时是 0.834 对 0.856，早停时是 0.855 对 0.859，都在误差范围附近。
- **加上小组修正之后最差组最高**，0.876，代价是平均准确率从 0.947 降到 0.884。
- **最朴素的办法几乎一样好**：把每组删到同样多，只用约 200 条数据，最差组 0.870。

### Tent

30 列输入，8 个类别，在旧数据上训练 2.2 万个参数的网络。归一化层只有 512 个参数。约 3 分钟，一个种子。错误率，越低越好：

| 上线后的变化 | 不适应 | 只换统计量 | Tent | 更新全部参数 |
| --- | --- | --- | --- | --- |
| 没有变化 | 0.190 | 0.194 | 0.193 | **0.189** |
| 每列的单位和零点改变 | 0.586 | 0.332 | **0.329** | 0.352 |
| 单位改变，再加噪声 | 0.614 | 0.425 | 0.424 | **0.423** |
| 规律改变（部分列互换） | 0.521 | 0.482 | 0.481 | **0.439** |

- **换统计量拿走了几乎全部收益**，0.586 到 0.332；降熵只再降 0.003。
- 更新全部参数在“规律改变”时反而最好，与论文的经验不同。这个网络很小，偏移也比较规则，不宜推广。

降熵的作用取决于**类别本来分得多开**。把各类中心的间距拉大，仍是“单位改变，再加噪声”，学习率 0.005：

| 类别间距 | 没有偏移时 | 不适应 | 只换统计量 | Tent |
| --- | --- | --- | --- | --- |
| 1.0 | 0.194 | 0.614 | 0.421 | **0.413** |
| 1.8 | 0.017 | 0.352 | 0.140 | **0.119** |
| 2.5 | 0.002 | 0.375 | 0.048 | **0.035** |

类别分得开时，低熵的预测多半是对的，降熵让错误再少 15% 到 27%。类别本来就重叠时，只少 2%。流失预测属于后一种：很多用户的结果本身就不确定，**逼模型更确定没有依据**。

每批人数的影响（单位改变加噪声）：

| 每批人数 | 200 | 50 | 16 | 8 | 4 |
| --- | --- | --- | --- | --- | --- |
| 只换统计量 | 0.425 | 0.433 | 0.451 | 0.486 | 0.546 |
| Tent | 0.424 | 0.429 | 0.449 | 0.484 | 0.547 |

**数据按类别排队到来时，它会严重失败**。没有任何偏移的数据，不适应的错误率是 0.200，换统计量和 Tent 都升到 0.855。

学习率也很敏感。数据重复 3 遍后，学习率 0.001 的错误率是 0.416，0.01 是 0.454，0.1 是 0.671，熵降下去了，预测却错了。

## 实验结论

- **Group DRO 需要正则**：在 Waterbirds 图像上，不加正则时最差组 76.9%，加强 L2 后 84.6%，早停 86.0%。同样加强 L2 的普通训练，最差组只有 21.3%。
- **CelebA**：不加正则时两种训练的最差组都约 41%，加强 L2 的 Group DRO 升到 86.7%，早停 88.3%。
- **小组修正**：Waterbirds 从 84.6% 升到 90.5%，CelebA 从 86.7% 升到 87.8%。
- **与加权相比**：三个数据上最差组是 91.4 对 88.0、88.9 对 83.3、77.7 对 64.8，论文里 Group DRO 更好；本文的小实验没有重现这个差距。
- **Tent**：图像损坏测试 CIFAR-10-C 上，错误率从 40.8% 降到 14.3%，其中只换统计量就降到 17.3%。ImageNet-C 从 59.5% 到 49.9%，再到 44.0%。
- **Tent 失败的情况**：从手写数字换到门牌数字，错误率 79.8%，没有帮助；自然采集的数据变化上没有提升。论文中更新全部参数从未胜过不适应的模型。

## 用在流失预测时

1. **第一步是分组看指标**：渠道、地区、新老用户、套餐，与流失标签交叉。只看总体 AUC 发现不了这类问题。
2. 发现差距后，先试“各组等权”或“删到一样多”，再加正则。它们简单，效果常常不输 Group DRO。
3. 选模型要看验证集上**最差组**的指标。验证集里最小的组也要有几百人，否则指标本身就是噪声。
4. 上线后某列换了口径，首选是修数据管道，其次是按天重新计算这一列的均值和方差。这对应 Tent 中收益最大的那一步。
5. 流失用户占比本身会随季节变化。这时按批对齐会把真实的变化抹掉，**不能使用**。
6. 预测完的几十天后就有真实标签，应当定期用标签重新训练，不必长期依赖无标签适应。

## 注意

1. Group DRO 需要知道分组。没有想到的捷径，它帮不上忙。
2. 提高最差组，通常会降低一些平均指标。是否值得，由业务决定。
3. Tent 要求网络里有归一化层，树模型用不了。
4. 上线后持续自我更新的模型要保留原始版本，错误率异常时能立刻退回。

## 在谱系中的位置

[RevIN](revin-san.md) 用每条序列自己的均值和方差来对齐，与 Tent 换统计量是同一个想法，但它在训练时就这样做，更稳定。[时间漂移](../20-tabular/temporal-shift.md) 讨论的是训练与上线之间的变化。多个目标之间的权重怎样调整，见 [ESMM 与 PCGrad](esmm-pcgrad.md)；Group DRO 调整的是不同人群之间的权重。

## 自测

1. 训练集上每一组都已 100% 正确，Group DRO 还能做什么？
2. 为什么强正则会让普通训练的最差组更差？
3. 一批里全是流失用户，Tent 会怎样？

<details>
<summary>参考答案</summary>

1. 什么也做不了。各组损失都接近 0，没有可以加权的差别。要先用正则或早停阻止模型背下训练集。
2. 权重受限时，模型优先使用一条就能解释 95% 数据的捷径，真正的原因要用更多权重，反而被压掉。
3. 换统计量会把这批人的均值当作中心，把一半人推到“留存”一侧；降熵再让这些错误的判断更确定。

</details>

## 参考资料

- Group DRO：[arXiv:1911.08731](https://arxiv.org/pdf/1911.08731)
- Tent：[arXiv:2006.10726](https://arxiv.org/pdf/2006.10726)

---

上一篇：[ESMM 与 PCGrad](esmm-pcgrad.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[Muon](muon.md)
