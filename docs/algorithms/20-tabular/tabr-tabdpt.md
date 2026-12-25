# TabR、TabDPT、LimiX：让表格模型学会查资料

> **一句话**：TabR 在预测时去训练集里翻出相似的样本，把它们的标签带进来。TabDPT 和 LimiX 走得更远：先在大量表格上预训练，遇到新表直接参考上下文作答，不再训练。

- 家族：表格
- 时间：TabR 2023；TabDPT 2024；LimiX 2025
- 原文：[TabR](https://arxiv.org/abs/2307.14338) · [TabDPT](https://arxiv.org/abs/2410.18164) · [LimiX](https://arxiv.org/abs/2509.03505)

## 要解决什么问题

普通网络把训练集压进参数里，训练完就不再看原始数据。对图片、语言，这没有问题。表格常有**很局部的规律**：某个城市、某个套餐、某个年龄段的用户有自己的水平。参数很难记住每一处细节，[树模型](../00-foundations/gbdt.md) 却能切出小块单独处理。

另一个办法是把训练集留着，预测时现查。这就是近邻法。它的缺点是距离不会学习：无关的列会把相似的人推远。

三个模型都在回答：**怎样把“查资料”做成可以学习的部分**。

## 推导：TabR

### 第一步：从普通注意力出发

把要预测的样本当查询，训练集当键和值，就是一层注意力：

```math
h\leftarrow h+\sum_{i\in\text{前}m\text{名}}\mathrm{softmax}_i\big(S(x,x_i)\big)\,V(x,x_i)
```

论文发现直接这样做收益很小，关键是下面三处修改。

### 第二步：三处修改

**1. 把标签放进值里**。相似的人是谁不重要，重要的是他们的结果：

```math
V=W_Y(y_i)+\dots
```

**2. 用同一个投影，负距离代替点积**：

```math
k=W_K\tilde x,\qquad S(x,x_i)=-\lVert k-k_i\rVert^2
```

查询和键不再分开投影。“像不像”是对称的，而且一个样本永远与自己最像。这正是[可学习的近邻](modernnca.md)。

[▶ 动图：TabR：带着问题去翻训练集](../../demos/tabr-lookup.html)

1. 播放。先投影，再找 12 位最近的人，按距离加权平均他们的结果。这时噪声列也参与距离，误差 0.29。
2. 把噪声列的权重调到 0，误差降到 0.18。**学习投影，就是学习哪些列该算进距离**。
3. 只取 1 个邻居，误差升到 0.26，单个标签带噪声；取 40 个且锐利程度为 0，等于对一大片人求平均，误差 0.39。

**3. 按差值修正邻居的答案**：

```math
V(x,x_i)=W_Y(y_i)+T(k-k_i)
```

$T$ 是一个小网络。它回答：“这位邻居与我差这么多，他的答案该加多少、减多少？”

[▶ 动图：差值修正：邻居的答案还要挪一挪](../../demos/tabr-correct.html)

1. 播放。要预测活跃 9.5 天的用户，8 个邻居平均只有 7.8 天。直接平均得 16.5，真实是 22.9。
2. 按差值修正后得到 22.9，差 0.1。
3. 把活跃天数调到 5，邻居分布在两侧，直接平均已经不错，修正的作用变小。

动图中的斜率由真实曲线给出，TabR 要自己学。

### 第三步：训练时不能看到自己

训练样本自己也在候选里，而且距离为 0。不排除它，模型只要照抄答案，训练损失就为 0，上线时完全失效。

数据里有近似重复的行时，这个问题仍然存在，论文专门提醒了这一点。

## 推导：TabDPT

### 第一步：换表也不重新训练

[TabPFN](tabpfn.md) 的做法是：在大量合成表格上预训练，新表的训练集作为上下文输入，一次前向就给出预测。TabDPT 改了两处。

**用真实表格**。收集 123 张公开表，共 3200 万行。问题是 123 张表只有 123 个任务，太少。

### 第二步：任意一列都可以当目标

每次随机挑一列当答案，其余列当输入。

[▶ 动图：任意一列都可以当考题](../../demos/dpt-columns.html)

1. 播放。盖住“流失”，参考上下文行猜；再盖住“消费”“年龄”“优惠券”。同一张表给出多种任务。
2. 120 张表、每张 5 列，可以出 600 种题。取消勾选“任意列当目标”，只剩 120 种。
3. 有的题答不准。年龄与其他列关系弱，猜 47.2，答案是 31。预训练时，模型也会学到**哪些情况下不该太有把握**。

论文里只用原来的标签列训练，约 50 轮后就开始过拟合；任意列当目标则可以一直训练下去。

### 第三步：检索上下文

上下文长度有限，论文取 2048 行。训练集更大时，为每个要预测的样本检索最相近的行放进去。**训练时也用检索来的上下文**，让模型习惯“上下文都和我很像”这种情形。

## 推导：LimiX

LimiX 与新版 [TabPFN](tabpfn.md) 一样，每个格子一个 Token。它有三处特别：

1. 每一层先做两次列之间的注意力，再做一次行之间的注意力。
2. 预训练时随机遮住 10% 到 40% 的格子，有时遮整列、整块。目标不只是标签，**任何格子都要会填**。所以同一个模型可以分类、回归，也可以补缺失值。
3. 推理时用模型自己的注意力挑选重要的列和行，再预测一次。

## 图解

```mermaid
flowchart TB
    Q["怎样利用训练集"] -->|"压进参数"| M["MLP / 树模型"]
    Q -->|"预测时现查"| K["近邻法<br/>距离固定"]
    K -->|"距离可学习"| N["ModernNCA"]
    N -->|"加差值修正和主干网络"| R["TabR<br/>每张表单独训练"]
    Q -->|"先学会参考上下文"| P["TabPFN<br/>合成表格"]
    P -->|"真实表格 + 任意列 + 检索"| D["TabDPT"]
    P -->|"遮住任意格子"| L["LimiX"]
```

## 手算例子

**TabR 的一次检索**。投影后 $k=1.0$，候选只有三位：

| 邻居 | $k_i$ | $y_i$ | $-(k-k_i)^2$ | softmax |
| --- | --- | --- | --- | --- |
| 甲 | 0.8 | 10 | −0.04 | 0.521 |
| 乙 | 0.5 | 7 | −0.25 | 0.422 |
| 丙 | −0.5 | 2 | −2.25 | 0.057 |

- 只按标签平均： $0.521\times10+0.422\times7+0.057\times2=8.28$。
- 三位邻居的 $k_i$ 都比 1.0 小。假设 $T$ 学到“ $k$ 每多 1，答案多 6”，三个答案变成 $11.2$、 $10$、 $11$，平均 $5.84+4.22+0.63=10.68$。

修正之后，三位邻居的说法也变得一致了。

## 从零实现

```python
import sys, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
torch.set_num_threads(1)
# ---------- a. TabR：预测时去训练集里翻相似的样本 ----------
def table(n, seed, world):
    """局部规律：前 2 列决定属于哪个小区，每个小区有自己的水平，另加平滑部分。整体规律：只有平滑部分。"""
    r = np.random.default_rng(seed); X = r.normal(size=(n, 10)); s = np.sin(X[:, 2]) + .5 * X[:, 3] * X[:, 4]; G = np.random.default_rng(5).normal(size=(14, 14)); c = np.clip(((X[:, :2] + 3) / 6 * 14).astype(int), 0, 13); y = s + (1.2 * G[c[:, 0], c[:, 1]] if world == "局部规律" else np.sin(2 * X[:, 0]) + .5 * X[:, 1]); return torch.tensor(X, dtype=torch.float32), torch.tensor(y + .3 * r.normal(size=n), dtype=torch.float32)
class Net(nn.Module):
    """how：无检索 / 注意力（查询与键分开，点积，只取标签）/ TabR（同一个投影，负距离，标签加差值修正）。"""
    def __init__(s, how, d=96, m=96):
        super().__init__(); s.how, s.m = how, m; s.e = nn.Sequential(nn.Linear(10, d), nn.ReLU()); s.k, s.q, s.y = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(1, d); s.v = nn.Linear(d, d); s.t = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d, bias=False)); s.p = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.ReLU(), nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))
    def forward(s, x, X, Y, me=None):
        h = s.e(x)
        if s.how != "无检索":
            C = s.e(X); K = s.k(C); dot = "点积" in s.how; q = s.q(h) if dot else s.k(h); S = q @ K.T / K.shape[1] ** .5 if dot else -((q ** 2).sum(1, keepdim=True) + (K ** 2).sum(1) - 2 * q @ K.T)
            if me is not None: S = S.scatter(1, me[:, None], -1e9)            # 训练时不能看到自己
            v, i = S.topk(s.m, 1); w = v.softmax(1)[..., None]
            val = s.v(C[i]) if "不给标签" in s.how else s.y(Y[i][..., None]) + (s.t(q[:, None] - K[i]) if "差值" in s.how else 0); h = h + (w * val).sum(1)
        return s.p(h)[:, 0]
def fit(how, X, Y, seed, steps=2500):
    torch.manual_seed(seed); m = Net(how); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-3); n = len(X); v = n // 5; best = (9e9, None); Xt, Yt = X[v:], Y[v:]
    for i in range(steps):
        b = torch.randint(0, n - v, (128,)); l = F.mse_loss(m(Xt[b], Xt, Yt, b), Yt[b]); opt.zero_grad(); l.backward(); opt.step()
        if i % 100 == 99:
            with torch.no_grad(): e = F.mse_loss(m(X[:v], Xt, Yt), Y[:v]).item()
            if e < best[0]: best = (e, copy.deepcopy(m.state_dict()))
    m.load_state_dict(best[1]); return m, Xt, Yt
def rmse(p, y): return float(((p - y) ** 2).mean() ** .5)
def part_a():
    for world in ("局部规律", "整体规律"):
        X, Y = table(4000, 0, world); Z, yz = table(4000, 9, world); nz = yz.numpy(); print(f"[{world}] 噪声下限 0.300；提升树 {rmse(HistGradientBoostingRegressor(max_iter=400, learning_rate=.06, early_stopping=True, random_state=0).fit(X, Y).predict(Z), nz):.3f}；近邻平均 {rmse(KNeighborsRegressor(10, weights='distance').fit(X, Y).predict(Z), nz):.3f}", flush=True); keep = {}
        for how in ("无检索", "点积，不给标签", "点积，给标签", "负距离，给标签", "负距离，给标签和差值（TabR）"):
            R = []
            for s in range(3):
                m, Xt, Yt = fit(how, X, Y, s)
                with torch.no_grad(): R.append(rmse(m(Z, Xt, Yt).numpy(), nz))
            keep[how] = m; print(f"   {how:18s} 误差 {np.mean(R):.3f} ± {np.std(R):.3f}", flush=True)
        X2, Y2 = table(16000, 7, world); m = keep["负距离，给标签和差值（TabR）"]
        with torch.no_grad(): print(f"   不重新训练，只把候选换成 1.6 万条新样本：{rmse(m(Z, X2, Y2).numpy(), nz):.3f}；候选只剩 300 条：{rmse(m(Z, Xt[:300], Yt[:300]).numpy(), nz):.3f}", flush=True)
# ---------- b. TabDPT 的两个主张：用真实表格自监督，推理时检索上下文 ----------
def real(seed, n=1500, d=8):
    """假装是一张“真实表格”：少数隐藏因素加几条非线性规则，列与列相关。"""
    r = np.random.default_rng(seed); z = r.normal(size=(n, 4)); X = np.tanh(z @ r.normal(size=(4, d))) + .3 * r.normal(size=(n, d)); a, b, c = r.permutation(4)[:3]; f = [np.sin(2 * z[:, a]) + z[:, b], np.abs(z[:, a]) + .5 * z[:, b] * z[:, c], (z[:, a] > 0) * 2. + z[:, b], z[:, a] * z[:, b]][r.integers(4)]
    A = np.c_[X, f + .2 * r.normal(size=n)]; return torch.tensor((A - A.mean(0)) / A.std(0), dtype=torch.float32)
class ICL(nn.Module):
    """一行一个 Token；查询行只能看上下文行，不能互看。"""
    def __init__(s, D=8, d=96): super().__init__(); s.x, s.y = nn.Linear(D, d), nn.Linear(1, d); s.a = nn.ModuleList([nn.MultiheadAttention(d, 4, batch_first=True) for _ in range(4)]); s.n = nn.ModuleList([nn.LayerNorm(d) for _ in range(8)]); s.f = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) for _ in range(4)]); s.o = nn.Linear(d, 1)
    def forward(s, C, yc, Q):
        h = torch.cat([s.x(C) + s.y(yc[..., None]), s.x(Q)], 1); n = C.shape[1]
        for i in range(4): u = s.n[2 * i](h); h = h + s.a[i](u, u[:, :n], u[:, :n], need_weights=False)[0]; h = h + s.f[i](s.n[2 * i + 1](h))
        return s.o(h[:, n:])[..., 0]
def split(T, t, g, D=8): o = [j for j in range(T.shape[1]) if j != t]; g.shuffle(o); return T[:, o[:D]], T[:, t]
def near(X, q, k): return torch.cdist(q, X).topk(k, 1, largest=False).indices
def pretrain(Ts, ssl, retr, steps=2500, B=12, n=64):
    torch.manual_seed(0); g = np.random.default_rng(0); m = ICL(); opt = torch.optim.AdamW(m.parameters(), 1e-3)
    for i in range(steps):
        for q in opt.param_groups: q["lr"] = 1e-3 * min(1, i / 100, 1.02 - i / steps)
        C, yc, Q, yq = [], [], [], []
        for _ in range(B):
            T = Ts[g.integers(len(Ts))]; X, y = split(T, int(g.integers(9)) if ssl else 8, g); j = near(X, X[g.integers(len(X))][None], 2 * n)[0] if retr and g.random() < .5 else torch.as_tensor(g.choice(len(X), 2 * n, replace=False)); j = j[torch.as_tensor(g.permutation(2 * n))]; mu, sd = y[j[:n]].mean(), y[j[:n]].std() + .1; y = (y - mu) / sd; C.append(X[j[:n]]); yc.append(y[j[:n]]); Q.append(X[j[n:]]); yq.append(y[j[n:]])
        l = F.mse_loss(m(torch.stack(C), torch.stack(yc), torch.stack(Q)), torch.stack(yq).clamp(-5, 5)); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
    return m
@torch.no_grad()
def test(m, Ts, how, k):
    e = []
    for T in Ts:
        X, y, Q, q = T[:1000, :8], T[:1000, 8], T[1000:1200, :8], T[1000:1200, 8]
        if how == "检索": j = near(X, Q, k); C, yc = X[j], y[j]; mu, sd = yc.mean(1, keepdim=True), yc.std(1, keepdim=True) + .1; p = m(C, (yc - mu) / sd, Q[:, None])[:, 0] * sd[:, 0] + mu[:, 0]
        else: mu, sd = y[:k].mean(), y[:k].std() + .1; p = m(X[None, :k], (y[None, :k] - mu) / sd, Q[None])[0] * sd + mu
        e.append(1 - ((p - q) ** 2).mean().item() / q.var().item())
    return np.mean(e)
def part_b():
    E = [real(10000 + s) for s in range(40)]; h = np.mean([1 - ((HistGradientBoostingRegressor(max_iter=150, learning_rate=.06, random_state=0).fit(T[:1000, :8], T[:1000, 8]).predict(T[1000:1200, :8]) - T[1000:1200, 8].numpy()) ** 2).mean() / T[1000:1200, 8].var().item() for T in E]); print(f"40 张没见过的表，提升树每张单独训练 1000 行：R² {h:.3f}", flush=True)
    for nt in (8, 100):
        Ts = [real(s) for s in range(nt)]
        for nm, ssl, retr in (("只用原标签列", False, True), ("任意列当目标", True, True), ("任意列当目标，训练时不检索", True, False)):
            m = pretrain(Ts, ssl, retr); print(f"预训练 {nt:3d} 张表，{nm:13s} R²：随机 64 行 {test(m, E, '随机', 64):.3f}  检索 64 行 {test(m, E, '检索', 64):.3f}  检索 256 行 {test(m, E, '检索', 256):.3f}  全部 1000 行 {test(m, E, '随机', 1000):.3f}", flush=True)
if __name__ == "__main__": [f() for k, f in (("a", part_a), ("b", part_b)) if k in (sys.argv[1:] or "ab")]
```

### TabR

4000 条样本，10 列，其中一部分无关。两种规律：**局部规律**里，前两列把用户划进 196 个小格，每格有自己的水平；**整体规律**里，只有平滑的函数。噪声下限 0.300。单线程 CPU 约 40 分钟，3 个随机种子。

| 做法 | 局部规律：误差 | 整体规律：误差 |
| --- | --- | --- |
| 提升树 | **0.671** | 0.405 |
| 近邻平均，距离不学习 | 1.247 | 0.725 |
| 无检索的网络 | 1.217 ± 0.008 | 0.442 ± 0.006 |
| 点积检索，不给标签 | 1.202 ± 0.006 | 0.408 ± 0.003 |
| 点积检索，给标签 | 1.208 ± 0.026 | **0.387** ± 0.008 |
| 负距离检索，给标签 | 0.916 ± 0.014 | 0.392 ± 0.001 |
| 负距离，给标签和差值（TabR） | 0.902 ± 0.007 | 0.388 ± 0.005 |

训练好的 TabR 不再训练，只更换检索库：

| 检索库 | 局部规律 | 整体规律 |
| --- | --- | --- |
| 原来的 3200 条 | 0.902 | 0.388 |
| 换成 1.6 万条新样本 | **0.808** | **0.370** |
| 只剩 300 条 | 1.166 | 0.509 |

- **规律很局部时，检索才有决定性的作用**。无检索的网络 1.217，几乎学不到各个小格的水平；换成可学习的负距离检索，降到 0.9 左右。
- **关键的一步是把点积换成负距离**。查询和键分开投影时，给不给标签都没有用，模型没能学会“找同一个小格里的人”。
- **差值修正在这里只有很小的收益**，0.916 到 0.902，与种子间的波动同一量级。
- **提升树在局部规律上仍然领先很多**，0.671 对 0.902。切小格子正是树的强项。
- **不用重新训练，只加检索库就能变好**，这是把数据留在外面的好处。反过来，检索库太小，效果会明显变差。

### TabDPT

预训练用模拟的“真实表格”：每张有少数隐藏因素，列与列相关。之后在 40 张没见过的表上测试，不再训练。单线程 CPU 约 40 分钟，与其他任务同时运行，一个种子。

对照：提升树在每张新表上单独训练 1000 行， $R^2$ 是 0.486。下表各列是预测时给多少行上下文。

| 预训练 | 随机 64 行 | 检索 64 行 | 检索 256 行 | 全部 1000 行 |
| --- | --- | --- | --- | --- |
| 8 张表，只用标签列 | **0.440** | 0.551 | 0.553 | 0.548 |
| 8 张表，任意列当目标 | 0.376 | 0.544 | 0.535 | 0.494 |
| 8 张表，任意列当目标，训练时不检索 | 0.414 | 0.534 | 0.520 | 0.519 |
| 100 张表，只用标签列 | 0.417 | **0.553** | **0.558** | **0.549** |
| 100 张表，任意列当目标 | 0.369 | 0.546 | 0.532 | 0.484 |
| 100 张表，任意列当目标，训练时不检索 | 0.424 | 0.529 | 0.510 | 0.521 |

- **检索非常有效**。同样只看 64 行，从随机挑选换成检索，0.44 升到 0.55，已经达到给全部 1000 行的水平。
- **不训练也能胜过单独训练的提升树**，0.55 对 0.486。每张表只有 1000 行，而且测试表与预训练表来自同一种生成方式，这对预训练有利。
- **“任意列当目标”在这里没有带来好处，反而略差**，与论文相反。原因出在模拟数据上：标签列只有 4 种规律，8 张表已经足够学会；把模型的容量分去预测其他列，只会分心。真实表格的标签千差万别，任务数才会成为瓶颈。这个实验**不能支持也不能否定**论文的主张。

## 实验结论

- **TabR 的三处修改缺一不可**：论文在房价数据上的误差，普通 MLP 0.499，普通注意力检索 0.484，三处修改全部加上 0.403。在完整版里去掉任意一处，结果就接近 MLP。
- **与树模型比**：论文的测试数据上，集成后的平均名次 TabR 1.3，XGBoost 2.5，CatBoost 2.5，LightGBM 2.4。在另一组中等规模数据上，对 XGBoost 26 胜 14 平 3 负。它在个别数据上明显输给树。
- **代价**：训练慢得多。天气数据原本要 18 小时；训练中途冻结检索到的邻居，降到 3 小时，误差从 1.315 升到 1.325。
- **TabDPT**：在 CC18 分类上 AUC 0.933，TabPFN v2 是 0.932，XGBoost 0.926。回归的 R² 是 0.742 对 0.740。**与 TabPFN v2 基本持平**，说明真实数据也能走通，不是必须用合成数据。
- **TabDPT 的速度**：算上调参时间，比各种基线快 10 倍以上；只算预测，树模型反而快约 10 倍。
- **LimiX**：在作者自建的分类测试集上 AUC 0.871，TabICL 0.847，AutoGluon 0.846，TabPFN v2 0.843；在公开的 CC18 上差距缩小，0.939 对 0.932。前一个测试集由作者自己挑选，看的时候要留意。

## 用在流失预测时

1. **检索会放大时间泄漏**。候选里如果有同一位用户更晚的记录，模型会直接抄到未来的结果。候选只能取预测日之前、结果已经揭晓的样本。
2. 检索库可以每天更新而不重新训练，适合规律变化较快的业务。要验证旧投影在新数据上是否仍然有效。
3. 样本只有几千条、来不及调参时，TabDPT、TabPFN 一类先跑一个强基线。样本上百万时，树模型仍然最省事。
4. TabDPT 的作者说明，模型假设样本独立同分布，没有考虑时间漂移。流失数据恰好有漂移，必须按时间切分来验证。
5. 检索到的邻居可以当作解释：“和你最像的 5 位用户，4 位流失了。”

## 注意

1. TabR 每次预测要与全部候选比较。线上要预先算好键，并使用近似最近邻索引。
2. 检索库里存的是真实用户记录，涉及隐私和删除权。用户要求删除后，库里也要删。
3. 上下文学习的模型，标签类别数、列数都有上限，用之前先查。

TabR 论文附录的后五分之一、LimiX 的训练算力细节，本文没有核对。

## 在谱系中的位置

[ModernNCA](modernnca.md) 只保留“可学习的近邻”，更简单更快；TabR 在它之前，并多了差值修正和主干网络。[TabPFN](tabpfn.md) 与 [TabICL](tabicl.md) 用合成数据预训练，TabDPT 证明真实数据也可以。多张表时，见 [关系型深度学习](relational-dl.md)。

## 自测

1. TabR 训练时如果忘记排除自己，训练损失和线上效果会怎样？
2. 为什么说“任意列当目标”与语言模型的“遮住一个词”是同一种思路？
3. 近邻法已经能查资料，TabR 比它多了什么？

<details>
<summary>参考答案</summary>

1. 训练损失很快接近 0，因为自己的标签就在候选里，权重最大。线上没有自己的标签，效果很差。
2. 都不需要额外标注，从数据本身制造大量预测任务，逼模型学会各部分之间的关系。
3. 投影是学出来的，无关的列不进入距离；邻居的答案按差值修正；检索结果只是加到主干网络上，没有用时可以忽略。

</details>

## 参考资料

- TabR：[arXiv:2307.14338](https://arxiv.org/pdf/2307.14338)
- TabDPT：[arXiv:2410.18164](https://arxiv.org/pdf/2410.18164)
- LimiX：[arXiv:2509.03505](https://arxiv.org/pdf/2509.03505)

---

上一篇：[TabICL](tabicl.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[关系型深度学习](relational-dl.md)
