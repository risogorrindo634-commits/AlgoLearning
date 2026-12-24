# 生存分析：从 Cox 到神经网络，预测什么时候流失

> **一句话**：很多用户到观察结束时还没流失，这不等于不会流失。生存分析把“还没看到”当作一条有用的信息，预测每个时间点仍然留存的概率。

- 家族：优化与迁移
- 时间：DeepSurv 2016，发表于 2018；Nnet-survival 2018；表格基础模型做生存分析 2026
- 原文：[DeepSurv](https://arxiv.org/abs/1606.00931) · [Nnet-survival](https://arxiv.org/abs/1805.00917) · [Tabular Foundation Models for Survival Analysis](https://arxiv.org/abs/2601.22259)

## 要解决什么问题

普通流失模型回答“未来 30 天会不会走”。但还有两类信息被浪费了：

- 第 3 天走和第 29 天走，标签相同。
- 刚注册 10 天的用户，30 天窗口还没走完，往往被直接丢掉。

第二种情况叫**删失**：只知道他至少留了 10 天，之后未知。

[▶ 动图：没看到流失，不等于没有流失](../../demos/surv-cens.html)

1. 播放。每周只有“还在观察”的人参与计算。用 6000 人估计 24 周留存率，真实是 38%。
2. 把删失当作没流失，得到 57%，偏高。直接丢掉删失，得到 25%，偏低。逐周相乘是 38%。
3. 把“失去观察的快慢”调到 0.1，前两种变成 72% 和 11%，逐周相乘仍是 38%。
4. 调到 0，三种方法都正确。**删失越多，处理方法越重要**。

## 推导

### 第一步：两个基本量

- **生存函数** $S(t)$：到时间 $t$ 仍未流失的概率。
- **风险** $h(t)$：已经留到 $t$ 的人，下一刻流失的速率。

两者可以互相换算：

```math
S(t)=\exp\Big(-\int_0^t h(u)\,du\Big)
```

离散时间下更直观：每段有一个条件流失概率 $h_k$，那么 $S_k=\prod_{j\le k}(1-h_j)$。

### 第二步：删失怎样进入似然

- 在 $t$ 时流失的人，贡献 $h(t)S(t)$。
- 在 $t$ 时失去观察的人，贡献 $S(t)$，也就是“至少留到了 $t$”。

前提是**失去观察与是否将要流失无关**。如果系统正是在用户快流失时停止记录，下面所有方法都会有偏差。

### 第三步：Cox 模型，只比较谁先走

假设每个人的风险曲线形状相同，只差一个倍数：

```math
h(t\mid x)=h_0(t)\,e^{r(x)}
```

当第 $i$ 个人流失时，问：在所有还在的人里，走的恰好是他的概率？ $h_0(t)$ 在分子分母中约掉：

```math
\mathcal L=-\sum_{i:\,\text{流失}}\Big[r(x_i)-\ln\sum_{j:\,t_j\ge t_i}e^{r(x_j)}\Big]
```

这叫**偏似然**，形式与对比学习的损失一样：正例是走的人，负例是还在的人。

[▶ 动图：偏似然：在还在的人里，走的为什么是他](../../demos/surv-risk.html)

1. 播放。甲在第 2 周流失，6 人都在，他的概率是 0.39。最后三项合计 −2.14。
2. 把放大倍数调到 0，等于不区分用户，合计 −4.28。调到 −1，分数反了，合计 −8.98。
3. 调整“全体加上同一个数”，结果不变。**偏似然只学到相对风险**，绝对概率要另外估计 $h_0(t)$。

**DeepSurv** 只改一处：把线性的 $r(x)=w^\top x$ 换成神经网络。

### 第四步：Nnet-survival，直接预测每段的概率

Cox 的假设是：甲的风险若是乙的两倍，那就始终是两倍，两人的留存曲线不会交叉。现实中，新用户开头流失快，后来稳定；合约用户则相反。

Nnet-survival 把时间切成若干段，网络为每段输出一个 $h_k(x)$。损失就是逐段的二分类：

```math
\mathcal L_i=-\sum_{k<k_i}\ln(1-h_k(x_i))-\mathbb 1_{\text{流失}}\ln h_{k_i}(x_i)
```

走过的段记“没流失”，最后一段记“流失”，删失之后的段不计。每位用户的损失只依赖自己，所以可以随意分批；Cox 的分母涉及所有还在的人，小批量只能近似。

[▶ 动图：每周一个小概率，连乘出整条曲线](../../demos/surv-hazard.html)

1. 上图是每段的条件概率，下图是连乘的结果。甲类一开始危险，乙类越往后越危险，两条留存曲线交叉。
2. 用固定倍数去近似，最好的倍数是 1.07，几乎看不出两类人的差别，留存率最多差 0.14。
3. 把“两类走势的差别”逐渐调小，固定倍数的近似越来越好。

### 第五步：变成普通分类，交给表格基础模型

2026 年的工作更直接：对每个时间点 $t$ 建一个二分类“到 $t$ 时流失了吗”，用 [TabPFN](../20-tabular/tabpfn.md) 这类模型来做。

到 $t$ 之前就失去观察的人没有标签，只能去掉。但去掉之后，剩下的人偏向早流失的。补救办法是给留下的人加权，权重是“到此刻仍未被删失”的概率的倒数：

```math
w_i(t)=\frac{1}{\hat G(\min(t_i,t))}
```

$\hat G$ 用同样的逐段相乘来估计，只是把“删失”当作事件。

## 图解

```mermaid
flowchart TB
    D["观察时间 + 是否流失"] --> Q{"怎样建模"}
    Q --> C["只比较先后<br/>Cox → DeepSurv"]
    Q --> H["逐段条件概率<br/>Nnet-survival"]
    Q --> B["逐个时间点分类<br/>按删失概率加权"]
    Q --> P["直接输出事件时间的分布<br/>DeepHit"]
    C --> S["留存曲线 S(t)"]
    H --> S
    B --> S
    P --> S
```

## 手算例子

五位用户：第 2 周流失、第 3 周失去观察、第 5 周流失、第 6 周失去观察、第 8 周流失。求第 6 周的留存率。

- 第 2 周：5 人里走 1 人， $S=4/5=0.8$。
- 第 3 周：失去观察， $S$ 不变，但还在的人数减到 3。
- 第 5 周：3 人里走 1 人， $S=0.8\times2/3=0.533$。

当作没流失会得到 $3/5=0.6$，丢掉第二位用户会得到 $2/4=0.5$。

Nnet-survival 的损失：某人三段的概率是 0.1、0.2、0.3。第三段流失，似然 $0.9\times0.8\times0.3=0.216$；第二段结束后失去观察，似然 $0.9\times0.8=0.72$。

## 从零实现

```python
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
torch.set_num_threads(1); H, K = 24., 12; GRID = np.arange(1, K + 1) * H / K   # 观察 24 周，切成 12 段

def hazard(X, t, world):                                                    # 每周流失风险
    r = .9 * X[:, 0] + .6 * X[:, 1] * (X[:, 2] > 0) - .5 * np.abs(X[:, 3])
    if world == "比例风险": return .05 * np.exp(r)
    return np.where(X[:, 0] > 0, .16 * np.exp(-t / 5), .012 * np.exp(t / 9)) * np.exp(.6 * X[:, 1] * (X[:, 2] > 0))   # 曲线交叉：一群人先危险，另一群人后危险
def data(n, seed, world):
    r = np.random.default_rng(seed); X = r.normal(size=(n, 6)); dt = .25; T = np.full(n, np.inf); S, c = np.ones((n, K)), np.zeros(n); e = r.exponential(size=n)
    for i in range(int(H / dt)): h = hazard(X, (i + .5) * dt, world) * dt; hit = np.isinf(T) & (c + h >= e); T[hit] = i * dt + r.random(hit.sum()) * dt; c += h; k = (i + 1) * dt / (H / K); S[:, int(np.ceil(k)) - 1] = np.exp(-c)
    C = np.minimum(r.uniform(2, 40, n), H); return X.astype(np.float32), np.minimum(T, C), T <= C, S                # 观察时间、是否流失、真实生存曲线
def mlp(k): return nn.Sequential(nn.Linear(6, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, k))
def train(m, loss, n, seed, steps=1500):
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2); g = np.random.default_rng(seed); v = n // 5; best = (1e9, None)
    for i in range(steps):
        L = loss(m, torch.as_tensor(g.integers(v, n, 256))); opt.zero_grad(); L.backward(); opt.step()
        if i % 50 == 49:
            with torch.no_grad(): L = loss(m, torch.arange(v)).item()
            if L < best[0]: best = (L, {a: b.clone() for a, b in m.state_dict().items()})
    m.load_state_dict(best[1])

def cox(X, t, e, deep, seed):
    """偏似然：只比较“此刻还在的人里，谁先走”。基线风险事后用 Breslow 公式补上。"""
    torch.manual_seed(seed); m = mlp(1) if deep else nn.Linear(6, 1); Xt, tt, et = torch.tensor(X), torch.tensor(t), torch.tensor(e, dtype=torch.float32)
    def loss(m, b): o = torch.argsort(tt[b], descending=True); b = b[o]; r = m(Xt[b])[:, 0]; return -((r - torch.logcumsumexp(r, 0)) * et[b]).sum() / et[b].sum()
    train(m, loss, len(X), seed); r = np.exp(m(Xt)[:, 0].detach().numpy()); o = np.argsort(-t); risk = np.cumsum(r[o]); inc = np.where(e[o], 1 / risk, 0); H0 = np.array([inc[t[o] <= g].sum() for g in GRID])
    return lambda Z: np.exp(-H0[None] * np.exp(m(torch.tensor(Z)).detach().numpy()))
def nnet(X, t, e, seed):
    """每段一个条件流失概率。活过的段记 ln(1-h)，流失的那段记 ln h，删失后的段不计。"""
    torch.manual_seed(seed); m = mlp(K); k = np.minimum((t / (H / K)).astype(int), K - 1); s = (np.arange(K)[None] < k[:, None]) | ((np.arange(K)[None] == k[:, None]) & (~e & (t >= H))[:, None]); f = (np.arange(K)[None] == k[:, None]) & e[:, None]
    mid = (np.arange(K)[None] == k[:, None]) & (~e)[:, None] & ((t / (H / K)) % 1 > .5)[:, None]; s = torch.tensor(s | mid, dtype=torch.float32); f = torch.tensor(f, dtype=torch.float32); Xt = torch.tensor(X)   # 删失时已过半段，算活过这一段
    train(m, lambda m, b: (F.binary_cross_entropy_with_logits(m(Xt[b]), f[b], reduction="none") * (s[b] + f[b])).sum(1).mean(), len(X), seed); return lambda Z: np.cumprod(1 - torch.sigmoid(m(torch.tensor(Z))).detach().numpy(), 1)
def km_cens(t, e):                                                          # “还没被删失”的概率 G(t)
    o = np.argsort(t); at = np.arange(len(t), 0, -1); G = np.cumprod(np.where(~e[o], 1 - 1 / at, 1)); return lambda q: np.maximum(np.r_[1, G][np.searchsorted(t[o], q, "left")], .05)
def classify(X, t, e, mode, seed):
    """每个时间点一个二分类“到 g 时是否已流失”。mode 决定怎样处理还没到 g 就失去观察的人。"""
    G = km_cens(t, e); P = []
    for g in GRID:
        gone, stay = e & (t <= g), t >= min(g, H - 1e-9) if g < H else ~e & (t >= H); known = gone | stay
        if mode == "删失当作没流失": i, w = np.arange(len(t)), None
        elif mode == "直接丢掉删失": i, w = np.where(known)[0], None
        else: i = np.where(known)[0]; w = 1 / G(np.minimum(t, g))[i]
        P.append(HistGradientBoostingClassifier(max_iter=60, learning_rate=.08, max_leaf_nodes=8, min_samples_leaf=40, random_state=seed).fit(X[i], gone[i], sample_weight=w))
    def curve(Z): s = np.stack([1 - m.predict_proba(Z)[:, 1] for m in P], 1); return (np.minimum.accumulate(s, 1) + np.maximum.accumulate(s[:, ::-1], 1)[:, ::-1]) / 2   # 各时间点分开训练，取两种单调修正的平均
    return curve
def cindex(risk, t, e, m=4000):
    r, t, e = risk[:m], t[:m], e[:m]; ok = (t[:, None] < t[None]) & e[:, None]; return ((r[:, None] > r[None]) * ok + .5 * (r[:, None] == r[None]) * ok).sum() / ok.sum()
if __name__ == "__main__":
    for world in sys.argv[1:] or ("比例风险", "曲线交叉"):
        X, t, e, S = data(4000, 0, world); Z, tz, ez, SZ = data(8000, 99, world); print(f"[{world}] 观察到流失 {e.mean():.2f}，中途失去观察 {(~e & (t < H)).mean():.2f}；用真实曲线排序的 C 指数 {cindex(-SZ.sum(1), tz, ez):.3f}")
        for nm, f in (("Cox 线性", lambda s: cox(X, t, e, False, s)), ("DeepSurv", lambda s: cox(X, t, e, True, s)), ("Nnet-survival", lambda s: nnet(X, t, e, s)), *((f"分类：{k}", lambda s, k=k: classify(X, t, e, k, s)) for k in ("删失当作没流失", "直接丢掉删失", "按删失概率加权"))):
            R = []
            for s in range(3): P = f(s)(Z); R.append([cindex(-P.sum(1), tz, ez), np.abs(P - SZ).mean(), P[:, -1].mean()])
            R = np.mean(R, 0); print(f"   {nm:14s} C 指数 {R[0]:.3f}  与真实生存曲线的平均差 {R[1]:.3f}  预测 24 周留存 {R[2]:.3f}（真实 {SZ[:, -1].mean():.3f}）", flush=True)
```

单线程 CPU 上约 1 分钟。4000 人训练，8000 人测试，观察 24 周，约三分之一的人中途失去观察，3 个随机种子。C 指数衡量排序：随机取两人，先走的那个是否风险更高。数据是模拟的，所以还能与真实曲线直接比较。最后三行用提升树做逐时间点分类，代替论文中的表格基础模型。

**比例风险成立**（C 指数上限 0.742，真实 24 周留存 0.438）：

| 方法 | C 指数 | 与真实曲线的平均差 | 预测 24 周留存 |
| --- | --- | --- | --- |
| Cox 线性 | 0.719 | 0.073 | 0.435 |
| DeepSurv | 0.733 | **0.047** | 0.436 |
| Nnet-survival | **0.735** | 0.051 | 0.432 |
| 分类：删失当作没流失 | 0.732 | 0.066 | 0.530 |
| 分类：直接丢掉删失 | 0.731 | 0.075 | 0.326 |
| 分类：按删失概率加权 | 0.731 | 0.056 | 0.420 |

**两类用户的曲线交叉**（上限 0.658，真实留存 0.351）：

| 方法 | C 指数 | 与真实曲线的平均差 | 预测 24 周留存 |
| --- | --- | --- | --- |
| Cox 线性 | 0.609 | 0.116 | 0.330 |
| DeepSurv | 0.618 | 0.109 | 0.331 |
| Nnet-survival | 0.637 | 0.072 | 0.327 |
| 分类：删失当作没流失 | **0.652** | 0.071 | 0.467 |
| 分类：直接丢掉删失 | 0.651 | 0.083 | 0.205 |
| 分类：按删失概率加权 | 0.648 | **0.055** | 0.312 |

- **C 指数看不出删失处理错了**。三种分类做法的 C 指数几乎相同，预测留存却是 0.530、0.326 和 0.420，真实是 0.438。
- **比例风险成立时 DeepSurv 最准，曲线交叉时它的误差翻倍**。换成更大的网络也没用，问题在假设。
- **加权的分类做法在两种情况下都稳健**，但仍略微低估留存，因为后期权重大、样本少。
- 各时间点分开训练，曲线可能不单调，要做一次修正。代码取两个方向修正的平均，只取一个方向会产生系统偏差。

## 实验结论

- **DeepSurv 不总是胜出**。论文的真实数据上，C 指数为 Cox / DeepSurv / 随机生存森林：WHAS 0.818 / 0.863 / **0.894**，SUPPORT 0.583 / **0.618** / 0.613，METABRIC 0.631 / **0.643** / 0.624。模拟的非线性数据上差距大：0.507 / 0.649 / 0.646。
- **Nnet-survival 与 Cox 类方法排序能力相当**。SUPPORT（9105 位病人）上 C 指数 0.732，Cox-nnet 0.735，DeepSurv 0.730，普通 Cox 0.734。它的概率误差最低，但差距很小。论文建议切 15 到 40 段。
- **表格基础模型略有优势**。54 个静态数据集上，C 指数 0.699 对 CoxPH 的 0.695，积分布里尔分数 0.152 对 0.158。平均名次最好的是专用的 MITRA-CF（5.5），TabPFN 的做法是 6.0，CoxPH 是 6.7。
- 同一篇论文里，随时间更新特征的数据集只有 6 个，专门的联合模型仍然领先：C 指数 0.712 对 0.674。

## 用在流失预测时

1. 新用户的观察期没走完，不要丢掉，当作删失。
2. 时间起点要一致：从注册算起，还是从今天算起，是两个不同的问题。每天给老用户打分，应从今天算起，见 [DeepHit](deephit.md) 一文中的滚动写法。
3. 需要“第几周最危险”，用逐段概率；只需要排名，DeepSurv 或普通分类就够。
4. 用户主动注销和长期不登录是两种不同的结局，属于竞争风险，用 [DeepHit](deephit.md)。

## 注意

1. 除了 C 指数，一定要看留存率的数值是否准确。
2. 小批量训练 Cox 损失时，批量至少几百，并保证每批都有流失的人。
3. 删失率在末尾很高时，权重会很大，要设上限；代码里把 $\hat G$ 的下限设为 0.05。
4. 特征不能用到流失之后的信息，例如“总活跃天数”。

## 在谱系中的位置

[DeepHit](deephit.md) 直接输出事件时间的完整分布，并支持多种结局。[事件点过程](../10-time-series/point-process.md) 处理反复发生的事件，而流失只发生一次。[HEPA](../40-self-supervised/hepa.md) 先自监督学习表示，再预测事件何时发生。标签晚到的在线训练见 [延迟反馈](delayed-feedback.md)。

## 自测

1. 为什么“删失当作没流失”会高估留存？
2. DeepSurv 用了神经网络，为什么仍然画不出交叉的曲线？
3. 两个模型 C 指数相同，怎样选？

<details>
<summary>参考答案</summary>

1. 失去观察的人里，有一部分之后会流失，却全部被算作留存。
2. 网络只让倍数随特征任意变化，但倍数不随时间变化，所有人共用同一条基线形状。
3. 比较留存率的数值误差或布里尔分数，再看校准曲线。如果业务只用排名，选更简单的那个。

</details>

## 参考资料

- DeepSurv：[arXiv:1606.00931](https://arxiv.org/pdf/1606.00931)
- Nnet-survival：[arXiv:1805.00917](https://arxiv.org/pdf/1805.00917)
- 表格基础模型做生存分析：[arXiv:2601.22259](https://arxiv.org/pdf/2601.22259)

---

上一篇：[DeepHit](deephit.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[延迟反馈](delayed-feedback.md)
