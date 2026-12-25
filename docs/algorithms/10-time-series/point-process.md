# 事件点过程：从 Hawkes 到 Transformer Hawkes

> **一句话**：不把时间切成格子，直接学“此刻每天平均会来几次”这条强度曲线，于是能同时回答下一次何时来、来的是什么。

- 家族：时间序列
- 时间：Hawkes 过程 1971；神经 Hawkes 2017；Transformer Hawkes 2020
- 原文：[Neural Hawkes](https://arxiv.org/abs/1612.09328) · [Transformer Hawkes](https://arxiv.org/abs/2002.09291) · [2026 年的重新评估](https://arxiv.org/abs/2611.06348)

## 要解决什么问题

用户的行为是一串带时间戳的事件：第 1.5 天浏览，第 2.2 天又浏览，第 6.8 天购买。常见的处理是按周汇总成计数，但这会丢掉两样东西：

- **间隔**。一天内来三次，与一周内均匀来三次，含义不同。
- **沉默**。十天没有任何事件，本身就是信息，而事件序列里根本没有“没发生”这一行。

[SASRec](../30-user-behavior/sasrec.md) 回答“下一个是什么”，但不回答“什么时候”。点过程同时回答两者，并且能把沉默计入损失。

## 推导

### 第一步：强度

在已知历史 $\mathcal H_t$ 的条件下，极短时间 $dt$ 内发生第 $k$ 类事件的概率是 $\lambda_k(t)\,dt$。 $\lambda_k(t)$ 就是**强度**，单位是“次/天”。它不是概率，可以大于 1。

强度是常数时，就是泊松过程，过去对未来没有影响。

### 第二步：Hawkes 过程，过去激发未来

```math
\lambda_k(t)=\mu_k+\sum_{t_i<t}\alpha_{k_i,k}\,e^{-\delta_{k_i,k}(t-t_i)}
```

每个旧事件给强度加上 $\alpha$，再按 $\delta$ 指数消退。一次事件平均直接引出 $\alpha/\delta$ 次后续，称为**分支比**。单一类型时它必须小于 1，否则事件会越滚越多。

[▶ 动图：每来一个事件，强度就跳一下](../../demos/pp-intensity.html)

1. 播放。第 11 天前后四次事件挨得很近，强度逐次叠高；之后没有新事件，强度退回基础值。
2. 把“一次事件的影响”调到 1.2，分支比变成 1.2，过程不再稳定。
3. 调到 −0.8，表示来过之后反而安静。直接相加会得到负的强度，只能硬截断。这正是经典形式的短板。

### 第三步：似然，两项互相制衡

在 $[0,T]$ 内观察到事件 $(t_i,k_i)$，对数似然是：

```math
\log L=\underbrace{\sum_i\log\lambda_{k_i}(t_i)}_{\text{发生的地方，强度要高}}-\underbrace{\int_0^T\sum_k\lambda_k(t)\,dt}_{\text{没发生的时间，强度要低}}
```

第二项从何而来？把时间切成长度为 $\Delta$ 的小格，每格不发生的概率是 $1-\lambda\Delta\approx e^{-\lambda\Delta}$，全部相乘就是 $e^{-\int\lambda}$。**沉默就这样进入了损失**。

[▶ 动图：发生的地方要高，没发生的地方要低](../../demos/pp-likelihood.html)

1. 播放，影响从 0 增加到 2。事件处的强度不断上升，曲线下的面积也同步增加。
2. 对数似然先升后降，在 0.5 附近最高。面积可以理解为“模型认为该来几次”，实际是 9 次。
3. 把消退速度调到 0.3，最佳影响变成约 0.1：消退越慢，每次事件贡献的面积越大，影响就必须更小。

### 第四步：神经 Hawkes，强度由会衰减的记忆决定

经典形式有三个限制：影响只能为正、只能相加、只能立刻出现并指数消退。神经 Hawkes 用 LSTM 的隐状态取代求和：

```math
\lambda_k(t)=f_k\big(w_k^\top h(t)\big),\qquad f_k(x)=s_k\log\big(1+e^{x/s_k}\big)
```

$f_k$ 是带尺度的 softplus，保证强度为正，又允许影响为负。关键是记忆在两次事件之间**也在变化**：

```math
c(t)=\bar c_{i}+(c_{i}-\bar c_{i})\,e^{-\delta_{i}(t-t_i)}
```

每来一个事件，LSTM 给出三样东西：新的起点 $c_i$、长期目标 $\bar c_i$、衰减速度 $\delta_i$。于是“买完先安静三天再慢慢恢复”可以表达出来。

### 第五步：Transformer Hawkes，用注意力编码历史

LSTM 要逐个事件递推。Transformer Hawkes 改用带因果掩码的自注意力，把时间戳做成正弦编码加进向量，两次事件之间用一条直线外推：

```math
\lambda_k(t)=f_k\Big(\alpha_k\frac{t-t_j}{t_j}+w_k^\top h(t_j)+b_k\Big)
```

可以并行训练，但两次事件之间的形状只剩“softplus 套一条直线”，只能单调变化，而且 $\alpha_k$ 对所有历史都一样。

### 第六步：积分算不出来怎么办

神经网络的强度没有解析积分。在每个间隔内随机取几个点，用平均值乘以长度，就是**无偏**的蒙特卡洛估计。评估时要多取一些点。

### 第七步：从强度生成未来

**稀疏化采样**：先取一个上界 $\lambda^*\ge\lambda(t)$，按它撒候选点，再以 $\lambda(t)/\lambda^*$ 的概率留下。

[▶ 动图：先多撒点，再按强度筛掉一部分](../../demos/pp-thinning.html)

1. 播放。留下的点会抬高之后的强度，引来更多的点。
2. 默认上界是当前强度的 1.5 倍，43 个候选留下 23 个。
3. 上界放宽到 4 倍，102 个候选只留下 23 个。更浪费，但结果的分布不变。

模拟很多条未来，取平均就能回答“30 天内会来几次”“30 天都不来的概率”，后者就是流失概率。

## 图解

```mermaid
flowchart LR
    E["事件：时间 + 类型"] --> H["编码历史<br/>求和 / LSTM / 注意力"]
    H --> L["强度曲线<br/>每类一条，始终为正"]
    L --> A["事件处的 log 强度"]
    L --> B["曲线下的面积<br/>蒙特卡洛估计"]
    A --> LL["对数似然"]
    B --> LL
    L --> S["稀疏化采样"] --> F["模拟未来<br/>何时来、来什么、会不会不来"]
```

## 手算例子

一类事件， $\mu=0.2,\alpha=0.6,\delta=1$，在 $t=1,2$ 各发生一次，观察到 $T=4$。

- $\lambda(1)=0.2$， $\lambda(2)=0.2+0.6e^{-1}=0.421$。对数之和 $-1.609-0.866=-2.475$。
- 面积： $0.2\times4+0.6(1-e^{-3})+0.6(1-e^{-2})=0.8+0.570+0.519=1.889$。
- 对数似然 $-4.364$。
- 与常数强度比较：最优常数是 $2/4=0.5$，得 $2\ln0.5-2=-3.386$，反而更高。只有两个事件，不足以支持“互相激发”，这组参数也不是最优的。

## 从零实现

造两个强度已知的世界，因此可以算出**理论上最好**的对数似然，看每个模型离它多远：

- **互相激发**：真的是 Hawkes 过程。
- **买完就安静**：购买之后强度降到接近 0，几天后才恢复；一天内浏览满两次才会想买，一次没有用。这两条都违反“只能激发、只能相加”。

```python
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1); T, K = 20., 2                                    # 每人观察 20 天，两类事件：0 浏览，1 购买

# ---------- 两个世界：真实强度已知 ----------
MU, AL, DE = np.array([.3, .1]), np.array([[.9, .3], [.2, .5]]), 1.5       # AL[i, k]：一次 i 类事件给 k 类强度加多少
def world(name, t, ts, ks):
    ts, ks = np.array(ts), np.array(ks, int); dt = t - ts
    if name == "互相激发": return MU + (AL[ks] * np.exp(-DE * dt)[:, None]).sum(0) if len(ts) else MU.copy()
    buy = dt[ks == 1]; calm = 1 - .95 * np.exp(-(buy.min() / 3) ** 2) if len(buy) else 1.   # 买完之后安静几天，再慢慢恢复
    hot = ((ks == 0) & (dt < 1)).sum() >= 2                                # 一天内浏览满两次才想买，一次没有用
    return np.array([1.2 * calm, .02 + 1. * hot * calm])
def simulate(name, r):                                                      # 稀疏化采样：先按上界撒点，再按比例保留
    t, ts, ks = 0., [], []; top = 2.3 if name != "互相激发" else None
    while True:
        up = top or world(name, t + 1e-9, ts, ks).sum(); t += r.exponential(1 / up)
        if t > T or len(ts) >= 80: return ts, ks
        lam = world(name, t, ts, ks)
        if r.random() * up < lam.sum(): ts.append(t); ks.append(int(r.random() * lam.sum() > lam[0]))
def batch(seqs):                                                           # 最前面补一个 0 时刻的起始标记（类型 2）
    n = max(len(s[0]) for s in seqs) + 1; t, k, m = torch.full((len(seqs), n), T), torch.zeros(len(seqs), n, dtype=torch.long), torch.zeros(len(seqs), n)
    for i, (a, b) in enumerate(seqs): L = len(a); t[i, 0] = 0; k[i, 0] = K; t[i, 1:L + 1] = torch.tensor(a); k[i, 1:L + 1] = torch.tensor(b); m[i, 1:L + 1] = 1
    return t, k, m

# ---------- 模型：都只需回答“第 j 个事件之后过了 dt，强度是多少” ----------
class Poisson(nn.Module):
    def __init__(s): super().__init__(); s.a = nn.Parameter(torch.zeros(K))
    def encode(s, t, k): return t
    def rate(s, h, dt): return F.softplus(s.a).expand(*dt.shape, K)
class Hawkes(nn.Module):
    def __init__(s): super().__init__(); s.mu, s.al, s.de = nn.Parameter(torch.zeros(K)), nn.Parameter(torch.zeros(K, K)), nn.Parameter(torch.zeros(K, K))
    def encode(s, t, k):                                                   # 每对类型维护一个指数衰减的累加量，O(N) 递推
        R, out, de = torch.zeros(len(t), K, K), [], F.softplus(s.de); one = F.one_hot(k, K + 1)[..., :K].float()
        for j in range(t.shape[1]):
            if j: R = R * torch.exp(-de * (t[:, j] - t[:, j - 1])[:, None, None])
            R = R + one[:, j, :, None]; out.append(R)
        return torch.stack(out, 1)
    def rate(s, h, dt): return F.softplus(s.mu) + (F.softplus(s.al) * h[:, :, None] * torch.exp(-F.softplus(s.de) * dt[..., None, None])).sum(-2)
class NeuralHawkes(nn.Module):                                             # 连续时间 LSTM：记忆在两次事件之间向目标值衰减
    def __init__(s, d=32): super().__init__(); s.d = d; s.e = nn.Embedding(K + 1, d); s.g = nn.Linear(2 * d, 7 * d); s.w = nn.Linear(d, K)
    def encode(s, t, k):
        B = len(t); c = cb = torch.zeros(B, s.d); de = torch.ones(B, s.d); o = torch.zeros(B, s.d); out = []
        for j in range(t.shape[1]):
            if j: c = cb + (c - cb) * torch.exp(-de * (t[:, j] - t[:, j - 1])[:, None])
            h = o * torch.tanh(c); i, f, z, ib, fb, zb, r = s.g(torch.cat([s.e(k[:, j]), h], -1)).chunk(7, -1)
            cb = fb.sigmoid() * cb + ib.sigmoid() * zb.tanh(); c = f.sigmoid() * c + i.sigmoid() * z.tanh(); de = F.softplus(r); o = torch.sigmoid(z + r)
            out.append(torch.stack([c, cb, de, o]))
        return torch.stack(out, 2)                                         # [4, B, N, d]
    def rate(s, h, dt):
        c, cb, de, o = (v[:, :, None] for v in h); return F.softplus(s.w(o * torch.tanh(cb + (c - cb) * torch.exp(-de * dt[..., None]))))
class THP(nn.Module):                                                      # 自注意力编码历史，两次事件之间线性外推再过 softplus
    def __init__(s, d=32):
        super().__init__(); s.e = nn.Embedding(K + 1, d); s.f = 1 / 10 ** (torch.arange(0, d, 2) / d * 3)
        s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 64, 0., batch_first=True, norm_first=True), 2, enable_nested_tensor=False); s.w = nn.Linear(d, K); s.a = nn.Parameter(torch.zeros(K))
    def encode(s, t, k):
        p = t[..., None] * s.f * 6; x = s.e(k) + torch.cat([p.sin(), p.cos()], -1); s.t = t
        return s.tr(x, mask=nn.Transformer.generate_square_subsequent_mask(t.shape[1]), is_causal=True)
    def rate(s, h, dt): return F.softplus(s.a * dt[..., None] / (s.t[:, :, None, None] + 1) + s.w(h)[:, :, None])

def loglik(m, t, k, mask, M=8):
    h = m.encode(t, k); gap = torch.cat([t[:, 1:], torch.full((len(t), 1), T)], 1) - t
    at = m.rate(h, gap[..., None])[:, :-1, 0]; ev = at.gather(-1, k[:, 1:, None]).squeeze(-1).clamp_min(1e-9).log()   # 发生了的：强度越高越好
    u = (torch.arange(M) + torch.rand(*gap.shape, M)) / M; area = (m.rate(h, u * gap[..., None]).sum(-1).mean(-1) * gap).sum()   # 没发生的时间：强度积分越小越好
    return (ev * mask[:, 1:]).sum() - area, ((at.argmax(-1) == k[:, 1:]) * mask[:, 1:]).sum()
def fit(m, tr, te, steps, lr, seed=0):
    g = np.random.default_rng(seed); opt = torch.optim.Adam(m.parameters(), lr); n = len(tr[0]); va, tr, best = [v[:n // 5] for v in tr], [v[n // 5:] for v in tr], (-9e9, None)
    for i in range(steps + 1):
        if i % 50 == 0:                                                     # 留 20% 的人决定何时停
            with torch.no_grad(): v = loglik(m, *va, M=20)[0].item()
            if v > best[0]: best = (v, [p.detach().clone() for p in m.parameters()])
        for q in opt.param_groups: q["lr"] = lr * min(1, 2.02 - 2 * i / steps)
        b = torch.as_tensor(g.integers(0, len(tr[0]), 64)); L = int(tr[2][b].sum(1).max()) + 1; mk = tr[2][b][:, :L]
        loss = -loglik(m, tr[0][b][:, :L], tr[1][b][:, :L], mk)[0] / mk.sum(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
    with torch.no_grad():
        for p, q in zip(m.parameters(), best[1]): p.copy_(q)
        n = te[2].sum(); a, c = loglik(m, *te, M=40); return (a / n).item(), (c / n).item()
def oracle(name, seqs):
    ll = acc = n = 0
    for ts, ks in seqs:
        for i, (t, k) in enumerate(zip(ts, ks)): lam = world(name, t, ts[:i], ks[:i]); ll += np.log(lam[k]); acc += lam.argmax() == k; n += 1
        g = (np.arange(400) + .5) * T / 400; ll -= sum(world(name, x, ts[:(j := np.searchsorted(ts, x))], ks[:j]).sum() for x in g) * T / 400
    return ll / n, acc / n

if __name__ == "__main__":
    for name in sys.argv[1:] or ["互相激发", "买完就安静"]:
        r = np.random.default_rng(0); S = [simulate(name, r) for _ in range(2300)]; te = S[2000:]; A = oracle(name, te)
        ks = np.concatenate([s[1] for s in te]); print(f"[{name}] 人均事件 {np.mean([len(s[0]) for s in S]):.1f}，购买占 {ks.mean():.2f}；真实强度：对数似然 {A[0]:.3f}  类型准确率 {A[1]:.3f}")
        for n in (100, 2000):
            tr = batch(S[:n])
            for nm, C, st, lr in (("泊松过程", Poisson, 300, .05), ("经典 Hawkes", Hawkes, 500, .03), ("神经 Hawkes", NeuralHawkes, 1200 if n > 100 else 300, 5e-3), ("Transformer Hawkes", THP, 1500 if n > 100 else 300, 2e-3)):
                R = []
                for seed in range(2 if n > 100 else 3): torch.manual_seed(seed); m = C(); R.append(fit(m, tr, batch(te), st, lr, seed))
                R = np.mean(R, 0); print(f"   训练 {n:4d} 人  {nm:18s} 参数 {sum(p.numel() for p in m.parameters()):6d}  与真实强度的差距 {A[0] - R[0]:.3f}  类型准确率 {R[1]:.3f}", flush=True)
```

单线程 CPU 上每个世界约 5 到 10 分钟。表中是每个事件与真实强度的对数似然差距，越小越好：

| 模型 | 参数 | 互相激发：100 人 | 2000 人 | 买完就安静：100 人 | 2000 人 |
| --- | --- | --- | --- | --- | --- |
| 泊松过程 | 2 | 0.354 | 0.352 | 0.357 | 0.356 |
| 经典 Hawkes | 10 | **0.001** | **−0.001** | 0.254 | 0.252 |
| 神经 Hawkes | 14722 | 0.015 | 0.003 | **0.048** | **0.019** |
| Transformer Hawkes | 17252 | 0.259 | 0.159 | 0.224 | 0.116 |

- **规律确实是 Hawkes 时，10 个参数就够了**。100 人的数据已经贴近理论上限，神经 Hawkes 要到 2000 人才基本追平。（−0.001 是测试集的抽样波动。）
- **规律不是 Hawkes 时，加数据也没有用**。经典 Hawkes 从 100 人到 2000 人，差距始终是 0.25，这是结构造成的；神经 Hawkes 用 2000 人降到 0.019。
- **Transformer Hawkes 在这里一直落后**，加数据有改善但没有追上。它要从正弦编码里学会时间间隔，两次事件之间又只能沿一条直线外推；2000 人也远小于它在论文里用的数据量。
- **类型准确率几乎分不出好坏**。连泊松过程都有 0.70 和 0.84，因为“总是猜浏览”就能得到这个分数。评价点过程要看对数似然或时间误差。

## 实验结论

- **神经 Hawkes**：在合成数据上，真实过程是神经形式时，经典 Hawkes 的强度误差约为真实方差的 70%，神经 Hawkes 约 9%；真实过程就是 Hawkes 时，两者都约 1%。与上面的小实验一致。
- **Transformer Hawkes**：论文报告在 StackOverflow 上，下一事件类型准确率 47.0%，神经 Hawkes 46.3%；时间误差 4.99，此前最好的是 5.57。约 10 万到 20 万参数即可，训练比神经 Hawkes 快约 2 倍。
- **统一评测**：[EasyTPP](https://arxiv.org/abs/2307.08097) 在相同条件下比较后写道，没有一种方法能胜过其余所有方法。
- **2026 年的重新评估**：以前的比较对经典 Hawkes 不公平。只要让基础强度和影响曲线用样条灵活表示，并允许抑制，它在五个常用数据集的多数上追平或胜过神经模型。例如 StackOverflow 每事件对数似然 −2.32，Transformer Hawkes 为 −2.39。只有 Amazon 和重症监护数据上，神经模型明显领先。

**建议的顺序**因此是：灵活的 Hawkes 先行，确认数据里有两两相加解释不了的结构，再上神经模型。

## 用在流失预测时

1. 需要**逐条事件**，周面板已经丢掉了时间戳，用不上。
2. “未来 30 天零事件”的概率可以直接从强度积分得到，不必另设标签窗口。但它是模型外推出来的，要与直接训练的分类器比较。
3. 学到的影响矩阵便于解释：投诉之后，登录的强度是升还是降？注意这是**预测关系，不是因果**，论文也特别说明了这一点。
4. 周末、节假日造成的起伏要放进基础强度，否则会被误认为事件之间的激发。

## 注意

1. 同一时刻的多个事件（一次下单多件商品）违反基本假设，需要合并或打散。
2. 时间单位会影响训练。先把平均间隔缩放到 1 附近。
3. 观察截止到 $T$，最后一次事件到 $T$ 之间的沉默必须计入积分。漏掉它，模型会低估沉默，也就低估流失。

## 在谱系中的位置

[SASRec 主线](../30-user-behavior/sasrec.md)与它共享“历史编码器”，差别在于是否建模时间。强度就是生存分析里的风险函数，[DeepHit](../60-optimization-transfer/deephit.md) 只关心一次事件，点过程允许反复发生。[时间间隔编码](../30-user-behavior/time-interval.md)是更轻量的替代。观测本身不规则时怎样编码，见[不规则时间](irregular-time.md)。

## 自测

1. 为什么不能只最大化事件处的强度？
2. 事件类型准确率很高，能说明模型好吗？
3. 经典 Hawkes 为什么无法表达“买完就安静”？

<details>
<summary>参考答案</summary>

1. 强度可以无限增大。面积项惩罚它在没有事件的时候也保持很高。
2. 不能。某类事件占多数时，永远猜它就有很高的准确率，而且完全没有检验时间。
3. $\alpha\ge0$，每个事件只能抬高强度。允许负值又可能让强度小于 0，需要 softplus 之类的函数保证为正。

</details>

## 参考资料

- 神经 Hawkes：[arXiv:1612.09328](https://arxiv.org/pdf/1612.09328)
- Transformer Hawkes：[arXiv:2002.09291](https://arxiv.org/pdf/2002.09291)
- EasyTPP：[arXiv:2307.08097](https://arxiv.org/html/2307.08097v3)
- 重新评估：[arXiv:2611.06348](https://arxiv.org/pdf/2611.06348)，最后一部分附录没有读到

---

上一篇：[智能体做时序预测](agentic-forecasting.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[不规则时间](irregular-time.md)
