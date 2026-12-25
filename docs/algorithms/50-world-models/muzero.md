# MuZero：不知道规则，也能在脑子里推演

> **一句话**：不要求模型还原环境的样子，只要求它把奖励、价值和策略猜对。在这样学到的隐状态里做树搜索，再用搜索的结果来教策略。

- 家族：世界模型
- 时间：2019（Nature 2020）
- 原文：[MuZero](https://arxiv.org/abs/1911.08265)

## 要解决什么问题

运营一位用户，每周可以选择：不打扰、发推送、发券。推送马上有效果，但会积累疲劳；券有限。只看眼前一周，会把用户推走。要做好，得**提前想几步**。

下棋程序可以想很多步，因为规则已知，走一步之后棋盘变成什么样，算一下就知道。用户没有规则可查。

已有的两条路各有难处：

- **直接学策略**（无模型）：不推演，需要大量真实尝试。
- **先学一个环境模型再推演**：过去的做法是预测下一帧画面、下一个观测。画面里大部分内容与决策无关，模型的能力被浪费在细节上，推演几步就失真。

MuZero 的问题是：**做计划到底需要模型预测什么**。

## 推导

### 第一步：只预测三样东西

做计划时，每走一步要知道：拿到多少奖励 $r$，这里值多少 $v$，接下来该考虑哪些动作 $p$。MuZero 就只训练这三样，由三个网络完成：

```math
z^0=h(o_1,\dots,o_t),\qquad (r^k,z^k)=g(z^{k-1},a^k),\qquad (p^k,v^k)=f(z^k)
```

- $h$：把观测变成隐状态。
- $g$：给一个动作，推出奖励和下一个隐状态。
- $f$：从隐状态给出策略和价值。

$z$ 没有规定的含义，**没有任何损失要求它能还原观测**。

[▶ 动图：隐状态不必像真实状态，只要能答对三个问题](../../demos/muz-unroll.html)

1. 播放。只有第 0 步看到真实观测，之后 5 步全在隐状态里推演。真实环境和隐状态外形完全不同，但奖励逐步对得上。
2. 误差逐步累积。每步误差设为 0.06 时，第 2 步差 0.04，第 5 步差 0.12。
3. 每步误差调到 0.4，第 5 步差 0.81，预测已经没有意义。

### 第二步：展开 K 步一起训练

从经历中取一段，用真实做过的动作展开 $K=5$ 步，每一步都对齐三个目标：

```math
\mathcal L=\sum_{k=0}^{K}\Big[\ell_r(u_{t+k},r^k)+\ell_v(G_{t+k},v^k)+\ell_p(\pi_{t+k},p^k)\Big]+c\lVert\theta\rVert^2
```

- $u$：真实奖励。
- $G$：真实的后续收益；Atari 上用 10 步奖励加上之后的价值估计。
- $\pi$：当时**搜索得到的访问次数占比**，不是实际选的动作。

一起训练很重要：第 5 步的误差会一路传回 $h$ 和 $g$，逼着它们保留 5 步之后还用得上的信息。论文把每次经过 $g$ 的梯度减半，避免展开越长，训练信号越大。

### 第三步：在学到的模型里搜索

树搜索的四个步骤和选择公式见 [AlphaZero](../90-reinforcement/alphazero.md) 一文。简单说，每次模拟从根走到叶，每一步选择下式最大的动作：

```math
\bar Q(z,a)+c\,P(z,a)\,\frac{\sqrt{\sum_bN(z,b)}}{1+N(z,a)}
```

$\bar Q$ 是平均收益， $P$ 是策略网络的建议， $N$ 是访问次数。模型是学来的之后，有三处不同：

1. **展开节点用 $g$**，不调用真实环境。
2. **不知道哪些动作不允许**。只在根节点用真实信息排除，树的内部靠模型自己学会不走。
3. **奖励大小未知**，所以把 $Q$ 按树中见过的最小、最大值缩放到 0 到 1，与后一项才能比较。

[▶ 动图：在脑子里试一试：搜索怎样改进策略](../../demos/muz-search.html)

1. 播放。策略网络偏爱“推送”，占 75%。48 次模拟之后，“发券”被访问 35 次，与规则已知时的最优一致。
2. 探索系数调到 0，48 次全走“不打扰”，因为最先试的就是它。
3. 调到 4，访问次数主要听策略网络的，选了“推送”。
4. 把策略网络的偏爱调到 0.96，48 次都给了“推送”。**建议太偏时，搜索没有机会纠正**，所以训练时要在根节点加随机扰动。

动图里的环境规则是写死的，用来单独看搜索；MuZero 的规则来自 $g$。

### 第四步：循环起来

搜索的结果比策略网络自己的判断更好。用它当老师训练策略网络，下一轮搜索的起点就更高。如此反复：玩、搜索、训练、再玩。

### 第五步：旧经历重新分析

旧经历的动作和奖励是事实，不会过时，但当时的搜索结果已经落后。论文用最新的网络对旧经历**重新搜索一遍**，得到新的策略和价值目标，叫 Reanalyze。

[▶ 动图：旧数据，用新模型重新打分](../../demos/muz-reanalyze.html)

1. 播放。每轮重新分析一半的旧经历，水平到 0.80；从不重新分析只有 0.58。
2. 比例调到 1，水平 0.84，边际收益变小。
3. 比例为 0，把每条经历多训练到 20 遍，水平 0.74，仍不如重新分析。

动图是示意性的模拟，曲线形状由设定的公式决定，不是训练结果。

## 图解

```mermaid
flowchart TB
    O["真实观测"] -->|"h"| Z0["隐状态 z⁰"]
    Z0 -->|"g + 动作"| Z1["z¹"] -->|"g + 动作"| Z2["z²"]
    Z1 --> R1["奖励"]
    Z0 -->|"f"| P0["策略、价值"]
    Z1 -->|"f"| P1["策略、价值"]
    Z2 -->|"f"| P2["策略、价值"]
    Z0 & Z1 & Z2 -.-> S["树搜索"]
    S -->|"访问次数"| A["选动作，与真实环境交互"]
    A --> B[("经历池")]
    B -->|"展开 5 步训练"| O
    S -->|"当作策略的目标"| B
```

## 手算例子

**一次选择**。根节点已经模拟 10 次， $c=1.25$， $\sqrt{10}=3.16$：

| 动作 | $\bar Q$ | $P$ | $N$ | 探索项 | 合计 |
| --- | --- | --- | --- | --- | --- |
| 不打扰 | 0.5 | 0.2 | 2 | $1.25\times0.2\times3.16/3=0.26$ | 0.76 |
| 推送 | 0.6 | 0.7 | 7 | $1.25\times0.7\times3.16/8=0.35$ | 0.95 |
| 发券 | 0.8 | 0.1 | 1 | $1.25\times0.1\times3.16/2=0.20$ | **1.00** |

发券只试过 1 次，策略网络也不看好，但得分高，下一次就去试它。

**归一化**。树里见过的 $Q$ 最小 2，最大 6。 $Q=5$ 缩放为 $(5-2)/(6-2)=0.75$。

## 从零实现

```python
import copy, sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1); T, NA, GAM = 12, 3, 1.                            # 12 周，每周三选一：不打扰、发推送、发券

class Env:
    """一批用户。活跃 e、疲劳 f、剩余的券 c、用户类型 k。推送马上见效但累积疲劳，疲劳高时活跃下滑；券的效果好，每人只有 2 张。规则是确定的，智能体看不到规则。"""
    def reset(s, n, r): s.e, s.f, s.c, s.k, s.t = r.integers(2, 8, n), np.zeros(n, int), np.full(n, 2), r.integers(0, 3, n), 0; return s.obs()
    @staticmethod
    def rule(e, f, c, k, a):
        push, cou = a == 1, (a == 2) & (c > 0); e2 = e + push * np.where(f <= 1 + (k == 1), 1, 0) + cou * np.where(k == 2, 1, 3) - (f >= 3) * 2 - ((~push) & (~cou) & (k == 0)); f2 = np.clip(f + push * np.where(k == 1, 1, 2) - (~push) * 1, 0, 5); e2 = np.clip(e2, 0, 9); return e2, f2, c - cou, e2 / 9. - .15 * cou + .12 * push * (f <= 2)
    def step(s, a): s.e, s.f, s.c, r = s.rule(s.e, s.f, s.c, s.k, a); s.t += 1; return s.obs(), r
    def obs(s): n = len(s.e); return torch.tensor(np.c_[s.e / 5 - 1, s.f / 2.5 - 1, s.c - 1., np.eye(3)[s.k], np.full(n, s.t / 6 - 1)], dtype=torch.float32)
def optimal():
    """规则已知时用动态规划算出的最优总收益，作为上限。"""
    g = np.stack(np.meshgrid(np.arange(10), np.arange(6), np.arange(3), np.arange(3), indexing="ij"), -1).reshape(-1, 4).T; V = np.zeros((10, 6, 3, 3)); one = np.ones(g.shape[1], int); P = []
    for t in range(T): Qs = np.stack([(lambda o: o[3] + V[o[0], o[1], o[2], g[3]])(Env.rule(*g, a * one)) for a in range(NA)]); P.append(Qs.argmax(0).reshape(V.shape)); V = Qs.max(0).reshape(V.shape)
    return V, P[::-1]
class Net(nn.Module):
    """h：观测 → 隐状态；g：隐状态 + 动作 → 奖励和下一个隐状态；f：隐状态 → 策略和价值。没有任何一项要求还原观测。"""
    def __init__(s, d=48): super().__init__(); s.center = 1; L = lambda i, o: nn.Sequential(nn.Linear(i, 96), nn.ReLU(), nn.Linear(96, o)); s.h, s.g, s.r, s.f = L(7, d), L(d + NA, d), L(d + NA, 1), L(d, NA + 1); s.n = nn.LayerNorm(d, elementwise_affine=False)
    def start(s, o): return s.n(s.h(o))
    def move(s, z, a): u = torch.cat([z, F.one_hot(a, NA).float()], 1); return s.n(z + s.g(u)), s.r(u)[:, 0]
    def head(s, z): o = s.f(z); return o[:, :NA], o[:, NA]
@torch.no_grad()
def search(net, o, sims, left, r=None):
    """在学到的模型里做树搜索。一批用户各有一棵树，全部用数组存。返回访问次数占比和根的价值。
    与论文的一处不同：这里每周都有收益，越深的节点剩余收益越小，直接归一会掩盖动作之间的差别，所以先减去节点自己的价值。"""
    B = len(o); M = sims + 1; I = np.arange(B); z = net.start(o); p, v = net.head(z); Z = torch.zeros(B, M, z.shape[1]); Z[:, 0] = z; P = np.zeros((B, M, NA)); P[:, 0] = p.softmax(1).numpy(); N, W, R = np.zeros((B, M, NA)), np.zeros((B, M, NA)), np.zeros((B, M, NA)); C = np.full((B, M, NA), -1); lo, hi = np.full(B, -1e-3), np.full(B, 1e-3); U = np.zeros((B, M)); U[:, 0] = v.numpy() * net.center
    if r is not None: P[:, 0] = .75 * P[:, 0] + .25 * r.dirichlet([.5] * NA, B)
    for m in range(1, M):
        x = np.zeros(B, int); go = np.ones(B, bool); path = []; ax = np.zeros(B, int)
        while go.any():
            n, w = N[I, x], W[I, x]; q = np.where(n > 0, w / np.maximum(n, 1) - U[I, x][:, None], 0); q = (q - lo[:, None]) / (hi - lo)[:, None]; a = (q + 1.25 * P[I, x] * np.sqrt(n.sum(1, keepdims=True) + 1e-8) / (1 + n)).argmax(1); path.append((x.copy(), a, go.copy())); ax = np.where(go, a, ax); nx = C[I, x, a]; stop = nx < 0; x = np.where(go & ~stop, nx, x); go = go & ~stop
        z2, rw = net.move(Z[torch.arange(B), torch.as_tensor(x)], torch.as_tensor(ax)); p, v = net.head(z2); Z[:, m] = z2; U[:, m] = v.numpy() * net.center; P[:, m] = p.softmax(1).numpy(); R[I, x, ax] = rw.numpy(); C[I, x, ax] = m; dep = sum(g for _, _, g in path); G = np.where(dep >= left, 0, v.numpy())                      # 到期之后没有价值
        for d in range(len(path) - 1, -1, -1): x_, a_, g_ = path[d]; j = I[g_]; G[j] = R[j, x_[j], a_[j]] * (d < left) + G[j]; N[j, x_[j], a_[j]] += 1; W[j, x_[j], a_[j]] += G[j]; q = W[j, x_[j], a_[j]] / N[j, x_[j], a_[j]] - U[j, x_[j]]; lo[j], hi[j] = np.minimum(lo[j], q), np.maximum(hi[j], q)
    return N[:, 0] / N[:, 0].sum(1, keepdims=True), W[:, 0].sum(1) / N[:, 0].sum(1)
def play(net, n, sims, r, explore=0.):
    env = Env(); o = env.reset(n, r); H = []
    for t in range(T):
        pi, v = search(net, o, sims, T - t, r if explore else None) if sims else (lambda h: (h[0].softmax(1).detach().numpy(), h[1].detach().numpy()))(net.head(net.start(o))); w = pi ** (1 / max(explore, .01)); a = ((w / w.sum(1, keepdims=True)).cumsum(1) > r.random((n, 1))).argmax(1) if explore else pi.argmax(1); o2, rw = env.step(a); H.append((o, a, rw, pi, v)); o = o2
    return H
def fit(seed, K=5, sims=16, rounds=30, center=1, probe=None):
    torch.manual_seed(seed); r = np.random.default_rng(seed); net = Net(); net.center = center; opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4); buf = []
    for it in range(rounds):
        H = play(net, 128, sims, r, max(.25, 1 - 1.5 * it / rounds)); buf = (buf + [tuple(np.stack([np.asarray(h[j]) for h in H], 1) for j in range(5))])[-25:]; D = [np.concatenate([b[j] for b in buf]) for j in range(5)]; ret = np.cumsum(D[2][:, ::-1], 1)[:, ::-1]; O, A, Rw, Pi, Rt = (torch.tensor(np.ascontiguousarray(x), dtype=d) for x, d in ((D[0], torch.float32), (D[1], torch.long), (D[2], torch.float32), (D[3], torch.float32), (ret, torch.float32)))
        for _ in range(100):
            i, t = torch.randint(0, len(O), (128,)), torch.randint(0, T, (128,)); z = net.start(O[i, t]); L = 0.
            for k in range(K + 1):
                on = (t + k < T).float(); u = (t + k).clamp(max=T - 1); p, v = net.head(z); L = L + ((-(Pi[i, u] * p.log_softmax(1)).sum(1) + .05 * (v - Rt[i, u]) ** 2) * on).mean() / (K if k else 1)
                if k < K: z, rw = net.move(z, A[i, u]); L = L + ((rw - Rw[i, u]) ** 2 * on).mean() * 2 / K; z.register_hook(lambda g: g * .5)       # 动态网络收到的梯度减半
            opt.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.); opt.step()
        if probe and it % 5 == 4: probe(it, net)
    return net
def total(H): return sum(h[2] for h in H).mean()
if __name__ == "__main__":
    V, P = optimal(); r = np.random.default_rng(99); env = Env(); env.reset(2000, r); best = V[env.e, env.f, env.c, env.k].mean()
    def fixed(pol): e = Env(); o = e.reset(2000, np.random.default_rng(99)); return sum((lambda q: q[1])(e.step(pol(e))).mean() for _ in range(T))
    rr = np.random.default_rng(1); greedy = lambda e: np.stack([Env.rule(e.e, e.f, e.c, e.k, np.full(len(e.e), a))[3] for a in range(NA)]).argmax(0); print(f"12 周总收益：最优 {best:.2f}；随机 {fixed(lambda e: rr.integers(0, 3, len(e.e))):.2f}；从不打扰 {fixed(lambda e: np.zeros(len(e.e), int)):.2f}；知道规则、只看眼前一周 {fixed(greedy):.2f}", flush=True); ev = lambda net, s: total(play(net, 2000, s, np.random.default_rng(99)))
    nets = []
    for sd in range(2): nets.append(fit(sd, probe=lambda it, n: print(f"   种子 {sd} 第 {it + 1} 轮（{(it + 1) * 128} 位用户）：只用策略网络 {ev(n, 0):.2f}  搜索 16 次 {ev(n, 16):.2f}", flush=True)))
    print("测试时的搜索次数：" + "  ".join(f"{s} 次 {np.mean([ev(n, s) for n in nets]):.2f}" for s in (0, 2, 4, 8, 16, 50)), flush=True)
    for nm, kw in (("只学一步，不展开（K=1）", dict(K=1)), ("训练时只搜索 4 次", dict(sims=4)), ("不减去节点价值，直接归一", dict(center=0))): ns = [fit(sd, **kw) for sd in range(2)]; print(f"{nm}：只用策略网络 {np.mean([ev(n, 0) for n in ns]):.2f}  搜索 16 次 {np.mean([ev(n, 16) for n in ns]):.2f}", flush=True)
    n = nets[0]; e = Env(); o = e.reset(2000, np.random.default_rng(5)); z = n.start(o); q = np.random.default_rng(6); err = []
    with torch.no_grad():
        for t in range(T): a = q.integers(0, 3, 2000); z, rw = n.move(z, torch.as_tensor(a)); _, r_ = e.step(a); err.append(np.sqrt(((rw.numpy() - r_) ** 2).mean()))
    print("在隐状态里连续推演，第 1 / 3 / 5 / 8 / 12 步的奖励误差：" + " / ".join(f"{err[i - 1]:.3f}" for i in (1, 3, 5, 8, 12)))
```

环境是上面的用户运营，共 12 周。规则是确定的，但智能体不知道。因为状态有限，可以用动态规划算出**真正的最优收益 11.38**，用来检查学得怎样。单线程 CPU 约 15 分钟，2 个随机种子。

| 对照 | 12 周总收益 |
| --- | --- |
| 从不打扰 | 4.40 |
| 知道规则，只看眼前一周 | 6.28 |
| 随机 | 7.90 |
| 最优（动态规划） | 11.38 |

| 训练中见过的用户 | 640 | 1280 | 1920 | 2560 | 3200 | 3840 |
| --- | --- | --- | --- | --- | --- | --- |
| 种子 0，只用策略网络 | 9.93 | 10.34 | 10.79 | 10.78 | 10.88 | 10.92 |
| 种子 0，搜索 16 次 | 10.77 | 10.79 | 10.89 | 10.92 | 10.92 | **10.96** |
| 种子 1，只用策略网络 | 8.73 | 10.34 | 10.74 | 10.79 | 11.11 | 11.13 |
| 种子 1，搜索 16 次 | 10.67 | 11.05 | 11.12 | 11.12 | 11.13 | **11.15** |

训练结束后，改变测试时的搜索次数：

| 搜索次数 | 0 | 2 | 4 | 8 | 16 | 50 |
| --- | --- | --- | --- | --- | --- | --- |
| 总收益 | 11.02 | 10.66 | 11.03 | 11.05 | **11.06** | 11.03 |

| 改动（两个种子平均） | 只用策略网络 | 搜索 16 次 |
| --- | --- | --- |
| 完整 | 11.02 | 11.06 |
| 只学一步，不展开（ $K=1$） | 11.06 | 11.08 |
| 训练时只搜索 4 次 | 10.76 | 10.88 |
| 选择动作时不减去节点价值 | 7.36 | 7.84 |

- **达到最优的 97%**，事先不知道任何规则，隐状态也没有被要求还原观测。
- **搜索在训练早期最有用**。640 位用户时，搜索把收益从 8.73 提到 10.67。训练充分之后，策略网络已经学会了搜索的结论，两者只差 0.04。
- **搜索次数太少反而有害**。只搜 2 次，访问次数几乎不含信息，收益低于完全不搜。
- **展开 5 步在这里没有好处**。这个环境的观测已经包含全部信息，每步都能重新编码， $K=1$ 同样够用。论文的场景更难，不能由此否定多步展开。
- **一个实现细节决定成败**。每周都有收益时，越深的节点剩余收益越小，直接把 $Q$ 按全树的最小、最大值归一，动作之间的差别会被深度的差别淹没，总收益只有 7.84，还不如随机。先减去节点自己的价值再归一，问题消失。论文的算法没有这一步，这是本文为短期、每步都有奖励的环境所做的修改。
- **推演误差随步数增长**：第 1、3、5、8、12 步的奖励误差是 0.038、0.082、0.108、0.139、0.217。

## 实验结论

- **棋类**：围棋、国际象棋、将棋上达到 AlphaZero 的水平，训练时没有给模型规则。围棋略微超过。
- **Atari**：57 个游戏，人类归一化得分的中位数 2041%，此前最好的 R2D2 是 1921%；其中 42 个游戏超过它。
- **少量数据**：只用 2 亿帧、大量重新分析时，中位数 731%，对照 LASER 431%，Rainbow 231%。
- **搜索次数**：棋类中，思考时间越长越强；Atari 中约 100 次后不再提升，**只用策略网络、不搜索，也能达到接近的水平**。说明搜索的好处大多已被策略网络学会。
- **失败的地方**：《蒙特祖玛的复仇》得分是 0。奖励极稀少时，它没有专门的探索办法。

## 用在流失预测时

1. 只有在**动作会影响用户后续状态**、并且要连续决策时才需要它。一次性发券用 [增量建模](../70-decision/uplift-metalearners.md) 就够了。
2. 不能让它拿真实用户做探索。先用历史日志训练模型，再离线评估，见 [离线策略评估](../70-decision/off-policy-evaluation.md)。
3. 用户的反应是随机的，而 MuZero 假设环境确定。它会学到平均反应，低估风险；后续工作 Stochastic MuZero 处理了这一点。
4. 可以只借用一个想法：**让隐状态去预测与决策有关的量**（留存、收入、疲劳），而不是还原全部日志。

## 注意

1. 模型只在见过的动作附近可靠。日志里从没发过券的人群，搜索时仍会给出一个看似合理的分数。
2. 隐状态无法解释，出错时很难判断是模型错还是搜索错。
3. 计算量大。棋类每步 800 次模拟，Atari 每步 50 次，训练用了大量 TPU。

## 在谱系中的位置

它与 [DreamerV3](dreamerv3.md) 都在隐状态里推演。DreamerV3 要还原观测，并在想象中训练策略；MuZero 不还原，靠搜索做计划。[TD-MPC2](td-mpc2.md) 与它最接近，同样只预测奖励和价值，适合连续动作，用采样优化代替树搜索。只预测特征、不看奖励的路线见 [LeWorldModel](leworldmodel.md) 和 [V-JEPA 2](v-jepa-2.md)。价值用分类来回归的做法见 [HL-Gauss](hl-gauss.md)。

## 自测

1. 隐状态与真实状态毫无相似之处，为什么计划仍然有效？
2. 策略网络的训练目标为什么是访问次数，而不是实际选择的动作？
3. 展开步数设为 1，会失去什么？

<details>
<summary>参考答案</summary>

1. 搜索只用到奖励、价值和策略。只要沿任意一串动作推演，这三样都对，计划的结果就与真实环境中相同。
2. 访问次数综合了整次搜索，反映各动作的相对好坏；单个动作只有一个结果，还带有随机性。
3. $g$ 没有练过连续使用，第二步开始的输入是自己的输出，训练中从没见过，搜索稍深就不可靠。

</details>

## 参考资料

- MuZero：[arXiv:1911.08265](https://arxiv.org/pdf/1911.08265)

---

上一篇：[TD-MPC2](td-mpc2.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[LeWorldModel](leworldmodel.md)
