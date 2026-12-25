# DQN 与它的改进：用神经网络代替 Q 表

> **一句话**：网络输入状态，输出每个动作的价值。直接套用 Q 学习会崩溃，DQN 靠回放池和目标网络稳住了训练；后来的改进逐一修补高估、传播慢等问题。

- 家族：强化学习
- 时间：DQN 2013（NIPS 研讨会），2015 年发表于 Nature；Rainbow 2017（AAAI 2018）；PQN 2024
- 原文：[DQN](https://arxiv.org/pdf/1312.5602) · [Double DQN](https://arxiv.org/pdf/1509.06461) · [Rainbow](https://arxiv.org/pdf/1710.02298) · [PQN](https://arxiv.org/pdf/2407.04811)

## 要解决什么问题

[Q 学习](q-learning.md)要给每个状态和动作存一个数。雅达利游戏的一帧有几万个像素，用户的状态有几十列连续特征，表格根本列不下，而且没见过的状态完全没有估计。

自然的想法是用网络 $Q_\theta(s,a)$ 拟合，相近的状态互相借用。但 2013 年之前，这样做常常发散。

## 推导

### 损失函数

把 Q 学习的目标当作回归的标签：

```math
y=r+\gamma(1-d)\max_{a'}Q_{\theta^-}(s',a'),\qquad L(\theta)=\mathbb E\big[(y-Q_\theta(s,a))^2\big]
```

$d=1$ 表示真正终止。求梯度时把 $y$ 当作常数，不对它求导，叫**半梯度**。它看起来像监督学习，但有两处不同，每处都会让训练崩溃。

### 问题一：样本前后相关

一局游戏里相邻的帧几乎一样。智能体走到右边，这一段的训练数据就全是右边，网络为了拟合右边改动了参数，左边学到的就被忘掉了。

**回放池**：把经历存进一个大池子，训练时从中随机抽。每一批混合了不同时期、不同位置的数据，接近独立同分布；每条经历还能反复使用。它能成立，是因为 Q 学习是异策略的。

[▶ 动图：只学眼前，就会忘掉从前](../../demos/dqn-replay.html)

1. 选“只用刚采到的”，走到哪里哪里才准，全程误差 0.99。
2. 选“从回放池随机抽”，误差 0.15。
3. 把容量降到 200，误差回升到 0.38，因为池里又只剩最近一段了。

### 问题二：目标跟着自己跑

监督学习的标签不动。这里的标签 $y$ 由同一个网络算出来：更新 $\theta$ 抬高了 $Q(s,a)$，相邻的 $Q(s',a')$ 往往也被一起抬高，目标又上升，如此循环。

**目标网络**：复制一份参数 $\theta^-$ 专门算目标，每隔 $C$ 步才同步一次。在两次同步之间，它就是一个标签固定的普通回归。

[▶ 动图：追着自己的影子跑](../../demos/dqn-target.html)

这是文献里著名的两状态反例，正确答案是 0。

1. 默认每步同步，参数一路发散到一万。
2. 改成每 20 步同步，120 步之后是 24；每 60 步，是 3.2。**目标网络放慢了发散，没有消除原因**。
3. 把“第二个状态也更新的比例”拉到 0.3，立刻收敛。原因是数据分布恢复了正常，这就是[致命三角](q-learning.md)里的“异策略”。

### 改进一：双 DQN

取最大会高估，解法与双 Q 学习相同。现成有两个网络，正好分工：在线网络选，目标网络评：

```math
y=r+\gamma\,Q_{\theta^-}\big(s',\ \arg\max_{a'}Q_\theta(s',a')\big)
```

论文还证明，即使平均误差为 0，只要均方误差为 $C$、有 $m$ 个动作，高估就至少有 $\sqrt{C/(m-1)}$。

### 改进二：多步回报

把一步目标换成 $n$ 步：

```math
y=\sum_{k=0}^{n-1}\gamma^kr_{t+k}+\gamma^n\max_{a'}Q_{\theta^-}(s_{t+n},a')
```

奖励一次往回传 $n$ 步。严格来说，旧数据的后几步是旧策略走的，会带来偏差，但 $n=3$ 这样的小数值在实践中效果很好。

### 改进三：对偶结构

很多状态下选什么都差不多。把输出拆成“状态价值”和“动作优势”：

```math
Q(s,a)=V(s)+A(s,a)-\frac{1}{|\mathcal A|}\sum_{a'}A(s,a')
```

减去平均是为了让拆分唯一：否则 $V$ 加一个常数、 $A$ 减同一个常数，结果不变。每条数据都能更新 $V$，不论做的是哪个动作。

### 改进四：预测分布，而不只是平均

[▶ 动图：只学平均值，会丢掉什么](../../demos/dqn-dist.html)

默认设置下，稳妥与冒险两个动作的平均回报都是 5.00，但分布完全不同。C51 把回报范围切成 51 格，预测落在每格的概率，用交叉熵训练。实践中它更稳定，部分原因是用分类代替回归，详见 [HL-Gauss](../50-world-models/hl-gauss.md)。

### 改进五：优先回放

TD 误差大的经历更值得再学一次，按 $|\delta|^\alpha$ 的概率抽样，再用重要性权重修正偏差。

## 图解

```mermaid
flowchart LR
    ENV["环境"] -->|"(s, a, r, s')"| B["回放池"]
    B -->|"随机抽一批"| Q["在线网络 θ"]
    B --> T["目标网络 θ⁻"]
    T -->|"目标 y"| L["损失"]
    Q --> L
    L -->|"梯度"| Q
    Q -.->|"每 C 步复制"| T
    Q -->|"ε 贪心"| ENV
```

## 手算例子

$r=1,\gamma=0.99$，下一状态有两个动作。在线网络给出 $(10,12)$，目标网络给出 $(11,9)$。

- DQN： $1+0.99\times\max(11,9)=11.89$。
- 双 DQN：在线网络选第 2 个动作，目标网络给它 9 分， $1+0.99\times9=9.91$。
- 真正终止时，两者都是 1。

## 从零实现

下面的倒立摆与 Gym 的 CartPole-v1 物理参数相同：每坚持一步得 1 分，最多 500 步。 $\gamma=0.99$，所以任何状态的真实价值都不超过 $1/(1-0.99)=100$，**超过 100 就一定是高估**。

```python
import sys, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(1)


class Pole:  # 倒立摆小车，物理参数与 Gym 的 CartPole-v1 相同，n 个环境并行
    def __init__(s, n):
        s.n = n
        s.x = torch.rand(n, 4) * 0.1 - 0.05
        s.t = torch.zeros(n)

    def step(s, a):
        x, v, th, w = s.x.T
        f = a.float() * 20 - 10
        c, sn = th.cos(), th.sin()
        tmp = (f + 0.05 * w**2 * sn) / 1.1
        al = (9.8 * sn - c * tmp) / (0.5 * (4 / 3 - 0.1 * c**2 / 1.1))
        ac = tmp - 0.05 * al * c / 1.1
        y = torch.stack([x + 0.02 * v, v + 0.02 * ac, th + 0.02 * w, w + 0.02 * al], 1)
        s.t += 1
        fail = (y[:, 0].abs() > 2.4) | (y[:, 2].abs() > 0.2095)
        over = s.t >= 500
        done = fail | over
        ln = s.t.clone()
        s.x = torch.where(done[:, None], torch.rand(s.n, 4) * 0.1 - 0.05, y)
        s.t = torch.where(done, 0.0, s.t)
        return y, fail, done, ln  # 到 500 步是人为截断，不算失败


class Net(nn.Module):
    def __init__(s, duel=False, norm=False, h=64):
        super().__init__()
        N = nn.LayerNorm if norm else nn.Identity
        s.f = nn.Sequential(nn.Linear(4, h), N(h), nn.ReLU(), nn.Linear(h, h), N(h), nn.ReLU())
        s.q = nn.Linear(h, 2)
        s.v = nn.Linear(h, 1) if duel else None

    def forward(s, x):
        z = s.f(x)
        q = s.q(z)
        return q if s.v is None else s.v(z) + q - q.mean(1, keepdim=True)


def train(
    seed,
    replay=True,
    target=True,
    double=False,
    nstep=1,
    duel=False,
    norm=False,
    g=0.99,
    E=8,
    iters=5000,
    every=200,
    cap=20000,
    lr=1e-3,
):
    torch.manual_seed(seed)
    env, q = Pole(E), Net(duel, norm)
    qt = Net(duel, norm)
    qt.load_state_dict(q.state_dict())
    o = torch.optim.Adam(q.parameters(), lr)
    S = torch.zeros(cap // E, E, 4)
    N, A, D, C = (
        S.clone(),
        torch.zeros(cap // E, E, dtype=torch.long),
        torch.zeros(cap // E, E),
        torch.zeros(cap // E, E),
    )
    rec, big = [], 0.0
    for it in range(iters):
        eps = max(0.05, 1 - it / 1000)
        x = env.x.clone()
        a = torch.where(torch.rand(E) < eps, torch.randint(2, (E,)), q(x).argmax(1))
        y, fail, done, ln = env.step(a)
        k = it % (cap // E)
        S[k], A[k], N[k], D[k], C[k] = x, a, y, fail.float(), done.float()
        if done.any() and it > iters * 0.8:
            rec += ln[done].tolist()  # 只统计最后 20% 训练中完成的局
        if it < 50 + nstep:
            continue
        if replay:
            i = torch.randint(min(it + 1, cap // E) - nstep, (64,))
            i = (i + (it + 1 if it + 1 > cap // E else 0)) % (cap // E)
            e = torch.randint(E, (64,))
        else:
            i = torch.full((E,), k - nstep + 1) % (cap // E)
            e = torch.arange(E)  # 不用回放：只学刚发生的那一步
        R, disc, last, alive = 0.0, 1.0, N[i, e], torch.ones(len(i))
        term = torch.zeros(len(i))
        for m in range(nstep):
            j = (i + m) % (cap // E)
            R = R + disc * alive
            term = torch.maximum(term, alive * D[j, e])
            last = torch.where(alive[:, None] > 0, N[j, e], last)
            alive_new = alive * (1 - C[j, e])
            p = disc * g if m == 0 else torch.where(alive > 0, p * g, p)
            disc *= g
            alive = alive_new
        with torch.no_grad():
            T = qt if target else q
            nx = T(last)
            best = nx.gather(1, q(last).argmax(1, keepdim=True))[:, 0] if double else nx.max(1).values
            tgt = R + p * (1 - term) * best
        l = F.smooth_l1_loss(q(S[i, e]).gather(1, A[i, e][:, None])[:, 0], tgt)
        o.zero_grad()
        l.backward()
        nn.utils.clip_grad_norm_(q.parameters(), 10.0)
        o.step()
        big = max(big, tgt.max().item()) if it > iters * 0.5 else big
        if it % every == 0:
            qt.load_state_dict(q.state_dict())
    return (sum(rec) / len(rec) if rec else 500.0), big


V = {
    "完整 DQN": {},
    "不用回放": dict(replay=False),
    "不用目标网络": dict(target=False),
    "两者都不用": dict(replay=False, target=False),
    "两者都不用 + LayerNorm": dict(replay=False, target=False, norm=True),
    "双 DQN": dict(double=True),
    "3 步回报": dict(nstep=3),
    "对偶结构": dict(duel=True),
    "双 + 3 步 + 对偶": dict(double=True, nstep=3, duel=True),
    "目标网络每 20 次同步": dict(every=20),
    "目标网络每 2000 次同步": dict(every=2000),
    "回放池只有 800 条": dict(cap=800),
}
if __name__ == "__main__":
    print("5 个种子：平均坚持步数（最差 – 最好）   目标值的最大值（真实上限 100）")
    for name in sys.argv[1:] or V:
        r = [train(s, **V[name]) for s in range(5)]
        L = [a for a, _ in r]
        print(f"{name:<16} {sum(L)/5:4.0f}（{min(L):.0f} – {max(L):.0f}）   {sum(b for _, b in r)/5:.0f}", flush=True)
```

## 关键参数实验

训练最后两成的平均坚持步数，5 个种子：

| 配置 | 平均（最差 – 最好） | 目标值的最大值 |
| --- | --- | --- |
| **完整 DQN** | 228（163 – 304） | 24 |
| 不用回放 | 14（10 – 24） | 29 |
| 不用目标网络 | 10（10 – 10） | **184 万** |
| 两者都不用 | 10（10 – 10） | 103 万 |
| **两者都不用 + LayerNorm** | **450（362 – 500）** | 102 |
| 双 DQN | 221（168 – 247） | 23 |
| 3 步回报 | 216（142 – 279） | 54 |
| 对偶结构 | 212（175 – 254） | 23 |
| 双 + 3 步 + 对偶 | 200（131 – 258） | 54 |
| 目标网络每 20 次同步 | 10（10 – 10） | 128 万 |
| 目标网络每 2000 次同步 | 23（10 – 47） | 3 |
| 回放池只有 800 条 | 103（46 – 192） | 23 |

- 去掉目标网络，或同步太勤，数值就爆炸；同步太慢（2000 次）又几乎学不动，最大目标值只到 3。**同步间隔是最敏感的参数。**
- 双 DQN、多步、对偶在这里**没有帮助**，差别都在种子之间的波动以内。CartPole 只有两个动作、奖励每步都有，这些改进针对的问题不突出，不能据此否定它们。
- 最意外的是第 5 行：不用回放、不用目标网络，只在网络里加 LayerNorm，反而最好。这与 PQN 的结论一致。原因是 LayerNorm 限制了中间表示的大小，一个状态的更新不会让相邻状态的值无限抬高。
- 对比要留意口径：不用回放时每次更新只有 8 条最新数据，用回放时是 64 条。

## 实验结论

**DQN（2013）**：7 个雅达利游戏里，6 个超过以前的学习方法，3 个超过人类专家，例如 Breakout 平均 168 分，人类 31 分。但需要长期规划的 Seaquest 只有 1705，人类是 28010。用的回放池为 100 万帧，每批 32 条， $\epsilon$ 在前 100 万帧从 1 降到 0.1。

**双 DQN**：49 个游戏的人类归一化得分中位数从 93.5% 提高到 114.7%。

**Rainbow**：57 个游戏，中位数（以“随机空操作开局”计）：

| 方法 | 中位数 |
| --- | --- |
| DQN | 79% |
| 双 DQN | 117% |
| 优先回放 | 140% |
| 对偶 | 151% |
| 分布式（C51） | 164% |
| **六项全用** | **223%** |

从完整的 Rainbow 里逐项拿掉，**优先回放和多步回报**影响最大，其次是分布式；双 Q 和对偶的影响最小，因为别的部件已经覆盖了它们的作用。

**PQN（2024）**：去掉回放池和目标网络，用 LayerNorm 加大量并行环境，达到与 Rainbow 相当的中位数，时间上快约 50 倍。环境能大量并行时，它更简单也更快；环境昂贵、一条数据要反复用时，仍然需要回放池。

## 注意

1. **监控最大 Q 值**。算出理论上限，超过就说明在发散，比看得分更早发现问题。
2. **至少跑 5 个种子**，报告最差与最好。同一份代码，最好与最差能差两倍。
3. **动作连续或特别多时不适用**，取最大这一步算不动，改用 [SAC](sac.md) 或[策略梯度](policy-gradient.md)。
4. **不要直接拿来训练历史日志**，没见过的动作会被严重高估，见 [CQL 与 IQL](../70-decision/offline-rl.md)。

## 在谱系中的位置

[Q 学习](q-learning.md)加神经网络。[SAC](sac.md) 把它推广到连续动作，也沿用了回放池和目标网络。[离线强化学习](../70-decision/offline-rl.md)相当于回放池固定不变的 DQN。

## 自测

1. 目标网络解决的是“致命三角”里的哪一条？
2. 为什么 SARSA 不能直接配合大的回放池？
3. 最大 Q 值从 30 突然涨到 3000，先检查什么？

<details>
<summary>参考答案</summary>

1. 三条都没有真正消除。它缓解的是自举带来的“目标跟着自己跑”，把过程拆成一段段固定目标的回归。
2. SARSA 的目标需要当前策略的下一个动作，而池子里存的是旧策略的动作。
3. 先看终止标记有没有乘上 $(1-d)$，再看奖励有没有异常值，然后是目标网络的同步间隔和学习率。

</details>

## 参考资料

- Mnih 等，DQN：[arXiv:1312.5602](https://arxiv.org/pdf/1312.5602)
- van Hasselt 等，Double DQN：[arXiv:1509.06461](https://arxiv.org/pdf/1509.06461)
- Hessel 等，Rainbow：[arXiv:1710.02298](https://arxiv.org/pdf/1710.02298)
- Gallici 等，PQN：[arXiv:2407.04811](https://arxiv.org/pdf/2407.04811)

---

上一篇：[时序差分与 Q 学习](q-learning.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[策略梯度](policy-gradient.md)
