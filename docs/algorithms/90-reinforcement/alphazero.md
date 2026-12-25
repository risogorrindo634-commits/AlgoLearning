# MCTS 与 AlphaZero：先在脑中推演，再落子

> **一句话**：规则已知时，可以在脑中模拟。搜索树把次数集中到有希望的走法上；网络提供直觉，搜索纠正直觉，再用纠正后的结果训练网络，如此循环。

- 家族：强化学习
- 时间：UCT 2006，AlphaGo 2016，AlphaZero 2017（2018 年发表于 Science）
- 原文：[AlphaZero](https://arxiv.org/pdf/1712.01815)

## 要解决什么问题

[动态规划](mdp.md)要遍历所有状态。围棋的局面数约为 $10^{170}$，不可能。但下棋时并不需要知道每个局面的价值，只要知道**眼前这个局面**该走哪一步。

所以把算力全部用在当前局面附近，往后推演。问题变成：推演的次数有限，应该花在哪几步上？这正是[老虎机](bandits.md)的问题。

## 推导

### 蒙特卡洛树搜索

树的每个节点是一个局面，每条边 $(s,a)$ 记录访问次数 $N$ 和平均价值 $Q$。一次模拟分四步：

1. **选择**：从根出发，每层选得分最高的边，直到走出树外。
2. **展开**：把新局面加进树。
3. **估值**：估计新局面有多好。传统做法是随机走到终局看输赢。
4. **回传**：把结果沿路加回去。双方轮流走，所以**每上一层变一次号**。

模拟几百次之后，选访问次数最多的那一步。

### 选择公式

UCT 把 UCB1 直接用在每个节点上。AlphaZero 用的是带先验的版本 PUCT：

```math
a=\arg\max_a\ \Big[Q(s,a)+c\,P(s,a)\,\frac{\sqrt{\sum_bN(s,b)}}{1+N(s,a)}\Big]
```

三股力量： $Q$ 是目前的结果； $P$ 是网络的直觉，决定先试谁；分母让试得多的让位给试得少的。与 UCB 相比，探索项按 $1/N$ 而不是 $1/\sqrt N$ 衰减，试够之后几乎完全由 $Q$ 说了算。

[▶ 动图：选择公式里的三股力量](../../demos/az-puct.html)

1. 先验偏向甲（真实价值只有 0.1），丙才是最好的（0.5）。播放，开头次数都给了甲，之后逐渐转向丙，300 次后丙占 67%。
2. $c=0$，第一个得到正分的乙被一直选下去，100% 走错。
3. $c=10$，先验压倒一切，300 次后甲仍是最多的。

[▶ 动图：每次模拟，搜索树长出一点](../../demos/az-tree.html)

1. 对方已有两子连线，必须去堵。播放后 400 次模拟有 85% 集中到正确的一格。
2. 改成 $c=0$，搜索认定了错误的一格，再没试过别的。
3. 先验换成“猜错了”，仍有 87% 找到正确的一步：**搜索能纠正错误的直觉**。

### 为什么访问次数是更好的策略

搜索结束后，令 $\pi(a\mid s)\propto N(s,a)^{1/\tau}$。这个分布综合了网络的直觉和几百次推演的结果，通常比网络自己的 $P$ 强。这就是**策略改进**，与[动态规划](mdp.md)里“照着 Q 挑最大”起同样的作用，只是用搜索来完成。

### 自我对弈形成闭环

一个网络，两个输出： $(p,v)=f_\theta(s)$， $p$ 是落子概率， $v$ 是对输赢的估计。

- 用 $v$ 代替随机走到终局，估值又快又准。
- 用搜索后的 $\pi$ 当 $p$ 的标签：**让直觉学会推演的结论**。
- 用最终输赢 $z$ 当 $v$ 的标签。

```math
L=(z-v)^2-\pi^\top\log p+c\|\theta\|^2
```

直觉更准，搜索就更深更准；搜索更准，标签就更好。没有用到任何人类棋谱。

防止自我对弈陷入单一套路，有两个措施：根节点的先验混入 25% 的 Dirichlet 噪声；每局的前若干步按访问次数抽样，而不总是取最大。

## 图解

```mermaid
flowchart LR
    N["网络 f：<br/>落子概率 p，价值 v"] --> M["MCTS：<br/>每步几百次模拟"]
    M --> P["访问次数分布 π"]
    P -->|"按 π 落子"| G["自我对弈到终局，得到 z"]
    G --> D["数据：(局面, π, z)"]
    P --> D
    D -->|"p 学 π，v 学 z"| N
```

## 手算例子

某节点有三步棋， $c=1.5$，总次数 $10+5+1=16$，开方为 4。

| 走法 | 先验 $P$ | 次数 $N$ | 平均价值 $Q$ | 探索项 | 总分 |
| --- | --- | --- | --- | --- | --- |
| A | 0.6 | 10 | 0.10 | $1.5\times0.6\times4/11=0.327$ | 0.427 |
| **B** | 0.3 | 5 | 0.30 | $1.5\times0.3\times4/6=0.300$ | **0.600** |
| C | 0.1 | 1 | 0.00 | $1.5\times0.1\times4/2=0.300$ | 0.300 |

选 B。假设这次模拟在 B 的下一层展开新局面，网络认为对**轮到走的一方（对手）** $v=0.4$。回传给 B 时变号，得 $-0.4$，于是 $Q_B$ 更新为 $(5\times0.3-0.4)/6=0.183$， $N_B=6$。

## 从零实现

井字棋足够小，可以穷举出每个局面的真值，因此能准确统计“坏棋”的比例，即走了一步使结果变差的棋。网络只有一层隐藏层，反向传播手写，不依赖深度学习框架。

```python
import numpy as np, sys
from functools import lru_cache

WIN = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def result(b):  # b：长 9 的元组，1 是轮到走的一方，−1 是对手。返回刚走完的结果
    if any(b[i] == b[j] == b[k] == -1 for i, j, k in WIN):
        return -1.0  # 对手刚连成三子，我方输
    return 0.0 if 0 not in b else None


def play(b, a):
    b = list(b)
    b[a] = 1
    return tuple(-v for v in b)  # 走一步并交换视角


@lru_cache(None)
def solve(b):
    r = result(b)
    return r if r is not None else max(-solve(play(b, a)) for a in range(9) if b[a] == 0)  # 穷举得到的真值


class MCTS:
    def __init__(s, evaluate, c=1.5, noise=0.0, rng=None):
        s.f, s.c, s.noise, s.r = evaluate, c, noise, rng or np.random.default_rng(0)
        s.P, s.N, s.W = {}, {}, {}

    def search(s, b, root=False):  # 返回当前局面对“轮到走的一方”的价值
        r = result(b)
        if r is not None:
            return r
        if b not in s.P:  # 展开叶子：用网络或随机对局给出先验和价值
            p, v = s.f(b)
            p = np.where(np.array(b) == 0, p, 0)
            s.P[b], s.N[b], s.W[b] = p / p.sum(), np.zeros(9), np.zeros(9)
            return v
        P, N, W = s.P[b], s.N[b], s.W[b]
        if root and s.noise:
            legal = np.array(b) == 0
            d = np.zeros(9)
            d[legal] = s.r.dirichlet([1.0] * legal.sum())
            P = (1 - s.noise) * P + s.noise * d
        u = W / np.maximum(N, 1) + s.c * P * np.sqrt(N.sum() + 1e-8) / (1 + N)
        u[np.array(b) != 0] = -9
        a = int(u.argmax())  # PUCT 公式
        v = -s.search(play(b, a))
        N[a] += 1
        W[a] += v
        return v  # 回传时每层变号

    def policy(s, b, sims):
        [s.search(b, True) for _ in range(sims)]
        return s.N[b] / s.N[b].sum()


rng = np.random.default_rng(0)


def rollout(b):
    k = 1.0
    while (r := result(b)) is None:
        b = play(b, int(rng.choice([i for i in range(9) if b[i] == 0])))
        k = -k
    return k * r


uniform = lambda b: (np.ones(9), rollout(b))


def match(f, n=100):  # 对手随机落子；统计输的次数，以及选中非最优着法的比例
    lose = bad = tot = 0
    for g in range(n):
        b, me = (0,) * 9, g % 2 == 0
        while (r := result(b)) is None:
            if me:
                a = f(b)
                tot += 1
                bad += -solve(play(b, a)) < solve(b)
            else:
                a = int(rng.choice([i for i in range(9) if b[i] == 0]))
            b = play(b, a)
            me = not me
        lose += r == -1 and me
    return lose, bad / tot * 100


class Net:  # 一层隐藏层，两个头：落子概率 p 与价值 v，手写反向传播
    def __init__(s, h=64, seed=0):
        r = np.random.default_rng(seed)
        s.w = [
            r.normal(size=(18, h)) / 18**0.5,
            np.zeros(h),
            r.normal(size=(h, 9)) * 0.01,
            np.zeros(9),
            r.normal(size=(h, 1)) * 0.01,
            np.zeros(1),
        ]
        s.m = [0 * w for w in s.w]
        s.v = [0 * w for w in s.w]
        s.t = 0

    def enc(s, B):
        B = np.asarray(B)
        return np.concatenate([B == 1, B == -1], -1).astype(float)

    def fwd(s, X):
        h = np.maximum(X @ s.w[0] + s.w[1], 0)
        z = h @ s.w[2] + s.w[3]
        p = np.exp(z - z.max(-1, keepdims=True))
        return h, p / p.sum(-1, keepdims=True), np.tanh(h @ s.w[4] + s.w[5])[..., 0]

    def __call__(s, b):
        _, p, v = s.fwd(s.enc(b))
        return p + 1e-6, v

    def step(s, B, Pi, Z, lr=3e-3):  # 损失 = (z − v)² − πᵀ log p
        X = s.enc(B)
        h, p, v = s.fwd(X)
        n = len(X)
        dz = (p - Pi) / n
        dv = (2 * (v - Z) * (1 - v**2) / n)[:, None]
        dh = (dz @ s.w[2].T + dv @ s.w[4].T) * (h > 0)
        G = [X.T @ dh, dh.sum(0), h.T @ dz, dz.sum(0), h.T @ dv, dv.sum(0)]
        s.t += 1
        for w, g, m, u in zip(s.w, G, s.m, s.v):
            m += 0.1 * (g - m)
            u += 0.001 * (g * g - u)
            w -= lr * m / (1 - 0.9**s.t) / (np.sqrt(u / (1 - 0.999**s.t)) + 1e-8)


def alphazero(iters=30, games=20, sims=30, noise=0.25, seed=0, log=True):
    net, buf, r = Net(seed=seed), [], np.random.default_rng(seed)
    for it in range(iters + 1):
        if log and it in (0, 5, 10, 20, 30):
            f = lambda b: int(np.where(np.array(b) == 0, net(b)[0], -1).argmax())
            t = lambda b: int(MCTS(net).policy(b, 30).argmax())
            a, c = match(f, 200), match(t, 100)
            print(
                f"第 {it:2d} 轮  只用网络：200 局输 {a[0]}，坏棋 {a[1]:.1f}%    网络 + 30 次搜索：100 局输 {c[0]}，坏棋 {c[1]:.1f}%",
                flush=True,
            )
        for _ in range(games):
            b, hist, T = (0,) * 9, [], MCTS(net, noise=noise, rng=r)
            while (z := result(b)) is None:
                pi = T.policy(b, sims)
                hist.append((b, pi))
                b = play(
                    b, int(r.choice(9, p=pi)) if len(hist) < 4 else int(pi.argmax())
                )  # 前几步按访问次数抽样，之后取最多
            for s_, pi in reversed(hist):
                z = -z
                buf.append((s_, pi, z))  # 终局结果作为每个局面的标签
        buf = buf[-6000:]
        for _ in range(60):
            i = r.integers(len(buf), size=64)
            net.step(*map(np.array, zip(*[buf[k] for k in i])))
    return net


if __name__ == "__main__":
    print("空棋盘的真值", solve((0,) * 9))
    print("纯 MCTS（随机对局估值）对随机落子的对手，100 局")
    for n in (5, 20, 100, 400):
        print(
            f"  每步 {n:3d} 次模拟：输 {(m := match(lambda b: int(MCTS(uniform).policy(b, n).argmax()), 100 if n < 400 else 40))[0]} 局，坏棋 {m[1]:.1f}%",
            flush=True,
        )
    b = (1, 1, 0, -1, -1, 0, 0, 0, 0)
    T = MCTS(uniform)
    print("己方两子连线、下一步可赢：100 次模拟的访问分布", (T.policy(b, 100) * 100).round().astype(int))
    b = (0, 0, 0, -1, -1, 0, 1, 0, 0)
    T = MCTS(uniform)
    print("对方两子连线、必须堵 5 号位：访问分布      ", (T.policy(b, 200) * 100).round().astype(int))
    print(
        "探索系数 c（每步 50 次模拟）的坏棋比例",
        {
            c: round(match(lambda b: int(MCTS(uniform, c).policy(b, 50).argmax()), 100)[1], 1)
            for c in (0.0, 0.3, 1.5, 5.0, 50.0)
        },
    )
    print("自我对弈训练")
    alphazero()
    print("根节点不加噪声、每步 30 次模拟")
    alphazero(noise=0.0)
```

## 关键参数实验

**每步模拟几次**，不用网络，随机对局估值，对手随机落子：

| 每步模拟次数 | 5 | 20 | 100 | 400 |
| --- | --- | --- | --- | --- |
| 输掉的局数 | 23 / 100 | 9 / 100 | 3 / 100 | 0 / 40 |
| 坏棋比例 | 30.4% | 20.9% | 9.5% | 5.3% |

**探索系数**，每步 50 次模拟的坏棋比例：

| $c$ | 0 | 0.3 | 1.5 | 5 | 50 |
| --- | --- | --- | --- | --- | --- |
| 坏棋 | 24.8% | 15.6% | **14.8%** | 14.9% | 22.7% |

两端都差，中间很宽的一段几乎一样好。

**自我对弈训练**，每轮 20 局，每步 30 次模拟：

| 轮数 | 只用网络，坏棋（200 局输） | 网络 + 30 次搜索，坏棋（100 局输） |
| --- | --- | --- |
| 0 | 40.5%（83） | 18.6%（7） |
| 5 | 25.0%（35） | 13.7%（5） |
| 10 | 20.3%（20） | 9.1%（3） |
| 20 | 15.3%（16） | 6.4%（2） |
| **30** | **11.9%（3）** | **2.4%（0）** |

- 训练好的网络配 30 次搜索（2.4%），胜过没有网络的 400 次搜索（5.3%）。**好的直觉能替代十倍以上的推演。**
- 任何时候，加上搜索都比只用网络好得多，差距正是下一轮的学习目标。
- 去掉根节点噪声，只用网络的坏棋率相近（11.6%），加搜索是 6.2%，比有噪声的 2.4% 差。这里只跑了一个种子，差距只能作参考。

## 实验结论

- 每步 800 次模拟，训练 70 万步，每批 4096 个局面。训练 9 小时下国际象棋、12 小时下将棋、34 小时下围棋。
- 国际象棋对 Stockfish，100 局 28 胜 72 和 0 负；将棋对 Elmo，90 胜 2 和 8 负；围棋对 AlphaGo Zero，60 胜 40 负。
- AlphaZero 每秒只看 8 万个局面，Stockfish 看 7000 万个。少将近一千倍，靠的是把算力花在值得看的地方。
- 三种棋用同一套超参数，只有根节点噪声按平均合法着法数调整：国际象棋 0.3、将棋 0.15、围棋 0.03。
- 训练动用了 5000 个第一代 TPU 生成对局，这个规模一般团队无法复现。论文与 Stockfish 比赛的设定（固定每步一分钟等）也曾受到质疑。

## 注意

1. **前提是能准确模拟**。规则不知道时，要先学一个模型，在模型里搜索。[世界模型](../50-world-models/README.md)家族走的就是这条路。
2. **最常见的错误是忘记变号**。每上一层都要换到另一方的视角。单人问题则不变号，还要加上每步的奖励和折扣。
3. **推理很贵**。每次决策要跑几百次网络。可以离线搜索，再把结果蒸馏成一个只需前向一次的网络。
4. **不只能下棋**。凡是规则明确、动作离散、能算出最终得分的问题都适用，例如排班、装箱、化学合成路线。用户行为没有可靠的模拟器，通常不适用。

## 在谱系中的位置

选择公式来自[老虎机](bandits.md)的 UCB，“评估—改进”的循环来自[策略迭代](mdp.md)，策略与价值两个头来自[演员—评论家](policy-gradient.md)。把真实规则换成学来的模型，就进入[世界模型](../50-world-models/README.md)，[MuZero](../50-world-models/muzero.md) 就是这样做的，[TD-MPC2](../50-world-models/td-mpc2.md) 也是“学模型，再在里面规划”。

## 自测

1. 为什么最后选访问次数最多的，而不选平均价值最高的？
2. 用网络的 $v$ 代替随机对局，有什么得失？
3. 如果根节点不加噪声，先验又很自信，会发生什么？

<details>
<summary>参考答案</summary>

1. 只访问过一两次的走法，平均价值可能碰巧很高。访问次数多说明它长期保持了高分，更可靠。
2. 得到的是方差小、速度快，而且能评估随机对局看不出的局面；失去的是无偏，网络有系统性的错误时，搜索会被误导，要靠终局的真实结果慢慢纠正。
3. 搜索几乎只看先验推荐的走法，标签又强化了先验，永远发现不了更好的走法。

</details>

## 参考资料

- Silver 等，AlphaZero：[arXiv:1712.01815](https://arxiv.org/pdf/1712.01815)
- Sutton 与 Barto，第 8.11 节蒙特卡洛树搜索：[在线全文](http://incompleteideas.net/book/the-book-2nd.html)

---

上一篇：[多臂老虎机](bandits.md) ｜ [返回目录](../../../README.md)
