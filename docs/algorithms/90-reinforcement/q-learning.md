# 时序差分与 Q 学习：不知道规则，边走边学

> **一句话**：不等一局结束，每走一步，就用“这一步的奖励加上下一个状态的估计”去修正上一个状态的估计。对动作价值这样做并取最大，就是 Q 学习。

- 家族：强化学习
- 时间：时序差分 1988，Q 学习 1989，双 Q 学习 2010
- 原文：[Sutton 与 Barto](http://incompleteideas.net/book/the-book-2nd.html)，第 5 至 7 章 · [Double Q-learning](https://proceedings.neurips.cc/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html)

## 要解决什么问题

[动态规划](mdp.md)需要知道转移概率。现实中没人告诉你“发券后有几成会回来”，只能真的去发，观察一条条经历 $(s,a,r,s')$。怎样从经历中学到 $V$ 和 $Q$？

## 推导

### 两种朴素的办法，各有毛病

目标都是让 $V(s)$ 逼近真实回报的期望，更新都是“往目标挪一点”：

```math
V(s_t)\leftarrow V(s_t)+\alpha\,[\,\text{目标}-V(s_t)\,]
```

| 方法 | 目标 | 偏差 | 方差 |
| --- | --- | --- | --- |
| 蒙特卡洛 | 走到底的真实回报 $G_t$ | 无 | 大，后面每一步的运气都算进来 |
| 时序差分 TD(0) | $r_t+\gamma V(s_{t+1})$ | 有，用了还不准的估计 | 小，只含一步的运气 |

时序差分用估计去更新估计，叫**自举**。括号里的差叫 TD 误差：

```math
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)
```

它的含义是“实际比预期好多少”。估计准确时， $\delta$ 的平均值为 0。

它为什么能收敛？贝尔曼方程说 $V^\pi(s)$ 正好是目标的期望，所以每次更新都是带噪声地执行一次动态规划。只要学习率逐渐减小（总和无穷、平方和有限）且每个状态都被反复访问，噪声会平均掉，误差则按 $\gamma$ 收缩。

### 折中：走 n 步再用估计

```math
G_t^{(n)}=r_t+\gamma r_{t+1}+\dots+\gamma^{n-1}r_{t+n-1}+\gamma^nV(s_{t+n})
```

$n=1$ 是 TD(0)， $n\to\infty$ 是蒙特卡洛。 $n$ 越大，偏差越小（剩下的估计被 $\gamma^n$ 缩小），方差越大。

[▶ 动图：走几步再更新](../../demos/ql-nstep.html)

1. 默认 $n=4$，10 局之后平均误差 0.21。
2. 换成 1，误差 0.31：右端的奖励每局只往回传一格左右。
3. 换成“走到底”，误差 0.73：同一个格子，这局走到右边、下局走到左边，目标来回跳。把学习率调小，它才会好一些。

### 从评估到控制：学 Q

只有 $V$ 还不会选动作，因为不知道每个动作通向哪里。所以直接学 $Q(s,a)$：

**SARSA**，用实际会做的下一个动作：

```math
Q(s,a)\leftarrow Q(s,a)+\alpha\big[r+\gamma Q(s',a')-Q(s,a)\big]
```

**Q 学习**，用下一步最好的动作：

```math
Q(s,a)\leftarrow Q(s,a)+\alpha\big[r+\gamma\max_{a'}Q(s',a')-Q(s,a)\big]
```

SARSA 学的是**当前这个（带探索的）策略**的价值，叫同策略。Q 学习学的是**最优策略**的价值，不管数据是谁产生的，叫异策略。这使 Q 学习可以反复使用旧数据，是 [DQN](dqn.md) 的前提。

**期望 SARSA** 介于两者之间，对下一个动作求期望而不抽样，方差更小：把 $Q(s',a')$ 换成 $\sum_{a'}\pi(a'\mid s')Q(s',a')$。

要持续访问所有动作，通常用 $\epsilon$ 贪心：以 $\epsilon$ 的概率随机选，否则选当前最好的。

[▶ 动图：悬崖边上的两种学法](../../demos/ql-cliff.html)

1. Q 学习走 13 步的最短路，紧贴悬崖；但训练时常被随机动作推下去，最近 50 局平均 −49 分。
2. 换成 SARSA，它绕远路走 17 步，训练得分 −22。
3. 把 $\epsilon$ 拉到 0，两者学到同一条路。差别完全来自“要不要把自己以后的失误算进去”。

### Q 学习的隐患：取最大会高估

每个 $Q$ 都带误差。对一组有噪声的数取最大，挑中的往往是**误差恰好为正**的那个：

```math
\mathbb E\big[\max_a\hat Q(a)\big]\ \ge\ \max_a\mathbb E\big[\hat Q(a)\big]
```

高估又会通过自举传给前面的状态。

**双 Q 学习**的办法是把“选”与“评”分开：维护两份估计，用 $Q_1$ 选动作，用 $Q_2$ 给它打分：

```math
Q_1(s,a)\leftarrow Q_1(s,a)+\alpha\big[r+\gamma\,Q_2\big(s',\arg\max_{a'}Q_1(s',a')\big)-Q_1(s,a)\big]
```

$Q_1$ 选中某个动作是因为它的误差偏正，但 $Q_2$ 的误差与此无关，偏差就没有被放大。

[▶ 动图：挑最大的，往往挑到运气最好的](../../demos/ql-maxbias.html)

所有动作的真实价值都是 0。每个动作试 10 次、共 64 个动作时，一组估计得出 0.74，两组估计得出 0.02。每个动作只试 1 次，高估达到 2.35。

## 图解

```mermaid
flowchart LR
    S["状态 s"] --> A["ε 贪心选动作 a"] --> E["环境给出 r 和 s'"]
    E --> D["TD 误差<br/>r + γ·下一步的估计 − Q(s,a)"]
    D --> U["Q(s,a) 往目标挪一点"]
    U --> A
    E --> S
```

## 手算例子

$\alpha=0.5,\gamma=0.9$。当前 $Q(s,\text{发})=2$， $Q(s',\text{发})=4,\ Q(s',\text{不发})=6$。在 $s$ 发券，得到 $r=-1$，到达 $s'$，下一个实际动作是随机探索到的“发”。

- SARSA：目标 $-1+0.9\times4=2.6$，更新为 $2+0.5\times0.6=2.3$。
- Q 学习：目标 $-1+0.9\times6=4.4$，更新为 $2+0.5\times2.4=3.2$。
- 期望 SARSA， $\epsilon=0.1$：下一步的期望 $0.95\times6+0.05\times4=5.9$，目标 $4.31$，更新为 $3.155$。

## 从零实现

代码包括三个实验：随机游走上的 $n$ 步比较、悬崖行走、最大化偏差。

```python
import numpy as np


# 一、19 个格子的随机游走：左右等概率，走出右端得 1，走出左端得 −1。比较 n 步 TD
def walk(n, alpha, eps=10, runs=200, N=19, seed=0):
    r = np.random.default_rng(seed)
    true = np.arange(-N + 1, N, 2) / (N + 1)
    err = 0
    for _ in range(runs):
        V = np.zeros(N + 2)
        for _ in range(eps):
            S = [N // 2 + 1]
            while 0 < S[-1] <= N:
                S.append(S[-1] + (1 if r.random() < 0.5 else -1))
            T = len(S) - 1
            rew = 1.0 if S[-1] > N else -1.0
            for t in range(T):
                G = rew if t + n >= T else V[S[t + n]]
                V[S[t]] += alpha * (G - V[S[t]])  # 只有最后一步有奖励，γ=1
            err += np.sqrt(((V[1:-1] - true) ** 2).mean())
    return err / runs / eps


print("n 步 TD 的平均误差（10 局内）    α = 0.05   0.1    0.2    0.4    0.8")
for n in (1, 2, 4, 8, 16, 10**6):
    print(
        "蒙特卡洛" if n > 999 else f"n={n:<6}", *[f"{walk(n, a):.3f}" for a in (0.05, 0.1, 0.2, 0.4, 0.8)], sep="   "
    )


# 二、悬崖：Q 学习与 SARSA
def cliff(kind, eps=0.1, alpha=0.5, episodes=500, runs=30):
    H, W = 4, 12
    D = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    on, gr, fall = 0.0, 0.0, 0.0

    def step(s, a):
        x, y = min(max(s[0] + D[a][0], 0), H - 1), min(max(s[1] + D[a][1], 0), W - 1)
        return ((3, 0), -100.0, False) if x == 3 and 0 < y < W - 1 else ((x, y), -1.0, (x, y) == (3, W - 1))

    for k in range(runs):
        r = np.random.default_rng(k)
        Q = np.zeros((H, W, 4))
        act = lambda s: int(r.integers(4)) if r.random() < eps else int(r.choice(np.flatnonzero(Q[s] == Q[s].max())))
        for ep in range(episodes):
            s, a, done, G, t = (3, 0), None, False, 0.0, 0
            a = act(s)
            while not done and t < 1000:
                n, rew, done = step(s, a)
                b = act(n)
                nxt = (
                    0.0
                    if done
                    else (
                        Q[n].max()
                        if kind == "Q"
                        else Q[n][b] if kind == "SARSA" else (1 - eps) * Q[n].max() + eps * Q[n].mean()
                    )
                )
                Q[s][a] += alpha * (rew + nxt - Q[s][a])
                s, a = n, b if kind == "SARSA" else act(n)
                G += rew
                t += 1
                fall += (rew < -50) and ep >= episodes - 100
            on += G if ep >= episodes - 100 else 0
        s, G, t = (3, 0), 0.0, 0
        done = False
        while not done and t < 100:
            s, rew, done = step(s, int(Q[s].argmax()))
            G += rew
            t += 1
        gr += G
    return on / runs / 100, fall / runs, gr / runs


print("悬崖：训练时每局得分 / 最后 100 局掉崖次数 / 关掉探索后的得分")
for e in (0.01, 0.1, 0.3):
    print(
        f"ε={e}",
        *[
            f"{n} {a:.0f} / {b:.1f} / {c:.0f}"
            for n, k in (("Q 学习", "Q"), ("SARSA", "SARSA"), ("期望 SARSA", "E"))
            for a, b, c in [cliff(k, e)]
        ],
        sep="    ",
    )


# 三、最大化偏差：起点可以直接结束得 0，或走到 B，B 的每个动作奖励都是 N(−0.1, 1)
def bias(double, m=10, episodes=300, runs=2000, alpha=0.1, eps=0.1):
    r = np.random.default_rng(0)
    left = np.zeros(episodes)
    QA, QB = np.zeros((2, runs, 2)), np.zeros((2, runs, m))
    i = np.arange(runs)
    for ep in range(episodes):
        q = QA.sum(0) if double else QA[0]
        a = np.where(
            r.random(runs) < eps,
            r.integers(2, size=runs),
            np.where(q[:, 0] == q[:, 1], r.integers(2, size=runs), q.argmax(1)),
        )
        left[ep] = (a == 1).mean()  # 动作 1：走到 B
        q = QB.sum(0) if double else QB[0]
        b = np.where(r.random(runs) < eps, r.integers(m, size=runs), (q + 1e-9 * r.random(q.shape)).argmax(1))
        rew = r.normal(-0.1, 1, runs)
        c = r.integers(2, size=runs) if double else np.zeros(runs, int)
        tgt = QB[1 - c, i, QB[c, i].argmax(1)] if double else QB[0].max(1)
        w = a == 1
        QA[c[w], i[w], 1] += alpha * (tgt[w] - QA[c[w], i[w], 1])
        QB[c[w], i[w], b[w]] += alpha * (rew[w] - QB[c[w], i[w], b[w]])
    return left


for m in (2, 10, 50):
    a, b = bias(False, m), bias(True, m)
    print(
        f"B 有 {m:2d} 个动作，选错的比例（最优 5%）  Q 学习 第 100 局 {a[95:105].mean()*100:.0f}% 第 300 局 {a[-10:].mean()*100:.0f}%   双 Q 学习 {b[95:105].mean()*100:.0f}% / {b[-10:].mean()*100:.0f}%"
    )
```

## 关键参数实验

**步数与学习率**，19 个格子的随机游走，前 10 局的平均误差：

| $n$ | $\alpha=0.05$ | 0.1 | 0.2 | 0.4 | 0.8 |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.526 | 0.506 | 0.471 | 0.413 | 0.346 |
| 2 | 0.506 | 0.470 | 0.406 | 0.312 | 0.319 |
| 4 | 0.473 | 0.413 | 0.323 | **0.266** | 0.391 |
| 8 | 0.427 | 0.348 | 0.280 | 0.318 | 0.475 |
| 16 | 0.385 | 0.324 | 0.327 | 0.418 | 0.573 |
| 蒙特卡洛 | 0.504 | 0.558 | 0.634 | 0.710 | 0.780 |

中等的 $n$ 最好，而且 $n$ 越大，适合的学习率越小，因为要靠小步长来压住方差。

**悬崖上的探索率**，格内是“训练时每局得分 / 关掉探索后的得分”：

| $\epsilon$ | Q 学习 | SARSA | 期望 SARSA |
| --- | --- | --- | --- |
| 0.01 | −16 / **−13** | −17 / −18 | −16 / −13 |
| 0.1 | −50 / **−13** | −27 / −31 | **−20** / −15 |
| 0.3 | −203 / **−13** | −66 / −61 | **−39** / −17 |

如果训练本身就在真实用户身上进行，训练得分才是代价，应选期望 SARSA。如果在模拟器里训练、上线时关掉探索，Q 学习更好。

**动作数与高估**，真正的最优是几乎不去陷阱状态（选错比例 5%，来自探索）：

| 陷阱里的动作数 | Q 学习，第 100 局 | 第 300 局 | 双 Q 学习，第 100 / 300 局 |
| --- | --- | --- | --- |
| 2 | 10% | 8% | 9% / 7% |
| 10 | 45% | 11% | 9% / 7% |
| 50 | **95%** | 75% | 9% / 7% |

动作越多高估越厉害。推荐有成千上万个候选，这个问题会非常突出。

## 致命三角

表格形式的 Q 学习有收敛保证。下面三样同时出现时，保证就没有了，数值可能发散到无穷：

1. **函数近似**：用网络代替表格，改一个状态会牵动其他状态。
2. **自举**：目标里含有自己的估计。
3. **异策略**：训练数据的分布与正在学的策略不一致。

[DQN](dqn.md) 三样俱全，它的两项主要发明都是为了在这里站稳。

## 注意

1. **终止状态的未来价值是 0**。忘了这一条，价值会一路涨上去。
2. **“超时”不等于“终止”**。因为观察窗口到期而截断的，仍应加上下一个状态的估计。用户数据里两者很容易混淆。
3. **状态少于几千个时，表格方法稳定又好解释**，先试它。
4. **用历史日志跑 Q 学习会严重高估**没发生过的动作，要用[离线强化学习](../70-decision/offline-rl.md)。

## 在谱系中的位置

它是[动态规划](mdp.md)的抽样版本。用网络代替表格就是 [DQN](dqn.md)；只学 $V$ 再直接改进策略，就是[策略梯度](policy-gradient.md)里的评论家； $n$ 步回报的加权平均就是那里的 GAE。

## 自测

1. 为什么 Q 学习可以用旧策略的数据，SARSA 不可以？
2. TD(0) 有偏差，为什么最后仍然会收敛到正确答案？
3. 蒙特卡洛在什么情况下优于时序差分？

<details>
<summary>参考答案</summary>

1. Q 学习的目标只用到 $(s,a,r,s')$ 和对所有动作取最大，与当时谁在决策无关。SARSA 的目标含有实际的下一个动作，学到的是产生数据的那个策略的价值。
2. 偏差来自 $V(s')$ 不准。随着训练， $V(s')$ 自己也在变准，偏差随之消失；唯一的不动点是贝尔曼方程的解。
3. 状态看不全、马尔可夫性不成立时，自举会把错误的估计当真，蒙特卡洛只用真实回报，不受影响。每局很短时，它的方差也不大。

</details>

## 参考资料

- Sutton 与 Barto，第 5 至 7 章：[在线全文](http://incompleteideas.net/book/the-book-2nd.html)
- van Hasselt，双 Q 学习（NeurIPS 2010）：[论文页](https://proceedings.neurips.cc/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html)

---

上一篇：[贝尔曼方程与动态规划](mdp.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[DQN](dqn.md)
