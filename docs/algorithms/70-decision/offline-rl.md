# 离线强化学习：CQL 与 IQL，只靠旧日志学会连续决策

> **一句话**：从旧日志里学“一连串动作怎样安排最好”，最大的危险是相信那些从没试过、只是看起来很美的动作。CQL 主动压低它们，IQL 干脆从不过问它们。

- 家族：从预测到决策
- 时间：CQL 2020；IQL 2021
- 原文：[Conservative Q-Learning](https://arxiv.org/abs/2006.04779) · [Implicit Q-Learning](https://arxiv.org/abs/2110.06169)

通用的强化学习基础在[贝尔曼方程与动态规划](../90-reinforcement/mdp.md)和 [Q 学习](../90-reinforcement/q-learning.md)两篇，这里只讲“不能与环境交互”带来的新问题。

## 要解决什么问题

触达用户很少是一次性的。今天发券，用户会活跃，也会学会等券；连发三天消息，第四天就可能退订。要优化的是**一段时间的总效果**，而不是当天的点击。

把它写成连续决策：状态 $s$（用户近况），动作 $a$（怎样触达），奖励 $r$（当天的价值），然后进入下一个状态 $s'$。 $Q(s,a)$ 表示“现在做 $a$，之后一直做得最好”的累计价值，满足：

```math
Q(s,a)=r+\gamma\max_{a'}Q(s',a')
```

在线强化学习可以一边学一边试：高估了某个动作，试一次就会发现不对。**离线时没有这个机会**，手里只有旧策略留下的日志 $D$。

## 推导

### 第一步：为什么直接套用 Q 学习会失败

问题出在 $\max_{a'}$。日志里没有出现过的动作，价值全靠网络外推，有高有低。取最大时，**恰好会挑中被高估得最厉害的那个**。这个高估值又成为上一个状态的学习目标，再被取一次最大，一步步放大。

[▶ 动图：没试过的动作，为什么总显得最好](../../demos/orl-ood.html)

1. 默认用普通 Q 学习。25 轮之后它选中了从没试过的动作 6，自己以为值 5.52，实际上天天这样做只值 1.50。
2. 把“外推误差”调到 0，它立刻选对了动作 3。**算法没有错，错在相信了没有证据的估计**。
3. 切换到 CQL 或 IQL，外推误差不变，两者都选中动作 3，实际值 4.00。

解决办法分两条路：压低没见过的动作，或者根本不查询它们。

### 第二步：CQL，主动压低

在普通的时序差分误差之外，加一项惩罚：把所有动作的 $Q$ 往下压，再把日志里出现过的抬回来：

```math
\min_Q\;\alpha\,E_{s\sim D}\Big[\log\sum_a e^{Q(s,a)}-E_{a\sim\pi_0}[Q(s,a)]\Big]+\frac12E_D\Big[\big(Q-(r+\gamma\,\bar Q)\big)^2\Big]
```

第一项从哪里来？本意是“找一个让 $Q$ 看起来最大的动作分布 $\mu$，把它的平均价值压下去”：

```math
\max_\mu\;E_{a\sim\mu}[Q(s,a)]+\mathcal H(\mu)
```

加上熵 $\mathcal H(\mu)$ 之后，最优的 $\mu$ 正比于 $e^Q$，代回去恰好就是 $\log\sum_ae^Q$。对它求梯度更直观：

```math
\frac{\partial}{\partial Q(s,a)}\Big[\log\sum_{a}e^{Q}-E_{\pi_0}[Q]\Big]=\underbrace{\frac{e^{Q(s,a)}}{\sum_{a'}e^{Q(s,a')}}}_{\text{看起来有多好}}-\underbrace{\pi_0(a\mid s)}_{\text{日志里有多常见}}
```

**看起来好、日志里却少见的动作被压低，反之被抬高**。论文证明， $\alpha$ 足够大时，学到的策略价值是真实价值的**下界**，所以叫“保守”。代价是 $\alpha$ 太大时，方法会退化成模仿旧策略。

### 第三步：IQL，从不查询没见过的动作

IQL 的想法是：只在日志出现过的动作里找最好的。但直接取最大有两个麻烦：每个状态往往只有一两条记录；结果带有运气，最大值会把好运当成本事。

于是用**期望分位数**代替最大值。对日志里的动作，学一个状态价值 $V(s)$：

```math
L_V=E_{(s,a)\sim D}\big[L_2^\tau\big(Q(s,a)-V(s)\big)\big],\qquad L_2^\tau(u)=\lvert\tau-\mathbb 1(u<0)\rvert\,u^2
```

$\tau=0.5$ 就是普通平方误差， $V$ 等于平均值； $\tau$ 接近 1 时，低估的代价远大于高估， $V$ 会被推向日志里最好的动作。

[▶ 动图：期望分位数：τ 越大，越靠近最好的动作](../../demos/orl-expectile.html)

1. 默认 $\tau=0.9$， $V$ 从平均值 1.78 升到 2.84，日志里的最大值是 3.89。
2. 把 $\tau$ 调到 0.99，升到 3.54；调回 0.5，停在 1.78。右图是整条关系曲线。
3. 勾选“混入一次碰巧的高分”，再把 $\tau$ 调到 0.97， $V$ 冲到 5.35。**τ 太大时，运气会被当成本事**。

有了 $V$，更新 $Q$ 时就不需要 $\max$：

```math
L_Q=E_{(s,a,s')\sim D}\big[\big(r+\gamma V(s')-Q(s,a)\big)^2\big]
```

整个过程只用到日志里的 $(s,a,r,s')$。最后取出策略，用带权重的模仿：

```math
L_\pi=-E_{(s,a)\sim D}\big[e^{\beta(Q(s,a)-V(s))}\log\pi(a\mid s)\big]
```

比平均水平好的动作，权重成倍增加； $\beta=0$ 时就是照抄旧策略。

### 第四步：为什么能拼出没人走过的好路

$V(s')$ 汇总的是**所有经过 $s'$ 的轨迹**，不管它们从哪里来。甲走好了前半程，乙走好了后半程，两人的经历就能接起来。这叫**拼接**，是它与单纯模仿的根本区别。

[▶ 动图：把零散的好片段拼成一条路](../../demos/orl-grid.html)

1. 默认 1000 条完全随机的轨迹，IQL 取 $\tau=0.7$。价值从终点一格一格传回来，最后路线走通，实际得 4.64，最优是 4.72。
2. 切到“只评估旧策略”。起点附近的价值只有 0.05，差别被噪声淹没，走不到终点。
3. 切到 $\tau=0.99$，自己以为值 7.78，实际是 0。切到普通 Q 学习，自己以为值 10.88，超过了总奖励 10，实际也是 0。
4. 把轨迹减到 100 条， $\tau=0.7$ 也只能得 0.93。

## 图解

```mermaid
flowchart TB
    D["旧日志 (s, a, r, s′)"] --> Q["更新 Q(s, a)"]
    Q --> P{"下一状态的价值怎么取"}
    P -->|"所有动作取最大"| N["普通 Q 学习<br/>选中被高估的动作"]
    P -->|"取最大，但先压低<br/>没见过的动作"| C["CQL"]
    P -->|"只看日志里的动作<br/>取期望分位数"| I["IQL"]
    N -.->|"误差循环放大"| Q
    C --> Q
    I --> Q
    I --> W["按优势加权模仿<br/>得到策略"]
    C --> A["直接选 Q 最大的动作"]
```

## 手算例子

**期望分位数**。某个状态的日志里有 3 个动作， $Q=1,2,6$，取 $\tau=0.9$。猜测 $V$ 落在 2 与 6 之间，则 6 的权重是 0.9，1 和 2 的权重都是 0.1：

```math
V=\frac{0.9\times6+0.1\times1+0.1\times2}{0.9+0.1+0.1}=5.18
```

5.18 确实在 2 与 6 之间，猜测成立。平均值是 3，最大值是 6。

**CQL 的一步**。3 个动作 $Q=[2,2,4]$，第 3 个从没出现过，前两个各占一半。 $e^Q=[7.39,7.39,54.6]$，归一化后是 $[0.11,0.11,0.79]$。梯度为 $[0.11-0.5,\;0.11-0.5,\;0.79-0]=[-0.39,-0.39,+0.79]$。沿负梯度走，前两个上升，第三个下降，正是想要的效果。

## 从零实现

下面在 8×8 迷宫里比较五种做法。12 个动作对应 4 个方向，每步 10% 概率走偏，奖励带噪声。 $Q$ 的初值随机，没见过的动作永远保持这个随机值，相当于神经网络的外推误差。

```python
import numpy as np
MAZE = ["S..#....", ".#.#.##.", ".#...#..", ".####.#.", "......#.", ".##.#...", "...#..#.", "#....#.G"]   # 走到 G 得 10 分并结束
G, S, A = 8, 64, 12; MOVE = [(-1, 0), (1, 0), (0, -1), (0, 1)]; START, GOAL, gam, slip = 0, 63, .95, .1
def land(s, a):                                                           # 12 个动作：4 个方向，每个方向有 3 种等价的走法，数据因此更稀疏
    y, x = divmod(s, G); v, u = y + MOVE[a % 4][0], x + MOVE[a % 4][1]; return s if not (0 <= v < G and 0 <= u < G) or MAZE[v][u] == "#" else v * G + u
P = np.zeros((S, A, S))
for s in range(S):
    for a in range(A):
        P[s, a, land(s, a)] += 1 - slip
        for b in range(4): P[s, a, land(s, b)] += slip / 4                # 10% 概率随机走
P[GOAL] = 0; R = 10. * P[:, :, GOAL]
def evaluate(pi): return np.linalg.solve(np.eye(S) - gam * np.einsum("sa,san->sn", pi, P), (pi * R).sum(1))[START]
V = np.zeros(S)
for _ in range(500): V = (R + gam * P @ V).max(1)
Qstar = R + gam * P @ V

def collect(good, rand, r, T=60, noise=.5):                               # 返回计数、平均奖励和经验转移；奖励带噪声
    N, Rs, C = np.zeros((S, A)), np.zeros((S, A)), np.zeros((S, A, S))
    for k in range(good + rand):
        s = START
        for _ in range(T):
            a = Qstar[s].argmax() if k < good else r.integers(A); n = r.choice(S, p=P[s, a]); N[s, a] += 1; Rs[s, a] += 10. * (n == GOAL) + noise * r.normal(); C[s, a, n] += 1; s = n
            if s == GOAL: break
    M = np.maximum(N, 1); return N, Rs / M, (C / M[:, :, None]).reshape(S * A, S)

def fit(D, how, r, tau=.9, alpha=1., it=600, init=2.):
    N, Rh, Ph = D; seen = N > 0; any_ = seen.any(1); beta = N / np.maximum(N.sum(1, keepdims=True), 1); Vs = np.zeros(S)
    Q = init * r.normal(size=(S, A))                                      # 初值带随机误差：没见过的动作永远得不到纠正，相当于网络的外推误差
    for _ in range(it):
        if how == "一步": Vs = (beta * Q).sum(1)                            # 只评估旧策略
        elif how == "IQL": u = Q - Vs[:, None]; w = beta * np.where(u > 0, tau, 1 - tau); Vs = np.where(any_, (w * Q).sum(1) / np.maximum(w.sum(1), 1e-9), 0)   # 期望分位数的不动点迭代，只用数据里的动作
        else: Vs = Q.max(1)                                                 # 朴素 Q 学习与 CQL 都取最大
        Vs = Vs * (np.arange(S) != GOAL); g = np.where(seen, Rh + gam * (Ph @ Vs).reshape(S, A) - Q, 0)
        if how == "CQL": m = np.exp(Q - Q.max(1, keepdims=True)); g = g - alpha * (m / m.sum(1, keepdims=True) - beta) * any_[:, None]
        Q = Q + .3 * g
    if how == "克隆": pi = np.where(any_[:, None], beta, 1 / A); return evaluate(pi), np.nan
    X = np.where(seen | ~any_[:, None], Q, -np.inf) if how in ("一步", "IQL") else Q                                        # 前两种只在见过的动作里挑
    return evaluate(np.eye(A)[X.argmax(1)]), Q[START][X[START].argmax()]

if __name__ == "__main__":
    print(f"最优策略从起点出发的价值 {V[START]:.2f}，均匀随机 {evaluate(np.full((S, A), 1 / A)):.2f}")
    methods = [("克隆", "克隆", {}), ("一步", "一步", {}), ("朴素 Q", "Q", {})] + [(f"CQL α={x}", "CQL", dict(alpha=x)) for x in (.5, 2., 5.)] + [(f"IQL τ={t}", "IQL", dict(tau=t)) for t in (.5, .7, .9, .99)]
    for good, rand in ((1, 99), (5, 95), (0, 1000)):
        res = {}
        for seed in range(20):
            D = collect(good, rand, np.random.default_rng(seed))
            for name, how, kw in methods: res.setdefault(name, []).append(fit(D, how, np.random.default_rng(seed + 99), **kw))
        print(f"[最优轨迹 {good} 条，随机轨迹 {rand} 条]")
        for k, v in res.items(): v = np.array(v); print(f"   {k:<10} 实际 {v[:, 0].mean():.2f}  自己以为 {v[:, 1].mean():.2f}")
```

约 20 秒。“实际”是把学到的策略放进真实迷宫精确计算的价值，“自己以为”是它自己的估计。最优 4.72，均匀随机 0.01，20 份数据平均：

| 方法 | 1 条最优 + 99 条随机 | 5 条最优 + 95 条随机 | 1000 条随机 |
| --- | --- | --- | --- |
| 照抄旧策略 | 0.02 | 0.09 | 0.01 |
| 只评估旧策略，再选最好 | 0.02 | 0.75 | 0.12 |
| 普通 Q 学习 | 0.09（以为 12.68） | 0.05（以为 12.70） | 0.54（以为 8.33） |
| CQL， $\alpha=0.5$ | 0.32（11.07） | 0.05（11.12） | 0.56（7.24） |
| CQL， $\alpha=2$ | 0.25（8.23） | 0.05（8.25） | 1.96（5.46） |
| CQL， $\alpha=5$ | 0.01（6.49） | **2.91**（6.85） | 2.59（4.24） |
| IQL， $\tau=0.5$ | 0.02（0.21） | 0.75（0.27） | 0.12（0.05） |
| IQL， $\tau=0.7$ | **1.24**（1.22） | 2.37（1.61） | **4.18**（0.71） |
| IQL， $\tau=0.9$ | 0.81（4.22） | 0.81（4.35） | 3.40（3.31） |
| IQL， $\tau=0.99$ | 0.25（9.87） | 0.05（9.87） | 1.25（6.26） |

- **自我感觉越好，往往越危险**。普通 Q 学习以为自己能得 12.68，比这个迷宫的总奖励还高。
- $\tau$ 有一个最佳区间。0.5 不会拼接，0.99 又把噪声当成了好运。
- CQL 的 $\alpha$ 很敏感，三种数据上合适的取值不同。即使 $\alpha=5$，自估仍高于实际，“下界”需要更大的 $\alpha$ 才能兑现。
- 全部是随机走的 1000 条日志，也能学出接近最优的策略。覆盖面比单条轨迹的质量更重要。

这是表格形式的小实验，数值只说明机制，不代表两种方法在大问题上的排名。

## 实验结论

IQL 论文在 D4RL 上的汇总（归一化得分之和，越高越好）：

| 任务 | 模仿 | 只模仿最好的 10% | Decision Transformer | CQL | IQL |
| --- | --- | --- | --- | --- | --- |
| 行走类 9 项 | 466.7 | 666.2 | 672.6 | **698.5** | 692.4 |
| 蚂蚁迷宫 6 项 | 100.2 | 134.2 | 112.2 | 303.6 | **378.0** |

- 行走类任务里，各方法差距不大，只模仿最好的 10% 也很强。**迷宫需要拼接，差距才拉开**。
- 训练 100 万步，IQL 约 20 分钟，同样用 JAX 实现的 CQL 约 80 分钟。
- 论文的取值：迷宫 $\tau=0.9,\beta=10$；行走类 $\tau=0.7,\beta=3$。

工业界的证据也有，但要看清比较对象。腾讯的[多目标融合](https://arxiv.org/html/2404.17589v5)线上一周实验，相对进化搜索的基线，人均有效消费：DDPG +1.39%，CQL+SAC +1.62%，IQL +2.09%，作者自己的方法 +4.64%。最后一项同时更换了探索数据，提升里有多少来自算法并不清楚。

## 用在流失预测时

1. **先问需不需要连续决策**。每月只触达一次、前后互不影响时，用[增量建模](uplift-metalearners.md)就够了。
2. 状态里必须包含**近期触达历史**，否则模型学不到疲劳。
3. 奖励不要只用当天点击，要包含后续留存，并扣除发券成本。
4. 第一版从 IQL、 $\tau=0.7$ 开始，并始终与“照抄旧策略”和“只模仿效果最好的 10%”比较。后两者打不过时，不要上线。
5. 用[离线策略评估](off-policy-evaluation.md)检查，不要用 $Q$ 自己的估计当成绩。

## 注意

1. 日志里没有的动作，任何离线方法都学不会。没有随机流量时，先收集数据。
2. $\tau$、 $\alpha$ 没有可靠的离线选法，换一份数据就可能要重新调。
3. 旧策略依据了没有记录的信息时，学到的价值会有混杂偏差，与增量建模的前提相同。
4. IQL 仍然通过模仿来取出策略，所以不可能大幅偏离旧日志。这是安全，也是上限。

## 在谱系中的位置

单步的版本是[离线策略评估](off-policy-evaluation.md)。另一条完全不同的路是不学价值，直接把决策当成序列续写，见 [Decision Transformer](decision-transformer.md)。[TD-MPC2](../50-world-models/td-mpc2.md) 用多个 Q 网络取最小来压住高估，是同一种病的另一种药；[DreamerV3](../50-world-models/dreamerv3.md) 则先学环境模型。普通 Q 学习与它的高估问题见 [DQN](../90-reinforcement/dqn.md)。

## 自测

1. 在线强化学习也会高估，为什么问题没有离线时严重？
2. IQL 的 $\tau$ 取 1 会怎样？
3. 所有日志都来自同一条固定规则，没有任何随机，能用 IQL 学出更好的策略吗？

<details>
<summary>参考答案</summary>

1. 在线时会真的去执行被高估的动作，得到低奖励后估计就被纠正。离线时永远收不到这个反馈。
2. $V$ 等于日志中见过的最大值。结果带随机性时，会把偶然的高奖励当作稳定可得；样本少时尤其明显。
3. 几乎不能。每个状态只有一个动作，期望分位数、平均值和最大值全都相同，学出来就是旧规则本身。

</details>

## 参考资料

- IQL：[arXiv:2110.06169](https://arxiv.org/pdf/2110.06169)
- CQL：[arXiv:2006.04779](https://arxiv.org/pdf/2006.04779)，附录 F 的超参数没有读到
- 腾讯 IntegratedRL-MTF：[arXiv:2404.17589](https://arxiv.org/html/2404.17589v5)

---

上一篇：[离线策略评估](off-policy-evaluation.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[Decision Transformer](decision-transformer.md)
