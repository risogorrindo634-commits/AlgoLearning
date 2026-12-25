# 多臂老虎机：边投放边学，少走弯路

> **一句话**：有几张券，不知道哪张好。每来一个人只能发一张、只看到这一张的结果。要在“多试试”和“用当前最好的”之间权衡，让总损失最小。

- 家族：强化学习
- 时间：汤普森采样 1933，UCB1 2002，LinUCB 为 WWW 2010
- 原文：[LinUCB](https://arxiv.org/pdf/1003.0146) · [An Empirical Evaluation of Thompson Sampling](https://proceedings.nips.cc/paper_files/paper/2011/file/e53a0a2978c28872a4505bdb51db06dc-Paper.pdf)

它是强化学习里最简单、也最容易在业务里落地的一类：**动作只影响这一次的结果，不影响以后的状态**。

## 要解决什么问题

传统的 A/B 测试先把流量平均分几周，得出结论再全量。这几周里，一半以上的用户拿到的是较差的方案。老虎机边投放边调整比例，差的方案很快就少发。

与监督学习的差别在于**只有部分反馈**：发了 A 券，就不知道发 B 会怎样。所以只用“当前最好的”会出问题：B 券头几次运气不好，就再也没有机会证明自己。

衡量标准叫**累计遗憾**，即比一直选最好的那个少拿多少，其中 $\Delta_a=\mu^*-\mu_a$ 是臂 $a$ 与最好的差距：

```math
\mathrm{Regret}(T)=\sum_{t=1}^{T}\big(\mu^*-\mu_{a_t}\big)=\sum_a\Delta_a\,\mathbb E[N_a(T)]
```

理论下界是 $\log T$ 量级：任何对各种情况都管用的算法，每个差的臂至少要试约 $\log T/\mathrm{KL}(\mu_a,\mu^*)$ 次，否则没法确认它差。能做到 $\log T$ 就算最优。

## 推导：四种策略

### ε 贪心

以 $\epsilon$ 的概率随机选，否则选平均值最高的。简单，但探索**不长记性**：已经确认很差的臂，照样按固定比例去试，所以遗憾随时间线性增长。

### UCB：乐观地看待没把握的

给每个臂的平均值加上一个“可能还有多好”的余量，选上界最高的。余量从 Hoeffding 不等式来。对取值在 0 到 1 之间的奖励，试过 $n$ 次后：

```math
P\big(\mu>\hat\mu+u\big)\le e^{-2nu^2}
```

让右边等于一个越来越小的数 $t^{-4}$，解出 $u=\sqrt{2\ln t/n}$，得到 UCB1：

```math
a_t=\arg\max_a\ \hat\mu_a+c\sqrt{\frac{2\ln t}{n_a}}
```

选中的臂只有两种可能：确实好，或者没把握。前者赚钱，后者长知识，都不亏。反过来看，一个差的臂要被选中，余量必须大于 $\Delta_a$，也就是 $n_a<2c^2\ln t/\Delta_a^2$，所以它总共只会被试约 $\log T$ 次。

### 汤普森采样：按“它是最好的”的概率去选

给每个臂的真实成功率维护一个后验分布。成功与否的问题用 Beta 分布最方便：起初 $\mathrm{Beta}(1,1)$，成功一次第一个参数加 1，失败一次第二个加 1。每一轮：

1. 从每个臂的后验里各抽一个数；
2. 选抽到的数最大的臂；
3. 用结果更新它的后验。

一个臂被选中的概率，恰好等于“在目前的认识下它是最好的”的概率。没把握的臂分布宽，偶尔会抽到高值；确认差的臂分布窄，自然不再出现。

[▶ 动图：四张券，先试哪张](../../demos/bandit-arms.html)

1. 汤普森采样：四条曲线从平坦开始，D 券的曲线越来越窄并停在最右边。1000 人之后损失 38 次，79% 的人拿到了最好的券。
2. 换成 UCB：宽度 0.3 时只损失 19 次；宽度降到 0.1 就锁定在 B 券，损失 205 次。
3. 换成 ε 贪心、 $\epsilon=0.1$：损失 92 次，这批用户里大部分时间认错了最好的券。
4. 多换几批用户，看看哪种方法的结果最不稳定。

[▶ 动图：探索多少才合适](../../demos/bandit-regret.html)

60 次重复的平均。默认设置下 UCB 的曲线逐渐变平，ε 贪心一直斜着往上，只选当前最好的损失最大。把 UCB 的宽度系数从 0.3 提高到 1.5，遗憾从 77 升到 344。

### LinUCB：不同的人适合不同的券

以上方法给所有人找同一个最好的臂。真正想要的是按用户特征 $x$ 选。假设每个臂的期望奖励是线性的， $\mathbb E[r\mid x,a]=x^\top\theta_a$。用岭回归估计：

```math
A_a=I+\sum xx^\top,\quad b_a=\sum rx,\qquad\hat\theta_a=A_a^{-1}b_a
```

预测值 $x^\top\hat\theta_a$ 的标准差正比于 $\sqrt{x^\top A_a^{-1}x}$，直接拿来当余量：

```math
a_t=\arg\max_a\ x^\top\hat\theta_a+\alpha\sqrt{x^\top A_a^{-1}x}
```

$x^\top A_a^{-1}x$ 衡量的是“**这一类用户**在这个臂上见过多少”，而不是这个臂总共试过多少次。

[▶ 动图：没见过的方向，不确定性最大](../../demos/bandit-linucb.html)

1. 已经见过 40 个用户，但都朝着相近的方向。新用户在 110 度，不确定性仍有 0.72。
2. 把新用户转到 20 度，与见过的人相近，不确定性只有 0.17，预测 0.84，真值 0.85。
3. 增大“已有用户的分散程度”，各个方向都缩小了。

## 图解

```mermaid
flowchart LR
    U["用户到来，特征 x"] --> S["每个臂：预测值 + 不确定性"]
    S --> P["选一个，记下选中的概率"]
    P --> R["观察结果<br/>可能延迟几天"]
    R --> M["更新这个臂的估计"]
    M --> S
```

## 手算例子

**UCB 与汤普森**。A 券试 10 次成功 6 次，B 券试 2 次成功 1 次， $t=12$， $\ln12=2.485$。

- UCB：A 为 $0.6+\sqrt{4.97/10}=1.305$，B 为 $0.5+\sqrt{4.97/2}=2.076$，选 B，因为它几乎没试过。
- 汤普森：A 的后验 $\mathrm{Beta}(7,5)$，均值 0.583、标准差 0.137；B 是 $\mathrm{Beta}(2,2)$，均值 0.5、标准差 0.224。从中抽样，两者都有机会胜出，A 略占优势。

**LinUCB**。某张券对特征 $(1,0)$ 的用户发过 4 次，奖励合计 2。于是 $A=\mathrm{diag}(5,1)$， $b=(2,0)$， $\hat\theta=(0.4,0)$。取 $\alpha=1$：

- 又来一个 $(1,0)$：预测 0.4，余量 $\sqrt{1/5}=0.447$，得分 0.847。
- 来一个 $(0,1)$：预测 0，余量 $\sqrt1=1$，得分 1。预测虽低，却更值得试。

## 从零实现与关键参数实验

```python
import numpy as np


def bernoulli(
    algo, p=None, K=10, gap=0.1, T=10000, runs=500, delay=1, seed=0, c=1.0, eps=0.1
):  # 所有重复实验并行；每 delay 步才收到一次反馈
    r = np.random.default_rng(seed)
    p = np.tile(np.r_[0.5, np.full(K - 1, 0.5 - gap)] if p is None else p, (runs, 1))
    K = p.shape[1]
    i = np.arange(runs)
    n, s = np.zeros((runs, K)), np.zeros((runs, K))
    dn, ds = n.copy(), s.copy()
    reg = np.zeros(runs)
    out = []
    for t in range(1, T + 1):
        m = s / np.maximum(n, 1)
        if algo == "TS":
            q = r.beta(1 + s, 1 + n - s)
        elif algo == "UCB":
            q = np.where(n == 0, 1e9 + r.random(n.shape), m + c * np.sqrt(2 * np.log(t) / np.maximum(n, 1)))
        else:
            e = eps if algo == "eps" else min(1, 50 / t) if algo == "decay" else 0
            q = np.where(n == 0, 1e9 + r.random(n.shape), m + 1e-9 * r.random(n.shape))
            q = np.where((r.random(runs) < e)[:, None], r.random(n.shape), q)
        a = q.argmax(1)
        x = r.random(runs) < p[i, a]
        dn[i, a] += 1
        ds[i, a] += x
        reg += p.max(1) - p[i, a]
        if t % delay == 0:
            n, s = dn.copy(), ds.copy()
        if t in (100, 1000, 10000):
            out.append(reg.mean())
    return out, reg.std()


print("累计遗憾（10 个臂，差距 0.1）       100 步   1000 步   10000 步   最后的标准差")
for name, kw in {
    "一直选当前最好": dict(algo="greedy"),
    "ε=0.1": dict(algo="eps"),
    "ε=0.01": dict(algo="eps", eps=0.01),
    "ε=50/t": dict(algo="decay"),
    "UCB1": dict(algo="UCB"),
    "UCB，宽度 ×0.5": dict(algo="UCB", c=0.5),
    "UCB，宽度 ×0.2": dict(algo="UCB", c=0.2),
    "汤普森采样": dict(algo="TS"),
}.items():
    o, s = bernoulli(**kw)
    print(f"{name:<12}", *[f"{v:8.1f}" for v in o], f"{s:8.1f}")
print("反馈延迟   UCB(×0.5)   汤普森")
[
    print(d, *[f"{bernoulli(a, delay=d, c=.5)[0][-1]:.0f}" for a in ("UCB", "TS")], sep="      ")
    for d in (1, 100, 1000)
]


# 上下文老虎机：每个用户 d 维特征，每个动作一组未知权重
def context(algo, a=1.0, T=3000, K=8, d=6, runs=40, noise=0.3):
    tot = 0
    for k in range(runs):
        r = np.random.default_rng(k)
        th = r.normal(size=(K, d))
        th /= np.linalg.norm(th, axis=1, keepdims=True)
        Ai, b = np.stack([np.eye(d)] * K), np.zeros((K, d))
        for t in range(T):
            x = r.normal(size=d)
            x /= np.linalg.norm(x)
            m = np.einsum("kij,kj->ki", Ai, b)
            mu = m @ x
            w = np.sqrt(np.einsum("i,kij,j->k", x, Ai, x))
            if algo == "lin":
                q = mu + a * w
            elif algo == "ts":
                q = mu + a * w * r.normal(size=K)
            elif algo == "eps":
                q = mu if r.random() > a else r.random(K)
            else:
                q = (
                    np.where(
                        cnt == 0,
                        9e9,
                        tots / np.maximum(cnt, 1) + 0.3 * np.sqrt(2 * np.log(t + 1) / np.maximum(cnt, 1)),
                    )
                    if t
                    else r.random(K)
                )
            if algo == "ucb" and t == 0:
                cnt, tots = np.zeros(K), np.zeros(K)
            j = int(np.argmax(q))
            y = th[j] @ x + noise * r.normal()
            tot += (th @ x).max() - th[j] @ x
            if algo == "ucb":
                cnt[j] += 1
                tots[j] += y
            else:
                v = Ai[j] @ x
                Ai[j] -= np.outer(v, v) / (1 + x @ v)
                b[j] += y * x  # 谢尔曼–莫里森公式，直接更新逆矩阵
    return tot / runs


print("上下文老虎机，3000 步累计遗憾")
print(
    "不看特征的 UCB",
    round(context("ucb")),
    "  ε=0.1",
    round(context("eps", 0.1)),
    "  ε=0.02",
    round(context("eps", 0.02)),
)
print("LinUCB α=0 / 0.1 / 0.3 / 1 / 2", *[round(context("lin", a)) for a in (0, 0.1, 0.3, 1, 2)])
print("线性汤普森 0.1 / 0.3 / 1", *[round(context("ts", a)) for a in (0.1, 0.3, 1)])

# 回放评估：用随机日志评估新策略，只保留动作恰好一致的记录
r = np.random.default_rng(0)
K = 5
p = np.array([0.02, 0.03, 0.04, 0.05, 0.08])
est = []
for _ in range(300):
    a = r.integers(K, size=20000)
    y = r.random(20000) < p[a]
    pi = r.choice(K, size=20000, p=[0.1, 0.1, 0.1, 0.2, 0.5])
    m = a == pi
    est.append(y[m].mean())
print(
    "回放估计",
    round(np.mean(est), 4),
    " 真值",
    round((p * [0.1, 0.1, 0.1, 0.2, 0.5]).sum(), 4),
    " 保留比例",
    round(m.mean(), 3),
    " 估计的标准差",
    round(np.std(est), 4),
)
```

**10 个臂，最好的 0.5，其余 0.4，500 次重复的累计遗憾**：

| 策略 | 100 步 | 1000 步 | 10000 步 | 各次之间的标准差 |
| --- | --- | --- | --- | --- |
| 一直选当前最好 | 8.0 | 71.8 | 694 | 457 |
| $\epsilon=0.1$ | 8.2 | 58.4 | 225 | 200 |
| $\epsilon=0.01$ | 8.0 | 68.6 | 466 | 428 |
| $\epsilon=50/t$ | 8.8 | 53.7 | 240 | 355 |
| UCB1，理论宽度 | 8.8 | 83.4 | 593 | 46 |
| UCB，宽度 ×0.5 | 8.5 | 71.5 | 263 | 48 |
| UCB，宽度 ×0.2 | 7.8 | 49.8 | **155** | 262 |
| **汤普森采样** | 8.6 | 68.1 | 167 | **48** |

- 理论上的 UCB1 太保守，一万步内还不如 $\epsilon=0.1$。把宽度缩到五分之一，平均最好，但标准差有 262，说明**有些次运气不好就锁错了**。
- 汤普森采样平均接近最好，又很稳定，而且没有参数要调。
- 前 100 步，各种方法几乎没有差别。流量太少时，老虎机帮不上忙。

**反馈延迟**。很多转化要几天后才知道。每隔若干步才集中收到一次反馈：

| 每几步更新一次 | UCB，宽度 ×0.5 | 汤普森采样 |
| --- | --- | --- |
| 1 | 263 | 167 |
| 100 | 322 | 168 |
| 1000 | **837** | 211 |

UCB 是确定的，没有新反馈时每次都选同一个臂，一错就错 1000 次。汤普森采样自带随机，会自动分散。

**上下文老虎机**，6 维特征、8 个臂、3000 步：

| 策略 | 遗憾 |
| --- | --- |
| 不看特征的 UCB | 1728 |
| 线性模型 + $\epsilon=0.1$ | 238 |
| 线性模型 + $\epsilon=0.02$ | 154 |
| LinUCB， $\alpha=0$ / 0.1 / 0.3 / 1 / 2 | 166 / 111 / 69 / **63** / 74 |
| 线性汤普森，尺度 0.1 / 0.3 / 1 | 93 / 95 / 286 |

最大的一步是**用上特征**。 $\alpha=0$ 也只有 166，因为不同的用户本身就带来了一定的随机探索。

## 上线之前：怎样用旧日志评估

新策略还没上线，只有旧的随机日志。LinUCB 论文提出**回放法**：逐条读日志，新策略若恰好选中日志里的动作，就保留这一条，否则丢掉。只要旧日志是均匀随机的，保留下来的平均奖励就是无偏的。

代码的最后一段验证了它：回放估计 0.0588，真值 0.0590。代价是 2 万条只留下 20.4%。旧日志不是均匀随机时，要用[离线策略评估](../70-decision/off-policy-evaluation.md)里的加权方法。

## 实验结论

**LinUCB** 用在雅虎首页的新闻推荐，约 3600 万条随机日志。在只有部分流量用于学习的设置下，相对点击率：

| 策略 | 投放桶的相对点击率 |
| --- | --- |
| ε 贪心，不看特征 | 1.596 |
| UCB，不看特征 | 1.594 |
| **LinUCB，每篇文章各学一套权重** | **1.795** |
| LinUCB，部分权重共享 | 1.730 |

比不看特征的方法高约 12.5%。数据越稀疏，共享权重的版本优势越大。

**汤普森采样**的论文在展示广告上比较，遗憾占比：汤普森 3.72%，LinUCB 4.14%，ε 贪心 4.98%，只利用不探索 5.00%，随机 31.95%。每次延迟 1000 步更新时，UCB 的遗憾是汤普森的将近 4 倍，与上面的小实验方向一致。

## 注意

1. **记下每次选中的概率**。没有它，日志以后就无法用来评估新策略。汤普森采样的概率要靠多次抽样估计。
2. **保留一小部分纯随机流量**，用于评估和纠偏。
3. **效果会随时间变**。对旧数据打折扣，或只用最近的窗口。
4. **别拿老虎机当显著性检验**。各臂的样本量由结果决定，直接套普通的置信区间会有偏差。需要严谨结论时仍用固定比例的实验。
5. **发券有长期影响时**（连发会麻木、会养成等券的习惯），老虎机的假设不成立，要回到[完整的强化学习](mdp.md)。
6. **优化使用率不等于优化增量**。本来就会买的人最爱用券，应当把奖励定义成[增量](../70-decision/uplift-metalearners.md)。

## 在谱系中的位置

它是只有一步的[强化学习](mdp.md)， $\gamma=0$。UCB 的想法延伸到树上，就是[蒙特卡洛树搜索](alphazero.md)的选择公式。与[离线策略评估](../70-decision/off-policy-evaluation.md)、[增量建模](../70-decision/uplift-metalearners.md)合起来，构成业务决策的常用工具。

## 自测

1. 为什么 $\epsilon$ 固定时，遗憾一定线性增长？
2. 反馈延迟很长时，为什么汤普森采样更合适？
3. 某张新券刚上线，没有任何数据。LinUCB 对它的第一次评分是多少？

<details>
<summary>参考答案</summary>

1. 即使已经知道最好的臂，每一步仍有 $\epsilon$ 的概率随机选，平均每步损失 $\epsilon\bar\Delta$，总和与 $T$ 成正比。
2. 它的选择本身是随机的，同一批用户会被分散到几个臂。UCB 在没有新反馈时会反复选同一个。
3. $A=I,b=0$，预测为 0，得分是 $\alpha\|x\|$，只有余量，通常足以让它得到尝试的机会。

</details>

## 参考资料

- Li 等，LinUCB：[arXiv:1003.0146](https://arxiv.org/pdf/1003.0146)
- Chapelle 与 Li，汤普森采样（NeurIPS 2011）：[论文](https://proceedings.nips.cc/paper_files/paper/2011/file/e53a0a2978c28872a4505bdb51db06dc-Paper.pdf)
- Sutton 与 Barto，第 2 章：[在线全文](http://incompleteideas.net/book/the-book-2nd.html)

---

上一篇：[TD3 与 SAC](sac.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[MCTS 与 AlphaZero](alphazero.md)
