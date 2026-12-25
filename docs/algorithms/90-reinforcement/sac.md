# TD3 与 SAC：连续动作，反复用旧数据

> **一句话**：动作是连续的数时，用一个网络去找“让 Q 最大的动作”。TD3 用三招压住高估；SAC 换了目标，除了拿高分，还要保持随机，并自动调节随机的程度。

- 家族：强化学习
- 时间：DDPG 2015（ICLR 2016）；TD3 与 SAC 均为 ICML 2018
- 原文：[TD3](https://arxiv.org/pdf/1802.09477) · [SAC](https://arxiv.org/pdf/1812.05905) · [DDPG](https://arxiv.org/abs/1509.02971)

## 要解决什么问题

[DQN](dqn.md) 能反复使用回放池里的数据，但只能处理少数几个离散动作。[PPO](ppo.md) 能处理连续动作，但每批数据用完就扔。真实的机器人一步要几十毫秒，数据很贵，需要两者兼得：**连续动作加异策略**。

## 推导

### DDPG：用网络代替取最大

离散时， $\max_aQ(s,a)$ 逐个比较即可。连续时，训练一个演员 $\mu_\phi(s)$ 直接输出最好的动作，让 Q 的梯度告诉它往哪边挪：

```math
\nabla_\phi J=\mathbb E_{s}\big[\nabla_aQ_\theta(s,a)\big|_{a=\mu_\phi(s)}\,\nabla_\phi\mu_\phi(s)\big]
```

评论家照旧用 TD 目标 $y=r+\gamma Q_{\theta^-}(s',\mu_{\phi^-}(s'))$。目标网络改成每步慢慢跟随： $\theta^-\leftarrow(1-\tau)\theta^-+\tau\theta$， $\tau=0.005$。

它的弱点是非常容易崩溃。演员专门去找 Q 最高的地方，而 Q 总有误差，于是它精准地走到 Q **被高估得最厉害**的地方，再用那个虚高的值去训练前一个状态。

### TD3：三招压住高估

**第一招，两个 Q 取较小**。独立训练两个评论家，目标用较小的那个：

```math
y=r+\gamma\min_{i=1,2}Q_{\theta_i^-}(s',\tilde a)
```

低估比高估安全：被低估的动作只是少去，不会像高估那样吸引演员过去，再把误差传开。

**第二招，目标动作加噪声**。相近的动作价值应当相近，所以在目标动作附近求平均，抹平又高又窄的假峰：

```math
\tilde a=\mu_{\phi^-}(s')+\mathrm{clip}(\varepsilon,-0.5,0.5),\qquad\varepsilon\sim\mathcal N(0,0.2^2)
```

**第三招，演员延后更新**。评论家更新两次，演员才更新一次。评论家还没学准时，演员追着跑只会放大误差。

[▶ 动图：演员专挑被高估的地方](../../demos/sac-critic.html)

1. 播放默认设置。单个 Q：演员选中的动作，真实价值 0.96，目标值却是 1.81，高估 0.85。
2. 两个 Q 取较小，高估降到 0.21；只做平滑，0.28；两招都用，几乎没有偏差。
3. 换几组误差看看，两招都用时更常见的是轻微低估。

### SAC：把随机写进目标

**最大熵目标**：每一步除了奖励，再加上策略的熵。

```math
J(\pi)=\sum_t\mathbb E\big[r(s_t,a_t)+\alpha\,H(\pi(\cdot\mid s_t))\big]
```

$\alpha$ 叫温度。好处是两个差不多好的动作都会保留，探索不需要另外加噪声；策略也更不怕扰动。

对应的贝尔曼目标，把熵 $-\log\pi$ 算进下一个状态的价值，同样取两个 Q 的较小值：

```math
y=r+\gamma\Big(\min_iQ_{\theta_i^-}(s',a')-\alpha\log\pi(a'\mid s')\Big),\qquad a'\sim\pi(\cdot\mid s')
```

固定 $Q$，最优策略有解析解，正是以 $Q$ 为“能量”的玻尔兹曼分布：

```math
\pi^*(a\mid s)\propto\exp\big(Q(s,a)/\alpha\big)
```

$\alpha\to0$ 退化成取最大， $\alpha$ 很大接近均匀乱选。演员要做的就是逼近它：

```math
\min_\phi\ \mathbb E\big[\alpha\log\pi_\phi(a\mid s)-\min_iQ_{\theta_i}(s,a)\big]
```

[▶ 动图：温度决定策略有多随机](../../demos/sac-entropy.html)

Q 有两座高度接近的峰。 $\alpha=0.1$ 时两座峰都保留； $\alpha=0.02$ 时 97% 集中到左边一座，另一座再也得不到数据。

**重参数化**。写成 $a=\tanh(\mu+\sigma\varepsilon)$， $\varepsilon$ 是与参数无关的标准正态。梯度可以穿过抽样，直接从 $Q$ 传到 $\mu,\sigma$，方差远小于[策略梯度](policy-gradient.md)的写法。

**tanh 的修正**。tanh 把无限的数轴压进 $(-1,1)$，密度也随之改变：

```math
\log\pi(a\mid s)=\log\mathcal N(u;\mu,\sigma)-\sum_i\log(1-\tanh^2u_i)
```

[▶ 动图：tanh 之后要修正密度](../../demos/sac-tanh.html)

默认设置下， $a=0.9$ 处的对数密度应为 0.48，漏掉修正会算成 −1.18。熵算错，下面的自动调温也会跟着错。这是自己实现 SAC 时最常见的错误。

**自动调温**。 $\alpha$ 该取多少，取决于奖励的大小，每个任务都不同。改成规定一个目标熵 $\bar H$，让 $\alpha$ 自己去满足它：

```math
J(\alpha)=\mathbb E\big[-\alpha\,(\log\pi(a\mid s)+\bar H)\big],\qquad\bar H=-\dim(\mathcal A)
```

实际的熵低于目标， $\alpha$ 上升，鼓励探索；高于目标则下降。

## 图解

```mermaid
flowchart LR
    B["回放池"] --> T["目标：<br/>两个 Q 取较小，减 α·log π"]
    T --> Q["更新两个 Q"]
    Q --> P["演员：重参数化抽样<br/>最大化 Q − α·log π"]
    P --> A["温度 α：<br/>让熵接近目标熵"]
    A --> T
    P -->|"直接抽样，自带探索"| E["环境"] --> B
```

| | DDPG | TD3 | SAC |
| --- | --- | --- | --- |
| 策略 | 确定 | 确定 | 随机 |
| 探索 | 外加噪声 | 外加噪声 | 策略自带 |
| 评论家 | 1 个 | 2 个取小 | 2 个取小 |
| 目标平滑 | 无 | 加噪声 | 抽样自带 |
| 演员更新 | 每步 | 每两步 | 每步 |

## 手算例子

$r=1,\gamma=0.99,\alpha=0.2$。下一状态抽到动作 $a'$， $\log\pi(a')=-1.5$，两个目标 Q 是 10.0 和 9.4。

- DDPG（只用第一个）： $1+0.99\times10=10.90$。
- TD3： $1+0.99\times9.4=10.306$。
- SAC： $1+0.99\times(9.4+0.2\times1.5)=1+0.99\times9.7=10.603$。

自动调温， $\bar H=-1$：括号内 $\log\pi+\bar H=-2.5$， $J(\alpha)=2.5\alpha$，做梯度下降使 $\alpha$ 变小。此时策略比目标更随机，不需要更多鼓励。

## 从零实现

单摆，物理参数与 Gym 的 Pendulum-v1 相同。力矩不足以直接抬起，要先来回摆动蓄力。总奖励最高约 −150 左右，随机策略约 −1200。

```python
import sys, math, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(1)


class Pendulum:  # 与 Gym 的 Pendulum-v1 相同：力矩不够直接抬起，必须先摆动蓄力
    def __init__(s, n):
        s.n = n
        s.reset()

    def reset(s):
        s.th, s.w, s.t = (torch.rand(s.n) * 2 - 1) * math.pi, torch.rand(s.n) * 2 - 1, 0

    def obs(s):
        return torch.stack([s.th.cos(), s.th.sin(), s.w / 4], 1)

    def step(s, a):
        u = a[:, 0].clamp(-1, 1) * 2
        e = (s.th + math.pi) % (2 * math.pi) - math.pi
        r = -(e**2 + 0.1 * s.w**2 + 0.001 * u**2)
        s.w = (s.w + (15 * s.th.sin() + 3 * u) * 0.05).clamp(-8, 8)
        s.th = s.th + s.w * 0.05
        s.t += 1
        return r


mlp = lambda a, b, h=64: nn.Sequential(nn.Linear(a, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, b))


class Agent:
    def __init__(s, algo, nq=2, delay=2, smooth=0.2, alpha=None, noise=0.1, g=0.98):
        s.__dict__.update(algo=algo, delay=delay, smooth=smooth, noise=noise, g=g, auto=alpha is None)
        s.pi = mlp(3, 2 if algo == "SAC" else 1)
        s.pt = mlp(3, 1) if algo != "SAC" else None
        s.Q, s.T = nn.ModuleList(mlp(4, 1) for _ in range(nq)), nn.ModuleList(mlp(4, 1) for _ in range(nq))
        s.T.load_state_dict(s.Q.state_dict())
        if s.pt:
            s.pt.load_state_dict(s.pi.state_dict())
        s.la = torch.tensor(math.log(alpha or 0.2), requires_grad=True)
        s.op, s.oq, s.oa = (
            torch.optim.Adam(s.pi.parameters(), 1e-3),
            torch.optim.Adam(s.Q.parameters(), 1e-3),
            torch.optim.Adam([s.la], 1e-3),
        )

    def sample(s, x):
        m, l = s.pi(x).chunk(2, 1)
        l = l.clamp(-5, 2)
        u = m + l.exp() * torch.randn_like(m)
        lp = (-0.5 * ((u - m) / l.exp()) ** 2 - l - 0.919 - 2 * (math.log(2) - u - F.softplus(-2 * u))).sum(1)
        return u.tanh(), lp  # tanh 压缩之后要修正密度

    def act(s, x, explore):
        return (
            (s.sample(x)[0] if explore else s.pi(x)[:, :1].tanh())
            if s.algo == "SAC"
            else (s.pi(x).tanh() + (s.noise * torch.randn(len(x), 1) if explore else 0)).clamp(-1, 1)
        )

    def q(s, nets, x, a):
        return torch.stack([f(torch.cat([x, a], 1))[:, 0] for f in nets])

    def update(s, x, a, r, y, k):
        al = s.la.exp().detach()
        with torch.no_grad():
            if s.algo == "SAC":
                b, lp = s.sample(y)
                t = s.q(s.T, y, b).amin(0) - al * lp
            else:
                b = (s.pt(y).tanh() + (s.smooth * torch.randn(len(y), 1)).clamp(-0.5, 0.5)).clamp(-1, 1)
                t = s.q(s.T, y, b).amin(0)
            t = r + s.g * t
        l = ((s.q(s.Q, x, a) - t) ** 2).mean(1).sum()
        s.oq.zero_grad()
        l.backward()
        s.oq.step()
        if k % s.delay == 0:
            if s.algo == "SAC":
                b, lp = s.sample(x)
                l = (al * lp - s.q(s.Q, x, b).amin(0)).mean()
                s.op.zero_grad()
                l.backward()
                s.op.step()
                if s.auto:
                    la = -(s.la.exp() * (lp.detach() - 1.0)).mean()
                    s.oa.zero_grad()
                    la.backward()
                    s.oa.step()  # 目标熵 = −动作维数 = −1
            else:
                l = -s.q(s.Q[:1], x, s.pi(x).tanh()).mean()
                s.op.zero_grad()
                l.backward()
                s.op.step()
            with torch.no_grad():
                [
                    u.lerp_(v, 0.01)
                    for n, m in ((s.T, s.Q), (s.pt, s.pi))
                    if n is not None
                    for u, v in zip(n.parameters(), m.parameters())
                ]


def train(seed, algo, E=4, iters=5000, **k):
    torch.manual_seed(seed)
    ag, env = Agent(algo, **k), Pendulum(E)
    B = [torch.zeros(iters, E, d) for d in (3, 1, 1, 3)]
    curve = []
    for it in range(iters):
        if env.t == 200:
            env.reset()
        x = env.obs()
        with torch.no_grad():
            a = ag.act(x, True) if it > 200 else torch.rand(E, 1) * 2 - 1
        r = env.step(a)
        [b[it].copy_(v) for b, v in zip(B, (x, a, r[:, None] / 8, env.obs()))]
        if it >= 200:
            i, e = torch.randint(it + 1, (128,)), torch.randint(E, (128,))
            ag.update(B[0][i, e], B[1][i, e], B[2][i, e, 0], B[3][i, e], it)
        if it in (1499, 2999, iters - 1):
            with torch.no_grad():
                v = Pendulum(50)
                X0 = v.obs()
                a0 = ag.act(X0, False)
                est = ag.q(ag.Q, X0, a0)[0].mean().item()
                tot = dis = 0.0
                for h in range(200):
                    r = v.step(ag.act(v.obs(), False))
                    tot += r.mean().item()
                    dis += ag.g**h * r.mean().item() / 8
            curve.append(tot)
    return curve, est - dis, ag.la.exp().item()


V = {
    "DDPG": dict(algo="TD3", nq=1, delay=1, smooth=0.0),
    "TD3": dict(algo="TD3"),
    "TD3，单个 Q": dict(algo="TD3", nq=1),
    "TD3，不延迟": dict(algo="TD3", delay=1),
    "TD3，不平滑": dict(algo="TD3", smooth=0.0),
    "TD3，探索噪声 0": dict(algo="TD3", noise=0.0),
    "SAC，自动温度": dict(algo="SAC", delay=1),
    "SAC，α=0.001": dict(algo="SAC", delay=1, alpha=0.001),
    "SAC，α=0.2": dict(algo="SAC", delay=1, alpha=0.2),
    "SAC，α=1": dict(algo="SAC", delay=1, alpha=1.0),
    "SAC，单个 Q": dict(algo="SAC", delay=1, nq=1),
}
if __name__ == "__main__":
    print("4 个种子平均总奖励：第 1500 / 3000 / 5000 轮（最后一次的最差值）  Q 的高估")
    for n in sys.argv[1:] or V:
        R = [train(s, **V[n]) for s in range(4)]
        print(
            f"{n:<12}",
            " / ".join(f"{sum(c[j] for c, _, _ in R)/4:.0f}" for j in range(3)),
            f"（{min(c[-1] for c, _, _ in R):.0f}）",
            f"  {sum(b for _, b, _ in R)/4:+.2f}",
            f"  α={R[0][2]:.3f}" if "SAC" in n else "",
            flush=True,
        )
```

## 关键参数实验

4 个种子，用不带探索的策略测试。最后一列是“网络给出的 Q”减去“实际折扣回报”：

| 配置 | 第 1500 轮 | 第 3000 轮 | 第 5000 轮（最差） | Q 的偏差 |
| --- | --- | --- | --- | --- |
| DDPG | −743 | −163 | −150（−174） | +0.69 |
| TD3 | −1270 | −229 | −156（−172） | +1.98 |
| TD3，单个 Q | −1208 | −275 | −153（−178） | +2.60 |
| TD3，演员不延迟 | −705 | −149 | −155（−168） | −2.52 |
| TD3，不平滑 | −1255 | −230 | −157（−169） | +2.25 |
| **SAC，自动温度** | **−516** | −189 | **−142（−161）** | −1.61 |
| SAC， $\alpha=0.001$ | −474 | −196 | −149（−187） | −1.71 |
| SAC， $\alpha=0.2$ | −854 | −193 | −156（−171） | −0.70 |
| SAC， $\alpha=1$ | −1141 | −543 | **−352（−439）** | 含熵，不可比 |
| SAC，单个 Q | −405 | −153 | −147（−155） | +0.62 |

- **温度设错代价最大**： $\alpha=1$ 只能得到 −352。自动调温自己找到了 0.023。
- 取两个 Q 的较小值，SAC 的偏差从 +0.62 变成 −1.61，方向与理论一致。
- **TD3 的优势在这里没有显现**，DDPG 同样学得会。单摆只有 3 维状态、1 维动作，Q 很容易学准，没有多少高估可压。这张表只能用来看机制，不能给三种算法排名。
- 演员延后更新使早期变慢（−1270 对 −705），这是换取稳定的代价。

## 实验结论

TD3 论文，MuJoCo 上 100 万步，10 个种子：

| 方法 | HalfCheetah | Hopper | Walker2d | Ant |
| --- | --- | --- | --- | --- |
| DDPG（原版） | 3306 | 2020 | 1844 | 1005 |
| **TD3** | **9637** | **3564** | **4683** | **4372** |

消融（单独的一组实验）：

| 配置 | HalfCheetah | Hopper | Walker2d | Ant |
| --- | --- | --- | --- | --- |
| 完整 | 9533 | 3305 | 4565 | 4185 |
| 去掉延后更新 | 9591 | 2407 | 4696 | 3754 |
| 去掉目标平滑 | 8988 | 2393 | 4034 | 4155 |
| 去掉两个 Q 取小 | 9793 | 1837 | 2579 | **850** |

**取较小值最重要**：Ant 上去掉它，从 4185 掉到 850；但在 HalfCheetah 上去掉反而略好。任务不同，每一招的作用也不同。

SAC 论文的亮点是真实机器人：四足机器人用约 16 万步、两小时左右的真实数据学会了走路，而且能适应训练时没见过的斜坡和台阶。同一套超参数用于所有任务：学习率 $3\times10^{-4}$，每批 256， $\tau=0.005$，目标熵为动作维数的相反数。

## 注意

1. **默认选 SAC 加自动调温**。需要确定的输出时，上线取均值即可。
2. **动作要归一化到 $[-1,1]$**，目标熵的默认值以此为前提。
3. **监控两个 Q 的差和绝对值**。持续上涨超过理论上限，就是在发散。
4. **数据固定不变时不能直接用**，演员会跑到没有数据的地方，见 [CQL 与 IQL](../70-decision/offline-rl.md)。
5. **业务里的“连续动作”**，如折扣力度，常常分成 5 到 10 档就够用，先试[老虎机](bandits.md)或离散方法。

## 在谱系中的位置

[DQN](dqn.md) 在连续动作上的延伸，两个 Q 取小源自[双 Q 学习](q-learning.md)。[TD-MPC2](../50-world-models/td-mpc2.md) 在此之上加了世界模型和规划。

## 自测

1. 为什么“低估”比“高估”安全？
2. SAC 测试时为什么通常取均值，而不是抽样？
3. 奖励全部放大 10 倍，固定的 $\alpha$ 会怎样？自动调温呢？

<details>
<summary>参考答案</summary>

1. 高估的动作会吸引演员，虚高的值再传给前面的状态，自我放大。低估的动作只是少被选中，不会传播。代价是可能错过好的动作。
2. 随机是为了探索和训练稳定，测试时不需要，取均值通常得分更高。
3. 固定的 $\alpha$ 相当于缩小到十分之一，策略变得更确定，探索不足。自动调温会让 $\alpha$ 也升高约 10 倍，熵保持在目标附近。

</details>

## 参考资料

- Fujimoto 等，TD3：[arXiv:1802.09477](https://arxiv.org/pdf/1802.09477)
- Haarnoja 等，SAC：[arXiv:1812.05905](https://arxiv.org/pdf/1812.05905)
- Lillicrap 等，DDPG：[arXiv:1509.02971](https://arxiv.org/abs/1509.02971)

---

上一篇：[TRPO 与 PPO](ppo.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[多臂老虎机](bandits.md)
