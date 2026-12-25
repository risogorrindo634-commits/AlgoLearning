# 策略梯度与演员—评论家：直接改进策略

> **一句话**：直接调整选动作的概率，结果比预期好的动作多选，比预期差的少选。“预期”由另一个网络估计，这就是演员—评论家；GAE 则规定“比预期好多少”该看几步。

- 家族：强化学习
- 时间：REINFORCE 1992，策略梯度定理 1999，A3C 与 GAE 为 2016（预印本 2015 至 2016）
- 原文：[GAE](https://arxiv.org/pdf/1506.02438) · [A3C](https://arxiv.org/abs/1602.01783) · [Sutton 与 Barto](http://incompleteideas.net/book/the-book-2nd.html)，第 13 章

## 要解决什么问题

[DQN](dqn.md) 先学价值，再取最大得到动作，有三处不便：

1. 动作连续（出多少折扣、多大力矩）时，取最大本身就是一个优化问题。
2. 价值差一点点，最优动作可能突然跳变，训练不稳。
3. 只能得到确定的动作。有对手时，固定出法会被看穿。

策略梯度直接参数化策略 $\pi_\theta(a\mid s)$，对“期望总回报”求导，做梯度上升。

## 推导

### 策略梯度定理

目标 $J(\theta)=\mathbb E_{\tau\sim\pi_\theta}[R(\tau)]$， $\tau$ 是一整局的经历。困难在于 $\theta$ 影响的是**抽样的分布**，不能直接把梯度移进期望。用一个恒等式 $\nabla p=p\,\nabla\log p$：

```math
\nabla J=\int\nabla p_\theta(\tau)R(\tau)\,d\tau=\int p_\theta(\tau)\nabla\log p_\theta(\tau)R(\tau)\,d\tau=\mathbb E\big[R(\tau)\nabla\log p_\theta(\tau)\big]
```

一局的概率是初始分布、各步策略、各步转移的乘积。取对数变成求和，转移概率与 $\theta$ 无关，求导后消失：

```math
\nabla J=\mathbb E\Big[\sum_t\nabla\log\pi_\theta(a_t\mid s_t)\,R(\tau)\Big]
```

**不需要知道环境怎样运转**，只要能抽样。再注意到第 $t$ 步的动作影响不了之前的奖励，把 $R(\tau)$ 换成从 $t$ 开始的回报 $G_t$，这就是 REINFORCE。

直觉上， $\nabla\log\pi(a\mid s)$ 是“让这个动作更可能”的方向， $G_t$ 决定推多大力。

### 减基线：方向不变，噪声大减

如果所有回报都是正的，那么抽到什么就推高什么，只是力度不同，要很多样本才能抵消。减去只与状态有关的基线 $b(s)$：

```math
\mathbb E_a\big[\nabla\log\pi(a\mid s)\,b(s)\big]=b(s)\sum_a\nabla\pi(a\mid s)=b(s)\,\nabla\!\sum_a\pi(a\mid s)=b(s)\nabla1=0
```

期望不变，方差却可以小很多。实测 3 个动作、奖励为 10、11、12 的单步问题，精确梯度是 $(-0.333,0,0.333)$：

| 基线 | 梯度的均值 | 单个样本的方差 |
| --- | --- | --- |
| 不减 | 与精确值一致 | 81.5 |
| 减平均奖励 11 | 与精确值一致 | **0.9** |
| 减 20（选错了） | 与精确值一致 | 54.9 |

[▶ 动图：减基线](../../demos/pg-baseline.html)

1. 不减基线：12 次训练平均只有 58% 选对，其中 5 次早早锁定在别的动作上。
2. 减平均奖励：97%。
3. 减 20：所有奖励都变成负的，抽到谁就压低谁，66%。

### 优势函数与评论家

最自然的基线是状态价值 $V(s)$。相减之后就是**优势**：

```math
A(s,a)=Q(s,a)-V(s)
```

含义是“这个动作比平时的水平好多少”。 $V$ 由另一个网络估计，叫评论家；策略网络叫演员。

### GAE：优势该看几步

设 TD 误差 $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$。看 $n$ 步的优势估计，可以写成 $\delta$ 的和，因为中间的 $V$ 前后相消：

```math
\hat A_t^{(n)}=\sum_{k=0}^{n-1}\gamma^kr_{t+k}+\gamma^nV(s_{t+n})-V(s_t)=\sum_{l=0}^{n-1}\gamma^l\delta_{t+l}
```

$n=1$ 方差小但全靠 $V$ 准确， $n=\infty$ 不依赖 $V$ 但方差大。GAE 把所有 $n$ 按 $(1-\lambda)\lambda^{n-1}$ 加权平均，整理后极其简单：

```math
\hat A_t^{\mathrm{GAE}}=\sum_{l=0}^{\infty}(\gamma\lambda)^l\delta_{t+l},\qquad\text{递推：}\ \hat A_t=\delta_t+\gamma\lambda\hat A_{t+1}
```

两个参数作用不同。 $\gamma$ 规定**目标本身**看多远，小了就算 $V$ 完美也有偏差； $\lambda$ 只在 $V$ **不准**时才引入偏差。论文因此建议 $\lambda$ 可以取得比 $\gamma$ 小，最好的范围是 0.9 到 0.99。

[▶ 动图：优势看几步](../../demos/pg-gae.html)

1. 默认 $\gamma=0.98,\lambda=0.9$，权重每步乘 0.88，相当于看 8 步左右。
2. $\lambda=0$，第 9 步的优势是 −0.18；这一局实际多得 0.70，连正负都相反。
3. 把“价值函数的误差”拉到 3，再比较 $\lambda=0$ 和 1：前者跟着错成 −0.77，后者与实际的 2.12 完全一致。

### 熵奖励

策略一旦集中到某个动作，别的动作就不再被抽到，也就没有机会改正。所以在目标里加一项 $\beta\,H(\pi(\cdot\mid s))$，奖励保持一定的随机。

[▶ 动图：熵奖励](../../demos/pg-entropy.html)

一开始就偏向一个较差的动作。 $\beta=0$ 时，只有 10% 的概率选中最好的； $\beta=0.1$ 是 80%； $\beta=0.5$ 又降到 63%，因为太分散。

## 图解

```mermaid
flowchart LR
    S["状态"] --> PI["演员 π"] --> A["抽样动作"] --> E["环境"]
    S --> V["评论家 V"]
    E -->|"奖励，下一状态"| D["TD 误差 δ"]
    V --> D
    D --> G["GAE：从后往前累加"]
    G -->|"优势 × ∇log π"| PI
    G -->|"回报作为标签"| V
```

## 手算例子

三步经历， $\gamma=0.9,\lambda=0.8$，奖励 $(1,0,2)$，评论家给出 $V=(2,1.5,1)$，第三步之后终止。

- $\delta_3=2+0-1=1$
- $\delta_2=0+0.9\times1-1.5=-0.6$
- $\delta_1=1+0.9\times1.5-2=0.35$

从后往前， $\gamma\lambda=0.72$：

- $\hat A_3=1$
- $\hat A_2=-0.6+0.72\times1=0.12$
- $\hat A_1=0.35+0.72\times0.12=0.436$

第 2 步单看一步是坏的（−0.6），把后面的好结果算进来，变成略好（0.12）。

## 从零实现

与 [DQN](dqn.md) 用同一个倒立摆，最多坚持 500 步。

```python
import sys, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(1)

# 一、单步问题里直接测梯度的均值与方差：3 个动作，奖励 10、11、12 加噪声
torch.manual_seed(0)
r = torch.tensor([10.0, 11, 12])
p = torch.softmax(torch.zeros(3), 0)
a = torch.multinomial(p, 100000, True)
R = r[a] + torch.randn(100000)
glog = F.one_hot(a, 3) - p
print("精确梯度                ", (p * (r - (p * r).sum())).numpy().round(3))
for name, b in {"不减基线": 0.0, "减平均奖励 11": 11.0, "减 20（选错基线）": 20.0}.items():
    g = glog * (R - b)[:, None]
    print(f"{name:<10} 估计", g.mean(0).numpy().round(3), " 单个样本的方差", round(g.var(0).sum().item(), 1))


class Pole:  # 与 CartPole-v1 相同的物理参数，n 个环境并行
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
        done = fail | (s.t >= 500)
        ln = s.t.clone()
        s.x = torch.where(done[:, None], torch.rand(s.n, 4) * 0.1 - 0.05, y)
        s.t = torch.where(done, 0.0, s.t)
        return y, fail, done, ln


mlp = lambda o: nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, o))


def gae(r, v, nv, fail, done, g, lam):  # 从后往前递推；done 处断开，但截断时仍用 nv 自举
    A, last = torch.zeros_like(r), 0.0
    for t in reversed(range(len(r))):
        d = r[t] + g * nv[t] * (1 - fail[t]) - v[t]
        last = d + g * lam * (1 - done[t]) * last
        A[t] = last
    return A


def train(seed, lam=0.95, g=0.99, critic=True, norm=True, E=16, T=64, iters=300, lr=3e-3, ent=0.01):
    torch.manual_seed(seed)
    env, pi, V = Pole(E), mlp(2), mlp(1)
    o = torch.optim.Adam(pi.parameters(), lr)
    ov = torch.optim.Adam(V.parameters(), lr)
    rec = []
    for it in range(iters):
        X, A, N, Fl, D = [], [], [], [], []
        with torch.no_grad():
            for _ in range(T):
                x = env.x.clone()
                a = torch.distributions.Categorical(logits=pi(x)).sample()
                y, f, d, ln = env.step(a)
                X.append(x)
                A.append(a)
                N.append(y)
                Fl.append(f.float())
                D.append(d.float())
                rec += [(it, v) for v in ln[d].tolist()]
        X, A, N, Fl, D = map(torch.stack, (X, A, N, Fl, D))
        r = torch.ones(T, E)
        with torch.no_grad():
            v, nv = (V(X)[..., 0], V(N)[..., 0]) if critic else (torch.zeros(T, E), torch.zeros(T, E))
            adv = gae(r, v, nv, Fl, D, g, lam)
            ret = adv + v
        if norm:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        dist = torch.distributions.Categorical(logits=pi(X))
        l = -(dist.log_prob(A) * adv).mean() - ent * dist.entropy().mean()
        o.zero_grad()
        l.backward()
        o.step()
        if critic:
            for _ in range(5):
                lv = F.mse_loss(V(X)[..., 0], ret)
                ov.zero_grad()
                lv.backward()
                ov.step()
    late = [v for k, v in rec if k >= iters * 0.8]
    mid = [v for k, v in rec if iters * 0.3 <= k < iters * 0.4]
    return sum(mid) / max(len(mid), 1), sum(late) / max(len(late), 1) if late else 500.0


V_ = {
    "无评论家，λ=1，不标准化": dict(critic=False, lam=1.0, norm=False),
    "无评论家，λ=1，标准化": dict(critic=False, lam=1.0),
    "λ=0": dict(lam=0.0),
    "λ=0.5": dict(lam=0.5),
    "λ=0.9": dict(lam=0.9),
    "λ=0.95": {},
    "λ=1": dict(lam=1.0),
    "λ=0.95，γ=0.9": dict(g=0.9),
    "λ=0.95，γ=0.5": dict(g=0.5),
    "λ=0.95，不加熵": dict(ent=0.0),
    "λ=0.95，熵系数 0.3": dict(ent=0.3),
    "每次只收集 8 步": dict(T=8, iters=2400),
}
if __name__ == "__main__":
    print("5 个种子：训练到三成时 / 最后两成的平均坚持步数（最差 – 最好）")
    for n in sys.argv[1:] or V_:
        R = [train(s, **V_[n]) for s in range(5)]
        L = [b for _, b in R]
        print(f"{n:<16} {sum(a for a, _ in R)/5:.0f} / {sum(L)/5:.0f}（{min(L):.0f} – {max(L):.0f}）", flush=True)
```

## 关键参数实验

5 个种子，“训练到三成时 / 最后两成”的平均坚持步数：

| 配置 | 三成时 / 最后 | 最差 – 最好 |
| --- | --- | --- |
| 没有评论家， $\lambda=1$ | 238 / 362 | 198 – 461 |
| 没有评论家，再做标准化 | 227 / 243 | 127 – 343 |
| $\lambda=0$ | 80 / 183 | 9 – 471 |
| $\lambda=0.5$ | 139 / 352 | 121 – 500 |
| $\lambda=0.9$ | 225 / 444 | 234 – 500 |
| $\lambda=0.95$ | 298 / 445 | 232 – 500 |
| **$\lambda=1$** | **444 / 498** | 496 – 500 |
| $\lambda=0.95,\ \gamma=0.9$ | 214 / 190 | 149 – 255 |
| $\lambda=0.95,\ \gamma=0.5$ | 216 / 157 | 117 – 206 |
| $\lambda=0.95$，不加熵 | 267 / 427 | 317 – 500 |
| $\lambda=0.95$，熵系数 0.3 | 208 / 387 | 341 – 440 |
| $\lambda=0.95$，每次只收集 8 步，更新次数为 8 倍 | **448 / 500** | 500 – 500 |

- **评论家不准时， $\lambda=0$ 很危险**，最差的种子只坚持了 9 步。
- 这个任务里 $\lambda=1$ 最好：奖励每步都是 1，几乎没有随机性，方差本来就小，不必用偏差去换。奖励很吵的任务会相反。
- $\gamma=0.5$ 只看两三步，学到的是“现在别倒”，看不到车正滑向边界。
- 总步数相同时，“少收集、多更新”效果最好：5 个种子全部满分。评论家在每段末尾补上后面的价值，所以片段可以很短，不必等一局结束。代价是每批样本更少、更相关，任务更难时要靠更多并行环境来弥补。
- “没有评论家再做标准化”反而更差：标准化等于减去整批的平均，一局开头剩下的步数多，总被推高；临近结束的，总被压低，与动作好坏无关。

## 实验结论

- GAE 论文在倒立摆和三维行走任务上，最好的 $\lambda$ 大多在 0.9 到 0.99 之间。三维双足机器人学会行走，所需的模拟经验折合 1 到 2 周的真实时间，可见同策略方法有多费数据。
- A3C 的贡献主要在工程：多个并行的环境同时提供经历，不同环境的样本互不相关，因此**不需要回放池**。同步的版本 A2C 更简单，效果相当，后来成为主流写法。

## 注意

1. **同策略，数据只能用一次**。策略一变，旧数据的分布就不对了。想多用几次就要限制步子大小，见 [PPO](ppo.md)。
2. **一次更新过大可能无法恢复**。策略变差后，收集到的数据也变差，会越学越坏。学习率宁小勿大。
3. **策略损失的数值没有意义**，不会像监督学习那样稳定下降。要看回报、熵、价值函数的解释方差。
4. **[推荐里的大模型](../30-user-behavior/llm-rec.md)微调也是策略梯度**：状态是提示词，动作是生成的内容，奖励是用户反馈或打分。

## 在谱系中的位置

评论家来自[时序差分](q-learning.md)。限制每次更新的幅度就是 [PPO](ppo.md)；把熵写进目标、改用异策略数据就是 [SAC](sac.md)。只有一步的特例是[多臂老虎机](bandits.md)。

## 自测

1. 基线可以依赖动作吗？
2. 奖励全部加上 100，不减基线的 REINFORCE 会怎样？减去 $V(s)$ 之后呢？
3. $\gamma\lambda=0.9$ 时，GAE 大约看多少步？

<details>
<summary>参考答案</summary>

1. 一般不行。推导中把 $b(s)$ 提到求和号外面，靠的就是它与 $a$ 无关。依赖动作的基线需要另加修正项。
2. 期望梯度不变，方差大增，几乎学不动。减去准确的 $V(s)$ 后没有影响，因为 $V$ 同样升高了。
3. 约 $1/(1-0.9)=10$ 步。

</details>

## 参考资料

- Schulman 等，GAE：[arXiv:1506.02438](https://arxiv.org/pdf/1506.02438)
- Mnih 等，A3C：[arXiv:1602.01783](https://arxiv.org/abs/1602.01783)
- Sutton 与 Barto，第 13 章：[在线全文](http://incompleteideas.net/book/the-book-2nd.html)

---

上一篇：[DQN](dqn.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TRPO 与 PPO](ppo.md)
