# TRPO 与 PPO：每次只走一小步

> **一句话**：同一批数据多用几遍很省，但策略会偏离收集数据时的样子。TRPO 用 KL 散度圈出可信的范围，PPO 把新旧概率之比截断，用一行代码达到相近的效果。

- 家族：强化学习
- 时间：TRPO 为 ICML 2015；PPO 2017
- 原文：[TRPO](https://arxiv.org/pdf/1502.05477) · [PPO](https://arxiv.org/pdf/1707.06347) · [Implementation Matters](https://arxiv.org/pdf/2005.12729)

## 要解决什么问题

[策略梯度](policy-gradient.md)有两个毛病：

1. **浪费**。一批数据只更新一次就要扔掉。
2. **脆弱**。学习率大一点，策略突然变坏，接着收集到的全是坏数据，再也回不来。

两件事其实是同一个问题：**从旧策略收集的数据，能支撑新策略走多远？**

## 推导

### 替代目标

新策略 $\tilde\pi$ 比旧策略 $\pi$ 好多少，有一个精确的恒等式：

```math
J(\tilde\pi)=J(\pi)+\mathbb E_{\tau\sim\tilde\pi}\Big[\sum_t\gamma^tA^\pi(s_t,a_t)\Big]
```

意思是：按新策略走，沿途把旧策略眼中的优势加起来。证明只需把 $A^\pi=r+\gamma V^\pi(s')-V^\pi(s)$ 代入，中间项前后相消。

麻烦在于期望是对**新策略**取的，而手里只有旧策略的数据。做两步替换：

- 动作的差别用重要性权重修正：乘上 $\tilde\pi(a\mid s)/\pi(a\mid s)$，这一步是精确的。
- 状态分布的差别直接忽略，仍用旧策略到过的状态，这一步是**近似**。

得到替代目标，其中 $r_t$ 是概率之比：

```math
L(\theta)=\mathbb E_{\pi_{\mathrm{old}}}\big[r_t(\theta)\hat A_t\big],\qquad r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)}
```

在 $\theta=\theta_{\mathrm{old}}$ 处，它与真实目标的值和一阶导数都相同。离得越远越不可信。

### TRPO：给出可信范围

论文证明了一个下界，其中 $\epsilon=\max|A|$：

```math
J(\tilde\pi)\ \ge\ L(\tilde\pi)-C\,\max_s\mathrm{KL}\big(\pi\,\|\,\tilde\pi\big),\qquad C=\frac{4\epsilon\gamma}{(1-\gamma)^2}
```

每次让右边变大，真实回报就保证不下降。但 $C$ 太保守， $\gamma=0.99$ 时含有一万倍的系数，步子小得没法用。所以改成硬约束：

```math
\max_\theta L(\theta)\quad\text{使得}\quad\bar{\mathrm{KL}}(\pi_{\mathrm{old}}\|\pi_\theta)\le\delta
```

求解时，目标取一阶近似，约束取二阶近似，得到自然梯度方向 $F^{-1}g$， $F$ 是 Fisher 矩阵。实现上用共轭梯度迭代约 10 次，再沿方向回溯，确认 KL 没有超标。效果稳定，但写起来麻烦，也不方便与共享参数、dropout 配合。

### PPO：截断

想要的效果是“别走太远”。PPO 直接从目标函数里去掉走远的动力：

```math
L^{\mathrm{CLIP}}=\mathbb E\Big[\min\big(r_t\hat A_t,\ \mathrm{clip}(r_t,1-\epsilon,1+\epsilon)\hat A_t\big)\Big]
```

分情况看它的梯度：

| | $r<1-\epsilon$ | 在范围内 | $r>1+\epsilon$ |
| --- | --- | --- | --- |
| $\hat A>0$，想提高概率 | **有梯度** | 有梯度 | 无，已经够高 |
| $\hat A<0$，想降低概率 | 无，已经够低 | 有梯度 | **有梯度** |

加粗的两格是 $\min$ 的用处：如果概率朝**错误的方向**跑出范围，梯度仍然保留，好把它拉回来。

[▶ 动图：截断的目标函数](../../demos/ppo-clip.html)

1. 默认优势为 1，比值超过 1.2 之后，目标成为水平线，梯度为 0。
2. 看比值降到 0.6 时，目标仍然是斜线，会被拉回来。
3. 把优势改成 −1，图形左右反过来。

[▶ 动图：同一批数据用很多遍](../../demos/ppo-step.html)

只有少量样本，反复更新 60 轮。

1. “不限制”：估计收益涨到 0.52，**真实收益只有 0.07**。策略几乎只剩一个动作，而它只是在这批样本里碰巧表现好。
2. “截断比值”：估计 0.11，真实 0.05，KL 停在 0.03。
3. 换几批样本再看，不限制时，结果好坏全凭运气。

另一种版本是 KL 惩罚 $r_t\hat A_t-\beta\,\mathrm{KL}$，并根据实际 KL 的大小自动调节 $\beta$。

### 完整的损失

```math
L=L^{\mathrm{CLIP}}-c_1\big(V_\theta(s)-V^{\mathrm{target}}\big)^2+c_2H(\pi_\theta)
```

## 图解

```mermaid
flowchart LR
    C["用当前策略<br/>并行收集 T 步"] --> G["计算 GAE 与回报"]
    G --> O["记下旧概率 log π_old"]
    O --> M["切成小批"]
    M --> U["截断目标 + 价值损失 + 熵"]
    U -->|"重复 K 轮"| M
    U -->|"K 轮之后，丢掉数据"| C
```

## 手算例子

旧概率 0.5， $\epsilon=0.2$：

| 优势 | 新概率 | 比值 | 未截断 | 截断后 | 目标 | 对新概率的梯度 |
| --- | --- | --- | --- | --- | --- | --- |
| +1 | 0.30 | 0.6 | 0.6 | 0.8 | 0.6 | +2 |
| +1 | 0.55 | 1.1 | 1.1 | 1.1 | 1.1 | +2 |
| +1 | 0.70 | 1.4 | 1.4 | 1.2 | 1.2 | **0** |
| −1 | 0.30 | 0.6 | −0.6 | −0.8 | −0.8 | **0** |
| −1 | 0.70 | 1.4 | −1.4 | −1.2 | −1.4 | −2 |

梯度的大小是 $1/0.5=2$。

## 从零实现

```python
import sys, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(1)

# 一、手算例子：旧概率 0.5，优势 ±1，新概率变化时，截断目标和它的梯度
for A in (1.0, -1.0):
    for p in (0.3, 0.45, 0.55, 0.7):
        q = torch.tensor(p, requires_grad=True)
        r = q / 0.5
        L = torch.min(r * A, r.clamp(0.8, 1.2) * A)
        L.backward()
        print(f"优势 {A:+.0f}  新概率 {p}  比值 {r.item():.1f}  目标 {L.item():+.2f}  梯度 {q.grad.item():+.1f}")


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


def train(seed, clip=0.2, epochs=10, kl=0.0, E=16, T=128, iters=60, lr=1e-3, g=0.99, lam=0.95, ent=0.01, mb=256):
    torch.manual_seed(seed)
    env, pi, V = Pole(E), mlp(2), mlp(1)
    o = torch.optim.Adam([*pi.parameters(), *V.parameters()], lr)
    rec, KL, RM = [], [], []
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
            v = V(X)[..., 0]
            adv = gae(torch.ones(T, E), v, V(N)[..., 0], Fl, D, g, lam)
            ret = (adv + v).flatten()
            old = torch.log_softmax(pi(X), -1).flatten(0, 1)
            X, A, adv = X.flatten(0, 1), A.flatten(), adv.flatten()
        for _ in range(epochs):
            for i in torch.randperm(E * T).split(mb):
                lp = torch.log_softmax(pi(X[i]), -1)
                r = (lp - old[i]).gather(1, A[i][:, None])[:, 0].exp()
                a = (adv[i] - adv[i].mean()) / (adv[i].std() + 1e-8)
                s = r * a
                if clip:
                    s = torch.min(s, r.clamp(1 - clip, 1 + clip) * a)
                l = (
                    -s.mean()
                    + 0.5 * F.mse_loss(V(X[i])[:, 0], ret[i]) * 0.01
                    - ent * -(lp.exp() * lp).sum(1).mean()
                    + kl * (old[i].exp() * (old[i] - lp)).sum(1).mean()
                )
                o.zero_grad()
                l.backward()
                nn.utils.clip_grad_norm_(pi.parameters(), 0.5)
                o.step()
        with torch.no_grad():
            lp = torch.log_softmax(pi(X), -1)
            KL.append((old.exp() * (old - lp)).sum(1).mean().item())
            RM.append((lp - old).gather(1, A[:, None]).exp().max().item())
    m = lambda a, b: (lambda L: sum(L) / len(L) if L else 500.0)([v for k, v in rec if iters * a <= k < iters * b])
    return m(0.2, 0.35), m(0.8, 1), sum(KL) / iters, sum(RM) / iters


V_ = {
    "1 轮（等于策略梯度）": dict(epochs=1),
    "10 轮，截断 0.2": {},
    "10 轮，截断 0.1": dict(clip=0.1),
    "10 轮，截断 0.4": dict(clip=0.4),
    "10 轮，不截断": dict(clip=0),
    "10 轮，KL 惩罚 β=1": dict(clip=0, kl=1.0),
    "10 轮，KL 惩罚 β=10": dict(clip=0, kl=10.0),
    "40 轮，截断 0.2": dict(epochs=40),
    "40 轮，不截断": dict(epochs=40, clip=0),
}
if __name__ == "__main__":
    print("4 个种子：早期 / 最后两成的平均坚持步数（最差）  每次更新后的平均 KL  最大概率比")
    for n in sys.argv[1:] or V_:
        R = [train(s, **V_[n]) for s in range(4)]
        c = list(zip(*R))
        print(
            f"{n:<16} {sum(c[0])/4:.0f} / {sum(c[1])/4:.0f}（{min(c[1]):.0f}）   {sum(c[2])/4:.4f}   {sum(c[3])/4:.2f}",
            flush=True,
        )
```

## 关键参数实验

倒立摆，每次收集 2048 步，共 60 次，4 个种子。“早期 / 最后”是平均坚持步数，满分 500：

| 配置 | 早期 / 最后（最差） | 每次更新后的平均 KL | 最大概率比 |
| --- | --- | --- | --- |
| 1 轮 | 246 / 308（191） | 0.0044 | 1.29 |
| **10 轮，截断 0.2** | 428 / 500（500） | 0.0046 | 1.32 |
| 10 轮，截断 0.1 | 411 / 500（500） | 0.0014 | 1.16 |
| 10 轮，截断 0.4 | 304 / 497（490） | 0.0154 | 1.72 |
| **10 轮，不截断** | 160 / 202（149） | **1.92** | **221** |
| 10 轮，KL 惩罚 $\beta=1$ | 377 / 498（493） | 0.0032 | 1.30 |
| 10 轮，KL 惩罚 $\beta=10$ | 101 / 500（500） | 0.0003 | 1.05 |
| 40 轮，截断 0.2 | **492** / 500（500） | 0.0055 | 1.46 |
| 40 轮，不截断 | 118 / 270（119） | 4.41 | 182 |

- 不截断时多用几遍数据反而比只用一遍差。截断之后，40 轮也安全，而且学得最快。
- 截断**不是硬约束**。 $\epsilon=0.2$ 时最大比值是 1.32，因为一条样本的梯度为 0，不代表别的样本不会牵动它。
- $\beta=10$ 过于保守，早期很慢，但最后也学会了。

## 实验结论

PPO 论文在 7 个连续控制任务上的归一化得分：

| 做法 | 得分 |
| --- | --- |
| 不截断、不惩罚 | −0.39 |
| 截断， $\epsilon=0.1$ | 0.76 |
| **截断， $\epsilon=0.2$** | **0.82** |
| 截断， $\epsilon=0.3$ | 0.70 |
| 自适应 KL，最好的一档 | 0.74 |
| 固定 KL 惩罚，最好的一档 | 0.72 |

49 个雅达利游戏，按整个训练过程的平均分计，PPO 赢了 30 个，ACER 赢 18 个；按最后 100 局计，ACER 28 个，PPO 19 个。可见 PPO 的优势是**学得快**，不是最终分数最高。

连续控制的默认配置：每次 2048 步，每批 64 条，10 轮，学习率 $3\times10^{-4}$， $\gamma=0.99,\lambda=0.95$。

### 真正起作用的是什么

“Implementation Matters”发现，PPO 的官方代码里有一批没有写进正文的细节：观测归一化、奖励缩放、价值函数截断、学习率衰减、正交初始化等。把它们拆开比较：

| 配置 | Walker2d | Hopper | Humanoid |
| --- | --- | --- | --- |
| PPO（截断 + 细节） | 3292 | 2513 | 806 |
| 只有截断，没有细节 | 2735 | 2142 | 674 |
| TRPO，没有细节 | 2791 | 2043 | 586 |
| **TRPO + 细节** | 3050 | 2466 | **1030** |
| 只有细节，没有截断 | 2867 | 2371 | 831 |

有细节而不截断，竟比有截断而没有细节的更好。**复现 PPO 时，这些细节与算法本身同样重要**；读论文时也要当心，把功劳全算给标题里的那个想法。这与我的小实验并不矛盾：我的代码没有学习率衰减等保护，去掉截断就立刻崩溃。

## 注意

1. **每轮都打印 KL 和被截断的比例**。KL 超过 0.02 左右就提前停止本批的更新，这是常见的保险。
2. **优势要在小批内标准化**，奖励要缩放到合适的大小，否则价值损失会淹没策略损失。
3. **先加并行环境，再加轮数**。环境足够快时，多收集新数据比反复用旧数据稳。
4. **没有模拟器就用不了**。PPO 要不断用当前策略收集新数据，用真实用户收集既慢又有风险。先考虑[离线策略评估](../70-decision/off-policy-evaluation.md)和[老虎机](bandits.md)。

## 在谱系中的位置

[策略梯度](policy-gradient.md)加上步长限制。与走异策略路线的 [SAC](sac.md) 相比，它更稳、更容易并行，但更费样本。它也是大模型用人类反馈做微调的常用算法。

## 自测

1. 第一轮的第一个小批里，截断起作用吗？
2. 为什么不能简单地写成 $\mathrm{clip}(r)\hat A$，而要再取一次 $\min$？
3. 把轮数从 10 增加到 40，应该同时留意什么？

<details>
<summary>参考答案</summary>

1. 不起作用。此时新旧策略相同，所有比值都是 1，它就是普通的策略梯度。
2. 只写截断，当概率朝错误方向跑出范围时梯度也会是 0，错误就无法纠正。
3. KL 和截断比例。轮数越多，越接近在一批旧数据上过拟合，价值函数也一样。

</details>

## 参考资料

- Schulman 等，TRPO：[arXiv:1502.05477](https://arxiv.org/pdf/1502.05477)
- Schulman 等，PPO：[arXiv:1707.06347](https://arxiv.org/pdf/1707.06347)
- Engstrom 等，实现细节的影响：[arXiv:2005.12729](https://arxiv.org/pdf/2005.12729)

---

上一篇：[策略梯度](policy-gradient.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TD3 与 SAC](sac.md)
