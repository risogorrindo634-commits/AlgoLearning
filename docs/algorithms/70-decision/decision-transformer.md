# Decision Transformer：把决策当成续写

> **一句话**：把“还差多少分、现在什么情况、做了什么”排成一句话，让 Transformer 学着续写。想要高分，就在开头写上高分。

- 家族：从预测到决策
- 时间：2021；用于推荐的 DT4Rec 2023、TADT-CSA 2025
- 原文：[Decision Transformer](https://arxiv.org/abs/2106.01345) · [按回报模仿何时有效](https://arxiv.org/abs/2206.01079)

## 要解决什么问题

[CQL 与 IQL](offline-rl.md) 都要学价值函数，训练目标依赖自己的估计，容易不稳定。Decision Transformer（DT）问了一个很直接的问题：日志里既有做得好的，也有做得差的，能不能把它当成**普通的监督学习**？

只模仿全部日志，得到的是平均水平。DT 的办法是把结果也写进输入：模型学的不是“通常怎么做”，而是“**最后得了这么多分的人，当时是怎么做的**”。使用时，把想要的分数写进去即可。

## 推导

### 第一步：把轨迹写成一句话

一条轨迹是状态、动作、奖励的序列。DT 不直接输入奖励，而是输入**剩余回报**，也就是从现在到结束还能拿多少分：

```math
\hat R_t=\sum_{t'=t}^{T}r_{t'}
```

然后按天交错排列：

```math
\tau=(\hat R_1,s_1,a_1,\hat R_2,s_2,a_2,\dots,\hat R_T,s_T,a_T)
```

为什么用剩余回报而不是当天奖励？决策时还不知道当天会得多少分，但可以说出**希望**得多少分。它是一个可以由使用者指定的量。

### 第二步：模型与训练

最近 $K$ 天共 $3K$ 个 Token。三种 Token 各用一个线性层变成向量，**同一天的三个 Token 加上同一个时间嵌入**，送入因果[Transformer](../00-foundations/transformer.md)。在状态 Token 的位置预测动作：

```math
L=-\sum_t\log p_\theta\big(a_t\mid\hat R_{\le t},s_{\le t},a_{<t}\big)
```

离散动作用交叉熵，连续动作用平方误差。没有自举，没有目标网络，没有折扣系数。

### 第三步：使用时逐日扣减

1. 写入目标，例如 $\hat R_1=6$，和当前状态，得到动作。
2. 执行，得到奖励 $r_1$ 和新状态。
3. 下一个目标是 $\hat R_2=\hat R_1-r_1$，继续。

[▶ 动图：告诉它想要多少分，它照着做](../../demos/dt-rollout.html)

1. 默认目标是 6 分。第一行橙色是“还差多少”，每天按实际得分扣减，最后得到 6.15 分，而日志的平均只有 2.03 分。
2. 把目标改成 2 或 4，实际也恰好得 2.00 和 4.00。**同一份日志、同一个模型，换个目标就换一种策略**。
3. 改成 12，只得到 7.75。日志里最高是 8.60，没有样本可以模仿。目标是条件，不是魔法。

动图用“在日志里查找相近处境”代替神经网络，效果等同于一个完美拟合条件分布的 DT。

### 第四步：它学的到底是什么

写成概率，DT 拟合的是 $p(a\mid s,\hat R)$。由贝叶斯公式：

```math
p(a\mid s,\hat R=g)\;\propto\;\underbrace{\pi_0(a\mid s)}_{\text{旧策略多常这样做}}\cdot\underbrace{p(\hat R=g\mid s,a)}_{\text{这样做之后恰好得 }g\text{ 分的概率}}
```

它问的是“得了 $g$ 分的人多半做了什么”，不是“做什么的**平均**得分最高”。结果完全确定时，两者一致。结果带随机性时，就会分道扬镳。

[▶ 动图：想要高分，就会学到赌博](../../demos/dt-luck.html)

1. 稳妥必得 1 分；赌一把有 20% 的机会得 3 分，平均只有 0.6 分，应该选稳妥。
2. 目标设为 3 分。得过 3 分的人 100% 都是赌的，模型于是每次都赌，实际只得 0.60。
3. 目标设为 1 分，反而得到 1.00，选对了。**目标更低，结果更好**。
4. 把赌赢的概率调到 50%，赌的平均分是 1.5，两种方法又一致了。

### 第五步：它不会拼接

DT 以整条轨迹为单位贴标签。甲走好了前半程却搞砸了后半程，整条都是低分，前半程的好动作不会被发现。

[▶ 动图：能不能把两个人的经历拼起来](../../demos/dt-stitch.html)

1. 从 A 出发想要 10 分，日志里没有先例，只能退回到见过的最高 3 分。
2. 切换到动态规划。价值从终点往回传，M 的价值是 10，不管之前是从哪里来的，于是从 A 学会走 M。
3. 切回“按回报模仿”，把“A 出发且得 10 分的人数”调到 1。只要有**一条**完整的好轨迹，它就能学会。

这两点说明了它的适用条件。Brandfonbrener 等人把它写成定理：要接近最优，需要**近似确定的环境、日志里有足够多达到目标回报的轨迹、目标在每一步都自洽**。缺少任意一条，都存在它必然失败的例子。

## 图解

```mermaid
flowchart LR
    G["目标：还差 6 分"] --> T
    S["状态：用户近况"] --> T["因果 Transformer<br/>看最近 K 天"]
    A0["之前的动作"] --> T
    T --> A["今天的动作"]
    A --> E["执行，得到奖励 r"]
    E -->|"还差 6 − r"| G
    E -->|"新状态"| S
```

## 手算例子

日志里有 3 条轨迹，每条 2 天，动作是“发”或“不发”：

| 轨迹 | 第 1 天 | 第 2 天 | $\hat R_1$ | $\hat R_2$ |
| --- | --- | --- | --- | --- |
| 甲 | 发，得 1 | 不发，得 2 | 3 | 2 |
| 乙 | 不发，得 0 | 发，得 1 | 1 | 1 |
| 丙 | 发，得 1 | 发，得 0 | 1 | 0 |

假设第 1 天状态相同。

- 不看目标，直接模仿：第 1 天有 $2/3$ 的概率发，第 2 天也是 $2/3$，会学到甲和丙的混合。
- 目标 3 分：第 1 天只有甲符合，选“发”，得 1，剩 2；第 2 天剩余 2 分的只有甲，选“不发”，得 2。总分正好 3。
- 目标 1 分：第 1 天乙、丙各占一半。

## 从零实现

一个 10 天的触达问题：活跃度越高，每天得分越多；发消息和发券都能提升活跃度，也会增加疲劳；疲劳时再打扰，活跃度会大跌。**疲劳度不告诉模型**，它只能从自己的动作历史中推断。

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(2); T = 10                    # 连续 10 天，每天选：0 不打扰、1 发消息、2 发券
def step(e, f, a):                                                        # e 活跃度 0–4，f 疲劳度 0–3（模型看不到 f），全部确定
    if a == 0: return (e if f > 0 else np.maximum(e - 1, 0)), max(f - 1, 0), e / 4
    ne = min(e + 1, 4) if f < 2 else max(e - 2, 0)
    return ne, min(f + 1, 3), e / 4 - (.0 if a == 1 else -.15 if f == 0 else .5)       # 券只在用户不疲劳时划算
from functools import lru_cache
@lru_cache(None)
def best(e, f, t): return 0. if t == T else max(r + best(ne, nf, t + 1) for ne, nf, r in (step(e, f, a) for a in range(3)))
def play(choose):                                                         # 从 e=1, f=0 出发
    e, f, E, Ac, Re = 1, 0, [], [], []
    for t in range(T): E.append(e); a = choose(E, Ac, Re); e, f, r = step(e, f, a); Ac.append(a); Re.append(r)
    return E, Ac, Re
rng = np.random.default_rng(0); D = [play(lambda *_: rng.choice(3, p=[.3, .4, .3])) for _ in range(3000)]
E, Ac = (torch.tensor([d[i] for d in D]) for i in (0, 1)); Re = torch.tensor([d[2] for d in D], dtype=torch.float32); RTG = Re.flip(1).cumsum(1).flip(1); G = RTG[:, 0]

class DT(nn.Module):
    def __init__(s, d=48, K=T, use_r=True):
        super().__init__(); s.K, s.use_r = K, use_r; s.r, s.s, s.a, s.t = nn.Linear(1, d), nn.Embedding(5, d), nn.Embedding(3, d), nn.Embedding(T, d)
        s.tr = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0., batch_first=True, norm_first=True), 2, enable_nested_tensor=False); s.out = nn.Linear(d, 3)
    def forward(s, R, E, A, t):                                           # 三种 Token 交错排列；同一天共用一个时间嵌入
        B, L = E.shape; p = s.t(t); r = s.r(R[..., None]) if s.use_r else torch.zeros_like(p)
        x = torch.stack([r + p, s.s(E) + p, s.a(A) + p], 2).reshape(B, 3 * L, -1)
        return s.out(s.tr(x, mask=nn.Transformer.generate_square_subsequent_mask(3 * L))[:, 1::3])                                 # 只在状态 Token 处输出动作

def train(idx, K=T, use_r=True, steps=1200):
    m = DT(K=K, use_r=use_r); o = torch.optim.AdamW(m.parameters(), 2e-3)
    for _ in range(steps):
        b = idx[torch.randint(len(idx), (128,))]; j = int(torch.randint(T - K + 1, (1,))); c = slice(j, j + K)
        l = F.cross_entropy(m(RTG[b, c], E[b, c], Ac[b, c], torch.arange(j, j + K).expand(128, K)).flatten(0, 1), Ac[b, c].flatten()); o.zero_grad(); l.backward(); o.step()
    return m.eval()

@torch.no_grad()
def rollout(m, target, n=200, seed=1):
    r = np.random.default_rng(seed); out = []
    def choose(E, A, R):
        t = len(E); k = min(m.K, t); left = [target - sum(R[:i]) for i in range(t)]                                                    # 已拿到的奖励要从目标里扣掉
        z = m(torch.tensor([left[-k:]], dtype=torch.float32), torch.tensor([E[-k:]]), torch.tensor([(A + [0])[-k:]]), torch.arange(t - k, t)[None])[0, -1]
        return int(r.choice(3, p=torch.softmax(z.double(), 0).numpy()))
    for _ in range(n): out.append(sum(play(choose)[2]))
    return np.mean(out)

if __name__ == "__main__":
    print(f"数据：均值 {G.mean():.2f}，前 10% 门槛 {G.quantile(.9):.2f}，最高 {G.max():.2f}；动态规划最优 {best(1, 0, 0):.2f}")
    all_, top = torch.arange(len(G)), torch.where(G >= G.quantile(.9))[0]; m, bc, bc10, m1 = train(all_), train(all_, use_r=False), train(top, use_r=False), train(all_, K=1)
    print(f"克隆全部 {rollout(bc, 0):.2f}，只克隆前 10% {rollout(bc10, 0):.2f}")
    for tg in (1., 2., 3., 4., 5., 6., 8., 12.): print(f"目标 {tg:<4} 实际：看 10 天 {rollout(m, tg):.2f}  只看当天 {rollout(m1, tg):.2f}")
```

四个模型依次训练，2 核 CPU 上约 3 分钟。日志来自随机策略，平均 2.07 分，最高 8.55 分；知道疲劳度的动态规划能得 8.70 分。

| 方法 | 实际得分 |
| --- | --- |
| 模仿全部日志 | 1.89 |
| 只模仿得分最高的 10% | 6.86 |

| 目标 | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DT，看 10 天 | 0.98 | 1.98 | 2.98 | 3.95 | 4.88 | 5.85 | 7.55 | **7.62** |
| DT，只看当天 | 0.91 | 1.74 | 2.61 | 3.54 | 4.32 | 5.02 | 5.98 | 6.10 |

- 目标在 6 分以内时，实际得分几乎与目标重合，一个模型覆盖了从差到好的所有策略。
- 目标 8 分时得 7.55，超过只模仿前 10% 的 6.86，因为它用上了全部 3000 条数据。
- **上下文长度很关键**。只看当天就无法推断疲劳，目标 8 分时只得 5.98。
- 这个环境是确定的，随机策略也恰好覆盖了好轨迹，正是 DT 最有利的条件。

## 实验结论

- **原论文**：在 D4RL 的 9 项行走任务上平均 74.7 分，CQL 63.9 分，模仿 46.4 分。但只模仿最好的 10% 数据，与 DT 几乎一样好（各项平均 56.7 对 56.1）。论文指出，DT 的好处是不需要事先知道该取前百分之几。
- **基线很重要**：[IQL](offline-rl.md) 论文用新版数据重测，CQL 是 698.5，高于 DT 的 672.6；蚂蚁迷宫需要拼接，DT 只有 112.2，IQL 是 378.0。
- **奖励稀疏或延迟是它的强项**。把奖励全部挪到最后一步，Hopper 三个数据集上 CQL 从 111.0、58.0、48.6 掉到 9.0、5.2、2.0，DT 是 107.3、60.7、78.5，几乎不变。
- **上下文**：Atari 的 Pong 游戏，看 50 步得 106.1，只看 1 步得 2.5。
- **系统比较**（[2305.14550](https://arxiv.org/abs/2305.14550)）：奖励稀疏、数据质量差时首选 DT；CQL 用约 5% 的数据就能达到峰值，DT 需要约 20%；随机性很强且数据质量低时，CQL 更稳。

### 用在推荐上

- [DT4Rec](https://arxiv.org/abs/2303.06347) 把用户留存写成目标。在 IQiYi 数据上，去掉对比学习后，它的留存提升指标从 26.0% 掉到 18.3%。留存由学出来的奖励模型打分，不是真实用户的反应。
- 快手海外版的 [TADT-CSA](https://arxiv.org/html/2507.20327v2) 用在直播排序上，5 天的线上实验中，相对使用同一状态压缩模块的 SAC，直播观看时长 +2.83%。

## 用在流失预测时

1. 适合的场景：结果要很久才知道（例如 90 天留存），中间没有可靠的当天奖励，并且有大量不同强度的历史触达。
2. 目标不要写得过高。先看日志中同类用户的回报分布，取 80% 到 90% 分位数附近。
3. 用户行为本身很随机，“最后留下来的人”里有很多本来就会留下，容易把**好运当成策略**。务必先用平均得分与 IQL、只模仿前 10% 三方比较。
4. 目标可以按人设定，例如对高价值用户写更高的目标，这是它独有的便利。

## 注意

1. 目标与状态不匹配时（给一个即将流失的人写最高分），输入是训练中没有出现过的组合，行为不可预料。
2. 它没有显式的“保守”机制，安全感来自始终模仿日志中出现过的动作。
3. 论文里的“比日志最好还好”只在 Seaquest 等个别情形出现，不要当成一般能力。

## 在谱系中的位置

与 [CQL 与 IQL](offline-rl.md) 互为对照：一个传递价值，一个模仿结果。骨干就是因果 [Transformer](../00-foundations/transformer.md)。“把目标写进输入”与 [PinRec 的效果条件化](../30-user-behavior/generative-rec.md)是同一个想法；“换成序列续写”与 [SASRec](../30-user-behavior/sasrec.md) 一脉相承。上线之前仍要做[离线策略评估](off-policy-evaluation.md)。

## 自测

1. 为什么输入剩余回报，而不是当天的奖励？
2. 目标越高越好吗？
3. 只模仿得分最高的 10% 与 DT 几乎一样好，DT 还有什么价值？

<details>
<summary>参考答案</summary>

1. 决策时当天的奖励还没有发生，无法作为输入。剩余回报可以由使用者指定，并在每天得到奖励后更新。
2. 不是。超出日志范围后没有样本可模仿；结果带随机性时，过高的目标会引向高风险动作，平均得分反而更低。
3. 不用事先决定取前百分之几，还能用上全部数据，数据少时更有利；同一个模型可以给出不同目标的策略。如果只需要最好的一种策略，数据又充足，直接模仿前 10% 是更简单的基线。

</details>

## 参考资料

- Decision Transformer：[arXiv:2106.01345](https://arxiv.org/pdf/2106.01345)
- 按回报模仿何时有效：[arXiv:2206.01079](https://arxiv.org/pdf/2206.01079)
- 何时选择 Decision Transformer：[arXiv:2305.14550](https://arxiv.org/pdf/2305.14550)
- DT4Rec：[arXiv:2303.06347](https://arxiv.org/pdf/2303.06347)；TADT-CSA：[arXiv:2507.20327](https://arxiv.org/html/2507.20327v2)

---

上一篇：[离线强化学习](offline-rl.md) ｜ [返回目录](../../../README.md)
