# TD-MPC2：不重建观测的世界模型

> **一句话**：只学对决策有用的潜状态，规划时在潜空间里试走几步再行动。

- 家族：世界模型与分布目标
- 时间：ICLR 2024
- 原文：[arXiv:2310.16828](https://arxiv.org/abs/2310.16828)

## 要解决什么问题

重建全部观测会浪费容量在无关细节上。决策只需要知道奖励和价值会怎样变化。

## 图解

```mermaid
flowchart TB
    O["观测"] --> E["编码器"]
    E --> Z["潜状态 z<br/>SimNorm 归一"]
    A["候选动作序列"] --> D["潜动力学<br/>逐步推演"]
    Z --> D
    D --> R["奖励预测"]
    D --> Q["末端价值 Q"]
    R & Q --> S["给动作序列打分"]
    S --> P["采样优化（MPPI）<br/>反复改进动作"]
    P --> A
    P --> ACT["执行第一步<br/>然后重新规划"]
```

## 隐空间模型加在线规划

### 1. 五个网络

| 网络 | 公式 | 作用 |
| --- | --- | --- |
| 编码器 | $z=h(s,e)$ | 观测变成隐状态 |
| 动力学 | $z'=d(z,a,e)$ | 预测下一隐状态 |
| 奖励 | $\hat r=R(z,a,e)$ | |
| 终值 | $\hat q=Q(z,a,e)$ | 5 个集成，目标取随机两个的较小值 |
| 策略 | $\hat a=p(z,e)$ | 给规划提供初始猜测 |

$e$ 是任务嵌入，长度限制在 1 以内。模型没有解码器，不重建画面。

### 2. 训练损失

```math
L=\sum_{t=0}^{H}\lambda^t\Big(20\,\|z'_t-\mathrm{sg}(h(s'_t))\|^2+0.1\,CE(\hat r_t,r_t)+0.1\,CE(\hat q_t,q_t)\Big),\quad\lambda=0.5
```

奖励和 Q 都在对数空间分 101 个箱，用交叉熵。这与 [HL-Gauss](hl-gauss.md) 的思路一致，不同任务的奖励尺度因此可以混在一起训练。

### 3. SimNorm

隐状态按 8 维一组做 softmax。每组的和恒为 1，数值不会爆炸，又不像离散编码那样难以传梯度。它还让表示倾向稀疏。

**为什么有界就不会爆炸**。每组的输出是概率向量 $p$，长度满足 $\frac{1}{\sqrt V}\le\|p\|\le1$，左边在均匀分布时取到，右边在只有一维非零时取到。总共 $D/V$ 组，所以整个隐状态的长度始终在 $\sqrt{D}/V$ 与 $\sqrt{D/V}$ 之间，与滚动了多少步无关。

[▶ 动图：隐状态滚动 20 步](../../demos/wm-simnorm.html)

1. 默认矩阵每步放大 1.2 倍。不归一化的长度从 3.94 涨到 151，SimNorm 保持在 0.61。
2. 放大倍数改成 0.6，不归一化的状态衰减到 0，信息消失；SimNorm 仍为 0.52。
3. 温度改成 0.2，每组几乎只剩 1 个维度起作用，接近离散编码；改成 5，8 个维度趋于平均。

### 4. 规划

每次决策用 MPPI：

1. 从高斯分布抽 512 条长为 3 的动作序列，其中少量来自策略网络。
2. 用模型滚动，得分为 3 步奖励加终点 Q 值。
3. 取前 64 条，按得分加权更新高斯的均值和方差。
4. 重复 6 轮，只执行第一个动作，下一时刻重新规划。

终值 $Q$ 弥补了规划步数短的缺点，策略网络则提供好的起点。

第 3 步的更新公式是

```math
w_i=\exp\big(\tfrac{1}{\tau}(G_i-G_{max})\big),\qquad \mu=\frac{\sum_iw_iA_i}{\sum_iw_i},\qquad \sigma^2=\frac{\sum_iw_i(A_i-\mu)^2}{\sum_iw_i}
```

得分越高的序列权重越大。与只取平均的交叉熵方法相比，它更相信最好的几条。 $\sigma$ 需要设下限，否则很快收缩到 0，再也找不到更好的动作。

[▶ 动图：抽样、打分、收窄、再抽样](../../demos/wm-mppi.html)

1. 播放默认设置，看抽样范围逐轮收窄，最后右侧显示真实执行的 15 步，平均得分 12.2。
2. 把终点价值改成“不用”，步数仍为 3，得分降到 6.9。小车离目标太远，三步之内看不到任何奖励。
3. 保持“不用”，把步数加到 6，得分回到 12.2。更长的规划可以代替终点价值，但计算量也翻倍。
4. 改成“不准”，得分 6.8。规划会认真地奔向错误的地方。

## 手算例子

动作 3 步，折扣取 0.9，某序列的预测奖励为 1、0、2，终点 Q 为 10：

```math
1+0.9\times0+0.81\times2+0.729\times10=9.91
```

终点价值贡献了 7.29，占大部分。Q 不准时，再精细的规划也会被带偏。

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

print(round(1 + .81*2 + .729*10, 2))
def simnorm(z, V=8): return z.view(*z.shape[:-1], -1, V).softmax(-1).flatten(-2)
print("SimNorm 每组和", simnorm(torch.randn(1, 16)*50).view(2, 8).sum(-1).tolist())

mlp = lambda a, b: nn.Sequential(nn.Linear(a, 64), nn.LayerNorm(64), nn.Mish(), nn.Linear(64, b))
def env(s, a):                                                    # s=(位置,速度)，目标是停在原点
    v = (s[:, 1] + .3*a[:, 0]).clamp(-1, 1); x = (s[:, 0] + v).clamp(-3, 3); n = torch.stack([x, v], 1); return n, torch.exp(-x**2) - .05*a[:, 0]**2

torch.manual_seed(0); h, d, R, Q = mlp(2, 32), mlp(33, 32), mlp(33, 1), mlp(33, 1); Qt = mlp(33, 1); Qt.load_state_dict(Q.state_dict()); pi = mlp(32, 1)
opt = torch.optim.Adam([p for m in (h, d, R, Q) for p in m.parameters()], 1e-3); op = torch.optim.Adam(pi.parameters(), 1e-3)
enc = lambda s: simnorm(h(s)); nxt = lambda z, a: simnorm(d(torch.cat([z, a], 1))); za = lambda z, a: torch.cat([z, a], 1)
for _ in range(1500):
    s = torch.stack([torch.rand(256)*6-3, torch.rand(256)*2-1], 1); z, L, zs = enc(s), 0., []
    for t in range(3):
        a = torch.rand(256, 1)*2 - 1; s2, r = env(s, a)
        with torch.no_grad(): tz = enc(s2); y = r[:, None] + .9*Qt(za(tz, pi(tz).tanh()))
        zs.append(z.detach()); L = L + .5**t*(2*(nxt(z, a) - tz).pow(2).sum(1).mean() + F.mse_loss(R(za(z, a)), r[:, None]) + .1*F.mse_loss(Q(za(z, a)), y)); z, s = nxt(z, a), s2
    opt.zero_grad(); L.backward(); opt.step()
    z = torch.cat(zs); lp = -Q(za(z, pi(z).tanh())).mean(); op.zero_grad(); lp.backward(); op.step()
    with torch.no_grad():
        for u, v in zip(Qt.parameters(), Q.parameters()): u.lerp_(v, .02)

@torch.no_grad()
def plan(s, H=3, N=256, K=32, it=5):
    mu, sd = torch.zeros(H, 1), torch.ones(H, 1)
    for _ in range(it):
        A = (mu + sd*torch.randn(N, H, 1)).clamp(-1, 1); z = enc(s).expand(N, -1); G = torch.zeros(N)
        for t in range(H): G += .9**t*R(za(z, A[:, t]))[:, 0]; z = nxt(z, A[:, t])
        G += .9**H*Q(za(z, pi(z).tanh()))[:, 0]; top = G.topk(K); w = (2*(top.values - top.values[0])).softmax(0)[:, None, None]; E = A[top.indices]
        mu = (w*E).sum(0); sd = ((w*(E-mu)**2).sum(0)).sqrt().clamp_min(.05)
    return mu[:1]
def rollout(policy, n=20, T=15):
    torch.manual_seed(3); tot = 0.
    for _ in range(n):
        s = torch.stack([torch.rand(1)*6-3, torch.zeros(1)], 1)
        for _ in range(T): s, r = env(s, policy(s)); tot += r.item()
    return round(tot/n, 2)
print("随机", rollout(lambda s: torch.rand(1, 1)*2-1), " 只用策略网络", rollout(lambda s: pi(enc(s)).tanh().detach()), " 规划", rollout(plan), "（上限低于 15）")
```

为便于阅读，这里把分箱交叉熵换成均方误差，只用 1 个 Q 网络，数据直接随机采样。

## 实验结论

80 个任务上的规模实验：

| 参数量 | 1M | 5M | 19M | 48M | 317M |
| --- | --- | --- | --- | --- | --- |
| 归一化得分 | 16.0 | 49.5 | 57.1 | 68.0 | 70.6 |

- 单任务版本在 104 个连续控制任务上使用同一套超参数。
- 用多任务模型微调到新任务，少量交互后得分 47.0，从零训练为 24.0。
- 从 4800 万加到 3.17 亿参数，只多 2.6 分，收益明显放缓。

## 与 DreamerV3 对比

| | [DreamerV3](dreamerv3.md) | TD-MPC2 |
| --- | --- | --- |
| 重建观测 | 是 | 否 |
| 决策 | 直接用演员网络 | 每步在线规划 |
| 推理成本 | 低 | 高 |
| 擅长 | 画面、离散动作、长程任务 | 连续控制 |

## 注意

与 JEPA 的差别在于它依赖奖励信号塑造表示。没有奖励时需要另外的防坍塌手段。

## 在谱系中的位置

尺度处理沿用 [DreamerV3](dreamerv3.md) 的思路；无奖励版本对照 [LeWorldModel](leworldmodel.md)。

## 自测

1. 为什么只执行第一步，而不是把规划好的整段动作都执行完？
2. 为什么 Q 的目标要在 5 个网络里随机取两个，再取较小值？
3. 规划比策略网络好多少，应该怎样评估是否值得？

<details>
<summary>参考答案</summary>

1. 模型推演越远误差越大。每走一步就用真实观测修正一次，可以防止误差累积。
2. 最大化动作会偏爱被高估的 Q，取较小值可以压低这种偏差。只取两个而不是全部五个，是为了避免过度悲观。
3. 在相同环境步数下比较两者得分，同时记录每次决策的耗时。若策略网络已接近规划，线上可以只用策略，把规划留给训练时产生数据。

</details>

## 参考资料

- 论文：[arXiv:2310.16828](https://arxiv.org/abs/2310.16828)
- 官方代码：[nicklashansen/tdmpc2](https://github.com/nicklashansen/tdmpc2)
- 项目主页：[tdmpc2.com](https://www.tdmpc2.com)

---

上一篇：[DreamerV3](dreamerv3.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[LeWorldModel](leworldmodel.md)
