# DreamerV3：在想象中学习

> **一句话**：先学一个能预测世界如何变化的模型，再在模型的“梦境”里训练策略。

- 家族：世界模型与分布目标
- 时间：2023；Nature 2025
- 原文：[arXiv:2301.04104](https://arxiv.org/abs/2301.04104)

## 要解决什么问题

真实环境试错成本高。不同任务的奖励大小相差几个数量级，换任务就得重新调参。

## 图解

```mermaid
flowchart TB
    subgraph WM["世界模型"]
        O["观测 x"] --> E["编码器"]
        E --> Z["离散潜变量 z"]
        H["循环状态 h"] --> Z
        Z --> H2["下一状态 h'"]
        A["动作 a"] --> H2
        H2 --> R["预测奖励、是否结束<br/>重建观测"]
    end
    H2 --> IM["在潜空间里<br/>想象未来若干步"]
    IM --> C["评论家<br/>估计长期回报"]
    IM --> AC["演员<br/>选择动作"]
    C --> AC
    SY["Symlog + Two-hot<br/>统一数值尺度"] -.-> R
    SY -.-> C
```

## 先学世界，再在世界里练习

### 1. 世界模型的六个部分

| 部分 | 公式 | 作用 |
| --- | --- | --- |
| 序列模型 | $h_t=f(h_{t-1},z_{t-1},a_{t-1})$ | 确定性记忆，GRU |
| 编码器 | $z_t\sim q(z_t\mid h_t,x_t)$ | 看到真实观测后的状态 |
| 动力学 | $\hat z_t\sim p(\hat z_t\mid h_t)$ | **不看观测**，猜测状态 |
| 奖励、继续 | $\hat r_t,\hat c_t$ | 预测得分和是否结束 |
| 解码器 | $\hat x_t$ | 重建观测 |

想象时没有观测，只能用动力学模型。所以训练的核心是让 $p$ 接近 $q$。状态 $z$ 是一组离散变量（多个分类分布），用直通估计传梯度。

### 2. 损失

```math
L=L_{pred}+1\cdot L_{dyn}+0.1\cdot L_{rep}
```

- $L_{dyn}=\max(1,\mathrm{KL}[\mathrm{sg}(q)\,\|\,p])$：让动力学去追编码器。
- $L_{rep}=\max(1,\mathrm{KL}[q\,\|\,\mathrm{sg}(p)])$：让编码器稍微迁就，变得更可预测。

系数不对称，是因为主要应由动力学去学习，而不是编码器丢掉信息来迎合。 $\max(1,\cdot)$ 称为 free bits：KL 已低于 1 nat 时不再压缩，把精力留给预测。

**把一个 KL 拆成两个**。 $\mathrm{KL}[q\|p]$ 同时对 $q$ 和 $p$ 有梯度，可以靠两种方式变小： $p$ 学得更准，或 $q$ 丢掉信息变得更好猜。停止梯度把两条路分开，再各给一个系数。对 $p$ 的 logit，梯度是 $p-q$，它只会把 $p$ 拉向 $q$ 的平均。对 $q$ 的梯度则含有 $\log\frac{q}{p}$，会把不同观测的编码拉向同一个 $p$，信息因此减少。

[▶ 动图：动力学去追编码器](../../demos/wm-kl.html)

1. 播放默认设置。KL 停在 1.00 nat，解码器认出观测的概率 98%，动力学 $p$ 给出了三种情况的混合猜测。
2. 把 free bits 调到 0，编码器权重调到 2。KL 压到 0.09，认出观测的概率降到 83%，信息被牺牲了。
3. 两个权重都调到 0，KL 停在 1.92，信息都在，但动力学没有学会，想象会从错误的状态出发。

### 3. 在想象中训练

从回放中的真实状态出发，用动力学模型向前滚动 15 步，在这些虚构轨迹上训练评论家和演员，不消耗真实交互。

[▶ 动图：越远越不准](../../demos/wm-imagine.html)

1. 默认模型只有 4% 的参数误差。想象到第 15 步，平均误差 0.66。
2. 参数误差调到 12%，同样 15 步的误差变成 1.11。
3. 改变想象步数 $H$。折扣 0.95 时，15 步之后的回报仍占总量的 46%，25 步之后占 28%。这部分要交给评论家， $H$ 就是在模型误差与评论家误差之间取舍。

评论家的目标是 $\lambda$ 回报，它把不同步数的估计混合起来：

```math
R_t^\lambda=r_t+\gamma c_t\big[(1-\lambda)v_{t+1}+\lambda R_{t+1}^\lambda\big]
```

$\lambda=0$ 只信评论家， $\lambda=1$ 只信想象出来的奖励，DreamerV3 取 0.95。

**$\lambda$ 是偏差与波动之间的旋钮**。设评论家处处高估 $b$，想象 $H$ 步。把 $\lambda$ 回报展开成各步估计的加权和，它继承的偏差是

```math
b\left[\frac{\gamma(1-\lambda)\big(1-(\gamma\lambda)^{H-1}\big)}{1-\gamma\lambda}+\lambda^{H-1}\gamma^H\right]
```

$\gamma=\lambda=0.95$、 $H=15$ 时是 $0.60\,b$；只信评论家时是 $0.95\,b$；只信奖励时降到 $\gamma^{15}b=0.46\,b$，不为 0，因为第 15 步之后仍要靠评论家。另一方面，每步奖励的波动会随实际使用的步数累加， $\lambda$ 越大波动越大。

[▶ 动图：信评论家，还是信想象](../../demos/wm-lambda.html)

1. 默认 $\lambda=0.95$：偏差平方 0.357，波动 0.209，合计 0.566。最好的取值是 0.97，差别很小。
2. $\lambda=0$ 的合计是 0.957，几乎全是评论家的偏差。
3. 评论家的偏差调到 0，最好的 $\lambda$ 变成 0.23。评论家可靠时应该多信它。
4. 奖励波动调到 0.6，最好的 $\lambda$ 降到 0.40。

所以 0.95 适合训练的大部分时间，那时评论家还不准。它不是所有情形下的最优。

### 4. 一套超参数跨任务的关键

| 技巧 | 解决的问题 |
| --- | --- |
| symlog 变换 $\mathrm{sign}(x)\ln(1+\|x\|)$ | 观测数值尺度不同 |
| symexp 间隔的 two-hot 评论家 | 奖励可能是 0.01，也可能是 10000 |
| 回报按 5–95 分位差归一化，且分母不小于 1 | 固定的探索强度适用于所有任务，奖励稀疏时不放大噪声 |
| 分类分布混入 1% 均匀分布 | 避免概率为 0 导致 KL 爆炸 |

[▶ 动图：同一套超参数怎样吃下不同尺度](../../demos/wm-symlog.html)

1. 第一帧看 symlog 的形状：0 附近接近直线，远处按对数压缩。
2. 第二帧四个任务的回报分位差从 0.004 到 13253，相差 6.5 个数量级。
3. 最后一帧除以 $\max(1,S)$，三个任务变成 1，稀疏奖励的任务保持 0.004，探索项占主导。
4. 分母下限改成 0，稀疏奖励也被放大到 1，策略会去追逐噪声。

## 手算例子

**symlog**： $0.1\to0.095$， $10\to2.40$， $10000\to9.21$。小值几乎不变，大值被压缩，并且可逆。

**回报归一化**：某批回报的 5% 分位为 2，95% 分位为 52， $S=50$，优势除以 50。若奖励稀疏，两个分位都接近 0， $S=\max(1,0)=1$，不会把噪声放大。

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

symlog = lambda x: x.sign()*x.abs().log1p(); symexp = lambda x: x.sign()*x.abs().expm1()
v = torch.tensor([.1, 10., 10000.]); print([round(a, 3) for a in symlog(v).tolist()], [round(a, 2) for a in symexp(symlog(v)).tolist()])

def twohot(y, bins):
    k = torch.searchsorted(bins, y, right=True).clamp(1, len(bins)-1); w = ((y - bins[k-1])/(bins[k] - bins[k-1])).clamp(0, 1)
    return F.one_hot(k-1, len(bins))*(1-w)[..., None] + F.one_hot(k, len(bins))*w[..., None]
bins = symexp(torch.linspace(-20, 20, 255)); y = torch.tensor([.03, 5000.]); print("two-hot 还原", [round(a, 3) for a in (twohot(y, bins) @ bins).tolist()])

class RSSM(nn.Module):
    """h 确定性记忆；z 为 8 组、每组 8 类的离散状态。"""
    def __init__(self, ox, a=2, H=64, G=8, C=8):
        super().__init__(); self.G, self.C = G, C; self.f, self.q, self.p = nn.GRUCell(G*C + a, H), nn.Linear(H + ox, G*C), nn.Linear(H, G*C)
        self.dec, self.rew = nn.Sequential(nn.Linear(H + G*C, 64), nn.ELU(), nn.Linear(64, ox)), nn.Sequential(nn.Linear(H + G*C, 64), nn.ELU(), nn.Linear(64, 1)); self.H = H
    def dist(self, l): return .99*l.view(-1, self.G, self.C).softmax(-1) + .01/self.C          # 1% 均匀混合
    def samp(self, p): s = F.one_hot(torch.distributions.Categorical(probs=p).sample(), self.C).float(); return (s + p - p.detach()).flatten(1)
    def step(self, h, z, a, x=None):                                                         # x 为 None 时就是想象
        h = self.f(torch.cat([z, a], 1), h); p = self.dist(self.p(h)); q = p if x is None else self.dist(self.q(torch.cat([h, x], 1)))
        return h, self.samp(q), p, q
    def init(self, b): return torch.zeros(b, self.H), torch.zeros(b, self.G*self.C)

def env(b, T=12):
    """一维小车：动作 0 向左、1 向右，靠近原点奖励高。"""
    x = torch.rand(b)*4 - 2; X, A, R = [], [], []
    for _ in range(T): a = torch.randint(0, 2, (b,)); x = (x + .4*(a*2-1)).clamp(-3, 3); X.append(x); A.append(a); R.append(torch.exp(-x**2))
    return torch.stack(X, 1)[..., None], F.one_hot(torch.stack(A, 1), 2).float(), torch.stack(R, 1)

torch.manual_seed(0); m = RSSM(1); opt = torch.optim.Adam(m.parameters(), 2e-3); kl = lambda a, b: (a*(a.log() - b.log())).sum((-1, -2))
for _ in range(700):
    x, a, r = env(128); h, z = m.init(128); L = 0
    for t in range(12):
        h, z, p, q = m.step(h, z, a[:, t], x[:, t]); s = torch.cat([h, z], 1)
        L = L + F.mse_loss(m.dec(s), x[:, t]) + F.mse_loss(m.rew(s)[:, 0], r[:, t]) + kl(q.detach(), p).clamp_min(1.).mean() + .1*kl(q, p.detach()).clamp_min(1.).mean()
    opt.zero_grad(); L.backward(); opt.step()
with torch.no_grad():
    torch.manual_seed(9); x, a, r = env(2000); h, z = m.init(2000); e = []
    for t in range(12):
        h, z, *_ = m.step(h, z, a[:, t], x[:, t] if t < 4 else None)                           # 前 4 步看观测，之后全靠想象
        e.append((m.dec(torch.cat([h, z], 1)) - x[:, t]).pow(2).mean().item())
    print("位置方差", round(x.var().item(), 2), " 看观测", round(e[3], 3), " 想象第 1/4/8 步", [round(e[i], 3) for i in (4, 7, 11)])
```

误差随想象步数增加，这就是只滚动 15 步、之后交给评论家估计的原因。

## 关键参数实验

小车的位置决定奖励，动作让它左右移动。观测有两维：位置，以及一维与任务无关的随机数。模型看 6 步观测，之后只靠想象。表中是奖励误差占方差的比例，1 相当于只猜均值。

```python
import torch, torch.nn as nn, torch.nn.functional as F
class RSSM(nn.Module):
    def __init__(s, ox=2, H=48, G=6, C=6, unimix=.01): super().__init__(); s.G, s.C, s.H, s.u = G, C, H, unimix; s.f, s.q, s.p = nn.GRUCell(G*C + 2, H), nn.Linear(H + ox, G*C), nn.Linear(H, G*C); s.dec, s.rew = (nn.Sequential(nn.Linear(H + G*C, 64), nn.ELU(), nn.Linear(64, o)) for o in (ox, 1))
    def dist(s, l): return (1 - s.u)*l.view(-1, s.G, s.C).softmax(-1) + s.u/s.C
    def step(s, h, z, a, x=None):
        h = s.f(torch.cat([z, a], 1), h); p = s.dist(s.p(h)); q = p if x is None else s.dist(s.q(torch.cat([h, x], 1))); k = F.one_hot(torch.multinomial(q.flatten(0, 1), 1)[:, 0], s.C).view_as(q).float(); return h, (k + q - q.detach()).flatten(1), p, q
def env(b, T=16):                                            # 小车位置决定奖励；观测的第二维是与任务无关的噪声
    x = torch.rand(b)*4 - 2; X, A, R = [], [], []
    for _ in range(T): a = torch.randint(0, 2, (b,)); x = (x + .4*(a*2 - 1) + .1*torch.randn(b)).clamp(-3, 3); X.append(torch.stack([x, torch.randn(b)], 1)); A.append(a); R.append(torch.exp(-x**2))
    return torch.stack(X, 1), F.one_hot(torch.stack(A, 1), 2).float(), torch.stack(R, 1)
kl = lambda a, b: (a*((a + 1e-9).log() - (b + 1e-9).log())).sum((-1, -2))
def run(seed, dyn=1., rep=.1, free=1., rec=1., rew=1., unimix=.01, steps=500):
    torch.manual_seed(seed); m = RSSM(unimix=unimix); opt = torch.optim.Adam(m.parameters(), 2e-3)
    for _ in range(steps):
        x, a, r = env(96); h, z, L = torch.zeros(96, m.H), torch.zeros(96, m.G*m.C), 0.
        for t in range(16):
            h, z, p, q = m.step(h, z, a[:, t], x[:, t]); s = torch.cat([h, z], 1); L = L + rec*F.mse_loss(m.dec(s if rec else s.detach()), x[:, t]) + rew*4*F.mse_loss(m.rew(s if rew else s.detach())[:, 0], r[:, t]) + dyn*kl(q.detach(), p).clamp_min(free).mean() + rep*kl(q, p.detach()).clamp_min(free).mean() + (0 if rec else 0*z.sum())
        opt.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(m.parameters(), 10.); opt.step()
    torch.manual_seed(9); x, a, r = env(3000); h, z = torch.zeros(3000, m.H), torch.zeros(3000, m.G*m.C); eo, er, K = [], [], []
    with torch.no_grad():
        Z = []
        for t in range(16):
            h, z, p, q = m.step(h, z, a[:, t], x[:, t] if t < 6 else None); eo.append((m.rew(torch.cat([h, z], 1))[:, 0] - r[:, t]).pow(2).mean().item()/r[:, t].var().item()); K.append(kl(q, p).mean().item())
    return eo[5], eo[8], eo[15], K[5]                         # 看观测、想象 3 步、想象 10 步的奖励误差（占方差比例），KL
print("设置  看观测  想象 3 步  想象 10 步  KL")
for name, o in {"默认": {}, "free bits 4": dict(free=4.), "没有 free bits，两边权重 1": dict(free=0., rep=1.), "奖励不塑造表示": dict(rew=0.)}.items(): print(name, [round(v, 3) for v in run(0, **o)])
```

3 个随机种子平均：

| 设置 | 看得到观测 | 想象 3 步 | 想象 10 步 | KL |
| --- | --- | --- | --- | --- |
| **默认：1 与 0.1，free bits 1** | 0.174 | 0.296 | 0.512 | 0.944 |
| 两边同权重 1 | 0.190 | 0.315 | 0.612 | 0.464 |
| 编码器不迁就（权重 0） | 0.183 | 0.310 | 0.541 | 1.142 |
| 动力学权重 0.1 | 0.166 | 0.298 | 0.539 | 0.952 |
| 没有 free bits | 0.173 | **0.290** | **0.487** | 0.858 |
| free bits 4 | 0.167 | 0.326 | 0.641 | 1.253 |
| 没有 free bits，两边权重 1 | 0.241 | 0.352 | 0.560 | 0.114 |
| 不重建观测 | **0.117** | 0.271 | 0.596 | 0.214 |
| 奖励不塑造表示 | 2.444 | 2.279 | 2.102 | 0.980 |
| 不混入 1% 均匀分布 | 0.167 | 0.305 | 0.561 | 0.954 |

怎么读：

- **KL 压得太狠，信息先丢**。没有 free bits 又两边同权重时，KL 只有 0.114，连看得到观测时的误差都升到 0.241。
- **free bits 太大，动力学学不会**。设为 4 时，KL 低于 4 就没有梯度，看得到观测时很准（0.167），想象 10 步却变差到 0.641。只看当前误差发现不了这个问题。
- 去掉 free bits 在这里反而略好，差距在 0.03 以内。free bits 的价值在于同一个数能适用于上百个任务，单个简单任务看不出来。
- **不重建观测，近处更准，远处更差**：当前误差 0.117 最低，想象 10 步为 0.596。表示不必记住那一维随机数，但也少了一个让动力学保持准确的信号。
- 奖励不塑造表示时误差超过 1。这里奖励头不回传梯度，只靠重建得到的表示不足以让奖励头在 500 步内学好。这与论文“去掉重建梯度比去掉奖励梯度更伤”**相反**：这里的观测只有两维，重建不出多少有用信息；论文用的是画面。

## 实验结论

- 一套固定超参数覆盖 150 多个任务，包括雅达利、连续控制和迷宫类。
- 第一个不依赖人类示范、从零在 Minecraft 中采到钻石的算法。
- 模型越大，不仅最终得分更高，需要的真实交互也更少。

### 论文的消融与规模

- 去掉各项技巧后，影响从大到小是：KL 平衡与 free bits、回报归一化、symexp 间隔的 two-hot。论文只画了曲线，没有数字表，所以这里只列顺序。
- 切断重建的梯度，比切断奖励的梯度损失更大。大部分表示来自无监督的重建。
- 参数量从 1200 万到 4 亿，得分单调上升；每步环境交互对应的训练次数越多，样本效率越高。

| 基准 | DreamerV3 | 对照 |
| --- | --- | --- |
| Atari（中位数，人类水平为 100%） | 830% | MuZero 693% |
| ProcGen | 66.01 | PPG 64.89 |
| DMLab | 71.4 | IMPALA 用 10 倍数据为 85.1 |
| Atari 10 万步（中位数） | 49% | TWM 51% |

- **不是处处第一**：Atari 10 万步的中位数略低于 TWM。DMLab 上给 IMPALA 10 倍的数据，它更高。
- Minecraft 中 10 个随机种子都找到过钻石，但按局计算只有 0.4% 的局成功。“能采到”不等于“稳定采到”。
- 主要超参数：批大小 16，序列长 64，学习率 $4\times10^{-5}$，折扣 0.997， $\lambda=0.95$，想象 15 步，熵系数 $3\times10^{-4}$。

## 可迁移到监督学习的部分

symlog、two-hot 输出头和 1% 均匀混合与强化学习无关，处理长尾数值时可以直接使用。整套世界模型则只在存在**动作**且动作影响结果时才有意义，单纯预测用户行为时不必引入。

## 注意

对用户行为预测没有“动作”可选，可借鉴的是潜状态动力学和 Symlog + Two-hot 这套尺度处理。

## 在谱系中的位置

Two-hot 与 [HL-Gauss](hl-gauss.md) 同类；去掉重建的路线见 [TD-MPC2](td-mpc2.md) 和 [LeWorldModel](leworldmodel.md)。

## 自测

1. symlog(0) 是多少？为什么它比普通对数更适合零值很多的计数？
2. 为什么 $L_{dyn}$ 的系数是 $L_{rep}$ 的 10 倍？
3. 模型在想象中得分很高，真实环境里却很差，可能是什么原因？

<details>
<summary>参考答案</summary>

1. 等于 0。普通对数在 0 处没有定义，symlog 在 0 附近接近线性，大数值才被压缩，零值与小计数都能保留。
2. 希望主要由动力学去学会预测编码，编码器只稍微配合。反过来，编码器会为了好预测而丢掉观测信息，想象的世界就失去细节。
3. 策略找到了模型的漏洞：某些状态动作在模型里被高估。应检查真实轨迹上的多步预测误差，缩短想象步数，并补充策略实际访问区域的真实数据。

</details>

## 参考资料

- 论文：[arXiv:2301.04104](https://arxiv.org/abs/2301.04104)
- 官方代码：[danijar/dreamerv3](https://github.com/danijar/dreamerv3)

---

上一篇：[HL-Gauss](hl-gauss.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TD-MPC2](td-mpc2.md)
