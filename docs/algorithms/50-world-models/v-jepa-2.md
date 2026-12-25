# V-JEPA 2：先看一百万小时视频，再学会动手

> **一句话**：先只看视频，靠“猜出被遮住部分的特征”学会理解画面。再用很少的带动作的数据，学会“做了这个动作，特征会变成什么”，就能直接规划动作去达到目标。

- 家族：世界模型
- 时间：2025
- 原文：[V-JEPA 2](https://arxiv.org/abs/2506.09985)

## 要解决什么问题

世界模型要回答：“我做了这个动作之后，会发生什么？”学它需要（现状，动作，结果）这样的数据，采集很贵，机器人尤其如此。

没有动作的数据却到处都是，例如网络视频。用户数据也一样：**行为日志有几十亿条，随机发券的实验记录只有几千条**。

于是分两步：

1. 用海量的无动作数据，学会**表示世界**。
2. 用少量带动作的数据，学会**动作怎样改变世界**。

## 推导

### 第一步：遮住一块，猜它的特征

把视频切成小块，遮住大部分。编码器 $E_\theta$ 只看留下的块，预测器 $P_\phi$ 猜出被遮住的块的**特征**：

```math
\mathcal L=\big\|P_\phi(\Delta_y,\,E_\theta(x))-\mathrm{sg}\big(E_{\bar\theta}(y)\big)\big\|_1
```

- $x$ 是留下的部分， $y$ 是完整视频， $\Delta_y$ 说明要猜哪些位置。
- $E_{\bar\theta}$ 是老师，参数是学生的滑动平均， $\mathrm{sg}$ 表示不回传梯度。
- 误差用绝对值，不用平方。

为什么不直接猜像素？

[▶ 动图：猜画面，还是猜特征](../../demos/vj-target.html)

1. 播放。小车在动，背景是每帧都不同的雪花。雪花强度 0.5 时，像素误差里 93% 来自雪花，怎样学都降不下去。
2. 雪花强度调到 0，像素误差全部与小车有关，猜像素也没有问题。
3. 调到 1，98% 来自雪花。**模型的力气花在了猜不出的东西上**。

猜特征时，老师可以不把雪花写进特征。风险是老师和学生一起变成常数，误差也为 0，这叫坍塌。滑动平均、停止梯度和额外的预测器一起防止坍塌，道理见 [自监督的几种范式](../00-foundations/ssl-paradigms.md)。

### 第二步：放大

论文在四个方向上放大，都有收益：

| 放大什么 | 平均准确率的提升 |
| --- | --- |
| 数据，从 200 万段到 2200 万段视频 | +1.0 |
| 模型，从 3 亿到 10 亿参数 | +1.5 |
| 训练时间 | +0.8 |
| 分辨率和其余改动，累计 | 84.2 升到 88.2 |

### 第三步：冻结编码器，学动作的后果

编码器不再更新。另外训练一个预测器，输入过去的特征 $z$、动作 $a$ 和机械臂状态，输出下一刻的特征：

```math
\hat z_{t+1}=P_\psi\big(z_{\le t},a_{\le t}\big)
```

损失有两项：

- **单步**：每一步都给真实的 $z_t$，预测 $z_{t+1}$。
- **连续推演**：把自己的预测喂回去，走 2 步，再与真实特征对齐。

[▶ 动图：一步准，不等于连走十步也准](../../demos/vj-rollout.html)

1. 播放。蓝点每一步都从真实位置出发，误差一直很小，最后一步 0.035。橙线只看自己的预测，误差最大到 0.244。
2. 勾选“训练时练过连续推演”，最大误差降到 0.068。
3. 单步偏差调到 0.08，连续推演的误差升到 0.723。

动图中“练过”的效果是设定出来的，用来说明机制。

### 第四步：规划，给一张目标画面就行

把目标画面也编码成 $z_{\text{目标}}$。要找一串动作，让预测的特征最接近它：

```math
a^*_{1:H}=\arg\min_{a_{1:H}}\ \big\|\hat z_{H}(a_{1:H})-z_{\text{目标}}\big\|_1
```

用交叉熵方法求解：

1. 从高斯分布抽许多串动作，在模型里推演。
2. 留下最接近目标的少数几串，用它们更新高斯的均值和方差。
3. 重复几轮，**只执行第一个动作**，看到新画面后重新规划。

[▶ 动图：给一个目标，让模型自己找动作](../../demos/vj-plan.html)

1. 播放。6 轮之后，路径绕过了墙，执行后离目标 0.12。
2. 每轮只试 10 串，停在 0.40，卡在墙边。**直线距离变近，路却不通**。
3. 模型误差调到 0.2：模型认为离目标只有 0.03，真的执行却离 0.54。搜索会专门找出模型出错的地方。
4. 误差调回 0.04，勾选“目标给中间一步”，执行后离目标 0.03。论文做较长的抓取任务时，也要人给出中间的画面。

全程没有奖励，也没有为每个任务重新训练。

## 图解

```mermaid
flowchart TB
    V["一百万小时视频<br/>没有动作"] --> M["遮住大部分"] --> E["编码器"] --> P["猜被遮住的特征"]
    V --> T["老师编码器<br/>滑动平均"] --> P
    E ==>|"冻结"| E2["编码器"]
    R["62 小时机器人录像<br/>带动作"] --> E2 --> A["动作条件预测器<br/>z + 动作 → 下一个 z"]
    G["目标画面"] --> E2
    A --> C["试许多串动作<br/>留下最接近目标的"] --> X["只执行第一步"]
    X -->|"看到新画面"| E2
```

## 手算例子

一维的例子。现在 $z=0$，目标 $z=3$，模型是 $\hat z=z+a$，两步，每步 $|a|\le2$。

第一轮抽 4 串，留下最好的 2 串：

| 动作 | 推演结果 | 与目标的距离 |
| --- | --- | --- |
| $(1,0)$ | 1 | 2 |
| $(2,0.5)$ | 2.5 | **0.5** |
| $(-1,1)$ | 0 | 3 |
| $(1.5,2)$ | 3.5 | **0.5** |

新的均值是 $(1.75,1.25)$，标准差是 $(0.25,0.75)$。均值对应的结果已经是 3.0。执行第一个动作 1.75，再看实际到了哪里，重新规划。

## 从零实现

```python
import copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1); S, PZ, D = 16, 4, 48; N = (S // PZ) ** 2; yy, xx = torch.meshgrid(torch.linspace(0, 1, S), torch.linspace(0, 1, S), indexing="ij")

def render(p, g, noise=.7):
    """16×16 的画面：p 是可以控制的小车（亮斑），再加每帧都不同的雪花。雪花占了画面波动的大部分。"""
    return 2.5 * torch.exp(-((xx - p[:, 0, None, None]) ** 2 + (yy - p[:, 1, None, None]) ** 2) / .03) + noise * torch.randn(len(p), S, S, generator=g)
def video(n, L, seed):
    """小车按动作移动，每步最多 0.15。返回画面、动作、小车的真实位置。"""
    g = torch.Generator().manual_seed(seed); p = torch.rand(n, 2, generator=g); X, A, Q = [render(p, g)], [], [p]
    for _ in range(L - 1): a = (torch.rand(n, 2, generator=g) * 2 - 1) * .15; p = (p + a).clamp(0, 1); X.append(render(p, g)); A.append(a); Q.append(p)
    return torch.stack(X, 1), torch.stack(A, 1), torch.stack(Q, 1)
patch = lambda x: x.reshape(*x.shape[:-2], S // PZ, PZ, S // PZ, PZ).transpose(-3, -2).reshape(*x.shape[:-2], N, PZ * PZ)
class Trunk(nn.Module):
    def __init__(s, L=2, d=D): super().__init__(); s.a = nn.ModuleList([nn.MultiheadAttention(d, 4, batch_first=True) for _ in range(L)]); s.f = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) for _ in range(L)]); s.n = nn.ModuleList([nn.LayerNorm(d) for _ in range(L + 1)])
    def forward(s, h):
        for a, f, n in zip(s.a, s.f, s.n): u = n(h); h = h + a(u, u, u, need_weights=False)[0]; h = h + f(h)
        return s.n[-1](h)
class Enc(nn.Module):
    def __init__(s): super().__init__(); s.i = nn.Linear(PZ * PZ, D); s.p = nn.Parameter(.1 * torch.randn(1, N, D)); s.t = nn.Parameter(.1 * torch.randn(1, 2, 1, D)); s.b = Trunk()
    def forward(s, x, keep=None):                                             # x：(B, 2 帧, N, 像素)；keep：留下哪些格子
        h = (s.i(x) + s.p[:, None] + s.t).flatten(1, 2); return s.b(h if keep is None else h.gather(1, keep[..., None].expand(-1, -1, D)))
    @torch.no_grad()
    def one(s, x): return F.layer_norm(s(patch(x)[:, None].expand(-1, 2, -1, -1))[:, N:], (D,))       # 单张画面：重复两次，取后一半
def pretrain(kind, X, seed=0, steps=3000, B=96):
    """遮住 60% 的格子去猜。隐空间：猜滑动平均老师的特征；像素：猜原始像素。"""
    torch.manual_seed(seed); np.random.seed(seed); e = Enc()
    if kind == "随机编码器": return e
    t = copy.deepcopy(e); pr, mk, pos = Trunk(1), nn.Parameter(torch.zeros(1, 1, D)), nn.Parameter(.1 * torch.randn(1, 2 * N, D)); out = nn.Linear(D, D if kind == "隐空间" else PZ * PZ); opt = torch.optim.AdamW([*e.parameters(), *pr.parameters(), *out.parameters(), mk, pos], 1e-3, weight_decay=.01); K = 13
    for i in range(steps):
        for q in opt.param_groups: q["lr"] = 1e-3 * min(1, i / 200, 1.02 - i / steps)
        b, s = torch.randint(0, len(X), (B,)), np.random.randint(X.shape[1] - 1); x = patch(X[b, s:s + 2]); o = torch.rand(B, 2 * N).argsort(1); keep = o[:, :K]; h = mk.expand(B, 2 * N, D).scatter(1, keep[..., None].expand(-1, -1, D), e(x, keep)); y = out(pr(h + pos)); m = torch.ones(B, 2 * N).scatter(1, keep, 0.)
        with torch.no_grad(): tg = F.layer_norm(t(x), (D,)) if kind == "隐空间" else x.flatten(1, 2)
        l = ((y - tg).abs().mean(-1) * m).sum() / m.sum(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(e.parameters(), 1.); opt.step()
        with torch.no_grad(): [a.lerp_(c, .01) for a, c in zip(t.parameters(), e.parameters())]
    return t if kind == "隐空间" else e
def probe(e, X, P, Xt, Pt):
    """冻结编码器，用线性回归读出小车的位置，看特征里有没有这条信息。"""
    f = lambda x: torch.cat([e.one(x).flatten(1), torch.ones(len(x), 1)], 1); A = f(X); w = torch.linalg.solve(A.T @ A + 30 * torch.eye(A.shape[1]), A.T @ P); return (f(Xt) @ w - Pt).norm(dim=1).mean().item()
class AC(nn.Module):
    """动作条件预测器：现在的特征 + 动作 → 下一刻的特征。"""
    def __init__(s): super().__init__(); s.a = nn.Linear(2, D); s.p = nn.Parameter(.1 * torch.randn(1, N, D)); s.b = Trunk(2); s.o = nn.Linear(D, D)
    def forward(s, z, a): return F.layer_norm(z + s.o(s.b(z + s.p + s.a(a / .15)[:, None])), (D,))
def dynamics(e, X, A, roll, seed=0, steps=1500):
    torch.manual_seed(seed); m = AC(); opt = torch.optim.AdamW(m.parameters(), 1e-3); Z = torch.stack([e.one(X[:, t]) for t in range(X.shape[1])], 1)
    for i in range(steps):
        for q in opt.param_groups: q["lr"] = 1e-3 * min(1, i / 100, 1.02 - i / steps)
        b, t = torch.randint(0, len(X), (64,)), torch.randint(0, X.shape[1] - 2, (64,)); z = m(Z[b, t], A[b, t]); l = (z - Z[b, t + 1]).abs().mean()
        if roll: l = l + (m(z, A[b, t + 1]) - Z[b, t + 2]).abs().mean()                 # 把自己的预测再喂回去一步
        opt.zero_grad(); l.backward(); opt.step()
    return m
@torch.no_grad()
def control(e, m, n=60, H=4, T=6, pop=64, iters=4, seed=5):
    """给一张目标画面，搜索一串动作让预测的特征最接近目标特征，只执行第一步，再重新规划。"""
    g = torch.Generator().manual_seed(seed); torch.manual_seed(seed); p = torch.rand(n, 2, generator=g); ang = torch.rand(n, generator=g) * 6.283; goal = (p + .45 * torch.stack([ang.cos(), ang.sin()], 1)).clamp(.05, .95); d0 = (p - goal).norm(dim=1).mean().item()
    if m is not None: zg = e.one(render(goal, g)).repeat_interleave(pop, 0)
    for _ in range(T):
        if m is None: a = (torch.rand(n, 2, generator=g) * 2 - 1) * .15
        else:
            z0 = e.one(render(p, g)).repeat_interleave(pop, 0); mu, sd = torch.zeros(n, H, 2), torch.full((n, H, 2), .12)
            for _ in range(iters):
                c = (mu[:, None] + sd[:, None] * torch.randn(n, pop, H, 2)).clamp(-.15, .15); z, J = z0, 0.
                for h in range(H): z = m(z, c[:, :, h].reshape(-1, 2)); J = J + (z - zg).abs().mean((1, 2)) * (1. if h == H - 1 else .3)
                k = J.view(n, pop).topk(8, 1, largest=False).indices; el = c.gather(1, k[..., None, None].expand(-1, -1, H, 2)); mu, sd = el.mean(1), el.std(1) + .01
            a = mu[:, 0]
        p = (p + a).clamp(0, 1)
    d = (p - goal).norm(dim=1); return d0, d.mean().item(), (d < .12).float().mean().item()
if __name__ == "__main__":
    X, _, P = video(6000, 6, 0); Xa, Aa, _ = video(1000, 6, 1); Xt, At, Pt = video(1000, 6, 2); d = control(None, None); print(f"目标平均在 {d[0]:.3f} 之外。随机动作：最后相距 {d[1]:.3f}，到达 {d[2]:.2f}", flush=True)
    for kind in ("随机编码器", "像素", "隐空间"):
        e = pretrain(kind, X); pe = probe(e, X[:3000, 0], P[:3000, 0], Xt[:, 0], Pt[:, 0]); print(f"[{kind}] 线性读出位置的误差 {pe:.3f}", flush=True)
        for nm, na, roll in (("1000 段带动作的录像，含两步推演", 1000, True), ("1000 段，只学一步", 1000, False), ("100 段，含两步推演", 100, True)):
            m = dynamics(e, Xa[:na], Aa[:na], roll)
            with torch.no_grad():
                Z = [e.one(Xt[:, t]) for t in range(6)]; z = Z[0]; er = []
                for t in range(5): z = m(z, At[:, t]); er.append(((z - Z[t + 1]).abs().mean() / (Z[0] - Z[t + 1]).abs().mean()).item())
            _, a, b = control(e, m); print(f"   {nm:18s} 推演 1 / 5 步的误差（“原地不动”为 1）{er[0]:.2f} / {er[4]:.2f}  最后相距 {a:.3f}  到达 {b:.2f}", flush=True)
```

16×16 的画面里有一辆可以控制的小车和每帧不同的雪花。先用 6000 段**没有动作**的录像训练编码器，再用 1000 段或 100 段带动作的录像训练预测器，最后给一张目标画面，规划 6 步。比较三种编码器：不训练的、猜像素的、猜特征的。一个随机种子，单线程 CPU 约 20 分钟。

目标平均在 0.330 之外，每步最多走 0.15。随机动作最后相距 0.374，到达率 0.12（距离小于 0.12 算到达）。

| 编码器 | 线性读出位置的误差 | 训练预测器的数据 | 推演 1 / 5 步的误差 | 最后相距 | 到达率 |
| --- | --- | --- | --- | --- | --- |
| 不训练 | 0.136 | 1000 段，含两步推演 | 0.78 / 0.78 | 0.119 | 0.80 |
| 不训练 | 0.136 | 1000 段，只学一步 | 0.79 / 0.81 | 0.139 | 0.65 |
| 不训练 | 0.136 | 100 段，含两步推演 | 0.84 / 0.87 | 0.214 | 0.43 |
| 猜像素 | 0.039 | 1000 段，含两步推演 | 0.66 / 0.48 | 0.060 | 0.93 |
| 猜像素 | 0.039 | 1000 段，只学一步 | 0.65 / 0.50 | 0.058 | 0.97 |
| 猜像素 | 0.039 | 100 段，含两步推演 | 0.68 / 0.53 | 0.061 | 0.97 |
| 猜特征 | 0.055 | 1000 段，含两步推演 | 0.72 / 0.62 | 0.070 | 0.90 |
| 猜特征 | 0.055 | 1000 段，只学一步 | 0.71 / 0.67 | 0.067 | 0.93 |
| 猜特征 | 0.055 | 100 段，含两步推演 | 0.76 / 0.68 | 0.082 | 0.87 |

推演误差以“假设画面不变”为 1。各编码器的特征不同，这一列只宜在同一个编码器内比较。

- **先看无动作的录像，确实省下带动作的数据**。只有 100 段带动作的录像时，不训练的编码器到达率 0.43，猜特征的 0.87，猜像素的 0.97。
- **猜特征在这里没有胜过猜像素**，读出位置和规划都略差。画面里只有一辆车，结构极简单，雪花又完全独立，猜像素学到的平均图像恰好就是小车。论文的理由针对真实视频：细节复杂、又无法完全猜准。这个小实验没有重现那种情形，不能用来支持论文的主张。
- **两步推演的训练没有稳定的好处**。它让第 5 步的误差略低（0.62 对 0.67，0.48 对 0.50），到达率却没有提高。每走一步都会重新观察，长推演本来就用得少。
- **不训练的编码器也能到达 0.80**，前提是有 1000 段带动作的数据。比较预训练方法时，这个对照必不可少。
- 每行只有 60 次试验、一个种子，到达率相差 0.05 以内没有意义。

## 实验结论

- **理解视频**：冻结编码器、只训练一个分类头，Something-Something v2 准确率 77.3%，ImageNet 84.6%。
- **预测接下来的动作**：Epic-Kitchens-100 上 39.7%，论文报告为当时最好。
- **动手**：只用 62 小时公开的机器人录像训练预测器，不在新实验室采集任何数据。伸手到指定位置成功率 100%；抓杯子 65%，抓盒子 25%；抓起再放下 80% 和 65%。对照方法 Octo 分别是 15%、0%、15% 和 10%。
- **规划速度**：每个动作约 16 秒，用生成视频的模型 Cosmos 做同样的规划要 4 分钟。**预测特征比生成画面省得多**。
- 论文承认的不足：对摄像头的位置敏感；长时间的规划会累积误差；目标必须是画面，还不能用文字。

机器人实验的规模不大，成功率来自少量重复，不宜过度解读。

## 用在流失预测时

1. 对应关系：视频是行为日志，动作是发券、推送，机器人录像是**随机实验**的记录。先用全部日志预训练编码器，再用实验数据训练动作预测器。
2. 编码器冻结之后，几千条实验记录就可能够用。普通日志里的动作不是随机给的，直接拿来学后果会混入选择偏差，处理办法见 [从预测到决策](../70-decision/README.md) 一族。
3. “目标”可以是一群活跃用户的平均特征。这时要小心：特征接近活跃用户，不等于真的变得活跃。
4. 在日志里猜特征而不猜原始事件，可以忽略点击中的随机噪声，对应的做法见 [LeWorldModel](leworldmodel.md)。

## 注意

1. 猜特征的损失不能用来比较模型好坏。坍塌时损失最低，一定要用下游任务检查。
2. 目标距离只看特征是否接近，不知道哪些步骤危险。上线前要加约束。
3. 老师忽略的信息就永远丢失了。如果被忽略的恰好是业务关心的小信号，后面无法补救。

## 在谱系中的位置

[LeWorldModel](leworldmodel.md) 用一个正则项防止坍塌，编码器和预测器一起训练，规模小；V-JEPA 2 用滑动平均老师，分两阶段，规模大。[TD-MPC2](td-mpc2.md) 同样在隐空间里规划，但需要奖励。[MuZero](muzero.md) 的隐状态只为奖励和价值服务，换一个任务就要重新训练；V-JEPA 2 的特征与任务无关。[DreamerV3](dreamerv3.md) 则选择还原观测。

## 自测

1. 预训练视频里没有动作，为什么对学习动作的后果有帮助？
2. 规划时为什么只执行第一步？
3. 为什么说搜索会“专门找出模型出错的地方”？

<details>
<summary>参考答案</summary>

1. 它已经学会把画面变成与物体、位置、运动有关的特征。动作预测器只需学习这些特征怎样随动作改变，任务小了很多。
2. 模型有误差，越往后越不准。执行一步后看到真实结果，可以纠正误差再规划。
3. 搜索挑的是模型给分最高的动作。模型在某处误判得过于乐观，那里的分数就偏高，更容易被选中。

</details>

## 参考资料

- V-JEPA 2：[arXiv:2506.09985](https://arxiv.org/pdf/2506.09985)

---

上一篇：[LeWorldModel](leworldmodel.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[RevIN 与 SAN](../60-optimization-transfer/revin-san.md)
