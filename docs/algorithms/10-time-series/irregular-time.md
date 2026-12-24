# 不规则时间：GRU-D、神经 CDE 与 ContiFormer

> **一句话**：记录时有时无时，“隔了多久”和“有没有记录”都是信息；三种办法分别让记忆衰减、让数据路径驱动状态、让注意力随时间连续变化。

- 家族：时间序列
- 时间：GRU-D 2016；神经 CDE 2020；ContiFormer 2023
- 原文：[GRU-D](https://arxiv.org/abs/1606.01865) · [Neural CDE](https://arxiv.org/abs/2005.08926) · [ContiFormer](https://arxiv.org/abs/2402.10635)

## 要解决什么问题

普通的循环网络和 Transformer 默认每一步间隔相同、每一列都有值。真实记录往往不是这样：满意度几个月才问一次，余额只在登录时刷新。补齐成规则表格时，常见做法各有代价：

| 做法 | 隐含的假设 |
| --- | --- |
| 填平均值 | 上次的数值毫无用处 |
| 沿用上次的值 | 上次的数值永远有效 |
| 线性插值 | 知道未来的下一次记录 |

[事件点过程](point-process.md)研究“事件什么时候来”。这一篇的问题不同：**记录的时间已经给定，怎样读懂它并作出判断**。

## 第一种：GRU-D，让旧信息逐渐褪色

记 $x_t$ 为数值， $m_t$ 为是否有记录， $\delta_t$ 为距上次记录多久。先算一个衰减系数：

```math
\gamma_t=\exp\{-\max(0,\,W_\gamma\delta_t+b_\gamma)\}\in(0,1]
```

**输入衰减**：没有记录时，从上次的值逐渐退回平均值：

```math
\hat x_t=m_t x_t+(1-m_t)\big(\gamma^x_t x_{\text{上次}}+(1-\gamma^x_t)\bar x\big)
```

**记忆衰减**：隐状态也乘上另一个系数， $\hat h_{t-1}=\gamma^h_t\odot h_{t-1}$。最后把掩码 $m_t$ 一起送进 GRU。

两个极端都包含在内： $\gamma=1$ 是沿用上次， $\gamma=0$ 是填平均值。每一列的衰减速度由数据决定。

[▶ 动图：上次的数值，过多久就不该再信](../../demos/irr-decay.html)

1. 默认真实状态的半衰期是 4 天。长期来看，沿用上次的误差是 1.19，**比直接填平均值的 1.01 还差**；逐渐退回是 0.91。
2. 把真实半衰期调到 40 天，沿用上次变成 0.55，按 4 天衰减反而是 0.76。
3. 再把模型假设也调到 40 天，误差降到 0.52。衰减速度必须与真实的变化速度相符，所以要让它可学习。

## 第二种：神经 CDE，让数据推着状态走

循环网络只在有记录的时刻更新。神经 CDE 把离散的记录连成一条连续路径 $X(t)$，让隐状态随路径移动：

```math
z(t)=z(0)+\int_0^tf_\theta\big(z(s)\big)\,dX(s)
```

$f_\theta(z)$ 是一个矩阵，把数据的**变化量**换算成状态的变化量。对比循环网络： $z_{t+1}-z_t=f(z_t,x_t)$，这里是 $z_{t+1}-z_t\approx f(z_t)(X_{t+1}-X_t)$。

因为 $dX=\frac{dX}{ds}ds$，它可以写成普通的微分方程，直接用现成的求解器，显存也不随序列长度乘以网络深度增长。

**必须把时间也放进路径里**。论文指出，不这样做，模型看不到路径走得多快。

[▶ 动图：同样的数值，走得快慢不同](../../demos/irr-path.html)

1. 甲在 5 天内完成六次记录，乙用了 20 天，数值完全相同。播放到底，两人的隐状态都是 0.65，拖延完全看不出来。
2. 勾选“把时间也当作一个通道”，终点变成 0.20 与 0.25。
3. 把时间通道的权重调到 1，差距扩大到 0.06 与 0.19。

再细看未勾选的情形：路径只有一个通道时，隐状态其实只取决于当前数值，连先后顺序都记不住。加入时间后才真正有了历史。

记录次数也应作为通道放进去，论文称为**观测强度**。

## 第三种：ContiFormer，让注意力连续变化

普通注意力只在事件发生的时刻计算。ContiFormer 让每条旧记录的键 $k_i(t)$ 和值 $v_i(t)$ 从发生时刻起按微分方程演变，查询 $q(t)$ 则用样条连接。权重取一段时间内的平均匹配程度：

```math
\alpha_i(t)=\frac{1}{t-t_i}\int_{t_i}^{t}q(\tau)\cdot k_i(\tau)\,d\tau
```

再做 softmax 并对值加权。于是任何时刻都能给出表示，不必等到下一条记录。

[▶ 动图：没有新事件时，关注点也在移动](../../demos/irr-attn.html)

1. 播放。第 13 天“续费”之后没有新事件，灰色的离散权重停住不动，蓝色的继续变化，到第 20 天相差 11 个百分点。
2. 把变化速度调到 0，两者完全相同，退回普通注意力。
3. 调到 2，差距扩大到 25 个百分点。

动图用固定的衰减代替了学出来的微分方程，只用来说明概念。

代价是要数值求解微分方程。论文用步长 0.1 的四阶方法，每层约 80 次前向计算。

## 图解

```mermaid
flowchart TB
    O["不规则的记录<br/>数值、是否有记录、间隔"] --> A["GRU-D<br/>输入与记忆按间隔衰减"]
    O --> B["神经 CDE<br/>连成路径，变化量推动状态"]
    O --> C["ContiFormer<br/>键和值随时间演变"]
    A --> S["任务输出"]
    B --> S
    C --> S
    A -.- A1["便宜，逐步计算"]
    B -.- B1["省显存，约慢 5 倍"]
    C -.- C1["最灵活，最贵"]
```

## 手算例子

某列平均值 $\bar x=50$，上次记录是 90，学到的 $W_\gamma=0.2$（每天）， $b_\gamma=0$。

- 隔 1 天： $\gamma=e^{-0.2}=0.819$， $\hat x=0.819\times90+0.181\times50=82.7$。
- 隔 10 天： $\gamma=e^{-2}=0.135$， $\hat x=55.4$，几乎回到平均。

神经 CDE：若 $f(z)=[0.5,\,-0.1]$ 分别对应“数值”和“时间”两个通道，数值从 2 变到 3，历时 4 天，状态变化 $0.5\times1-0.1\times4=0.1$。若只用 1 天，变化是 $0.4$。

## 从零实现

三个指标，每天只有约 15% 的机会被记录，标签取决于**最后一天的真实状态**。三个世界：状态很快过期、长期有效、以及“将流失的人记录得更勤”。

```python
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1); L, D = 40, 3                                      # 40 天，3 个指标

def data(n, seed, world):
    """指标是会回到 0 的随机过程；每天只有约 15% 的机会被记录。标签看最后一天的真实状态。"""
    r = np.random.default_rng(seed); phi = .85 if world != "长期有效" else .995; z = np.zeros((n, L, D)); z[:, 0] = r.normal(size=(n, D))
    for t in range(1, L): z[:, t] = phi * z[:, t - 1] + np.sqrt(1 - phi ** 2) * r.normal(size=(n, D))
    s = z[:, -1].sum(1) / np.sqrt(D); y = (r.random(n) < 1 / (1 + np.exp(-2.5 * s))).astype(int)
    p = np.full((n, L, D), .15)
    if world == "记录本身有信息": p = np.where(y[:, None, None] == 1, .165, .135) * np.ones((n, L, D))     # 将流失的人被联系得更多，记录更密
    m = (r.random((n, L, D)) < p).astype(float); d = np.zeros((n, L, D))
    for t in range(1, L): d[:, t] = 1 + np.where(m[:, t - 1] == 1, 0, d[:, t - 1])
    x = np.zeros((n, L, D)); last = np.zeros((n, D))
    for t in range(L): last = np.where(m[:, t] == 1, z[:, t], last); x[:, t] = last
    return [torch.tensor(v, dtype=torch.float32) for v in (x, m, d / 10)] + [torch.tensor(y)]

class Rnn(nn.Module):
    def __init__(s, kind, h=32): super().__init__(); s.kind = kind; s.r = nn.GRU(D * (3 if kind == "拼接" else 1), h, batch_first=True); s.o = nn.Linear(h, 2)
    def forward(s, x, m, d): return s.o(s.r({"填均值": x * m, "沿用上次": x, "拼接": torch.cat([x * m, m, d], -1)}[s.kind])[0][:, -1])
class GRUD(nn.Module):
    """离上次记录越久，输入越靠近平均值（这里是 0），记忆也越淡。"""
    def __init__(s, h=32): super().__init__(); s.h = h; s.wx, s.bx = nn.Parameter(torch.full((D,), .5)), nn.Parameter(torch.zeros(D)); s.gh = nn.Linear(D, h); s.c = nn.GRUCell(2 * D, h); s.o = nn.Linear(h, 2)
    def forward(s, x, m, d):
        h = torch.zeros(len(x), s.h)
        for t in range(L):
            g = torch.exp(-F.relu(s.wx * d[:, t] + s.bx)); xt = m[:, t] * x[:, t] + (1 - m[:, t]) * g * x[:, t]
            h = s.c(torch.cat([xt, m[:, t]], -1), h * torch.exp(-F.relu(s.gh(d[:, t]))))
        return s.o(h)
class CDE(nn.Module):
    """dz = f(z) dX：数据的变化量驱动隐状态。路径含时间、线性插值的数值和累计记录次数。"""
    def __init__(s, h=16): super().__init__(); s.h = h; s.c = 2 * D + 1; s.i = nn.Linear(s.c, h); s.f = nn.Sequential(nn.Linear(h, 32), nn.ReLU(), nn.Linear(32, h * s.c), nn.Tanh()); s.o = nn.Linear(h, 2)
    def forward(s, x, m, d):
        X = path(x, m); z = s.i(X[:, 0])
        for t in range(1, L):
            dX = X[:, t] - X[:, t - 1]; k = (s.f(z).view(-1, s.h, s.c) @ dX[..., None])[..., 0]          # 中点法，每天一步
            z = z + (s.f(z + k / 2).view(-1, s.h, s.c) @ dX[..., None])[..., 0]
        return s.o(z)
def path(x, m):
    nxt, tn, xl, tl = torch.zeros_like(x), torch.full_like(x, L), torch.zeros_like(x), torch.zeros_like(x); v, w = x[:, -1].clone(), torch.full_like(x[:, 0], L)
    for t in range(L - 1, -1, -1): v = torch.where(m[:, t] == 1, x[:, t], v); w = torch.where(m[:, t] == 1, t, w); nxt[:, t] = v; tn[:, t] = w
    a = torch.zeros_like(w)
    for t in range(L): a = torch.where(m[:, t] == 1, t, a); tl[:, t] = a
    q = torch.arange(L)[None, :, None]; fr = torch.where(tn > tl, (q - tl) / (tn - tl).clamp_min(1), 0.)
    return torch.cat([(q / L).expand(len(x), L, 1), x + (nxt - x) * fr, m.cumsum(1) / 5], -1)

def auc(s, y): o = s.argsort().argsort().double() + 1; p = y == 1; return ((o[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum())).item()
def run(make, tr, te, seed, lr=5e-3, steps=600):
    torch.manual_seed(seed); m = make(); opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-3); g = np.random.default_rng(seed); n = len(tr[3]); va = [v[:n // 5] for v in tr]; best = (0, 0)
    for i in range(steps):
        b = torch.as_tensor(g.integers(n // 5, n, 128)); loss = F.cross_entropy(m(*[v[b] for v in tr[:3]]), tr[3][b]); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
        if i % 40 == 39:
            with torch.no_grad(): a = auc((lambda q: q[:, 1] - q[:, 0])(m(*va[:3])), va[3]); best = max(best, (a, auc((lambda q: q[:, 1] - q[:, 0])(m(*te[:3])), te[3])))
    return best[1], m
if __name__ == "__main__":
    for w in sys.argv[1:] or ["很快过期", "长期有效", "记录本身有信息"]:
        tr, te = data(4000, 0, w), data(6000, 99, w); phi = .85 if w != "长期有效" else .995; x, m, d, y = te; gap = torch.where(m[:, -1] == 1, 0., d[:, -1] * 10)
        print(f"[{w}] 记录率 {tr[1].mean():.2f}  只用数值的理论上限 {auc((x[:, -1] * phi ** gap).sum(1), y):.3f}  只数记录次数 {auc(m.sum((1, 2)) + torch.rand(len(y)) * .1, y):.3f}")
        for nm, C in (("填均值", lambda: Rnn("填均值")), ("沿用上次", lambda: Rnn("沿用上次")), ("拼接数值、掩码、间隔", lambda: Rnn("拼接")), ("GRU-D", GRUD), ("神经 CDE", CDE)):
            R = [run(C, tr, te, s) for s in range(3)]; ex = ""
            if nm == "GRU-D": q = R[0][1]; ex = "  隔 10 天后输入保留 " + "/".join(f"{v:.2f}" for v in torch.exp(-F.relu(q.wx + q.bx)).tolist())
            print(f"   {nm:14s} AUC {np.mean([a for a, _ in R]):.3f} ± {np.std([a for a, _ in R]):.3f}{ex}", flush=True)
```

单线程 CPU 上约 13 分钟，神经 CDE 占了大半。测试 AUC，三个种子平均：

| 方法 | 很快过期 | 长期有效 | 记录本身有信息 |
| --- | --- | --- | --- |
| 填均值 | 0.715 | 0.852 | 0.743 |
| 沿用上次 | 0.719 | **0.882** | 0.720 |
| 拼接数值、掩码、间隔 | 0.716 | 0.857 | 0.796 |
| GRU-D | **0.736** | 0.879 | **0.810** |
| 神经 CDE | 0.711 | 0.879 | 0.791 |
| 只用数值的理论上限 | 0.741 | 0.884 | 0.740 |

- **很快过期时，GRU-D 接近理论上限**。它学到隔 10 天后只保留 36% 到 45% 的旧值，其余方法没有这种内置的倾向。
- **长期有效时，直接沿用上次就是最好的**，GRU-D 学到几乎不衰减（0.91 到 1.00），与它持平。
- **记录本身有信息时，看得到掩码的方法全面领先**。只看数值的上限是 0.740，GRU-D 达到 0.810。
- **神经 CDE 在长期有效时与最好的持平，状态很快过期时没有优势**。为了公平，它与其他方法用同样的训练步数、每天一步，而且只有很小的网络。论文中它的强项是平滑、采样较密的序列，这里的指标起伏剧烈，记录又稀疏。
- ContiFormer 没有实现，因为它的求解成本在单线程 CPU 上不现实。

## 实验结论

- **GRU-D**，院内死亡预测 AUC：MIMIC-III 上 0.853，把数值、掩码、间隔拼接起来的 GRU 为 0.838，随机森林 0.829。在多任务的疾病分类上只领先 0.002。合成实验中，掩码与标签无关时，拼接法明显变差，GRU-D 仍然最好。
- **神经 CDE**：手写字符分类，随机丢弃 70% 的点后，准确率 98.6%，ODE-RNN 95.3%，GRU-D 91.9%，显存只有后两者的十分之一左右。但在败血症预测上，**不加观测强度时 AUC 只有 0.776，低于 GRU-D 的 0.850**；加上后是 0.880 对 0.871。
- **ContiFormer**：UEA 分类数据集丢弃 70% 的点后，平均准确率 0.775，次好的 S5 是 0.740。

## 用在流失预测时

1. **第一步永远是加两列**：距上次记录多少天、最近记录了几次。交给提升树，往往已经得到大部分收益。
2. 客服、问卷、回访类字段的缺失几乎都含有信息：为什么有人被联系？同时要警惕**泄漏**，若记录变多是因为已经发现用户要走，上线时就用不上。
3. 周面板的大多数列每周都有值，用不上这一族。只有逐条日志或低频字段才需要。

## 注意

1. 神经 CDE 原文用自然三次样条连接数据，会用到**未来的记录**，不能直接用于实时打分。上线要改成只看过去的插值。
2. 平均值 $\bar x$ 只能从训练集计算。
3. 记录流程一改（例如问卷频率加倍），依赖掩码的模型会立刻失准，要单独监控记录率。

## 在谱系中的位置

GRU-D 是在循环网络上加时间衰减，与[时间间隔编码](../30-user-behavior/time-interval.md)的做法相通。[神经 Hawkes](point-process.md) 的记忆也在事件之间衰减，但目标是预测事件本身。[RevIN 与 SAN](../60-optimization-transfer/revin-san.md) 处理数值水平的变化，不处理采样不规则。ContiFormer 是 [Transformer](../00-foundations/transformer.md) 的连续时间版本。

## 自测

1. 为什么“沿用上次”有时比“填平均值”还差？
2. 神经 CDE 为什么要把时间当作一个通道？
3. 在你的数据里，怎样判断缺失是否有信息？

<details>
<summary>参考答案</summary>

1. 状态变化快时，旧值与现在几乎无关，却仍带着自己的波动，误差相当于两份独立波动之和。平均值只有一份。
2. 隐状态只随路径的变化量改变。数值路径相同但快慢不同时，积分结果相同，模型分不出来。
3. 只用掩码和记录次数训练一个模型，看 AUC 是否明显高于 0.5。再检查这种关系在上线时是否仍然存在。

</details>

## 参考资料

- GRU-D：[arXiv:1606.01865](https://arxiv.org/pdf/1606.01865)
- 神经 CDE：[arXiv:2005.08926](https://arxiv.org/pdf/2005.08926)
- ContiFormer：[arXiv:2402.10635](https://arxiv.org/pdf/2402.10635)，附录后半部分没有读到

---

上一篇：[事件点过程](point-process.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[PLE 与 PLR](../20-tabular/numerical-embeddings.md)
