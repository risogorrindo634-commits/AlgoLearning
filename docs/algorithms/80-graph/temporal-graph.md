# 时间图网络：TGN 与它的评估陷阱

> **一句话**：图上的边带着时间不断到来。TGN 给每个节点一份会更新的记忆，来一条边就改一次。难点有两个：不能让答案提前写进记忆，以及评估用的负样本不能太简单。

- 家族：图神经网络
- 时间：TGN 2020；EdgeBank 为 NeurIPS 2022
- 原文：[Temporal Graph Networks](https://arxiv.org/pdf/2006.10637) · [Towards Better Evaluation for Dynamic Link Prediction](https://arxiv.org/pdf/2207.10128)

## 要解决什么问题

用户点击、转账、通话，本来是一条条带时间的边。把它们压成一张静态图，“先买跑鞋后买奶粉”和“先买奶粉后买跑鞋”就没有区别了。

以前的折中是按天切快照，每天一张图。粒度粗了会丢掉顺序，粒度细了每张图都太稀。TGN 直接处理**事件流**：一串按时间排好的 $(\text{谁},\text{对谁},\text{何时},\text{边特征})$。

## 推导：五个模块

### 1. 记忆

每个节点存一个向量 $s_i$，概括它的全部历史。它不是可训练参数，而是运行中的状态，新节点从 0 开始。所以图能不断长大，不用重新训练。

### 2. 消息

时刻 $t$ 来了一条边 $(i,j)$，两端各生成一条消息：

```math
m_i(t)=[\,s_i(t^-)\,\|\,s_j(t^-)\,\|\,\phi(t-t_i^-)\,\|\,e_{ij}(t)\,]
```

$t_i^-$ 是 $i$ 上次更新的时刻，距今多久也是信息。 $\phi$ 是时间编码，一组不同频率的余弦：

```math
\phi(\Delta t)=\cos(\omega\Delta t+\varphi),\quad\omega,\varphi\text{ 可学习}
```

高频的分辨几分钟和几小时，低频的分辨几天和几个月。这与[不规则采样序列](../10-time-series/irregular-time.md)的做法相同。

### 3. 汇总

同一批里一个节点可能有好几条消息，取最近一条，或求平均。

### 4. 更新

```math
s_i(t)=\mathrm{GRU}\big(\bar m_i(t),\,s_i(t^-)\big)
```

GRU 的门决定旧记忆留多少、新消息听多少。

[▶ 动图：记忆随事件更新](../../demos/tgn-memory.html)

1. 播放：小周连买两次跑鞋，记忆升到 0.61；第 9 天起改买奶粉，两次之后变成 −0.57。静态图看不出这次转向。
2. 把“更新门”降到 0.1，记忆反应迟钝，最后只有 −0.09；拉到 0.9，几乎只记得最近一次。
3. 把“遗忘的快慢”改成 2 天，隔了几天没来，旧记忆就所剩无几。

### 5. 嵌入

直接用记忆有个毛病：用户三个月没来，记忆还停在三个月前，这叫**记忆陈旧**。TGN 在预测时再向邻居看一眼：对最近的若干条边做一次[注意力](gat.md)，每条边带上相对时间编码。用户自己没动静，但他的朋友在活动，表示也会随之更新。

```math
z_i(t)=\mathrm{Attn}\big(s_i(t),\ \{s_j(t)\,\|\,e_{ij}\,\|\,\phi(t-t_{ij})\}_{j\in N_i(t)}\big)
```

## 训练时最容易犯的错

任务是预测“ $i$ 和 $j$ 会不会相连”。最直觉的写法是：读入一批边，更新记忆，再计算这批边的损失。这样**答案已经写在记忆里了**。

反过来，先预测、再更新记忆，然后截断梯度，又会带来另一个问题：更新记忆的参数（GRU 和消息函数）没有参与损失的计算，永远得不到梯度。

TGN 的办法是**延后一批**：

1. 取出上一批留下的原始消息；
2. 用它更新记忆（这一步有梯度）；
3. 用更新后的记忆预测当前这批，计算损失；
4. 把当前这批存起来，留给下次。

[▶ 动图：答案有没有提前进入记忆](../../demos/tgn-leak.html)

切换到“错误”做法再播放，离线精确率高达 95.4，但按正确的顺序评估只有 84.4。

代价是批大小成了模型的一部分：一批 200 条，批内后面的事件看不到前面的。批越大越快，记忆也越旧。

## 图解

```mermaid
flowchart LR
    P["上一批的<br/>原始消息"] --> U["GRU 更新记忆"]
    U --> M["记忆 s"]
    M --> E["嵌入：看最近的邻居"]
    B["当前批的边"] --> E
    N["负样本"] --> E
    E --> L["预测相连的概率，算损失"]
    B -->|"预测之后才存入"| P
```

## 手算例子

动图里的简化更新式： $s\leftarrow(1-g)\,e^{-\Delta t/\tau}s+g\,m$，取 $g=0.5,\tau=12$ 天，买跑鞋的消息为 $+0.8$，奶粉为 $-0.8$。

- 第 1 天买跑鞋： $0.5\times0+0.5\times0.8=0.40$。
- 第 3 天又买跑鞋：旧记忆保留 $e^{-2/12}=0.85$， $0.5\times0.85\times0.40+0.40=0.57$。

动图显示 0.61，因为它的消息还含有对方的一点记忆，正如式子里的 $s_j$。

- 第 9 天买奶粉：旧记忆保留 $e^{-6/12}=0.61$， $0.5\times0.61\times0.61-0.40=-0.21$，已经转向。

## 从零实现与关键参数实验

200 个用户、100 件物品、12000 个事件。用户当前只对一个兴趣圈感兴趣，每次有 4% 的概率换圈；一半的时候会回头找最近用过的物品。

代码为了突出记忆机制，把第 5 步简化成“记忆、节点向量和时间编码的线性组合”，没有对邻居做注意力。

```python
import torch, torch.nn as nn, torch.nn.functional as F


def data(
    seed=0, U=200, I=100, c=10, T=12000, switch=0.04, repeat=0.5
):  # 用户当前只对一个兴趣圈感兴趣，偶尔换圈；一半时候回头找最近用过的物品
    g = torch.Generator().manual_seed(seed)
    r = lambda n: int(torch.randint(n, (1,), generator=g))
    u01 = lambda: float(torch.rand(1, generator=g))
    zi = [i % c for i in range(I)]
    by = [[i for i in range(I) if zi[i] == k] for k in range(c)]
    cur = [r(c) for _ in range(U)]
    last = [[] for _ in range(U)]
    t, ev = 0.0, []
    for _ in range(T):
        u = r(U)
        t += u01() * 2 / U
        if u01() < switch:
            cur[u] = r(c)
            last[u] = []
        i = last[u][r(len(last[u]))] if last[u] and u01() < repeat else by[cur[u]][r(len(by[cur[u]]))]
        last[u] = (last[u] + [i])[-3:]
        ev.append((u, U + i, t))
    e = torch.tensor(ev)
    return e[:, 0].long(), e[:, 1].long(), e[:, 2].float(), U, I


class TGN(nn.Module):
    def __init__(s, n, d=32, memory=True):
        super().__init__()
        s.n, s.d, s.mem = n, d, memory
        s.w, s.p = nn.Parameter(torch.logspace(0, -3, 8)), nn.Parameter(torch.zeros(8))
        s.x = nn.Embedding(n, d)
        s.gru = nn.GRUCell(3 * d + 8, d)
        s.proj = nn.Linear(2 * d + 8, d)
        s.out = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))
        s.reset()

    def reset(s):
        s.M, s.t, s.raw = torch.zeros(s.n, s.d), torch.zeros(s.n), None

    def phi(s, dt):
        return torch.cos(dt[:, None] * s.w * 10 + s.p)  # 时间编码：一组不同频率的余弦

    def fresh(s):  # 用“上一批留下的原始消息”更新记忆，这一步有梯度
        if s.raw is None or not s.mem:
            return s.M, s.t
        a, b, t = s.raw
        me, ot, tt = torch.cat([a, b]), torch.cat([b, a]), torch.cat([t, t])
        last = torch.full((s.n,), -1).scatter_reduce(0, me, torch.arange(len(me)) % len(a), "amax")
        node = (last >= 0).nonzero()[:, 0]
        pos = torch.zeros(s.n, dtype=torch.long)
        order = torch.argsort(torch.arange(len(me)) % len(a), stable=True)
        pos[me[order]] = order
        j = pos[node]  # 同一批里只留最近一条
        msg = torch.cat([s.M[node], s.M[ot[j]], s.x(ot[j]), s.phi(tt[j] - s.t[node])], 1)
        return s.M.index_copy(0, node, s.gru(msg, s.M[node])), s.t.index_copy(0, node, tt[j])

    def emb(s, M, tm, v, t):
        return s.proj(torch.cat([M[v], s.x(v), s.phi(t - tm[v])], 1))

    def score(s, M, tm, a, b, t):
        return s.out(torch.cat([s.emb(M, tm, a, t), s.emb(M, tm, b, t)], 1))[:, 0]


def ap(p, n):
    s = torch.cat([p, n])
    y = torch.cat([torch.ones(len(p)), torch.zeros(len(n))])[s.argsort(descending=True)]
    return ((y.cumsum(0) / torch.arange(1, len(y) + 1)) * y).sum().item() / len(p) * 100


def negatives(kind, u, seen, U, I, g):  # 随机物品；或者“这个用户以前用过、但现在没用”的物品
    r = torch.randint(I, u.shape, generator=g) + U
    if kind == "历史":
        for k, a in enumerate(u.tolist()):
            if seen[a]:
                r[k] = seen[a][int(torch.randint(len(seen[a]), (1,), generator=g))]
    return r


def run(D, memory=True, B=200, leak=False, epochs=6, seed=0):
    u, i, t, U, I = D
    N = len(u)
    a, b = int(N * 0.7), int(N * 0.85)
    torch.manual_seed(seed)
    m = TGN(U + I, memory=memory)
    o = torch.optim.Adam(m.parameters(), 2e-3)
    g = torch.Generator().manual_seed(1)
    res = {}

    def step(k, neg, train, leak):
        s = slice(k, min(k + B, N))
        x, y, tt = u[s], i[s], t[s]
        if leak:
            M0, t0 = m.fresh()
            m.M, m.t, m.raw = M0.detach(), t0.detach(), (x, y, tt)  # 错误做法：先把答案写进记忆，再预测
        M, tm = m.fresh()
        p, n = m.score(M, tm, x, y, tt), m.score(M, tm, x, neg, tt)
        if train:
            l = F.softplus(-p).mean() + F.softplus(n).mean()
            o.zero_grad()
            l.backward()
            o.step()
        m.M, m.t = M.detach(), tm.detach()
        m.raw = None if leak else (x, y, tt)
        return p.detach(), n.detach()

    for _ in range(epochs):
        m.reset()
        [step(k, negatives("随机", u[k : k + B], None, U, I, g), True, leak) for k in range(0, b, B)]
    for kind in ("随机", "历史"):
        for lk in ((True, False) if leak else (False,)):
            m.reset()
            seen = [[] for _ in range(U)]
            P, Q = [], []
            for k in range(0, N, B):
                neg = negatives(kind if k >= b else "随机", u[k : k + B], seen, U, I, g)
                with torch.no_grad():
                    p, n = step(k, neg, False, lk)
                if k >= b:
                    P.append(p)
                    Q.append(n)
                for q, w in zip(u[k : k + B].tolist(), i[k : k + B].tolist()):
                    seen[q].append(w)
            res[kind + ("（离线，带泄漏）" if lk else "")] = round(ap(torch.cat(P), torch.cat(Q)), 1)
    return res


def edgebank(D, window=None):  # 只背下出现过的边
    u, i, t, U, I = D
    N = len(u)
    b = int(N * 0.85)
    g = torch.Generator().manual_seed(1)
    seen = [[] for _ in range(U)]
    out = {}
    for kind in ("随机", "历史"):
        seen = [[] for _ in range(U)]
        P, Q = [], []
        for k in range(N):
            a = int(u[k])
            mem = seen[a][-window:] if window else seen[a]
            if k >= b:
                n = int(negatives(kind, u[k : k + 1], seen, U, I, g))
                P.append(float(int(i[k]) in mem))
                Q.append(float(n in mem))
            seen[a].append(int(i[k]))
        e = 1e-3 * torch.rand(len(P) * 2, generator=g)
        out[kind] = round(ap(torch.tensor(P) + e[: len(P)], torch.tensor(Q) + e[len(P) :]), 1)
    return out


D = data()
print("测试集平均精确率（负样本：随机 / 历史）")
print("EdgeBank，记住全部", edgebank(D))
print("EdgeBank，只记最近 5 次", edgebank(D, 5))
print("无记忆", run(D, memory=False))
print("TGN", run(D), flush=True)
print("TGN，先写记忆再预测", run(D, leak=True), flush=True)
for B in (50, 1000):
    print(f"TGN，批大小 {B}", run(D, B=B), flush=True)
```

测试集的平均精确率（AP），负样本分两种：随机抽的物品；这个用户**以前用过、但这次没用**的物品。

| 方法 | 随机负样本 | 历史负样本 |
| --- | --- | --- |
| EdgeBank：背下所有出现过的边 | 76.6 | 44.8 |
| EdgeBank：只背最近 5 次 | 82.4 | 66.7 |
| 不用记忆 | 62.8 | 42.9 |
| **TGN** | **88.6** | **68.0** |
| 先写记忆再预测，离线（带泄漏） | 95.4 | 86.3 |
| 同一个模型，按正确顺序评估 | 84.4 | 67.6 |

| 批大小 | 50 | 200 | 1000 |
| --- | --- | --- | --- |
| 随机负样本 | 89.4 | 88.6 | 66.8 |
| 历史负样本 | 67.5 | 68.0 | 49.5 |

- **泄漏能让离线指标虚高 11 到 19 个点**，而且线上比正确训练的还差。
- 换成历史负样本，TGN 只比“背下最近 5 次”高 1.3。大部分能力来自记住最近用过什么。
- 批大小 1000 时，平均每个用户在一批里有 5 个事件，记忆来不及更新，几乎退回到“不用记忆”。

## 评估：负样本太简单会骗人

常见做法是给每条真实的边随机配一条假边。可是随机抽到的用户和物品几乎从没见过面，而真实的边常常是重复的。只要回答“以前出现过吗”，就能得高分。

[▶ 动图：负样本的难度决定分数](../../demos/tgn-negatives.html)

不训练任何模型，只背历史。真实边有 60% 是重复时，随机负样本下能得 83，历史负样本下只有 41。

EdgeBank 论文用这个方法重测了几个模型（AUROC）：

| 模型 | Wikipedia，随机 | Wikipedia，历史 | Reddit，随机 | Reddit，历史 |
| --- | --- | --- | --- | --- |
| JODIE | 0.96 | 0.79 | – | – |
| TGAT | 0.95 | 0.74 | 0.98 | 0.78 |
| **TGN** | 0.98 | **0.84** | 0.99 | 0.81 |

（“–”表示这里没有摘录。）所有模型都明显下降，原来看似接近满分的任务并没有解决。

## 实验结论

TGN 论文使用随机负样本，未来边预测的 AP：

| 方法 | Wikipedia | Reddit | Twitter |
| --- | --- | --- | --- |
| JODIE | 94.62 | 97.11 | 85.20 |
| TGAT | 95.34 | 98.12 | – |
| **TGN-attn** | **98.46** | **98.70** | **94.52** |

（“–”表示这里没有摘录。）

- 去掉记忆，AP 约降 4 个点，每轮训练快约 3 倍。
- 有了记忆，嵌入只看一层邻居就够；没有记忆则要看两层。
- 取最近的邻居优于均匀抽样。
- 训练批大小为 200。

## 注意

1. **先跑 EdgeBank**。几行代码，常常让复杂模型的优势缩到很小。
2. **上线时也要延后更新**。线上记忆由实时流更新，离线按批更新，两者的陈旧程度要对得上。
3. **记忆是有状态的服务**。要能存、能恢复、能按时间回放。换模型版本时，全部记忆要用新参数重新跑一遍。
4. **能不用图就先不用**。只关心用户自己的历史时，[行为序列模型](../30-user-behavior/README.md)更直接。**对方的状态也在变化**，例如账户之间转账，才值得用时间图。

## 在谱系中的位置

记忆模块来自循环网络，嵌入模块来自 [GAT](gat.md)。它把[行为序列](../30-user-behavior/sasrec.md)的“一人一串”推广成互相影响的许多串。时间的编码方式见[时间间隔](../30-user-behavior/time-interval.md)和[不规则采样](../10-time-series/irregular-time.md)。

## 自测

1. 为什么延后一批能同时解决“泄漏”和“没有梯度”两个问题？
2. 一个三个月没来的用户，TGN 的嵌入为什么仍可能是新的？
3. 你的任务是预测用户会不会买**从没买过**的商品，还需要历史负样本吗？

<details>
<summary>参考答案</summary>

1. 更新记忆用的是上一批，不含当前答案，所以不泄漏；更新这一步发生在当前损失之前并参与了计算，所以 GRU 能得到梯度。
2. 嵌入时会对邻居做注意力，邻居的记忆在这三个月里更新过，时间编码也反映了间隔。
3. 正样本都是新边，历史负样本（以前买过的）可以靠“见过就判否”轻易排除，不再是难负例。更合适的是“热门但他没买”或“同类里他没买”的商品。

</details>

## 参考资料

- Rossi 等，TGN：[arXiv:2006.10637](https://arxiv.org/pdf/2006.10637)
- Poursafaei 等，EdgeBank 与评估：[arXiv:2207.10128](https://arxiv.org/pdf/2207.10128)
- PyTorch Geometric 示例：[TGN](https://github.com/pyg-team/pytorch_geometric/blob/master/examples/tgn.py)

---

上一篇：[LightGCN](lightgcn.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[图 Transformer](graph-transformer.md)
