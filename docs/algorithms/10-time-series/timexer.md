# TimeXer：区分主变量与外部变量

> **一句话**：要预测的变量看得细，辅助变量看得粗，再用一个全局 Token 把两边接起来。

- 家族：时间序列
- 时间：NeurIPS 2024
- 原文：[arXiv:2402.19072](https://arxiv.org/abs/2402.19072)

## 要解决什么问题

现实里我们常常只关心一个目标，例如电价，其余变量只是线索，例如天气。一视同仁会浪费算力，也会引入噪声。

## 图解

```mermaid
flowchart TB
    EN["内生变量<br/>（要预测的）"] --> PT["切 Patch<br/>多个时间 Token"]
    G["可学习全局 Token"] --> SA
    PT --> SA["自注意力<br/>Patch 与全局 Token 互看"]
    EX["外生变量<br/>（辅助线索）"] --> VT["每个变量压成<br/>1 个 Token"]
    SA --> G2["更新后的全局 Token"]
    G2 -->|"作为查询"| CA["交叉注意力"]
    VT -->|"作为键和值"| CA
    CA --> F["FFN，进入下一层"]
    SA --> F
    F --> Y["内生变量的未来"]
```

## 逐步拆解

### 1. 三种 Token

| Token | 个数 | 来自 | 作用 |
| --- | --- | --- | --- |
| Patch Token | $N=\lfloor T/P\rfloor$ | 内生变量的一段 | 保留时间细节 |
| 全局 Token | 1 | 可学习参数 | 代表整条内生序列，充当中转站 |
| 变量 Token | 每个外生变量 1 个 | 外生变量的整段历史 | 给出一条粗粒度线索 |

### 2. 每一层的三步

```math
\begin{aligned}
[P', G'] &= [P,G] + \mathrm{SelfAttn}([P,G]) \\
G'' &= G' + \mathrm{CrossAttn}(Q{=}G',\ K{=}V{=}V_{ex}) \\
[P,G]_{\text{next}} &= \mathrm{FFN}([P', G''])
\end{aligned}
```

（每步都带残差和归一化。）信息要传两步：外生线索先进入全局 Token，下一层的自注意力再把它分发给各个 Patch。所以至少需要两层，外生信息才能影响 Patch。

[▶ 动图：外生信息怎样传播](../../demos/ts-exogenous.html)

1. 橙色代表“含有外生信息”。第 1 层结束时只有全局 Token 变橙，第 2 层的自注意力才让 7 个 Patch 变橙。
2. 切换到“全部拼接互看”，一层就传遍，但每层分数从 67 个增加到 784 个。

### 3. 为什么外生变量只给一个 Token

- **容错**：外生变量的历史长度、采样频率可以和内生变量不同，只要用各自的线性层压成同样宽度即可。
- **省算力**：交叉注意力的代价只与外生变量个数成正比。
- **抗噪**：不去逐时刻对齐，避免把外生变量的每个小波动都当成信号。

**压缩为什么可能更准**。设外生变量的水平为 $\ell$，每个观测都带方差 $\sigma^2$ 的独立噪声。对 $L$ 个观测取平均，噪声方差降到 $\sigma^2/L$；逐点展开则把 $L$ 个带噪输入交给模型，要靠数据自己学出“应该取平均”。真正起作用的如果是整体水平，压缩就是正确的先验；如果是某个具体时刻的尖峰，压缩会把它抹掉。

[▶ 动图：外生变量值多少](../../demos/ts-exo-value.html)

1. 默认设置下，只看主变量误差为 0.179，压成 1 个数为 0.154，逐点展开为 0.356。
2. 训练条数增加到 2000，逐点展开降到 0.118，只略高于压缩的 0.110。数据量决定了要不要强先验。
3. 把“真实依赖强度”调到 0，不加外生变量才是最好的。

**外生变量的“未来值”要格外小心**。很多业务里真正有用的是未来的外生变量，例如明天的气温。历史数据里存着的是**实况**，上线时拿到的只有**预报**。设 $y=\beta z+\varepsilon$， $z$ 的方差为 1，预报 $\tilde z=z+\sigma\eta$。

- 用实况训练，学到 $\hat\beta=\beta$，上线误差是 $\sigma_\varepsilon^2+\beta^2\sigma^2$。
- 用预报训练，最小二乘会自动打折扣， $\hat\beta=\frac{\beta}{1+\sigma^2}$，上线误差是 $\sigma_\varepsilon^2+\beta^2\frac{\sigma^2}{1+\sigma^2}$。
- 完全不用外生变量，误差是 $\sigma_\varepsilon^2+\beta^2$。

比较第一与第三式：**预报误差 $\sigma$ 一旦超过 1（与变量本身的波动相当），用实况训练的模型还不如不用**。第二种做法则永远不差于不用。结论很实际：把历史上每天当时发布的预报存下来，用它训练，不要用事后的实况。

[▶ 动图：未来的外生变量是预报还是实况](../../demos/ts-exo-forecast.html)

1. 逐步加大预报误差：橙线（实况训练）在 $\sigma=1$ 附近穿过灰线， $\sigma=2$ 时误差 4.077，不用外生变量只有 1.119。
2. 蓝线（预报训练）始终在灰线之下，学到的权重从 1.00 自动降到 0.18。
3. 把依赖强度调到 2，橙线恶化得更快。越依赖外生变量，越要警惕这个问题。

### 4. 多变量预测怎么做

把每个变量轮流当成内生变量，其余当作外生变量，参数共享，一次并行完成。

## 手算例子

电价预测：过去 168 小时电价，Patch 长度 24，得到 7 个 Patch Token，每个代表一天。外生变量有负荷预测和风电预测，各 1 个 Token。

- 自注意力：8 个 Token 互看，共 $8\times8$。
- 交叉注意力：1 个查询看 2 个键，共 $1\times2$。

若改成把外生变量也切成 Patch 全部拼接，自注意力会变成 $22\times22$，论文消融表明这样反而更差。

## 从零实现

```python
import torch, torch.nn as nn

class TimeXerLayer(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.sa, self.ca = (nn.MultiheadAttention(d, h, batch_first=True) for _ in range(2))
        self.n1, self.n2, self.n3 = (nn.LayerNorm(d) for _ in range(3))
        self.ffn = nn.Sequential(nn.Linear(d, 2*d), nn.GELU(), nn.Linear(2*d, d))
    def forward(self, z, ex):                       # z: Patch Token 在前，全局 Token 在最后
        z = self.n1(z + self.sa(z, z, z, need_weights=False)[0])
        g = z[:, -1:]
        g = self.n2(g + self.ca(g, ex, ex, need_weights=False)[0])     # 只有全局 Token 看外生变量
        z = torch.cat([z[:, :-1], g], 1)
        return self.n3(z + self.ffn(z))

class TimeXer(nn.Module):
    def __init__(self, L, L_ex, T, P=24, d=64, h=4, layers=2):
        super().__init__()
        self.P, n = P, L // P
        self.ep, self.ev = nn.Linear(P, d), nn.Linear(L_ex, d)
        self.pos, self.g = nn.Parameter(torch.randn(n, d)*.02), nn.Parameter(torch.randn(1, 1, d)*.02)
        self.layers = nn.ModuleList(TimeXerLayer(d, h) for _ in range(layers))
        self.head = nn.Linear((n + 1) * d, T)
    def forward(self, y, ex):                       # y: B,L   ex: B,L_ex,C
        z = torch.cat([self.ep(y.unfold(1, self.P, self.P)) + self.pos, self.g.expand(len(y), -1, -1)], 1)
        v = self.ev(ex.transpose(1, 2))
        for layer in self.layers: z = layer(z, v)
        return self.head(z.flatten(1))

net = TimeXer(168, 48, 24)                          # 内生 168 步，外生只有 48 步也可以
print(net(torch.randn(4, 168), torch.randn(4, 48, 2)).shape)

one, two = TimeXer(168, 48, 24, layers=1).eval(), TimeXer(168, 48, 24, layers=2).eval()
def patch_change(m):                                # 改动外生变量后，Patch Token 是否变化
    out = []
    for ex in (torch.zeros(1, 48, 2), torch.ones(1, 48, 2)):
        z = torch.cat([m.ep(torch.ones(1, 7, 24)) + m.pos, m.g], 1); v = m.ev(ex.transpose(1, 2))
        for l in m.layers: z = l(z, v)
        out.append(z[:, :-1])
    return (out[0] - out[1]).abs().max().item()
print("一层", patch_change(one), " 两层", patch_change(two))   # 一层为 0，两层大于 0
```

## 关键参数实验

一条内生序列加 6 个外生变量，其中只有第 0 个有用：它的整体水平决定未来一天的抬升。比较论文消融里的几种接法。

```python
import torch, torch.nn as nn
torch.set_num_threads(2)
L, H, P, C = 96, 24, 24, 6                                  # 6 个外生变量，只有第 0 个真正有用
def batch(n):
    t = torch.arange(L + H).float(); load = torch.randn(n, 1) + 0.3*torch.sin(2*torch.pi*t/24)
    y = torch.sin(2*torch.pi*(t/24 + torch.rand(n, 1))) + 0.4*torch.randn(n, L + H); y[:, L:] += load[:, :H]
    ex = torch.randn(n, L, C); ex[..., 0] = load[:, :L] + 0.5*torch.randn(n, L)
    return y[:, :L], ex, y[:, L:]

class Net(nn.Module):
    def __init__(s, kind, d=32, layers=2):
        super().__init__(); s.kind = kind; n = L // P; many = lambda k: nn.ModuleList(k() for _ in range(layers))
        s.ep, s.ev = nn.Linear(P, d), nn.Linear(P if kind == "外生切段" else L, d)
        s.pos, s.g = nn.Parameter(torch.randn(n, d)*.02), nn.Parameter(torch.randn(1, 1, d)*.02)
        att = lambda: nn.MultiheadAttention(d, 4, batch_first=True)
        s.sa, s.ca, (s.n1, s.n2, s.n3) = many(att), many(att), (many(lambda: nn.LayerNorm(d)) for _ in range(3))
        s.ff = many(lambda: nn.Sequential(nn.Linear(d, 2*d), nn.GELU(), nn.Linear(2*d, d))); s.head = nn.Linear((n + 1)*d, H)
    def forward(s, y, ex):
        z = torch.cat([s.ep(y.unfold(1, P, P)) + s.pos, s.g.expand(len(y), -1, -1)], 1); n = z.shape[1]
        v = ex.transpose(1, 2); v = s.ev(v.unfold(2, P, P).flatten(1, 2) if s.kind == "外生切段" else v)
        if s.kind == "全部拼接": z = torch.cat([z, v], 1)
        for i in range(len(s.sa)):
            z = s.n1[i](z + s.sa[i](z, z, z, need_weights=False)[0])
            if s.kind in ("全局中转", "外生切段"):                     # 只有全局 Token 去看外生变量
                g = z[:, -1:]; z = torch.cat([z[:, :-1], s.n2[i](g + s.ca[i](g, v, v, need_weights=False)[0])], 1)
            if s.kind == "人人都看": z = s.n2[i](z + s.ca[i](z, v, v, need_weights=False)[0])
            z = s.n3[i](z + s.ff[i](z))
        return s.head(z[:, :n].flatten(1))

def run(kind, n=1000, seed=0):
    torch.manual_seed(seed); d = batch(n); va = batch(500); net = Net(kind); best = 9
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
    for i in range(400):
        j = torch.randint(0, n, (64,)); loss = (net(d[0][j], d[1][j]) - d[2][j]).pow(2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        if i % 20 == 19:                                              # 验证集上最好的一版
            with torch.no_grad(): e = (net(va[0], va[1]) - va[2]).pow(2).mean().item()
            if e < best: best, st = e, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(st); torch.manual_seed(77); y, ex, t = batch(2000)
    with torch.no_grad(): return [round((net(a, b) - t).pow(2).mean().item(), 3) for a, b in ((y, ex), (y, 0*ex), (0*y, ex))]
for kind in ("不用外生", "全局中转", "人人都看", "全部拼接", "外生切段"): print(kind, "[正常, 外生置零, 内生置零]", run(kind))
```

三个种子平均的测试 MSE（噪声下限约 0.16）：

| 接法 | 200 条训练 | 1000 条训练 | 测试时外生置零 |
| --- | --- | --- | --- |
| 不用外生变量 | 1.210 | 1.195 | 1.195 |
| 全局 Token 中转（TimeXer） | **0.224** | **0.191** | 1.182 |
| 每个 Patch 都直接看外生变量 | 0.226 | 0.196 | 1.182 |
| 外生变量也切段 | 0.228 | 0.198 | 1.189 |
| 全部拼接后互看 | 0.244 | 0.200 | 1.211 |

- **用不用外生变量，差别是 6 倍；怎样接，差别只有几个百分点**。与论文消融的 0.307 对 0.312–0.329 是同一个量级。先确认外生变量是否有信息，再讨论结构。
- 数据少时拼接最吃亏（0.244），因为它让所有 Token 互看，自由度最大。
- 训练时有、上线时缺，误差会回到“不用外生变量”的水平。上线前要对每个外生变量的缺失做演练。

## 实验结论

五个电价市场平均（历史 168、预测 24）：

| 版本 | MSE | MAE |
| --- | --- | --- |
| TimeXer | **0.307** | **0.265** |
| 外生变量也切 Patch | 0.312 | 0.268 |
| 拼接代替交叉注意力 | 0.312 | 0.270 |
| 去掉全局 Token | 0.316 | 0.273 |
| iTransformer（最强基线） | 0.335 | 0.289 |

- 把外生变量换成全零或随机噪声，MSE 只升到约 0.33；破坏内生变量则升到约 1.13–1.15。外生变量是锦上添花，主变量的历史才是根本。
- 在 Traffic 上 MSE 为 0.466，不如 iTransformer 的 0.428，论文归因于尖峰幅度的误差。

**分市场看**（MSE）：北欧 0.236、PJM 0.093、比利时 0.379、法国 0.385、德国 0.440。与最强基线的差距从北欧的 2%（Crossformer 0.240）到法国的 11%（Crossformer 0.434），并不均匀。

**长期预测的消融没有这么一致**：ETTh1 完整版 0.073，各变体 0.075–0.080；ETTm1 0.052 对 0.052–0.054；Traffic 上完整版 0.156，**拼接版 0.149 反而更好**。

**大规模气象实验**：3850 个气象站的逐小时气温，外生变量取自周围 3×3 网格的再分析数据，共 36 个，采样间隔是 3 小时，与气温不同步。这正是“每条外生序列各用一个线性层压成 Token”的用武之地：长度与频率不同也不需要插值对齐。

**复杂度**：外生变量有 $C$ 个时，交叉注意力是 $O(C)$，而 [iTransformer](itransformer.md) 的全变量注意力是 $O(C^2)$。Patch 之间仍是全注意力，内生历史很长时代价照旧。

## 用在用户行为上

把“核心活跃量”作为内生变量，把画像、套餐、反馈等作为外生变量，结构上很自然。要小心的是：训练时能拿到的外生变量，在预测时点必须同样可得，否则就是泄漏。

## 常用实现里的细节

NeuralForecast 的 `timexer.py` 有两点与直觉不同：

- **每个变量有自己的全局 Token**：参数形状是 `(1, n_vars, 1, d_model)`，变量数因此在建模时就固定了。上面手写版只用一个，因为我们只预测一条内生序列。
- **外生变量只接受历史值**：类属性写明 `EXOGENOUS_FUTR = False`。要用“已知的未来值”，得自己把未来段拼进外生序列的末尾，再喂给变量投影，或改用支持未来协变量的 [Chronos-2](chronos.md)。

## 注意

全局 Token 是信息瓶颈，外生变量对具体某个时刻的影响只能间接传递。

## 在谱系中的位置

Patch 侧来自 [PatchTST](patchtst.md)，变量 Token 侧来自 [iTransformer](itransformer.md)。

## 自测

1. 为什么不让每个 Patch 直接去查询外生变量？
2. 外生变量的未来值已知（如节假日），应该怎样接入？
3. 如果外生变量的影响只出现在某一小时，TimeXer 会遇到什么困难？

<details>
<summary>参考答案</summary>

1. 可以，但会增加计算量，也容易让每个时刻都去拟合外生变量的噪声。全局 Token 起到了过滤作用。
2. 把未来已知的部分也放进该变量的输入，再压成 Token。它的长度可以与主变量不同，因为每个外生变量有自己的线性映射。
3. 变量 Token 只有一个，具体时刻的信息在压缩时就变弱了，还要经过全局 Token 中转。这时应考虑对该变量切 Patch，或让 Patch 直接查询它。

</details>

## 参考资料

- 论文：[arXiv:2402.19072](https://arxiv.org/pdf/2402.19072)。各注意力公式见式 4–7，缺失实验见第 4 节。
- 官方代码：[thuml/TimeXer](https://github.com/thuml/TimeXer)

---

上一篇：[TimeMixer](timemixer.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TTM](ttm.md)
