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

## 用在用户行为上

把“核心活跃量”作为内生变量，把画像、套餐、反馈等作为外生变量，结构上很自然。要小心的是：训练时能拿到的外生变量，在预测时点必须同样可得，否则就是泄漏。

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
