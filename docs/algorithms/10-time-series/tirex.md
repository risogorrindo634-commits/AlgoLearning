# TiRex：循环网络的回归

> **一句话**：用 xLSTM 代替注意力，把未来当成“缺测值”，让记忆自己往前滚。

- 家族：时间序列
- 时间：NeurIPS 2025
- 原文：[arXiv:2505.23719](https://arxiv.org/html/2505.23719v2)

## 要解决什么问题

自回归要把预测值再喂回去，会把点预测当成事实，不确定性在段与段之间断掉。

## 图解

```mermaid
flowchart LR
    X["历史段"] --> E["Patch + 缺测标记<br/>每段 32 点"]
    N["未来段<br/>全部标成缺测"] --> E
    E --> B["12 个 sLSTM 块<br/>记忆逐段传递"]
    B --> O["每段输出 32 步 × 9 个分位数"]
    B -->|"记忆携带状态<br/>和不确定性"| B
```

## 逐步拆解

### 1. sLSTM 比经典 LSTM 多了什么

经典 LSTM 的门用 sigmoid，取值不超过 1，旧信息只能被保留或衰减。sLSTM 做了三处改动：

```math
c_t = f_t\,c_{t-1} + i_t\,z_t,\qquad n_t = f_t\,n_{t-1} + i_t,\qquad h_t = o_t\cdot\frac{c_t}{n_t}
```

- **指数门**： $i_t=\exp(\cdot)$ 可以大于 1，新信息能强力覆盖旧记忆。
- **归一化状态 $n_t$**：累计所有门的权重，保证 $c_t/n_t$ 是一个加权平均，不会爆炸。
- **稳定项**：在对数空间里减去一个最大值，防止指数溢出。

可以把 $c_t/n_t$ 理解为“权重可学习的指数滑动平均”。这正是时间序列需要的状态。

**展开递推，看清它是加权平均**。把 $c_t,n_t$ 的递推一直展开：

```math
\frac{c_t}{n_t}=\sum_{s\le t}a_{t,s}z_s,\qquad a_{t,s}=\frac{i_s\prod_{r=s+1}^{t}f_r}{\sum_{s'\le t}i_{s'}\prod_{r=s'+1}^{t}f_r}
```

权重全部非负且和为 1。遗忘门恒为 $f$、输入门恒为 1 时，就是普通的指数滑动平均，半衰期为 $\ln0.5/\ln f$（ $f=0.85$ 时约 4.3 步）。输入门 $i_s$ 决定某一步的重要性，遗忘门决定多久淡忘。因为分母同时累计，门再大也不会让输出爆炸。

[▶ 动图：指数门与滑动平均](../../demos/ts-slstm.html)

1. 第 27 周活跃骤降。橙线（门不超过 1）慢慢下滑，蓝线（指数门）几步就跟上。
2. 下方绿柱是各周的权重。门打开的那几周权重突然升高，旧的历史被整体稀释。
3. 把遗忘门调到 0.5，两条线都很灵敏，但平时也跟着噪声抖动。指数门的价值在于**平时平稳、需要时才灵敏**。

### 2. 输入输出

| 项目 | 设置 |
| --- | --- |
| Patch | 32 点，不重叠 |
| 归一化 | 每条序列 z-score |
| 输入投影 | 残差块，同时接收数值和缺失标记 |
| 骨干 | 12 个块，宽 512，每块是 sLSTM 加 FFN |
| 输出 | 每个 Token 输出 32 步 × 9 个分位数 |
| 参数 | 约 3500 万 |

### 3. 未来等于缺失

预测 $K$ 段时，在历史后面接 $K$ 个全缺失的 Patch。记忆继续向前滚动，每一步输出一段分位数。自回归会把中位数当作真值写回，下一段因此低估不确定性；这里不写回任何值，记忆里“我不确定”的信息得以保留，区间会自然变宽。

[▶ 动图：不确定性要不要传下去](../../demos/ts-uncertainty.html)

对随机游走，第 $h$ 步的标准差是 $\sigma\sqrt h$，区间应当一路变宽。

1. 写回中位数时，每段开头都把上一段的终点当成事实，标准差从 $\sigma$ 重新开始，形成锯齿。80% 区间实际只覆盖 46%。
2. 状态滚动的区间持续变宽，覆盖率 82%，接近目标。
3. 把每段长度从 8 缩短到 4，写回更频繁，覆盖率降到 37%；加长到 24 则是 67%。

自回归也能给出正确区间，前提是**采样多条路径**再统计，代价是多次前向。

### 4. 数据增强

幅度调制（模拟波动大小随时间变化）、截断（模拟传感器饱和）、尖峰注入（模拟突发事件）。它们都在模拟真实数据里的常见异常，让模型见多识广。

## 手算例子

输入值 $z=[10,10,2]$，遗忘门恒为 0.5，输入门 $i=[1,1,4]$：

| $t$ | $c_t$ | $n_t$ | $c_t/n_t$ |
| --- | --- | --- | --- |
| 1 | 10 | 1 | 10 |
| 2 | 15 | 1.5 | 10 |
| 3 | 15.5 | 4.75 | 3.26 |

第三步输入门为 4，记忆迅速转向新水平 2。如果门的上限是 1，第三步只能到 $(7.5+2)/(0.75+1)=5.43$。指数门让模型能更快响应突变，例如用户突然停止活跃。

## 从零实现

```python
import torch, torch.nn as nn

c = n = 0.
for z, i in ((10, 1), (10, 1), (2, 4)):
    c, n = 0.5*c + i*z, 0.5*n + i; print(c, n, round(c/n, 2))

class SLSTM(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d, self.W, self.R = d, nn.Linear(d, 4*d), nn.Linear(d, 4*d, bias=False)
    def forward(self, x):
        h = c = n = m = x.new_zeros(x.shape[0], self.d); out = []
        for t in range(x.shape[1]):
            z, li, lf, o = (self.W(x[:, t]) + self.R(h)).chunk(4, -1)
            lf = nn.functional.logsigmoid(lf)
            m_new = torch.maximum(lf + m, li)                       # 稳定项，防止 exp 溢出
            i, f, m = (li - m_new).exp(), (lf + m - m_new).exp(), m_new
            c, n = f*c + i*z.tanh(), f*n + i
            h = o.sigmoid() * c / n.clamp_min(1e-6); out.append(h)
        return torch.stack(out, 1)

class TinyTiRex(nn.Module):
    def __init__(self, P=8, d=64, layers=2):
        super().__init__()
        self.inp, self.out = nn.Linear(2*P, d), nn.Linear(d, P*9); self.P = P
        self.cells = nn.ModuleList(SLSTM(d) for _ in range(layers))
        self.ff = nn.ModuleList(nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2*d), nn.SiLU(), nn.Linear(2*d, d)) for _ in range(layers))
    def forward(self, x, miss):                                     # x: B,N,P  miss 同形状
        z = self.inp(torch.cat([x.masked_fill(miss, 0), miss.float()], -1))
        for cell, ff in zip(self.cells, self.ff): z = z + cell(z); z = z + ff(z)
        return self.out(z).view(*x.shape, 9)

QS = torch.arange(1, 10) / 10
def data(n):                                                        # 随机游走：越远越不确定
    x = torch.randn(n, 128).cumsum(1) * 0.2; return (x - x[:, 63:64]).view(n, 16, 8)

torch.manual_seed(0); net = TinyTiRex(); opt = torch.optim.Adam(net.parameters(), 2e-3)
for _ in range(400):
    x = data(128); miss = torch.zeros_like(x, dtype=torch.bool); miss[:, 8:] = True
    e = x[..., None] - net(x, miss); loss = torch.maximum(QS*e, (QS-1)*e)[miss].mean()
    opt.zero_grad(); loss.backward(); opt.step()
x = data(500); miss = torch.zeros_like(x, dtype=torch.bool); miss[:, 8:] = True
p = net(x, miss).sort(-1).values
width = (p[..., 8] - p[..., 0])[:, 8:].mean((0, 2))
print("未来各段的 80% 区间宽度", [round(w, 2) for w in width.tolist()])   # 逐段变宽
```

## 实验结论

- GIFT-Eval 零样本 CRPS 为 0.411，论文发表时第二名是 0.459。
- 推理比 TimesFM-2.0 快 11 倍以上。
- 连续块掩码提升了长跨度预测，且没有损害短跨度。
- 之后的 [Chronos-2](chronos.md) 在 fev-bench 上报告超过 TiRex，榜单更新很快，读数字时要看清时间。

## 对比

| | TiRex | 因果 Transformer |
| --- | --- | --- |
| 历史表示 | 固定大小的状态 | 保存全部键值 |
| 新增一段的代价 | 常数 | 随历史增长 |
| 训练并行度 | 时间方向必须顺序执行 | 完全并行 |
| 精确回看某段历史 | 弱 | 强 |

用户行为只有十几到几十步，顺序执行的缺点不明显，“衰减式记忆”反而是合适的先验，值得作为对照组。

## 注意

全部用 sLSTM 单元，只有约 3500 万参数。循环结构需要顺序更新，训练并行度不如注意力。

## 在谱系中的位置

与 [线性注意力与 Gated DeltaNet](../00-foundations/linear-attention-deltanet.md) 同属“固定大小状态”思路。

## 自测

1. 如果真实数据里本来就有缺测，这种设计会带来什么额外好处？
2. 遗忘门恒为 0.9、输入门恒为 1，记忆的半衰期是多少？
3. 为什么说 TiRex 的状态大小固定既是优点也是缺点？

<details>
<summary>参考答案</summary>

1. 缺测与未来走同一套机制，模型天然能处理有缺口的历史，不需要先插补。
2. $\ln0.5/\ln0.9\approx6.6$ 步。
3. 每来一段只需常数代价，适合在线更新；但所有历史都要压进这个状态，无法像注意力那样精确回看某一段。

</details>

## 参考资料

- 论文：[arXiv:2505.23719](https://arxiv.org/html/2505.23719v2)
- xLSTM：[arXiv:2405.04517](https://arxiv.org/abs/2405.04517)
- 代码：[NX-AI/tirex](https://github.com/NX-AI/tirex)、[NX-AI/xlstm](https://github.com/NX-AI/xlstm)

---

上一篇：[Toto 2.0](toto.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[PLE 与 PLR](../20-tabular/numerical-embeddings.md)
