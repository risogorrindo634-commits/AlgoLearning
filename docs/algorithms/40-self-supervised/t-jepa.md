# T-JEPA：表格上的潜空间预测

> **一句话**：遮住一行里的一些列，用其余列去猜这些列的“含义”，而不是数值。

- 家族：自监督
- 时间：ICLR 2025
- 原文：[arXiv:2410.05016](https://arxiv.org/html/2410.05016)

## 要解决什么问题

表格没有天然的数据增强方法。重建原始数值又会让模型忙着记噪声。

## 图解

```mermaid
flowchart TB
    R["一行特征"] --> C["上下文列<br/>（其余丢弃）"]
    R --> A["完整一行"]
    C --> CE["上下文编码器"]
    REG["REG Token"] --> CE
    CE --> P["预测器<br/>+ 目标列位置"]
    A --> TE["目标编码器<br/>EMA，不回传梯度"]
    TE --> SEL["只取目标列的表示"]
    P --> L["均方误差"]
    SEL --> L
    CE -.->|"滑动平均"| TE
```

## 列的子集之间互相预测

### 1. 表格为什么适合这种目标

图像可以裁剪、翻转来构造增广视图，表格不行：把“年龄”加噪或与别人交换，可能得到不存在的人。T-JEPA 不需要增广，只需要把列分成两部分。

### 2. 流程

1. 每列一个 Token，加上列编号和类型嵌入。
2. 随机选**上下文列**（在进入编码器之前掩码）和若干组**目标列**，两者不重叠。
3. 上下文编码器只看上下文列；目标编码器看全部列，然后在输出上取目标列的向量。
4. 预测器根据上下文表示和“要预测哪几列”，输出目标表示。
5. 目标编码器由 EMA 更新，不传梯度。

顺序上的差别很重要：目标在编码**之后**才取，所以目标向量已经包含整行的信息，预测的是“这一列在整行语境里的含义”，而不是原始取值。

[▶ 动图：T-JEPA 的一步训练](../../demos/ssl-tjepa.html)

1. 播放默认设置，注意右侧目标编码器收到了全部 8 列，只在最后取出 2 个向量。
2. 列下方的小圆点表示它来自哪个潜在因素。上下文含 4 列时，平均 78% 的目标能找到同因素的列。
3. 上下文减到 1 列，比例降到 25%，多数题目无从推断；增到 7 列，比例是 100%，却只剩 1 列可以出题。

### 3. `[REG]` 标记

作者发现，仅有 EMA 与停止梯度仍会坍缩：所有样本的表示变得一样。加入一个从不被掩码的 `[REG]` Token 后可避免。它不对应任何列，只吸收全局信息，下游使用时可以丢弃。

### 4. EMA 与停止梯度在做什么

目标编码器参数 $\bar\theta$ 不参与梯度，只按下式跟随：

```math
\bar\theta\leftarrow m\bar\theta+(1-m)\theta
```

展开后， $\bar\theta$ 是过去参数的指数加权平均，有效长度约 $\frac{1}{1-m}$ 步， $m=0.99$ 时约 100 步。损失对 $\theta$ 的梯度只要求“预测要追上目标”，并不奖励“把目标变得好预测”。两侧都传梯度时，后者成为捷径：把两边同时乘以 $c<1$，损失立即缩小为 $c^2$ 倍。

[▶ 动图：四个仪表一起看](../../demos/ssl-monitor.html)

1. 播放到第 700 步。两侧传梯度的损失降到 0.0014，EMA 的损失却停在 0.17。只看损失会选错模型。
2. 看标准差：0.039 对 0.909，坍缩清楚可见。
3. 普通探针仍有 0.42，加入 0.02 的微小噪声后只剩 0.02。上线后的数值截断、量化或数据波动都相当于这种噪声。

**动量在稳定与陈旧之间取舍**。设学生参数每步以速度 $v$ 朝一个方向移动，并带有标准差 $s$ 的独立抖动。对 EMA 展开求稳态：

```math
\text{落后}=\frac{m}{1-m}\,v,\qquad \text{教师的抖动}=s\sqrt{\frac{1-m}{1+m}}
```

$m$ 从 0.9 提高到 0.99，抖动缩小到约 1/3，落后却变成 11 倍。训练初期学生移动快，落后代价大；后期接近收敛，稳定更重要。论文因此把动量从 0.996 逐渐升到 1。

[▶ 动图：教师跟得多紧](../../demos/ssl-ema.html)

1. 默认 $m=0.99$，前期平均落后 0.30，每步变动 0.004。
2. $m=0$ 时教师就是学生，每步变动 0.414，答案一直在跳。
3. $m=0.999$ 时变动只有 0.0007，但落后 0.68，前期的答案几乎还停在初始状态。
4. 打开“逐渐升到 1”，结束时变动降到 0，答案完全固定。

**哪些列会被忽略**。均方误差下，预测器的最优输出是 $\mathbb E[\bar h_j\mid x_{ctx}]$，剩下的损失是 $\operatorname{Var}(\bar h_j\mid x_{ctx})$，也就是目标表示中无法由其他列推断的部分。编码器想降低损失，最省事的办法是**让表示里不含这部分**。一列若与其他列完全独立，它的信息只会增加损失，于是被逐渐丢掉。这解释了论文观察到的“自动忽略无关列”，也说明了风险：如果某一列与其他列都无关，却恰好决定下游标签，它同样会被丢掉。

## 手算例子：为什么坍缩是“最优解”

假设编码器对任何输入都输出常数 $c$，预测器也输出 $c$，那么损失为

```math
\|c-c\|^2=0
```

损失达到最小，表示却毫无用处。所以 JEPA 类方法的**训练损失下降不代表学到东西**，必须另外监控表示的方差或有效秩。

## 从零实现

```python
import copy, torch, torch.nn as nn, torch.nn.functional as F

class Enc(nn.Module):
    def __init__(self, n, d=32):
        super().__init__(); self.w, self.b, self.reg = nn.Parameter(torch.randn(n, d)), nn.Parameter(torch.randn(n, d)), nn.Parameter(torch.randn(1, 1, d))
        self.t = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2*d, 0., batch_first=True, norm_first=True), 2, enable_nested_tensor=False); self.n = nn.LayerNorm(d)
    def forward(self, x, cols=None):
        z = x[..., None]*self.w + self.b
        if cols is not None: z = z[:, cols]                              # 上下文：编码之前就去掉其余列
        return self.n(self.t(torch.cat([self.reg.expand(len(x), -1, -1), z], 1)))

def erank(h):                                                            # 有效秩：用到了多少个独立方向
    s = torch.linalg.svdvals(h - h.mean(0)); p = s/s.sum().clamp_min(1e-9); return torch.exp(-(p*(p + 1e-12).log()).sum()).item()

N = 12; torch.manual_seed(0); A = torch.randn(3, N)
def data(b): u = torch.randn(b, 3); return torch.tanh(u @ A) + .1*torch.randn(b, N), u      # 12 列由 3 个潜在因素生成

def train(stop):
    torch.manual_seed(0); ctx = Enc(N); tgt = copy.deepcopy(ctx) if stop else ctx
    q = nn.Parameter(torch.randn(N, 32)*.1); pred = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 32))
    opt = torch.optim.Adam([*ctx.parameters(), q, *pred.parameters()], 1e-3)
    for _ in range(400):
        x, _ = data(256); p = torch.randperm(N); c, t = p[:6], p[6:9]    # 不重叠
        h = ctx(x, c).mean(1); o = pred(torch.cat([h[:, None].expand(-1, 3, -1), q[t].expand(len(x), -1, -1)], -1))
        y = tgt(x)[:, 1:][:, t]; y = y.detach() if stop else y
        l = F.mse_loss(o, y); opt.zero_grad(); l.backward(); opt.step()
        if stop:
            with torch.no_grad():
                for a, b in zip(tgt.parameters(), ctx.parameters()): a.lerp_(b, .01)
    x, u = data(4000)
    with torch.no_grad(): h = ctx(x).mean(1)
    X = torch.cat([h, torch.ones(4000, 1)], 1); w = torch.linalg.lstsq(X[:2000], u[:2000]).solution
    r2 = 1 - (X[2000:] @ w - u[2000:]).pow(2).mean()/u[2000:].var()
    return f"损失 {l.item():.4f}  表示标准差 {h.std(0).mean():.4f}  有效秩 {erank(h):.1f}  还原潜在因素 R² {r2:.3f}"
print("停止梯度 + EMA：", train(True)); print("目标也传梯度：  ", train(False))
```

目标也传梯度时，损失低了约 50 倍，看起来“更好”，但表示的标准差从 0.28 缩到 0.008，所有样本几乎挤在一点，这就是坍缩。

两点提醒：线性探针会重新放大微小差异，所以它的 R² 仍有 0.94；有效秩不受整体缩放影响，也没有报警。因此**标准差、有效秩、探针要一起看**，单看任何一个都可能漏判。

## 关键参数实验

16 列里，前 8 列由 3 个潜在因素生成，后 8 列是彼此独立的随机数。训练 600 步后，用 60 条标签拟合线性探针，分别读出潜在因素和无关列。

```python
import copy, torch, torch.nn as nn, torch.nn.functional as F
N, K = 16, 8; torch.manual_seed(7); A = torch.randn(3, K)*1.2
def data(b): u = torch.randn(b, 3); return torch.cat([torch.tanh(u @ A) + .4*torch.randn(b, K), torch.randn(b, N - K)], 1), u      # 前 8 列由 3 个潜在因素生成，后 8 列与任何东西无关
class Enc(nn.Module):
    def __init__(s, reg=1, d=32): super().__init__(); s.w, s.b, s.reg = nn.Parameter(torch.randn(N, d)), nn.Parameter(torch.randn(N, d)), nn.Parameter(torch.randn(1, reg, d)); s.t = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2*d, 0., batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
    def forward(s, x, cols=None): z = x[..., None]*s.w + s.b; z = z if cols is None else z[:, cols]; return s.t(torch.cat([s.reg.expand(len(x), -1, -1), z], 1))
def run(seed, ctx=8, tgt=4, m=.99, reg=1, stop=True, raw=False, steps=600):
    torch.manual_seed(seed); f = Enc(reg); g = copy.deepcopy(f); q = nn.Parameter(torch.randn(N, 32)*.1); pred = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1 if raw else 32)); opt = torch.optim.Adam([*f.parameters(), q, *pred.parameters()], 3e-3)
    for _ in range(steps):
        x, _ = data(256); p = torch.randperm(N); c, t = p[:ctx], p[ctx:ctx + tgt]; h = f(x, c).mean(1); o = pred(torch.cat([h[:, None].expand(-1, tgt, -1), q[t].expand(len(x), -1, -1)], -1))
        if raw: y = x[:, t, None]                            # 对照：直接重建原值
        elif stop:
            with torch.no_grad(): y = g(x)[:, reg:][:, t]
        else: y = f(x)[:, reg:][:, t]
        l = F.mse_loss(o, y); opt.zero_grad(); l.backward(); opt.step()
        with torch.no_grad(): [a.lerp_(b, 1 - m) for a, b in zip(g.parameters(), f.parameters())]
    x, u = data(4000)
    with torch.no_grad(): h = f(x).mean(1)
    sd = h.std(0).mean().item(); h = h + .02*torch.randn_like(h); X = torch.cat([(h - h[:60].mean(0))/h[:60].std(0), torch.ones(4000, 1)], 1); fit = lambda y: 1 - (X[60:] @ torch.linalg.solve(X[:60].T @ X[:60] + 3*torch.eye(33), X[:60].T @ y[:60]) - y[60:]).pow(2).mean().item(); return l.item(), sd, fit(u), fit(x[:, K:])     # 只有 60 条标签
print("设置  损失  标准差  潜在因素 R²  无关列 R²")
for name, o in {"默认：看 8 列猜 4 列": {}, "不训练": dict(steps=1), "看 2 列": dict(ctx=2), "m=0.9": dict(m=.9), "目标也传梯度": dict(stop=False), "重建原值": dict(raw=True)}.items(): print(name, [round(v, 3) for v in run(0, **o)])
```

3 个随机种子平均：

| 设置 | 损失 | 标准差 | 潜在因素 R² | 无关列 R² |
| --- | --- | --- | --- | --- |
| **看 8 列猜 4 列， $m=0.99$** | 0.846 | 0.667 | 0.677 | 0.675 |
| 不训练 | 2.294 | 0.244 | 0.680 | 0.949 |
| 看 2 列 | 0.778 | 0.193 | 0.665 | 0.869 |
| 看 12 列 | 0.863 | 0.842 | 0.686 | 0.585 |
| 猜 1 列 | 1.389 | 0.288 | 0.689 | 0.905 |
| 猜 8 列 | 0.843 | 0.939 | **0.704** | **0.551** |
| $m=0$，只停梯度 | 1.077 | 0.938 | 0.654 | 0.702 |
| $m=0.9$ | 1.130 | 1.111 | 0.642 | 0.590 |
| $m=0.999$ | 0.871 | 0.526 | 0.693 | 0.744 |
| 目标也传梯度 | 0.004 | 0.012 | −0.852 | −0.566 |
| 没有 `[REG]` | 0.881 | 0.707 | 0.684 | 0.712 |
| 4 个 `[REG]` | 0.958 | 0.736 | 0.683 | 0.616 |
| 重建原值 | 0.873 | 0.675 | 0.682 | 0.731 |

怎么读：

- **学到的主要是“忘掉什么”**。无关列的可读性从 0.949 降到 0.675，潜在因素却没有更好读（0.680 对 0.677）。随机编码器已经把输入都保留了下来，8 列又足够简单，预训练在这里没有增加有用信息。
- **题目越难，忘得越多**。猜 8 列时无关列降到 0.551，潜在因素也最好，0.704。看 2 列时线索太少，编码器几乎没有变化。
- **损失最低的一行最糟**。目标也传梯度时损失 0.004，探针 R² 是负数，比直接猜均值还差。
- **`[REG]` 在这里不是必需的**。论文说没有它就会坍缩，这个 2 层的小模型没有复现，去掉后标准差仍有 0.707。
- 重建原值也会丢掉一部分无关列。编码器容量有限时，任何预测其他列的目标都有这个倾向。

## 实验结论

- 论文在 7 个数据集上评测。冻结表示后接 MLP，Adult 准确率 0.827 → 0.866，Helena 0.353 → 0.400。
- 最好的组合（ResNet + T-JEPA 表示）平均排名 2.6。
- 不是处处有效：Higgs 上大多没有提升。
- 作者发现，自监督学到的表示会自动忽略与目标无关的列，尽管训练时没有看过标签。

### 与提升树相比处在什么位置

| 做法 | Adult | Helena | Jannis | California（误差，越低越好） |
| --- | --- | --- | --- | --- |
| MLP | 0.827 | 0.353 | 0.672 | 0.511 |
| MLP + T-JEPA | 0.866 | **0.400** | **0.728** | 0.468 |
| XGBoost | 0.872 | 0.375 | 0.721 | 0.433 |
| CatBoost | **0.873** | 0.381 | 0.721 | **0.430** |

预训练把普通 MLP 拉到了与提升树同一水平，两胜两负。对 Higgs，MLP 加上 T-JEPA 后从 0.681 **降到 0.517**，论文的表里有这个数字，正文没有讨论；ResNet 则从 0.674 升到 0.705。换主干时必须重新验证。

论文还监控了坍缩过程：Jannis 上，表示的范数从 5.83 升到 70，均匀性指标从 3.12 升到 11.38，都在第 20 到 120 个周期之间拉开。预测器用 MLP 会坍缩，用 Transformer 才稳定。`[REG]` 是否必要，论文只有文字结论，没有给出数字对照。

## 用在面板上要改什么

原方法假设每行独立。用户面板的一行是“某用户某周”，相邻行高度相关。改动建议：按语义组而不是按单列掩码；同时掩掉时间与特征两个维度；预训练切分必须按时间，不能让未来的行进入训练。

## 注意

依赖 EMA 和 REG Token 防坍塌，属于经验做法。注意不要和 [MTS-JEPA 与按间隔条件化的 T-JEPA](mts-jepa.md) 页里的遥感 T-JEPA 混淆，两者同名但无关。

## 在谱系中的位置

来自 [自监督三大范式](../00-foundations/ssl-paradigms.md) 的 JEPA 分支；[LeJEPA 与 SIGReg](lejepa.md) 提供了不依赖 EMA 的替代方案。

## 自测

1. 为什么目标编码器不能用梯度一起训练？
2. 为什么上下文列要在进入编码器之前去掉，而目标列在编码之后才取？
3. 两列几乎是复制关系，例如“话费”和“含税话费”，会带来什么问题？

<details>
<summary>参考答案</summary>

1. 若两边一起用梯度优化，最省力的办法是让两个编码器都输出常数。停止梯度与 EMA 让目标变得缓慢而稳定，在实践中能缓解坍塌。
2. 上下文若先编码再去掉，注意力已经把目标列的信息混进来，答案泄漏。目标在编码后取，则能带上整行语境，预测的是含义而不是原始数值。
3. 只要一列在上下文、另一列是目标，题目就是抄答案。应把高度相关的列编成一组，一起放进上下文或一起遮住。

</details>

## 参考资料

- 论文：[arXiv:2410.05016](https://arxiv.org/abs/2410.05016)
- 作者代码：[jose-melo/t-jepa](https://github.com/jose-melo/t-jepa)
- 图像版本 I-JEPA：[arXiv:2301.08243](https://arxiv.org/abs/2301.08243)

---

上一篇：[TimeDART](timedart.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[MTS-JEPA 与按间隔条件化的 T-JEPA](mts-jepa.md)
