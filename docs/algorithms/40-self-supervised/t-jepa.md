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

## 实验结论

- 论文在 7 个数据集上评测。冻结表示后接 MLP，Adult 准确率 0.827 → 0.866，Helena 0.353 → 0.400。
- 最好的组合（ResNet + T-JEPA 表示）平均排名 2.6。
- 不是处处有效：Higgs 上大多没有提升。
- 作者发现，自监督学到的表示会自动忽略与目标无关的列，尽管训练时没有看过标签。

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
