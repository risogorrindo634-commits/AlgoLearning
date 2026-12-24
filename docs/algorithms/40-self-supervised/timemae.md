# TimeMAE：可见与遮蔽分开编码

> **一句话**：主编码器永远只看真实数据，“填空”交给另一个模块。

- 家族：自监督
- 时间：2023
- 原文：[arXiv:2303.00320](https://arxiv.org/html/2303.00320v4)

## 要解决什么问题

常规做法把 [MASK] 占位符一起送进主编码器。微调时输入里没有占位符了，前后分布不一致。

## 图解

```mermaid
flowchart TB
    X["序列切成子段"] --> M["随机遮住 60%"]
    M --> V["可见子段"]
    M --> K["被遮子段"]
    V --> E["主编码器<br/>只看可见部分"]
    E -->|"键和值"| D["解耦编码器<br/>交叉注意力"]
    Q["遮蔽占位符 + 位置"] -->|"查询"| D
    D --> C["任务一：猜离散码字"]
    D --> R["任务二：回归潜表示"]
    K --> CB["码本"] --> C
    K --> T["目标编码器<br/>EMA 更新"] --> R
    E -.->|"滑动平均"| T
```

## 切片、遮住、两个目标

### 1. 按窗口切片

单个时间点几乎不携带语义，逐点掩码后，模型用左右邻居插值就能填上。TimeMAE 用 1 维卷积把长为 $\sigma$ 的不重叠窗口压成一个 Token， $\sigma$ 从 4、8、12、16 中选。长 128 的序列在 $\sigma=8$ 时只剩 16 个 Token，注意力计算量降为原来的 $1/64$。

### 2. 60% 掩码与解耦编码

BERT 把 `[MASK]` 与真实 Token 一起送进编码器。但掩码比例达到 60% 时，编码器看到的大多是假内容，而微调时一个 `[MASK]` 都没有，两个阶段的输入分布不一致。TimeMAE 分成两步：

1. 可见编码器（自注意力）只处理可见 Token。
2. 解耦编码器（交叉注意力）用掩码位置作查询，去可见表示里取信息。可见表示在这一步不会被改动。

[▶ 动图：TimeMAE 的一步训练](../../demos/ssl-decouple.html)

1. 默认 $\sigma=8$、遮 60%。128 个点变成 16 个 Token，可见编码器只处理 6 个，配对数从 256 降到 36。
2. 看最后一步：在 8 点窗口上，直线插值的误差是方差的 170%，照抄邻居完全行不通。
3. 把窗口改成 1（逐点），插值误差降到 27%。题目太容易，模型学不到规律。
4. 遮蔽比例从 60% 降到 10%，插值误差从 170% 降到 88%，难度也随之下降。

### 3. 两个预测目标

| | 目标 | 损失 |
| --- | --- | --- |
| 码字分类 MCC | 每个窗口在码本中对应哪个码 | 交叉熵 |
| 表示回归 MRR | EMA 目标编码器输出的向量 | 均方误差 |

码本有 64–512 个可学习向量，按相似度取最近的一个，用直通估计传梯度。这相当于给连续的波形造出一套“词汇”。目标编码器由 EMA 更新，动量 0.99。总损失为 $\alpha L_{cls}+\beta L_{align}$。

### 4. 码本为什么容易闲置

最近邻分配是“赢家通吃”。设码字 $c_k$ 分到的窗口集合为 $A_k$，更新方向是

```math
\Delta c_k\propto\sum_{i\in A_k}(z_i-c_k)
```

$A_k$ 为空时更新量恰好为 0，这个码字下一步仍在原处，仍然抢不到窗口。一旦落后就永远落后。

常见的补救有三种：分配时加随机性（论文的做法是带噪声的 Softmax）、把闲置码字重置到某个真实窗口上、对使用频率加熵约束。

[▶ 动图：最近的赢，其余的得不到更新](../../demos/ssl-codes.html)

1. 播放默认设置。16 个码字从右上角出发，最后只有 4 个在用，6 种波形被挤进 4 个码。
2. 把 $K$ 加到 32，平均也只有 5.0 个在用。**码字数量不等于词汇量**。
3. 把“分配时的随机性”调到 1，16 个全部启用，平均距离平方从 0.93 降到 0.07。

## 手算例子：为什么要按窗口掩码

直线上升的序列 $1,2,3,4,5,6,7,8$：

- 只盖住第 4 点： $(3+5)/2=4$，插值就能得到，无需理解规律。
- 盖住第 3–6 点整个窗口：需要由两侧推断整段走势。

窗口越长，靠局部平滑蒙混过关越难。

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

class TimeMAE(nn.Module):
    def __init__(self, ch=1, win=8, n=16, d=48, K=64):
        super().__init__(); self.n, self.d = n, d
        self.tok = nn.Conv1d(ch, d, win, stride=win); self.pos = nn.Parameter(torch.randn(n, d)*.02)
        lay = lambda: nn.TransformerEncoderLayer(d, 4, 2*d, 0., batch_first=True, norm_first=True)
        self.vis, self.tgt = nn.TransformerEncoder(lay(), 2, enable_nested_tensor=False), nn.TransformerEncoder(lay(), 2, enable_nested_tensor=False)
        self.tgt.load_state_dict(self.vis.state_dict()); self.tgt.requires_grad_(False)
        self.mask, self.cross, self.reg = nn.Parameter(torch.randn(d)*.02), nn.MultiheadAttention(d, 4, batch_first=True), nn.Linear(d, d)
        self.book = nn.Parameter(torch.randn(K, d))
    def loss(self, x):
        B, m = len(x), int(self.n*.6); z = self.tok(x).transpose(1, 2); p = torch.rand(B, self.n).argsort(1); M, V = p[:, :m], p[:, m:]
        take = lambda t, i: t.gather(1, i[..., None].expand(-1, -1, self.d)); h = z + self.pos
        v = self.vis(take(h, V))                                         # 只编码可见部分
        q = self.mask + self.pos[M]; out = q + self.cross(q, v, v)[0]    # 掩码位置去可见部分取信息
        with torch.no_grad(): t = F.layer_norm(take(self.tgt(h), M), (self.d,))
        zc = F.normalize(take(z, M), dim=-1); bk = F.normalize(self.book, dim=-1); code = (zc.detach() @ bk.T).argmax(-1)
        cls = F.cross_entropy((F.normalize(out, dim=-1) @ bk.T/.1).flatten(0, 1), code.flatten())
        vq = (bk[code] - zc.detach()).pow(2).sum(-1).mean()              # 简化：让码字靠近数据
        return cls + F.mse_loss(self.reg(out), t) + vq, code
    @torch.no_grad()
    def ema(self, m=.99):
        for a, b in zip(self.tgt.parameters(), self.vis.parameters()): a.lerp_(b, 1-m)
    def feat(self, x): return self.vis(self.tok(x).transpose(1, 2) + self.pos).mean(1)

def data(b):                                                             # 三类波形：正弦、方波、锯齿，相位和频率随机
    y = torch.randint(0, 3, (b,)); t = torch.arange(128)/128; ph = ((3 + 3*torch.rand(b, 1))*t + torch.rand(b, 1)) % 1
    w = torch.stack([(6.283*ph).sin(), (ph < .5).float()*2-1, 2*ph-1], 1)[torch.arange(b), y]
    return (w + .4*torch.randn(b, 128))[:, None], y

def probe(m):
    torch.manual_seed(5); (x, y), (xt, yt) = data(90), data(2000)
    with torch.no_grad(): h, ht = m.feat(x), m.feat(xt)
    mu, sd = h.mean(0), h.std(0)+1e-6; h, ht = (h-mu)/sd, (ht-mu)/sd; l = nn.Linear(48, 3); o = torch.optim.Adam(l.parameters(), .02, weight_decay=1e-2)
    for _ in range(200): s = F.cross_entropy(l(h), y); o.zero_grad(); s.backward(); o.step()
    return round((l(ht).argmax(1) == yt).float().mean().item(), 3)

torch.manual_seed(0); m = TimeMAE(); print("随机编码器探针", probe(m)); torch.manual_seed(1)
opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], 1e-3)
for _ in range(500): l, code = m.loss(data(128)[0]); opt.zero_grad(); l.backward(); opt.step(); m.ema()
print("预训练后探针", probe(m), " 用到的码字数", len(code.unique()))
```

下游只有 90 条带标签样本。探针从约 0.965 提高到 0.996。三类波形本来就好区分，所以随机编码器的起点也很高，必须带着这个参照看结果。另外 64 个码字只用到 12 个左右，正是下一节要检查的问题。

## 使用时要检查什么

1. **码字使用率**。若 128 个码字只用到几个，分类目标就太简单了，说明码本坍缩。
2. **掩码比例**。60% 是分类任务上的经验值，序列很短时应降低，否则可见内容不够。
3. **稀疏周数据**。大量窗口全为零，预测“零”几乎不需要学习。可以只在非零窗口上计算损失，或提高它们的权重。

## 与视觉 MAE 的差别

| | MAE | TimeMAE |
| --- | --- | --- |
| 目标 | 原始像素 | 码字 + 表示向量 |
| 掩码位置的处理 | 与可见 Token 一起进解码器 | 单独的交叉注意力 |
| 目标网络 | 无 | EMA |

## 注意

码本可能坍塌到少数几个码字，论文用带噪声的 Softmax 缓解。

## 在谱系中的位置

结合了 [自监督三大范式](../00-foundations/ssl-paradigms.md) 中的重建与潜空间预测；解耦思想被源文档建议用于面板预训练。

## 自测

1. 如果遮蔽比例降到 5%，这个任务会变难还是变容易？
2. 为什么码字分类和表示回归两个目标要一起用？
3. 监控显示 512 个码字中有 500 个在用，能不能放心？

<details>
<summary>参考答案</summary>

1. 变容易。周围几乎都可见，靠局部插值就能完成，学到的表示反而更差。
2. 码字分类给出离散、稳定的类别信号，但会丢掉类内差异；表示回归保留细节，但单独使用容易坍缩。两者互补。
3. 还不够。要看使用频率的分布，若少数码字占了绝大多数窗口，有效词汇仍然很小。应计算困惑度，也就是使用频率熵的指数。

</details>

## 参考资料

- 论文：[arXiv:2303.00320](https://arxiv.org/abs/2303.00320)
- 作者代码：[Mingyue-Cheng/TimeMAE](https://github.com/Mingyue-Cheng/TimeMAE)
- 视觉版本 MAE：[arXiv:2111.06377](https://arxiv.org/abs/2111.06377)

---

上一篇：[用户模型的规模规律](../30-user-behavior/scaling-laws.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TimeDART](timedart.md)
