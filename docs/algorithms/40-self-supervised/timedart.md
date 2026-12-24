# TimeDART：自回归加扩散

> **一句话**：因果编码器记住过去，扩散解码器负责把加了噪声的下一段还原出来。

- 家族：自监督
- 时间：ICML 2025
- 原文：[arXiv:2410.05711](https://arxiv.org/abs/2410.05711)

## 要解决什么问题

纯自回归偏重整体走势，掩码重建偏重局部细节。均方误差还隐含高斯假设，容易把预测抹平。

## 图解

```mermaid
flowchart LR
    X["序列切 Patch"] --> C["因果 Transformer<br/>第 j 位汇总前 j-1 段"]
    X --> N["每段独立加噪<br/>噪声强度随机"]
    N -->|"查询"| D["去噪解码器"]
    C -->|"键和值<br/>只取对应位置"| D
    D --> R["还原干净的第 j 段"]
    R --> L["扩散损失"]
    C -.-> FT["微调：保留编码器<br/>丢弃解码器"]
```

## 自回归编码，扩散出题

### 1. 自回归负责趋势

干净序列切块、嵌入，整体右移一位并在最前补起始标记，送入因果 Transformer，得到 $c_j=f(x_{<j})$。每个 $c_j$ 只含第 $j$ 块之前的信息。

### 2. 扩散负责细节

每一块**独立**抽一个噪声步数 $s$，按余弦日程加噪：

```math
\hat x_j=\sqrt{\bar\alpha_s}\,x_j+\sqrt{1-\bar\alpha_s}\,\epsilon
```

若整条序列用同一个噪声强度，任务难度会整齐划一；独立采样让模型在同一条序列里同时面对简单和困难的块。

[▶ 动图：用干净的过去，还原模糊的现在](../../demos/ssl-dart.html)

1. 播放默认设置，6 块的噪声各不相同。第 1 块没有过去可用，只能靠自己；后面的块即使噪声很大也能还原。
2. 选“全序列相同”，噪声步保持 100，此时当前块没有任何线索。第 1 块的最优答案接近一条平线，因为它是所有可能波形的平均。第 6 块的误差只有 0.012，全靠过去。
3. 把噪声步调到 0，还原就是照抄，这道题没有价值。

**日程决定这些步数花在哪里**。步数是均匀抽的，所以真正的难度分布由 $\bar\alpha_s$ 的形状决定。对方差为 1 的数据，只看加噪块能恢复的信息占比恰好是 $\bar\alpha_s$。余弦日程取 $\bar\alpha_s=\cos^2\big(\tfrac{\pi}{2}\tfrac{s}{T}\big)$，在两端平缓，中间近似匀速下降。线性日程让每步的噪声量线性增加， $\bar\alpha_s$ 是连乘积， $T=1000$ 时后半程早已接近 0。

[▶ 动图：一百步都花在哪里](../../demos/ssl-schedule.html)

1. 默认是余弦日程、 $T=1000$：信号低于 5% 的步占 14%，把难度分成五档，每档占 13% 到 30%。
2. 换成线性日程，46% 的步信号低于 5%，五档占比变成 8% 到 60%。将近一半的练习是同一道题：完全靠过去猜。
3. 线性日程下把 $T$ 改成 100 而不改每步的噪声量，没有任何一步足够难。**日程和总步数必须一起调**，单独改一个会让题目整体变难或变容易。

### 3. 解码器怎样连接两者

解码器用加噪块作查询，用 $c$ 作键和值，并且掩码只允许第 $j$ 块看 $c_j$。它要回答：“已知过去的趋势，又看到一个模糊的现在，原来的块是什么？”损失是还原误差：

```math
L=\sum_j\mathbb E_{\epsilon,s}\big\|x_j-g(\hat x_j,c_j)\big\|^2
```

加噪块与干净块共用同一个嵌入层。预训练结束后，解码器丢弃，只保留编码器。

### 4. 为什么混合难度比单一难度好

均方误差下的最优还原是条件期望 $\mathbb E[x_j\mid \hat x_j,x_{<j}]$。过去有多重要，取决于 $\hat x_j$ 本身剩下多少信息：

- $\bar\alpha_s\to1$： $\hat x_j$ 已经给出答案，过去没有用处，编码器得不到有效梯度。
- $\bar\alpha_s\to0$：只剩 $\mathbb E[x_j\mid x_{<j}]$，模型只学到平均走势。
- 中间：两者都要用，编码器既要提供趋势，也要提供足以分辨细节的线索。

[▶ 动图：噪声越大，过去越重要](../../demos/ssl-dart-curve.html)

1. 噪声步 5 时，有没有过去误差都是 0.004；噪声步 100 时，没有过去是 0.501，有 3 块过去是 0.013。
2. 把抽样区间设成 0 到 10，利用过去平均只多消除 0.002 的误差，编码器几乎没有学习动力。
3. 设成 0 到 100，差距变成 0.205。区间必须覆盖足够大的噪声。

**把“过去有多重要”算出来**。设只看过去时，对当前块的猜测是均值 $m$、方差 $v$（数据总方差为 1，所以过去解释了 $1-v$）。再看到 $\hat x=\sqrt{\bar\alpha}\,x+\sqrt{1-\bar\alpha}\,\epsilon$，两条高斯信息合并后的最优还原是

```math
\mathbb E[x\mid\hat x,\text{过去}]=\frac{v\sqrt{\bar\alpha}\;\hat x+(1-\bar\alpha)\,m}{v\bar\alpha+1-\bar\alpha}
```

$m$ 前面的系数就是“过去”的权重。它也是损失传给编码器的梯度大小，因为编码器只能通过 $m$ 影响输出。取 $v=0.2$：

| $\bar\alpha$ | 过去的权重 | 编码器得到的信号 |
| --- | --- | --- |
| 0.99 | 0.05 | 几乎没有 |
| 0.9 | 0.36 | 较弱 |
| 0.5 | 0.83 | 强 |
| 0 | 1 | 全部，等同于自回归 |

噪声太小的样本不只是“没用”，它们还占掉了批次里的名额。另外，这里预测的是原始块而不是噪声。两种写法只差一个系数：

```math
\lVert x-\hat x_0\rVert^2=\frac{1-\bar\alpha}{\bar\alpha}\,\lVert\epsilon-\hat\epsilon\rVert^2
```

预测原始块等于给高噪声的步更大的权重，正好是编码器最能学到东西的地方。做图像生成时常预测噪声，那里要的是细节，目的不同。

## 手算例子：噪声步数决定任务类型

| $\bar\alpha_s$ | $\hat x_j$ | 模型实际在做什么 |
| --- | --- | --- |
| 1.0 | 等于原值 | 照抄，学不到东西 |
| 0.5 | $0.71x+0.71\epsilon$ | 用上下文去噪 |
| 0.0 | 纯噪声 | 完全靠过去预测，等于自回归 |

所以扩散目标是一组难度连续的任务，自回归预测只是其中最难的一端。直接回归会得到所有可能未来的平均，曲线过于平滑；轻度加噪的任务迫使模型关注局部形状。

## 从零实现

```python
import math, torch, torch.nn as nn, torch.nn.functional as F

abar = torch.cos(torch.linspace(0, 1, 101)*math.pi/2)**2                 # 余弦噪声日程
print("噪声步 0/50/100 的信号比例", [round(abar[i].item(), 2) for i in (0, 50, 100)])

class TimeDART(nn.Module):
    def __init__(self, P=8, d=64):
        super().__init__(); self.P = P; self.emb, self.sos = nn.Linear(P, d), nn.Parameter(torch.randn(1, 1, d)*.02)
        self.pos, self.st = nn.Parameter(torch.randn(1, 64, d)*.02), nn.Embedding(101, d)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2*d, 0., batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
        self.q, self.k, self.ff = nn.Linear(d, d), nn.Linear(d, d), nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2*d), nn.GELU(), nn.Linear(2*d, P))
    def context(self, p):                                                # c_j 只依赖第 j 块之前
        z = self.emb(p); z = torch.cat([self.sos.expand(len(p), -1, -1), z[:, :-1]], 1) + self.pos[:, :p.shape[1]]
        return self.enc(z, mask=nn.Transformer.generate_square_subsequent_mask(p.shape[1]))
    def loss(self, x, step=None):
        x = (x - x.mean(1, keepdim=True))/(x.std(1, keepdim=True) + 1e-5); p = x.unfold(1, self.P, self.P); c = self.context(p)
        s = torch.randint(1, 101, p.shape[:2]) if step is None else torch.full(p.shape[:2], step)      # 每块独立的噪声步数
        a = abar[s][..., None]; noisy = a.sqrt()*p + (1-a).sqrt()*torch.randn_like(p)
        h = self.q(self.emb(noisy) + self.st(s)) + self.k(c)             # 掩码只允许看 c_j，单个键的交叉注意力退化为相加
        return F.mse_loss(self.ff(h), p)

def data(b): t = torch.arange(96); return (6.283*t/(10 + 14*torch.rand(b, 1)) + 6.283*torch.rand(b, 1)).sin() + .1*torch.randn(b, 96)
torch.manual_seed(0); m = TimeDART(); opt = torch.optim.Adam(m.parameters(), 1e-3)
for _ in range(1200): l = m.loss(data(64)); opt.zero_grad(); l.backward(); opt.step()
with torch.no_grad():
    for s in (10, 50, 90, 100): print(f"噪声步 {s:3d} 还原误差 {m.loss(data(1000), s):.3f}")
    p = data(2).unfold(1, 8, 8); q = p.clone(); q[:, 5:] += 9; print("上下文无泄漏", torch.allclose(m.context(p)[:, :6], m.context(q)[:, :6], atol=1e-5))
```

噪声越大误差越高，因为能用的线索只剩过去。最后一行检查了因果性：修改第 5 块之后的内容，不影响前 6 个上下文。

## 关键参数实验

合成序列由正弦与尖锐方波混合，周期与形状每条不同。预训练 600 步后冻结编码器，用 200 条序列拟合一个线性头，预测下一块。

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
T = 100; COS = torch.cos(torch.linspace(0, 1, T + 1)*math.pi/2)**2; LIN = torch.cat([torch.ones(1), torch.cumprod(1 - torch.linspace(1e-3, .2, T), 0)])
def data(b, L=104):                                          # 周期加尖锐波形，周期与形状每条序列不同
    t = torch.arange(L); p = 10 + 14*torch.rand(b, 1); ph = (t/p + torch.rand(b, 1)) % 1; a = torch.rand(b, 1); return a*(6.283*ph).sin() + (1 - a)*(2*(ph < .3).float() - .6)*1.3 + .15*torch.randn(b, L)
class Dart(nn.Module):
    def __init__(s, P=8, d=64):
        super().__init__(); s.P = P; s.emb, s.sos = nn.Linear(P, d), nn.Parameter(torch.randn(1, 1, d)*.02); s.pos, s.st = nn.Parameter(torch.randn(1, 64, d)*.02), nn.Embedding(T + 1, d)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2*d, 0., batch_first=True, norm_first=True), 2, enable_nested_tensor=False); s.q, s.k, s.ff = nn.Linear(d, d), nn.Linear(d, d), nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2*d), nn.GELU(), nn.Linear(2*d, P))
    def ctx(s, p, causal=True):                              # 第 j 个输出只依赖第 j 块之前；causal=False 时看得到整条序列
        z = torch.cat([s.sos.expand(len(p), -1, -1), s.emb(p)], 1) + s.pos[:, :p.shape[1] + 1]; L = z.shape[1]; return s.enc(z, mask=torch.triu(torch.ones(L, L, dtype=torch.bool), 1) if causal else None)
    def loss(s, x, lo=1, hi=T, same=False, sched=COS, causal=True):
        p = x.unfold(1, s.P, s.P); c = s.ctx(p, causal)[:, :-1] if causal else s.ctx(p, False)[:, 1:]; B, n = p.shape[:2]; k = torch.randint(lo, hi + 1, (B, 1 if same else n)).expand(B, n); a = sched[k][..., None]; noisy = a.sqrt()*p + (1 - a).sqrt()*torch.randn_like(p); return F.mse_loss(s.ff(s.q(s.emb(noisy) + s.st(k)) + s.k(c)), p)
def evaluate(m, seed, n=200):                                # 冻结编码器，用 200 条序列拟合线性头，预测下一块
    torch.manual_seed(500 + seed); x, xt = data(n), data(3000); f = lambda v: m.ctx(v[:, :96].unfold(1, m.P, m.P))[:, -1]
    with torch.no_grad(): h, ht = f(x), f(xt)
    mu, sd = h.mean(0), h.std(0) + 1e-6; h, ht = torch.cat([(h - mu)/sd, torch.ones(n, 1)], 1), torch.cat([(ht - mu)/sd, torch.ones(3000, 1)], 1); w = torch.linalg.solve(h.T @ h + 5*torch.eye(h.shape[1]), h.T @ x[:, 96:]); return F.mse_loss(ht @ w, xt[:, 96:]).item()
def run(seed, steps=600, **o):
    torch.manual_seed(seed); m = Dart(); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(steps): l = m.loss(data(64, 96), **o); opt.zero_grad(); l.backward(); opt.step()
    return evaluate(m, seed)
for name, o in {"噪声 1 到 100": {}, "只有最大噪声": dict(lo=T), "噪声 1 到 20": dict(hi=20), "编码器看整条": dict(causal=False), "不预训练": dict(steps=0)}.items(): print(name, round(run(0, **o), 3))
```

3 个随机种子平均的预测误差，越低越好：

| 设置 | 误差 |
| --- | --- |
| **默认：噪声 1 到 100，各块独立** | 0.208 |
| 不预训练 | 0.439 |
| 只有最大噪声，等于纯自回归 | 0.203 |
| 噪声 50 到 100 | **0.200** |
| 噪声 1 到 20 | 0.320 |
| 全序列同一噪声 | 0.211 |
| 线性日程 | **0.200** |
| 编码器看整条，没有自回归 | 0.453 |

怎么读：

- **因果约束最重要**。编码器能看到整条序列时，误差 0.453，比不预训练还差。答案就在输入里，编码器没有必要去理解过去。
- **噪声太小最伤**。只抽 1 到 20 步，误差从 0.208 升到 0.320，与上面权重表的推断一致。
- **扩散本身在这里没有带来好处**。纯自回归的 0.203 与默认设置持平。下游只考均方误差，而纯自回归恰好直接优化它；序列又很规律，没有多少细节要学。
- 独立加噪与整条同噪声只差 0.003，不足以下结论。

## 论文的消融

预测任务的均方误差，各预测长度平均：

| 设置 | ETTh2 | ETTm2 | Electricity | PEMS04 |
| --- | --- | --- | --- | --- |
| 完整 | **0.346** | **0.257** | **0.163** | **0.133** |
| 去掉自回归 | 0.365 | 0.281 | 0.193 | 0.144 |
| 去掉扩散 | 0.352 | 0.265 | 0.164 | 0.145 |
| 两个都去掉 | 0.364 | 0.285 | 0.190 | 0.149 |
| 随机初始化后直接训练 | 0.358 | 0.269 | 0.177 | 0.145 |

- 四个数据集里有三个，自回归的贡献大于扩散，与小实验的排序相同。Electricity 上扩散只贡献 0.001。
- 去掉自回归后，前三个数据集的结果**比随机初始化还差**。错误的预训练目标会带来负迁移。
- 总步数取 750、1000、1250 没有区别。余弦日程优于线性日程：ETTm2 为 0.257 对 0.266，PEMS04 为 0.133 对 0.143。小实验里线性日程没有变差：它多出来的高噪声步等同于自回归，而自回归在那个任务上本来就最好。
- 解码器一层最好。解码器越强，编码器越可以偷懒。
- 相对随机初始化，误差平均下降约 6.8%；相对最好的对手约 3%。24 个指标中有 83.3% 取得最好，不是全部：ETTh1 上 SimMTM 的 0.409 略好于它的 0.411。

## 与相邻方法的对比

| | 掩码重建 | 自回归 | TimeDART |
| --- | --- | --- | --- |
| 用到未来信息 | 是 | 否 | 否 |
| 局部细节 | 较好 | 容易过平滑 | 好 |
| 推理是否要多步扩散 | 否 | 否 | 否，解码器已丢弃 |

用于分类时同样只取编码器输出。周粒度序列很短，切块后可能只有几块，此时扩散目标的好处有限，应先与简单的自回归预训练对比。

## 注意

扩散只用于预训练，下游推理不需要多步采样，所以推理不变慢。

## 在谱系中的位置

与 [TimeMAE](timemae.md) 都把“难题”放在编码器之外；预测目标仍是原始数值，与 [LeJEPA 与 SIGReg](lejepa.md) 的潜空间路线不同。

## 自测

1. 噪声强度为零时，这个任务学得到东西吗？
2. 为什么加噪块和干净块要共用同一个嵌入层？
3. 如果解码器允许第 $j$ 块看到 $c_{j+1}$，会出什么问题？

<details>
<summary>参考答案</summary>

1. 学不到。解码器的输入已经是干净答案，直接复制即可，不需要用到编码器的上下文。
2. 两者处在同一数值空间，共用嵌入让解码器的查询与编码器的键值可比，也迫使嵌入层学到对噪声不敏感的特征。
3. $c_{j+1}$ 由包括第 $j$ 块在内的干净内容算出，答案直接泄漏。损失会很低，编码器却不必理解过去。

</details>

## 参考资料

- 论文（ICML 2025）：[arXiv:2410.05711](https://arxiv.org/abs/2410.05711)
- 作者代码：[Melmaphother/TimeDART](https://github.com/Melmaphother/TimeDART)
- 扩散模型基础 DDPM：[arXiv:2006.11239](https://arxiv.org/abs/2006.11239)

---

上一篇：[TimeMAE](timemae.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[T-JEPA](t-jepa.md)
