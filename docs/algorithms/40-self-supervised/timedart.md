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
