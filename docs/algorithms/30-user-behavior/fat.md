# FAT：字段感知 Transformer

> **一句话**：让注意力知道“这是谁和谁在交互”，每对字段有自己的强度系数。

- 家族：用户行为
- 时间：2025-11
- 原文：[arXiv:2511.12081](https://arxiv.org/html/2511.12081)

## 要解决什么问题

标准 Transformer 对所有 Token 用同一套投影，等于默认“年龄看城市”和“城市看品牌”遵循同样规则。

## 图解

```mermaid
flowchart TB
    E["字段 Token<br/>嵌入 + 字段偏置"] --> QKV["字段专属 Q / K / V"]
    BASE["共享基矩阵 M 个"] --> HY["超网络<br/>按字段选 top-K 个基加权"]
    HY --> QKV
    HY --> FFN
    QKV --> S["相似度 × 字段对系数 w(i,j)"]
    S --> A["Softmax 加权"]
    A --> FFN["字段专属 FFN"]
    FFN --> Y["求和池化 → 点击率"]
```

## 在灵活与省钱之间

### 1. 从最灵活到最省参数

想让每对字段有自己的交互规则，有三种做法（ $F$ 个字段，宽度 $d$）：

| 做法 | 参数量 | 灵活度 |
| --- | --- | --- |
| 每对字段一个矩阵 | $F^2d^2$ | 最高，但存不下 |
| **每个字段一套投影 + 每对字段一个标量** | $Fd^2+F^2$ | 折中 |
| 所有字段共享（标准注意力） | $d^2$ | 最低 |

FAT 选第二种。投影矩阵决定“我提供什么信息”，标量 $w_{f_i,f_j}$ 决定“我和你的交互有多重要”，而且不对称：用户看物品与物品看用户可以不同。

### 2. 超网络进一步压缩

字段上千时， $Fd^2$ 仍然太大。于是保留 $M=64$ 个共享的基矩阵，每个字段只学一个 64 维向量，由小路由器算出对各个基的得分，取前 $K=3$ 个加权组合：

```math
W^{(f)}=\sum_{m\in\text{top-}K}\alpha_m^{(f)}B_m
```

存储降为 $O(Md^2+Fk)$。含义相近的字段会自动选到相似的基，数据少的字段由此借用数据多的字段的经验。训练结束后，每个字段的矩阵可以预先算好。

[▶ 动图：字段感知的参数账本](../../demos/ub-fat-params.html)

1. 300 个字段、 $d=64$：逐对矩阵 3.7 亿，分解 132 万，基合成 37 万。
2. 10 个字段时，基合成反而更贵（26 万对 4 万）。字段数少于基的个数就没有压缩的意义。
3. 3000 个字段时，每对一个标量的 $F^2$ 项成了主要部分，基合成是分解的 44%。

**为什么共享基还能提高精度**。每个字段单独估计 $p$ 个参数，误差约为 $p\sigma^2/n$。若 $G$ 个规则相近的字段共用一份，样本变成 $Gn$，方差降到 $1/G$，代价是抹掉个性带来的偏差。

[▶ 动图：共享基矩阵](../../demos/ub-fat-basis.html)

1. 每个字段 16 条数据：各学各的误差 0.70，全部共享 2.87，4 个基 0.27。
2. 数据加到 60 条，各学各的（0.16）与共享基（0.17）打平。数据再多，个性化更好。
3. 数据减到 4 条，共享基也失败（3.40），因为连该选哪个基都判断错了。

### 3. 其他细节

- 没有位置编码，改用字段偏置 $h_i=e_i+b_{f_i}$。
- FFN 同样是字段专属，由另一组基合成。
- 最后对所有 Token 求和，过 sigmoid。

## 手算例子

$F=500$， $d=64$：

- 每对字段一个矩阵： $500^2\times64^2\approx10.2$ 亿。
- 分解后： $500\times4096+250000\approx230$ 万。
- 再加超网络（ $M=64$，字段向量 64 维）： $64\times4096+500\times64+250000\approx54$ 万。

（只计一种投影，未含路由器。）

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

Fn, d, M = 500, 64, 64
print(f"逐对矩阵 {Fn**2*d*d:,}  分解 {Fn*d*d + Fn**2:,}  基组合 {M*d*d + Fn*64 + Fn**2:,}")

class BasisWeights(nn.Module):
    """由共享基矩阵合成每个字段的权重。"""
    def __init__(self, n_field, a, b, M=8, K=3, e=16):
        super().__init__(); self.K = K
        self.B, self.phi, self.g = nn.Parameter(torch.randn(M, a, b)/a**.5), nn.Parameter(torch.randn(n_field, e)), nn.Linear(e, M)
    def forward(self):
        top, idx = self.g(self.phi).topk(self.K, -1)
        return torch.einsum("fk,fkab->fab", top.softmax(-1), self.B[idx])

class FAT(nn.Module):
    def __init__(self, n_field, d=16, aware=True):
        super().__init__(); self.d, n = d, n_field if aware else 1; self.aware = aware
        self.emb, self.fb = nn.Parameter(torch.randn(n_field, d)*.3), nn.Parameter(torch.zeros(n_field, d))
        self.q, self.k, self.v = (BasisWeights(n, d, d) for _ in range(3))
        self.w, self.o = nn.Parameter(torch.ones(n_field, n_field)), nn.Linear(d, 1)
        self.f1, self.f2 = BasisWeights(n, d, 2*d), BasisWeights(n, 2*d, d)
    def forward(self, x):                               # x: B, F 个数值特征
        h = x[..., None]*self.emb + self.fb
        p = lambda W, z: torch.einsum("bfi,fio->bfo", z, W().expand(x.shape[1], -1, -1))
        s = p(self.q, h) @ p(self.k, h).transpose(1, 2)/self.d**.5
        if self.aware: s = s*self.w                     # 字段对标量，非对称
        z = h + s.softmax(-1) @ p(self.v, h); z = z + p(self.f2, F.silu(p(self.f1, z)))
        return self.o(z.sum(1))[:, 0]

def run(aware):
    torch.manual_seed(0); m = FAT(12, aware=aware); opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(600):
        x = torch.randn(512, 12); y = x[:, 0]*x[:, 1] - x[:, 2]*x[:, 3] + 0.5*x[:, 4]*x[:, 5]   # 不同字段对，规则不同
        l = F.mse_loss(m(x), y); opt.zero_grad(); l.backward(); opt.step()
    return round(l.item(), 3)
print("字段感知", run(True), "  全部共享", run(False), "（目标方差约 2.25）")
```

两种版本都能学会这个任务，全部共享的版本误差甚至略低（约 0.03 对 0.06）。原因是这里只有 12 个字段、数据无限，字段嵌入已经足以区分字段。字段专属参数的价值体现在字段很多、规则差异大的真实数据上，这段代码只演示**怎样用很少的参数合成它们**，不能证明效果。

## 实验结论

- 论文摘要报告，离线 AUC 最多比此前方法高 4.38%，线上点击率 +2.33%，每千次展示收入 +0.66%。
- 作者用 Rademacher 复杂度给出了扩展规律的理论解释：泛化误差取决于字段交互结构，而不只是参数总量。

## RankMixer 与 FAT 怎么选

| | [RankMixer](rankmixer.md) | FAT |
| --- | --- | --- |
| 保留注意力 | 否 | 是 |
| Token | 语义组，几十个 | 字段，可以很多 |
| 可解释性 | 弱 | $w_{ij}$ 可直接看出哪些字段对重要 |
| 算力利用率 | 高 | 中等 |

特征可以可靠分组时用前者，字段多且分组不明确时用后者。两篇论文结论看似相反，共识其实是同一条：**异质特征不该共用一套参数。**

## 注意

训练完成后可以预先算好每个字段的矩阵，推理时没有超网络开销。

## 在谱系中的位置

与 [RankMixer](rankmixer.md) 解决同一问题，路线相反：一个改进注意力，一个去掉注意力。

## 自测

1. 直接给每对字段一个完整矩阵，参数量会是什么量级？
2. $w_{f_i,f_j}$ 可以直接解释成“字段对的重要性”吗？
3. 选前 3 个基的操作不可导，路由器怎样训练？

<details>
<summary>参考答案</summary>

1. 字段数的平方乘以维度的平方，即 F²d²。1000 个字段、维度 64 时约 40 亿个参数。
2. 只能粗略参考。它乘在分数上，实际影响还取决于向量内积的大小，Softmax 又会做相对比较。严谨的做法是遮掉该字段对，看指标变化。
3. 被选中的基的得分经过 Softmax，这部分可导，梯度能传回字段向量。没被选中的基得不到梯度，训练初期需要加噪声或均衡约束，防止少数基垄断。

</details>

## 参考资料

- 论文：[arXiv:2511.12081](https://arxiv.org/html/2511.12081)
- 字段感知思想的源头 FFM：[论文 PDF](https://www.csie.ntu.edu.tw/~cjlin/papers/ffm.pdf)
- FwFM，每对字段一个标量的早期形式：[arXiv:1806.03514](https://arxiv.org/abs/1806.03514)

---

上一篇：[OneTrans](onetrans.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[LAIN](lain.md)
