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

**从逐对矩阵到标量，丢掉了什么**。两个字段之间最一般的双线性交互是 $x_i^\top W_{ij}x_j$。FAT 相当于规定

```math
W_{ij}=w_{ij}\,Q_iK_j^\top
```

同一个字段 $i$ 面对所有对象都用同一个 $Q_i$，只有强度 $w_{ij}$ 能变。因此它能表达“年龄对城市重要、对颜色不重要”，不能表达“年龄看城市时关注一个方向，看颜色时关注另一个方向”，除非用多个头分担。这条分解与因子分解机家族一脉相承：FFM 给每对字段一套向量，FwFM 退到每对一个标量，FAT 把后者搬进了注意力。

[▶ 动图：每对字段一个标量](../../demos/ub-fat-pair.html)

1. 默认 400 个样本：候选物品→最近点击学到 0.94（真实 0.97），反方向只有 −0.03（真实为 0）。不对称的关系能学出来。
2. 样本减到 50，无关字段对里出现了 0.19 的假信号。 $F^2$ 个标量虽然便宜，也需要数据来压住噪声。
3. 噪声调到 2，最大的假信号 0.20 已经和较弱的真实交互一样大。这时看 $w$ 的大小来解释模型并不可靠。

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

## 关键参数实验

24 个字段分成 4 组，同组规则相近但各有个性，只有 30 对字段真的有交互。任务是回归，指标是解释的方差比例，1 为完美，负数表示不如预测平均值。

```python
import torch, torch.nn as nn, torch.nn.functional as F
def make(n, Fd=24, d=8, G=4, seed=0):                       # 24 个字段分 4 组，同组字段的规则相近；只有 30 对字段真的有交互
    g = torch.Generator().manual_seed(seed); A = torch.randn(G, d, d, generator=g)/d**.5; own = .25*torch.randn(Fd, d, d, generator=g)/d**.5; R = A[torch.arange(Fd) % G] + own
    P = torch.zeros(Fd, Fd); P.view(-1)[torch.randperm(Fd*Fd, generator=g)[:30]] = torch.randn(30, generator=g).sign()
    X = torch.randn(n, Fd, d, generator=g); H = torch.einsum("bfi,fij->bfj", X, R); y = torch.einsum("bid,bjd,ij->b", H, H, P); return X, y/y.std()
class Fat(nn.Module):
    def __init__(s, how, pair=True, M=6, K=3, Fd=24, d=8):
        super().__init__(); s.how, s.pair, s.K = how, pair, K; n = {"shared": 1, "field": Fd, "basis": M}[how]; s.Q, s.V = (nn.Parameter(torch.randn(n, d, d)/d**.5) for _ in range(2))
        s.r = nn.Parameter(torch.randn(Fd, M)*.5) if how == "basis" else None; s.w = nn.Parameter(torch.randn(Fd, Fd)*.05 if pair else torch.ones(1, 1)*.02)
    def mats(s, B):
        if s.how != "basis": return B.expand(24, -1, -1) if s.how == "shared" else B
        v, i = s.r.abs().topk(s.K, 1); a = torch.zeros_like(s.r).scatter(1, i, s.r.gather(1, i)); return torch.einsum("fm,mij->fij", a, B)
    def forward(s, X): q, k = torch.einsum("bfi,fij->bfj", X, s.mats(s.Q)), torch.einsum("bfi,fij->bfj", X, s.mats(s.V)); return ((torch.einsum("bid,bjd->bij", q, k))*s.w).sum((1, 2))
def run(n, seed, steps=600, **o):
    X, y = make(n + 2000, seed=seed); torch.manual_seed(seed); m = Fat(**o); opt = torch.optim.AdamW(m.parameters(), 1e-2, weight_decay=1e-3); best = (9, 9)
    for s in range(steps):
        i = torch.randint(0, n, (256,)); l = F.mse_loss(m(X[i]), y[i]); opt.zero_grad(); l.backward(); opt.step()
        if s % 25 == 24:
            with torch.no_grad(): e = (m(X[n:]) - y[n:])**2; best = min(best, (e[:500].mean().item(), e[500:].mean().item()))
    return 1 - best[1], sum(p.numel() for p in m.parameters())
for name, o in {"全部共享": dict(how="shared"), "每字段一套": dict(how="field"), "基合成 M=6 K=3": dict(how="basis"), "每字段一套，无字段对标量": dict(how="field", pair=False)}.items(): print(name, [round(run(n, 0, **o)[0], 3) for n in (1000, 4000, 16000)], run(1000, 0, steps=1, **o)[1])
```

3 个随机种子平均：

| 设置 | 参数量 | 1000 条 | 4000 条 | 16000 条 |
| --- | --- | --- | --- | --- |
| 全部共享投影 | 704 | −0.383 | 0.193 | 0.295 |
| 每字段一套投影 | 3648 | −1.183 | **0.736** | **0.975** |
| 每字段一套，去掉字段对标量 | 3073 | −0.365 | −0.107 | 0.352 |
| 基合成 $M=4,K=1$ | 1184 | −0.453 | 0.348 | 0.585 |
| 基合成 $M=4,K=4$ | 1184 | −0.499 | 0.560 | 0.741 |
| 基合成 $M=6,K=3$ | 1488 | −0.664 | 0.410 | 0.670 |
| 基合成 $M=12,K=3$ | 2400 | −0.814 | 0.220 | 0.550 |
| 基合成 $M=12,K=1$ | 2400 | −0.591 | 0.532 | 0.776 |

怎么读：

- **字段对标量是关键**。去掉它，16000 条时从 0.975 掉到 0.352，与全部共享差不多。576 个标量换来的收益远大于它的参数量。
- **参数越多越怕数据少**。1000 条时谁都没学会，每字段一套的版本反而最差（−1.183）。
- **基多则 $K$ 宜小**。4 个基时 $K=4$ 好于 $K=1$，12 个基时反过来。论文也报告基的个数增加后，最优 $K$ 趋近 1：基够多，每个字段挑一个最合适的就行；基不够，才需要混合。
- 基合成在这里**没有**胜过每字段一套，即使数据少也没有。真实系统字段上百、样本极不均匀，情况不同，不能用这张表否定论文，也不要指望小任务上直接受益。

## 实验结论

- 论文摘要报告，离线 AUC 最多比此前方法高 4.38%（公开数据，见下文说明），线上点击率 +2.33%，每千次展示收入 +0.66%。
- 作者用 Rademacher 复杂度给出了扩展规律的理论解释：泛化误差取决于字段交互结构，而不只是参数总量。

### 论文的消融

每次去掉一个部件，数字是相对基线 DeepCTR 的 AUC 提升（百分点）：

| 版本 | 提升 |
| --- | --- |
| 完整 FAT-Large | **+0.47** |
| 去掉字段偏置 | +0.41 |
| 去掉字段对标量 | +0.35 |
| FFN 改为共享 | +0.35 |
| 投影改为共享 | +0.32 |
| 不用超网络，直接存每个字段的矩阵 | +0.46（参数约 5 倍） |
| 每对字段一个矩阵 | 超过 1500 亿参数，显存放不下 |

- 三处“字段专属”各贡献 0.12 到 0.15，没有哪一处可以单独代替其他。
- 超网络**不提高精度**，它的作用是把参数降到五分之一而不损失。

**规模规律**。论文拟合 $\Delta\mathrm{AUC}=1.16\times10^{-4}\,N^{0.405}$， $N$ 为参数量。参数翻倍，收益乘以 $2^{0.405}\approx1.32$；想让收益翻倍，参数要乘 $2^{1/0.405}\approx5.5$。

**不要误读 4.38%**。它来自 15 亿参数的 FAT-XL 在 MovieLens 上的结果。淘宝工业数据上，FAT-XL 为 +0.58，5.4 亿参数的 FAT-Large 为 +0.47，RankMixer 为 +0.23。

**线上代价**。基线延迟 45 毫秒、显存 20 GB、算力利用率 5%；FAT-Large 为 48 毫秒、100 GB、34%。若不预先算好每个字段的矩阵，延迟是 133 毫秒，会超时。缓存是上线的前提，不是锦上添花。

**学到的强度**可以读出业务含义：物品→最近点击 0.97，物品→用户画像 0.16；反过来，最近点击→物品 0.23。论文没有报告多次随机种子的波动。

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
