# RankMixer：不用注意力的特征混合

> **一句话**：用一次无参数的“换座位”代替注意力，再给每个 Token 配自己的 FFN。

- 家族：用户行为
- 时间：2025-07
- 原文：[arXiv:2507.15551](https://arxiv.org/html/2507.15551)

## 要解决什么问题

排序模型的特征差异极大，例如用户年龄和视频标签。在它们之间算点积相似度意义不大，而且显卡利用率低。

## 图解

```mermaid
flowchart TB
    F["数百个特征"] --> G["按语义分组<br/>拼接后切成 T 个 Token"]
    G --> S["每个 Token 切成 H 份"]
    S --> M["第 h 份全部拼在一起<br/>得到新的 Token"]
    M --> N1["残差 + 归一化"]
    N1 --> P1["Token 1 专属 FFN"]
    N1 --> P2["Token 2 专属 FFN"]
    N1 --> PT["Token T 专属 FFN"]
    P1 & P2 & PT --> O["池化 → 多任务输出"]
```

## 重排加专属网络

### 1. 从特征到 Token

几百个特征按语义分组（用户画像、视频内容、行为序列汇总、交叉统计……），组内嵌入拼接成长向量，再切成 $T$ 段，各自投影到宽度 $D$。1 亿参数版本用 $T=16,D=768$，10 亿版本用 $T=32,D=1536$，都只有 2 层。

为什么不一个特征一个 Token：几百个 Token 会让每个 Token 分到的计算太少；反过来全部揉成一个 Token，又退化成普通 MLP。

### 2. 多头 Token 混合

每个 Token 切成 $H$ 份。把所有 Token 的第 $h$ 份拼起来，成为新的第 $h$ 个 Token：

```math
s^h=\mathrm{Concat}\big(x_1^h,x_2^h,\dots,x_T^h\big)
```

取 $H=T$ 时，输出仍是 $T$ 个宽为 $D$ 的 Token，可以直接做残差。整个操作只是一次 `transpose`，没有参数，也没有浮点乘法。

[▶ 动图：多头 Token 混合](../../demos/ub-tokenmix.html)

1. 播放到第 2 步，小块按转置移动。编号“2.3”是原 Token 2 的第 3 段，它移到了新 Token 3 的第 2 段。
2. 取消“启用混合”，每个 Token 只含自己的内容。
3. $T=4,D=768$ 时，自注意力每层约需 1890 万次浮点运算，重排是 0。代价是混合方式固定，不能随样本变化。

### 3. 为什么不用自注意力

- 注意力用内积衡量相似度，前提是各 Token 在同一语义空间。用户年龄与视频标签的内积没有自然含义。
- $T\times T$ 的分数矩阵带来额外的显存读写，显卡算力用不满。
- 论文实测注意力在这里既慢，效果也不更好。

### 4. 专属 FFN 与稀疏专家

每个 Token 有自己的两层 FFN。这与 MMoE 不同：MMoE 的各专家看到同样的输入，这里每个 FFN 的输入和参数都不同。

扩到 10 亿参数后，把 FFN 换成稀疏混合专家。两个技巧防止专家训练不足：用 ReLU 门控让不同 Token 激活不同数量的专家；训练时用两个路由器，推理时只用稀疏的那个。

[▶ 动图：混合与专属网络的作用](../../demos/ub-rankmixer-fit.html)

用随机隐藏单元代替训练好的 FFN，直接求最优输出层：

1. “跨组乘积”：256 个隐藏单元时，混合加专属的误差是 0.57，不混合是 1.31，后者比什么都不学还差。两个因子不在同一个 Token 里，不可能算出乘积。
2. “组内乘积”：不混合反而更好（0.11 对 0.51），因为混合把同组信息拆散了。真实模型保留残差连接，两条路都在，这里为了看清楚去掉了残差。
3. “各组规则不同”：专属 FFN 的误差是 0.28，共享是 0.65。

**为什么会有专家学不到东西**。常见做法是用 Softmax 算出权重，再固定取前 $K$ 个专家。门控分数 $g_j$ 只有被选中时才有梯度，而被选中的专家通常会让损失下降，于是分数继续升高。开头微小的随机差异就这样被放大。RankMixer 换了两处：

```math
G_{ij}=\mathrm{ReLU}(h(s_i)_j),\qquad L=L_{task}+\lambda\sum_{i,j}G_{ij}
```

- **ReLU 门控**：激活几个由内容决定。信息多的 Token 可以多用几个，惩罚项 $\lambda$ 控制总量。
- **训练稠密、推理稀疏**（DTSI）：训练用一套稠密路由，所有专家都收到梯度；另一套稀疏路由同时训练，只加惩罚项，推理时使用。

[▶ 动图：稀疏专家的路由](../../demos/ub-moe.html)

1. 固定取前 2 个，60 步后有 1 个专家的累计训练量不到平均的四分之一。 $K=1$ 时有 2 个。
2. 换成 ReLU 门控，信息少的 Token 不激活专家，信息多的激活 2 个。但训练仍只经过激活的专家，还是有 1 个学不到。
3. 换成“训练稠密、推理稀疏”，训练不足的专家降到 0 个。两个技巧各管一件事，缺一不可。

论文报告，用这两招把专家稀疏到八分之一，精度几乎没有损失，吞吐量提高约 50%。

**数一数参数和计算**。 $k$ 是 FFN 的放大倍数， $L$ 层， $T$ 个 Token，宽度 $D$：

```math
\#\text{参数}\approx2kLTD^2,\qquad \text{FLOPs}\approx4kLTD^2
```

两者都随 $T$、 $L$ 线性增长，随 $D$ 平方增长，而且比值固定为 2。标准 Transformer 的 FFN 跨 Token 共用，参数是 $O(LD^2)$，计算却是 $O(LTD^2)$。换句话说，RankMixer 在**同样的计算量下多装了 $T$ 倍参数**，这是它能把模型做大而延迟不变的结构原因。

## 手算例子

$T=H=2$， $D=4$：

- 原 Token： $x_1=[a_1,a_2\,|\,a_3,a_4]$， $x_2=[b_1,b_2\,|\,b_3,b_4]$。
- 混合后： $s_1=[a_1,a_2,b_1,b_2]$， $s_2=[a_3,a_4,b_3,b_4]$。

每个新 Token 都同时含有两个原 Token 的内容，接下来的 FFN 就能计算 $a$ 与 $b$ 的交互。再混合一次，信息传遍全部维度。

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

def mix(x):                                             # B,T,D，要求 T 整除 D，H = T
    B, T, D = x.shape
    return x.view(B, T, T, D//T).transpose(1, 2).reshape(B, T, D)
print(mix(torch.tensor([[[1, 2, 3, 4], [11, 12, 13, 14]]]))[0].tolist())

class PerTokenFFN(nn.Module):
    def __init__(self, T, D, r=2):
        super().__init__(); w = lambda a, b: nn.Parameter(torch.randn(T, a, b)/a**.5)
        self.a, self.b, self.ba, self.bb = w(D, r*D), w(r*D, D), nn.Parameter(torch.zeros(T, r*D)), nn.Parameter(torch.zeros(T, D))
    def forward(self, x):                               # 每个 Token 用自己的矩阵，一次 einsum 并行算完
        return torch.einsum("btd,tde->bte", F.gelu(torch.einsum("btd,tde->bte", x, self.a) + self.ba), self.b) + self.bb

class RankMixer(nn.Module):
    def __init__(self, n, T=4, D=32, layers=2, use_mix=True):
        super().__init__(); self.T, self.g, self.um = T, n//T, use_mix
        self.inp = nn.Parameter(torch.randn(T, n//T, D)/(n//T)**.5)
        self.f = nn.ModuleList(PerTokenFFN(T, D) for _ in range(layers)); self.n = nn.ModuleList(nn.LayerNorm(D) for _ in range(2*layers))
        self.out = nn.Linear(D, 1)
    def forward(self, x):
        z = torch.einsum("btg,tgd->btd", x.view(len(x), self.T, self.g), self.inp)
        for i, f in enumerate(self.f):
            if self.um: z = self.n[2*i](z + mix(z))
            z = self.n[2*i+1](z + f(z))
        return self.out(z.mean(1))[:, 0]

def run(use_mix):
    torch.manual_seed(0); m = RankMixer(16, use_mix=use_mix); opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(400):
        x = torch.randn(512, 16); y = x[:, 0]*x[:, 13]     # 两个因子分别在第 1 组和第 4 组
        l = F.mse_loss(m(x), y); opt.zero_grad(); l.backward(); opt.step()
    return round(l.item(), 3)
print("有混合", run(True), " 无混合", run(False), "（目标方差约 1）")
```

没有混合步骤时，两个因子始终在各自的通道里，最后只是相加，永远学不到乘积。

## 关键参数实验

8 个字段，每个 10 种取值。标签由各字段的单独效应加 5 对字段的交叉组成，指标是 AUC。

```python
import torch, torch.nn as nn, torch.nn.functional as F
T, C = 8, 10                                                 # 8 个字段，每个字段 10 种取值；标签 = 单字段效应 + 若干对字段的交叉
torch.manual_seed(3); W1 = torch.randn(T, C)*.5; PAIR = [(0, 5), (1, 6), (2, 7), (3, 4), (0, 3)]; U = [(torch.randn(C, 3), torch.randn(C, 3)) for _ in PAIR]
def data(n):
    x = torch.randint(0, C, (n, T)); s = sum(W1[t][x[:, t]] for t in range(T)) + sum((a[x[:, i]]*b[x[:, j]]).sum(1) for (i, j), (a, b) in zip(PAIR, U))*.9; return x, (torch.rand(n) < torch.sigmoid(s - .5)).float()
class Block(nn.Module):
    def __init__(s, d, mix, ffn, skip, k=2):
        super().__init__(); s.mix, s.skip, s.ffn = mix, skip, ffn; s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d); n = T if ffn == "own" else 1
        s.a, s.b = nn.Parameter(torch.randn(n, d, k*d)/d**.5), nn.Parameter(torch.randn(n, k*d, d)/(k*d)**.5*.5)
        if mix == "attn": s.q = nn.Linear(d, 3*d)
        if mix == "concat": s.m = nn.Linear(T*d, T*d)
    def forward(s, x):
        B, _, d = x.shape
        if s.mix == "shuffle": y = x.view(B, T, T, d//T).transpose(1, 2).reshape(B, T, d)        # 头数等于 Token 数，形状不变
        elif s.mix == "attn": q, k, v = s.q(x).view(B, T, 3, 4, d//4).permute(2, 0, 3, 1, 4); y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, d)
        elif s.mix == "concat": y = s.m(x.flatten(1)).view(B, T, d)
        else: y = 0*x
        x = s.n1(y + x if s.skip else (y if s.mix != "none" else x)); a, b = (s.a.expand(T, -1, -1), s.b.expand(T, -1, -1)) if s.ffn == "shared" else (s.a, s.b)
        y = torch.einsum("bth,thd->btd", F.gelu(torch.einsum("btd,tdh->bth", x, a)), b); return s.n2(y + x if s.skip else y)
class Net(nn.Module):
    def __init__(s, mix="shuffle", ffn="own", skip=True, d=32, L=2): super().__init__(); s.e = nn.Parameter(torch.randn(T, C, d)*.3); s.b = nn.ModuleList(Block(d, mix, ffn, skip) for _ in range(L)); s.o = nn.Linear(d, 1)
    def forward(s, x):
        h = s.e[torch.arange(T), x]
        for b in s.b: h = b(h)
        return s.o(h.mean(1))[:, 0]
def auc(p, y): r = p.argsort().argsort().float() + 1; n1 = y.sum(); return ((r[y > 0].sum() - n1*(n1 + 1)/2)/(n1*(len(y) - n1))).item()
def run(seed, steps=1200, **o):
    torch.manual_seed(seed); m = Net(**o); opt = torch.optim.AdamW(m.parameters(), 2e-3)
    for _ in range(steps): x, y = data(512); l = F.binary_cross_entropy_with_logits(m(x), y); opt.zero_grad(); l.backward(); opt.step()
    torch.manual_seed(77); x, y = data(20000)
    with torch.no_grad(): return auc(m(x), y), sum(p.numel() for p in m.parameters())
for name, o in {"完整": {}, "去掉混合": dict(mix="none"), "FFN 共用": dict(ffn="shared")}.items(): print(name, *run(0, steps=600, **o))   # AUC，参数量
```

训练 1200 步，3 个随机种子平均：

| 设置 | AUC | 参数量 |
| --- | --- | --- |
| **完整 RankMixer，2 层宽 32** | 0.9246 | 6.8 万 |
| 去掉 Token 混合 | 0.7392 | 6.8 万 |
| 去掉残差 | 0.9218 | 6.8 万 |
| FFN 各 Token 共用 | 0.9223 | 1.1 万 |
| 混合换成自注意力 | 0.9242 | 7.5 万 |
| 混合换成整体拼接过线性层 | 0.9235 | 20 万 |
| 加到 4 层 | 0.9236 | 13.4 万 |
| 宽度加到 64 | 0.9250 | 26.8 万 |

怎么读：

- **混合必须有，用什么混合并不重要**。去掉它 AUC 掉 0.185，而无参数的转置、自注意力、线性层三者差别不到 0.001。既然一样，就选最便宜的。
- **共用 FFN 只低 0.002**，参数却只有六分之一。这个任务的 8 个字段性质相同，专属参数没有用武之地。字段差别大时才值得，见论文消融。
- 加深没有好处，加宽略有好处，与论文优先加宽的选择方向一致，但差别接近随机波动。

## 实验结论

离线（相对 DLRM-MLP 的“看完”任务 AUC 提升）：

| 模型 | 提升 |
| --- | --- |
| DHEN | +0.18% |
| Wukong | +0.29% |
| HiFormer | +0.48% |
| RankMixer 1 亿 | +0.64% |
| RankMixer 10 亿 | **+0.95%** |

- 显卡算力利用率从 4.5% 提高到 45%。参数增大很多而延迟基本不变，靠的是这一点。
- 抖音线上活跃天数约 +0.29%，使用时长 +1.08%。
- 扩展深度、宽度、Token 数的效果几乎相同，总参数量才是关键；其中加宽最利于提高算力利用率。

### 论文的消融

| 改动 | AUC 变化 |
| --- | --- |
| 去掉残差 | −0.07% |
| 去掉 Token 混合 | −0.50% |
| 去掉 LayerNorm | −0.05% |
| 专属 FFN 改为共用 | −0.31% |

把混合换成别的办法：

| 混合方式 | AUC 变化 | 参数 | FLOPs |
| --- | --- | --- | --- |
| 所有 Token 拼接过 MLP | −0.18% | – | – |
| 每个 Token 都看到全部输入 | −0.25% | – | – |
| 自注意力 | −0.03% | +16% | +71.8% |

- 自注意力**几乎一样好**，只是贵得多。论文反对注意力的理由主要是效率，“内积没有意义”这一条在精度上并不明显。
- 专属 FFN 在真实数据上贡献 0.31%，明显高于上面的小实验，因为真实特征组之间差别很大。

**谁受益最多**。低活跃用户的活跃天数 +1.74%、使用时长 +3.64%，远高于总体的 +0.29% 和 +1.08%。大模型对数据少的用户帮助更大，它能借用其他用户的规律。

## 迁移到用户面板

面板的几十个语义组天然就是 Token。专属 FFN 避免“活跃次数”和“间隔天数”两类列互相干扰，是最值得先试的部分。参数随组数线性增长，数据不够时，可以用一个共享 FFN 加每组一个低秩增量来折中。

## 注意

论文报告显卡算力利用率从 4.5% 提升到 45%。Token 划分依赖对特征语义的理解。

## 在谱系中的位置

[OneTrans](onetrans.md) 把序列建模也并进来；[FAT](fat.md) 则保留注意力并做字段感知。

## 自测

1. 混合步骤没有参数，那么特征之间的“交互”是在哪一步真正学到的？
2. $H=T$ 才能直接做残差。若 $H\ne T$ 会怎样？
3. 把两个无关的特征组合并进同一个 Token，会有什么后果？

<details>
<summary>参考答案</summary>

1. 在专属 FFN 里。重排把不同 Token 的片段放进同一个向量，FFN 的非线性变换才让它们真正相互作用。
2. 输出会变成 $H$ 个宽为 $TD/H$ 的 Token，与输入形状不同，不能相加。要么加投影，要么放弃残差。
3. 它们共用一个 FFN，互相争夺容量，回到了所有特征混在一起的老问题。分组应当按语义，并让各组的信息量大致均衡。

</details>

## 参考资料

- 论文：[arXiv:2507.15551](https://arxiv.org/html/2507.15551)
- Token 混合思想的源头 MLP-Mixer：[arXiv:2105.01601](https://arxiv.org/abs/2105.01601)
- 特征交叉的扩展规律 Wukong：[arXiv:2403.02545](https://arxiv.org/abs/2403.02545)

---

上一篇：[TAPES](tapes.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[OneTrans](onetrans.md)
