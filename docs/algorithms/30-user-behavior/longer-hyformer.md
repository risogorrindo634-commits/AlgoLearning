# LONGER 与 HyFormer：端到端读完几千条历史

> **一句话**：不再分两阶段检索，而是用“合并、少量查询、缓存”把长序列 Transformer 的成本压到能上线，再让序列与特征边读边混。

- 家族：用户行为
- 时间：LONGER 2025；HyFormer 2026
- 原文：[LONGER](https://arxiv.org/abs/2505.04421) · [HyFormer](https://arxiv.org/abs/2601.12681)

## 要解决什么问题

[SIM 与 TWIN](din-sim.md) 先粗筛再精算，粗筛漏掉的行为，后面再也补不回来。而且两个阶段分开优化，无法端到端训练。

直接用 Transformer 读完整段历史，又有两个障碍：

1. 注意力的计算量是 $O(L^2)$。
2. 线上一次请求要给几百个候选打分，每个候选都重算一遍历史。

LONGER 逐个解决这两件事。HyFormer 在此之上提出第三个问题：历史先被压缩、再与其他特征混合，是否太晚了？

## LONGER：三次省算

### 第一次：合并相邻行为

每 $K$ 条相邻行为合成一个 Token，长度从 $L$ 变为 $L/K$。合并不是求平均，而是先在组内跑一个小 Transformer（InnerTrans），再拼接投影，尽量保留组内细节。

单层的计算量之比为：

```math
\frac{\text{合并后}}{\text{合并前}}=\frac{6dK+L/K}{6d+L}
```

$L=2048,d=32,K=4$ 时等于 0.571，即节省 43%。为什么没有降到 1/16？因为合并后每个 Token 变宽了 $K$ 倍，前馈部分变贵（分子的 $6dK$），只有注意力部分省得多。

### 第二次：只让少量 Token 当查询

第一层用交叉注意力：查询 $O$ 是全局 Token 加上最近的 $k$ 个 Token，键和值是**全部**历史 $R$。

```math
O'=\mathrm{softmax}\!\left(\frac{(OW_Q)(RW_K)^\top}{\sqrt d}+\text{因果掩码}\right)RW_V
```

计算量从 $n^2$ 降到 $kn$。之后各层只在这 $k$ 个 Token 之间做自注意力，与历史长度无关。

查询怎么选？论文比较了几种，都用 100 个：

| 查询 | AUC |
| --- | --- |
| 最近 100 个 | **0.85290** |
| 最近 50 个 + 均匀 50 个 | 0.85255 |
| 均匀抽 100 个 | 0.85183 |
| 可学习的查询 | 0.84946 |

最近的行为既是信息，又是“当前在想什么”的提问。可学习的查询对每个人都一样，问不出针对性的问题。

[▶ 动图：LONGER 的三步省算](../../demos/long-merge.html)

1. 默认 2048 条历史。合并后注意力剩 1/16，加上 96 个查询后只剩 1.17%。
2. 把“每几条合并”调到 1，再调到 8，看哪一步省得最多。
3. 把历史长度拉到 4096。最后一帧的方块大小由查询数决定，不随历史变长而变贵。

### 第三次：缓存用户部分

因果掩码规定历史看不到候选。所以历史的键和值对所有候选都相同，只需算一次；每个候选只用自己的一个 Token 去读缓存。

[▶ 动图：候选共用一份缓存](../../demos/long-cache.html)

1. 默认 300 个候选，缓存后注意力计算量变为 1/73。
2. 把候选数调到 10，节省的比例随之变小。候选越多，缓存越划算。
3. 论文实测，接入长序列造成的吞吐下降从 40% 缩小到 6.8%。

代价是历史的编码不知道候选是谁，这与 [DIN](din-sim.md) 的思路相反。LONGER 让候选在每一层都去读缓存，来弥补这一点。

### 全局 Token

候选、用户编号、`[CLS]` 等作为全局 Token 放进查询。论文认为它们像锚点，能缓解深层注意力总是集中在开头几个 Token 上的现象。

## HyFormer：边读边混

过去的流水线是两段式：长序列先压成几个向量，再交给 [RankMixer](rankmixer.md) 之类的网络与画像、候选做特征交叉。压缩时并不知道后面需要什么，丢掉的信息无法找回。

HyFormer 让两件事在每一层交替发生：

1. **查询解码**：一组全局查询去读历史， $\tilde Q^{(l)}=\mathrm{CrossAttn}(Q^{(l)},K^{(l)},V^{(l)})$。
2. **查询增强**：把读到的结果与画像等非序列 Token 放在一起，像 RankMixer 那样切块、互换、再各自过前馈网络，结果加回查询。

增强后的查询带着新信息，到下一层**再读一次历史**，于是能问出更具体的问题。

[▶ 动图：两类信息何时相遇](../../demos/long-hyformer.html)

1. 先看默认的 HyFormer。第一帧里，查询一开始就含有画像和候选信息。
2. 切换到“先压缩，后混合”。各层压缩时右边两列始终空白，直到最后才亮起，之后不能再读历史。
3. 这张图只示意信息进入的先后，不是实测数值。

多段历史（点击、购买、搜索）怎么办？[OneTrans](onetrans.md) 把它们拼成一条。HyFormer 让每段历史保留自己的查询，各读各的，在增强步骤里交换信息。

## 图解

```mermaid
flowchart TB
    subgraph LG["LONGER"]
        A["几千条历史"] --> B["每 K 条合并"] --> C["第一层：近期查询<br/>读全部历史"] --> D["后续层：查询之间<br/>自注意力"]
        CAN["候选 Token"] -.->|"读缓存"| C
        CAN -.->|"读缓存"| D
    end
    subgraph HY["HyFormer"]
        Q["全局查询"] --> R["读历史"] --> X["与画像、候选混合"]
        X -->|"下一层"| R
    end
    D --> P["预测"]
    X --> P
```

## 手算例子

历史 2048 条， $K=4$， $k=96$，两层，300 个候选。只数注意力的格子：

| 步骤 | 格子数 |
| --- | --- |
| 不做任何优化，一层 | $2048^2=4{,}194{,}304$ |
| 合并后，一层 | $512^2=262{,}144$ |
| 第一层只用 96 个查询 | $96\times512=49{,}152$ |
| 第二层 | $96^2=9{,}216$ |
| 用户部分合计，只算一次 | 58,368 |
| 每个候选（读两层缓存和自己） | $512+96+2=610$ |

300 个候选共 $58{,}368+300\times610=241{,}368$ 格。若每个候选都重算用户部分，则是 $300\times58{,}978\approx1769$ 万格，相差 73 倍。

## 从零实现

一个包含合并、近期查询和缓存的小型 LONGER。数据里，点击取决于**较早**历史中同类目行为的多少，最近 64 条完全没有线索。

```python
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
L, K, d, C = 256, 4, 32, 20                                              # 历史长度、每组合并几个、维度、类目数

def attn(q, kv, W, causal=None):
    Q, Ke, V = W[0](q), W[1](kv), W[2](kv); s = Q @ Ke.transpose(1, 2) / d ** .5
    return (s.masked_fill(~causal, -1e9) if causal is not None else s).softmax(-1) @ V

class Longer(nn.Module):
    """先合并，再用少量查询做一次交叉因果注意力，后面几层只在查询之间做自注意力。候选放在最后。"""
    def __init__(self, recent=16, layers=2, history=L):
        super().__init__(); self.k, self.hist = recent, history; self.E = nn.Embedding(C, d); self.P = nn.Parameter(torch.randn(L, d) * .02)
        self.merge = nn.Linear(K * d, d); self.W = nn.ModuleList(nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(3)) for _ in range(layers))
        self.ff = nn.ModuleList(nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2*d), nn.GELU(), nn.Linear(2*d, d)) for _ in range(layers))
        self.n = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers)); self.c = nn.Linear(d, d); self.out = nn.Linear(d, 1)
    def seq(self, h): x = (self.E(h) + self.P)[:, -self.hist:]; return self.merge(x.reshape(len(h), -1, K * d))      # L -> L/K
    def user(self, h):                                                   # 只依赖用户，可缓存：每层的键值来源
        R = self.n[0](self.seq(h)); m = R.shape[1]; pos = torch.arange(m); q = R[:, -self.k:]; cache = [R]
        x = q + attn(q, R, self.W[0], pos[None, :] <= pos[-self.k:, None]); x = x + self.ff[0](x)
        for l in range(1, len(self.W)):
            y = self.n[l](x); cache.append(y); x = x + attn(y, y, self.W[l], torch.ones(self.k, self.k).tril().bool()); x = x + self.ff[l](x)
        return cache
    def score(self, cache, c):                                           # 每个候选只需一个查询去读缓存
        x = self.c(self.E(c))[:, None]
        for l, kv in enumerate(cache): q = self.n[l](x); x = x + attn(q, torch.cat([kv, q], 1), self.W[l]); x = x + self.ff[l](x)
        return self.out(x[:, 0]).squeeze(-1)
    def forward(self, h, c): return self.score(self.user(h), c)

def data(n, s):                                                          # 点击取决于较早历史里同类目行为的多少
    g = torch.Generator().manual_seed(s); H = torch.randint(0, C, (n, L), generator=g); c = torch.randint(0, C, (n,), generator=g)
    old = torch.rand(n, 1, generator=g) * .3; M = torch.rand(n, L, generator=g) < old; M[:, -64:] = False; H = torch.where(M, c[:, None], H)
    return H, c, (torch.rand(n, generator=g) < torch.sigmoid((M.sum(1) - 28.) / 5)).float()

def fit(m, tr, te, steps=500):
    torch.manual_seed(1); opt = torch.optim.Adam(m.parameters(), 2e-3)
    for _ in range(steps): b = torch.randint(0, len(tr[2]), (256,)); l = F.binary_cross_entropy_with_logits(m(tr[0][b], tr[1][b]), tr[2][b]); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad(): return roc_auc_score(te[2], m(te[0], te[1]))

flops = lambda L, d, K: (6 * d * K + L / K) / (6 * d + L)
print("合并后计算量占比 L=2048 d=32 K=4:", round(flops(2048, 32, 4), 3))
tr, te = data(20000, 0), data(4000, 1)
for name, a in {"只看最近 64 条": dict(history=64), "全部 256 条，16 个近期查询": dict(), "全部 256 条，4 个近期查询": dict(recent=4), "全部 256 条，64 个查询": dict(recent=64)}.items():
    torch.manual_seed(0); m = Longer(**a); print(f"{name:20s} AUC {fit(m, tr, te):.3f}")
torch.manual_seed(0); m = Longer().eval(); h = te[0][:1]; cand = torch.arange(C)
with torch.no_grad():
    full = m(h.expand(C, -1), cand); cached = m.score([k.expand(C, -1, -1) for k in m.user(h)], cand)
print("缓存与逐个重算的最大差异", (full - cached).abs().max().item())
```

单线程 CPU 上约 3 分钟。结果：

| 设置 | AUC |
| --- | --- |
| 只看最近 64 条 | 0.507 |
| 全部 256 条，64 个查询 | 0.922 |
| 全部 256 条，16 个近期查询 | 0.918 |
| 全部 256 条，4 个近期查询 | 0.918 |

- 查询只取最近的 4 个，仍能读到很久以前的线索。**少的是提问者，不是被读的内容**，这与直接截断历史有本质区别。
- 本例规律简单，4 个查询就够。真实数据的查询数要靠实验确定。
- 用缓存打分与逐个重算，结果完全一致。这是由结构保证的：用户部分的代码里根本没有候选。

## 实验结论

- **LONGER**（抖音广告转化率）：AUC 0.85290，基础模型 0.83968，未压缩的 Transformer 0.85111。压缩之后反而略好，且计算量约为一半。
- **InnerTrans**：在 250 个查询、合并 8 条的设置下，AUC 从 0.85291 到 0.85332。
- **线上**：广告三个场景的花费提升 1.06%–2.10%；电商直播人均订单 +7.92%，短视频 +4.61%。
- **HyFormer**（抖音搜索点击率）：

| 模型 | AUC | 参数（百万） | 训练计算量（万亿次） |
| --- | --- | --- | --- |
| LONGER + RankMixer | 0.6478 | 386 | 3.5 |
| 完整 Transformer + RankMixer | 0.6481 | 388 | 6.6 |
| HyFormer | **0.6489** | 418 | 3.9 |

计算量只多约一成，提升却大于把序列部分换成完整 Transformer。把查询改回只含候选信息，AUC 降 0.08%。

两篇都来自字节跳动的内部数据，没有公开数据可供复现。HyFormer 的线上实验一节没有读到。

## 用在用户行为预测时

- 12 周的周面板只有十几步，**不需要**这些省算技巧。它们适合改用原始事件流、历史达到几百条以上的时候。
- “少量查询读全部历史”适合列很多的面板：用几个查询去读几百列，成本与列数成正比，而不是平方。
- 没有候选时，缓存的价值体现在**多任务**：历史编码算一次，流失、活跃、消费各用一个任务 Token 去读。

## 注意

1. 合并假设相邻行为相关。若历史混合了多种行为类型，按时间硬切会把不相干的事件合在一起。
2. 缓存要求历史完全不依赖候选。在历史里加入“与候选是否同类目”这类特征，缓存立刻失效。
3. 节省比例取决于维度。 $d$ 较大时， $6dK$ 占主导，合并甚至可能让总计算量增加。

## 在谱系中的位置

取代 [SIM 与 TWIN](din-sim.md) 的两阶段方案，因果结构与 [SASRec](sasrec.md) 相同。HyFormer 的混合步骤来自 [RankMixer](rankmixer.md)，与 [OneTrans](onetrans.md) 是同一问题的两种答案。效果随长度和参数的变化见[规模规律](scaling-laws.md)。

## 自测

1. 合并 4 条后，注意力降为 1/16，总计算量为什么只省了 43%？
2. “最近 100 个查询读全部历史”与“只保留最近 100 条历史”有什么不同？
3. HyFormer 的第二层解码，比第一层多知道了什么？

<details>
<summary>参考答案</summary>

1. 合并后的 Token 更宽，前馈和投影的计算按宽度的平方增长，抵消了 Token 变少的好处。只有注意力图那部分按 1/16 缩小。
2. 前者的键和值仍是全部历史，很早的行为可以被读到；后者直接丢弃。小实验里分别是 0.918 和约 0.5。
3. 第一层的查询只含画像、候选和历史摘要。经过一次增强，它已包含从各段历史读到的具体内容，因此可以带着这些线索重读。

</details>

## 参考资料

- LONGER：[arXiv:2505.04421](https://arxiv.org/html/2505.04421v2)
- HyFormer：[arXiv:2601.12681](https://arxiv.org/html/2601.12681v2)
- 同期的纯混合路线 TokenMixer-Large：[arXiv:2602.06563](https://arxiv.org/abs/2602.06563)

---

上一篇：[DIN → SIM → TWIN](din-sim.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[PinnerFormer](pinnerformer.md)
