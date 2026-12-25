# PinnerFormer：预测未来 28 天而非下一步

> **一句话**：训练目标从“下一次点什么”换成“未来一段时间里会喜欢什么”，表示因此不容易过期。

- 家族：用户行为
- 时间：KDD 2022
- 原文：[论文 PDF](https://ai.stanford.edu/~jure/pubs/pinnerformer-kdd22.pdf)

## 要解决什么问题

实时更新用户向量很贵，每天批量算一次又会让向量变旧。只学下一步的模型过期得尤其快。

## 图解

```mermaid
flowchart LR
    H["过去的行为序列<br/>内容 + 动作 + 时间"] --> T["因果 Transformer"]
    T --> E1["位置 1 的向量"]
    T --> E2["位置 2 的向量"]
    T --> En["最新位置的向量<br/>= 用户表示"]
    F["未来 28 天内的正向行为"] --> P["每个位置随机抽一个<br/>作为正样本"]
    E1 & E2 & En --> L["采样 Softmax<br/>拉近正样本，推远负样本"]
    P --> L
```

## 从输入到目标，逐项拆解

### 1. 输入特征

每个行为拼接以下内容，再投影到统一宽度：

- 内容向量：256 维 PinSage 嵌入（预先训练好的图嵌入）。
- 行为类型、发生的页面：小型嵌入表。
- 停留时长取对数。
- 时间：对原始时间戳用一组固定周期（0.25 小时到 365 天）取 sin 和 cos，再加上“距最近一次行为多久”和“与上一次行为的间隔”两个对数值。

序列取最近 256 个行为。

### 2. 四种训练目标的对比

| 目标 | 哪些位置参与 | 预测什么 |
| --- | --- | --- |
| 下一行为（SASRec 式） | 每个位置 | 紧接着的 1 个行为 |
| 全部行为 | 只有最后一个位置 | 未来 K 天内的多个正向行为 |
| **密集全部行为** | 随机多个位置 | 每个位置从自己之后 K 天里抽 1 个 |

“密集”的意义在于一条序列能产生多道题目。每个位置只抽 1 个正样本，是为了控制显存。

[▶ 动图：密集全部行为目标](../../demos/ub-dense.html)

1. 默认的“密集全部行为”：随机 7 个位置出题，每题从未来 8 步里抽 1 个正向行为，平均向前看 6.1 步。
2. 换成“只预测下一步”，一条序列能出 13 道题，但平均只向前看 1 步。
3. 换成“只用最后一位”，平均看 4.7 步，全部题目却来自同一个位置。密集目标同时拿到了两者的长处。
4. 把窗口 $K$ 调到 1，密集目标退化成稀疏版的下一步预测。

### 3. 损失

用户向量 $u$ 与内容向量 $p$ 都做 L2 归一化，损失是带校正的采样 Softmax：

```math
L=-\log\frac{\exp(u\cdot p^+/\tau-\log Q(p^+))}{\sum_{p\in\{p^+\}\cup N}\exp(u\cdot p/\tau-\log Q(p))}
```

$Q(p)$ 是内容 $p$ 被抽为负样本的概率。批内负样本来自真实行为，热门内容出现得多，如果不减去 $\log Q$，模型会过度惩罚热门内容。负样本由批内样本和均匀随机样本混合而成，前者难，后者覆盖全库。

**减去 $\log Q$ 到底在校正什么**。完整 Softmax 的梯度要对全库求平均，只抽一部分负样本时，每个内容被抽到的机会不同。用重要性采样估计分母：

```math
\sum_{p}\exp(s_p)=\mathbb E_{p\sim Q}\left[\frac{\exp(s_p)}{Q(p)}\right]=\mathbb E_{p\sim Q}\big[\exp(s_p-\log Q(p))\big]
```

所以把分数改成 $s_p-\log Q(p)$，抽样估计的分母就是无偏的。假设热门内容被抽中的概率是冷门的 100 倍，不校正时它作为负样本受到的压制也约为 100 倍。

把模型训练到收敛时，它学到的分数满足（ $P$ 是真实分布， $Q$ 是抽样分布，省略只与用户有关的常数）：

```math
s^*(p)=\begin{cases}\log P(p\mid u) & \text{做校正}\\[2pt] \log P(p\mid u)-\log Q(p) & \text{不做校正}\end{cases}
```

不校正时学到的是“比平均热度高多少”，也就是互信息，而不是点击概率。它会系统地压低热门、抬高冷门。这未必一无是处：想多推冷门内容时，互信息本来就是合理的目标。问题在于很多人不知道自己选了哪一个。

[▶ 动图：采样校正](../../demos/ub-logq.html)

1. 默认不校正：最热门内容的分数比正确答案低 1.67，最冷门的高 0.82。
2. 勾选校正，误差降到 0，前 3 名全部正确。
3. 热度集中程度调到 2，不校正时最热门的低 3.35。热度越不均匀，偏差越大。
4. 不校正，但混入 50% 均匀随机负样本，偏差缩小到 0.97；100% 时消失。所以混合负样本本身也在减轻这个问题。

### 4. 为什么要因果掩码

训练时每个位置都要当作“当时的最新时刻”。没有掩码，中间位置就能直接看到未来行为，那正是它要预测的答案。

### 5. 目标窗口与保质期

设兴趣由长期部分 $\ell$ 与情境部分 $s_t$ 组成，情境的自相关按 $\rho^d$ 衰减。用第 $d$ 天的行为当目标，最优预测是 $\hat\ell+\rho^d\hat s_t$。单日目标取 $d=1$，会保留几乎全部情境；目标取未来 $K$ 天平均，情境前的系数变成 $\frac1K\sum_{d=1}^K\rho^d$， $K$ 越大它越小。换句话说，**目标窗口的长度决定了向量里装多少会过期的东西**。

[▶ 动图：向量过期的速度](../../demos/ub-stale.html)

1. 默认情境 2 天减半。第 1 天单日目标略好，从第 3 天起 10 天目标反超，第 7 天之后平均相关系数为 0.420 对 0.388。
2. 下方柱图说明原因：单日目标把大部分权重压在最近一天，长窗口更均匀地使用整段历史。
3. 把情境半衰期调到 10 天，两者几乎没有差别（0.545 对 0.543）。信号变化慢时，目标窗口不重要。

## 手算例子：过期的代价

设用户兴趣有两部分：长期偏好占 0.7，当下情境占 0.3，情境 1 天后完全改变。

| 模型 | 学到的内容 | 实时得分 | 隔天得分 | 损失 |
| --- | --- | --- | --- | --- |
| 单步目标 | 长期 + 情境 | 0.7 + 0.3 = 1.0 | 0.7 | 30% |
| 长窗口目标 | 主要是长期 | 0.8 | 0.75 | 6% |

数字是假设的，方向与论文实测一致：需要隔天使用的向量，应当用未来一段时间的目标来训练。

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

V, L, K = 20, 40, 10                                   # 内容类别数、历史长度、未来窗口

def users(b, T):
    """一半行为来自 2 个长期兴趣，一半来自短期情境（约每 5 步换一次）。"""
    long = torch.randint(0, V, (b, 2)); shift = torch.randint(0, 5, (b, 1))
    ctx = torch.randint(0, V, (b, T//5 + 2)).gather(1, (torch.arange(T) + shift)//5)
    pick = long.gather(1, torch.randint(0, 2, (b, T)))
    return torch.where(torch.rand(b, T) < 0.5, ctx, pick)

class Model(nn.Module):
    def __init__(self, d=48):
        super().__init__(); self.e, self.pos, self.out = nn.Embedding(V, d), nn.Embedding(L, d), nn.Linear(d, V)
        l = nn.TransformerEncoderLayer(d, 4, 96, 0., "gelu", batch_first=True, norm_first=True)
        self.t = nn.TransformerEncoder(l, 2, enable_nested_tensor=False)
    def forward(self, s):
        return self.out(self.t(self.e(s) + self.pos(torch.arange(L)), mask=nn.Transformer.generate_square_subsequent_mask(L)))

def train(dense):
    torch.manual_seed(1); m = Model(); opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(400):
        s = users(64, L + K); off = torch.randint(1, K+1, (64, L)) if dense else torch.ones(64, L, dtype=torch.long)
        y = s.gather(1, torch.arange(L) + off)          # 密集目标：每个位置从未来 K 步随机抽一个
        loss = F.cross_entropy(m(s[:, :L]).flatten(0, 1), y.flatten()); opt.zero_grad(); loss.backward(); opt.step()
    s = users(3000, L + K)
    with torch.no_grad(): top = m(s[:, :L])[:, -1].topk(2).indices
    hit = lambda a, b: (s[:, L+a:L+b, None] == top[:, None]).any(-1).float().mean().item()
    return round(hit(0, 1), 3), round(hit(6, 10), 3)

print("单步目标 (下一步命中率, 第 7-10 步命中率)", train(False))
print("密集目标 (下一步命中率, 第 7-10 步命中率)", train(True))
```

## 关键参数实验

2000 个内容，热度近似反比于名次。点击概率正比于“热度乘以兴趣匹配”。用批内 256 个、均匀随机 256 个，或两者混合作负样本。“P90 覆盖”是占全部推荐量九成的内容数除以内容总数，越大越分散。

```python
import torch, torch.nn as nn, torch.nn.functional as F
N, D = 2000, 16; torch.manual_seed(0); ITEM = F.normalize(torch.randn(N, D), dim=1); POP = (torch.arange(N).float() + 5)**-1.; POP = POP[torch.randperm(N)]; POP = POP/POP.sum()
def data(n):                                                 # 点击概率 ∝ 热度 × exp(兴趣)；历史 8 个，目标 1 个
    u = F.normalize(torch.randn(n, D), dim=1); p = POP*(9*u @ ITEM.T).exp(); s = torch.multinomial(p, 9); return s[:, :8], s[:, 8]
class M(nn.Module):
    def __init__(s): super().__init__(); s.f = nn.Sequential(nn.Linear(D, 64), nn.ReLU(), nn.Linear(64, 32)); s.g = nn.Embedding(N, 32); s.b = nn.Linear(D, 32); s.t = nn.Parameter(torch.tensor(2.5))
    def items(s, i): return F.normalize(s.b(ITEM[i]) + s.g(i), dim=-1)
    def user(s, h): return F.normalize(s.f(ITEM[h].mean(1)), dim=-1)
def run(neg="mix", corr=True, seed=0, steps=1500, B=256, R=256):
    torch.manual_seed(seed); m = M(); opt = torch.optim.Adam(m.parameters(), 3e-3); cnt = torch.zeros(N) + 1
    for _ in range(steps):
        h, y = data(B); cnt += y.bincount(minlength=N); q = cnt/cnt.sum(); rnd = torch.randint(0, N, (R,)); C = {"batch": y, "rand": rnd, "mix": torch.cat([y, rnd])}[neg]
        lq = {"batch": B*q, "rand": torch.full((N,), R/N), "mix": B*q + R/N}[neg].log() if corr else torch.zeros(N); u, s = m.user(h), m.t.exp()
        pos = (u*m.items(y)).sum(1, keepdim=True)*s - lq[y][:, None]*(neg != "rand"); S = u @ m.items(C).T*s - lq[C]; S = S.masked_fill(C[None] == y[:, None], -1e9); l = F.cross_entropy(torch.cat([pos, S], 1), torch.zeros(B, dtype=torch.long)); opt.zero_grad(); l.backward(); opt.step()
    torch.manual_seed(7); h, y = data(4000)
    with torch.no_grad(): top = (m.user(h) @ m.items(torch.arange(N)).T).scatter(1, h, -9.).topk(10, 1).indices
    share = top.flatten().bincount(minlength=N).sort(descending=True)[0].cumsum(0)/top.numel(); cov = (share < .9).sum().item()/N; head = POP > POP.sort(descending=True)[0][100]
    hit = (top == y[:, None]).any(1).float(); return hit.mean().item(), hit[~head[y]].mean().item(), cov
print("负样本  校正  召回@10  冷门内容召回@10  P90 覆盖")
for neg, c in (("batch", False), ("batch", True), ("mix", True)): print(neg, c, *[round(v, 3) for v in run(neg, c, 0, steps=700)])
```

训练 1500 步，3 个随机种子平均：

| 负样本 | log Q 校正 | 召回@10 | 冷门内容召回@10 | P90 覆盖 |
| --- | --- | --- | --- | --- |
| 批内 | 否 | 0.053 | 0.072 | **0.741** |
| 批内 | 是 | 0.204 | 0.035 | 0.073 |
| 均匀随机 | 否 | 0.176 | 0.019 | 0.051 |
| 均匀随机 | 是 | 0.176 | 0.018 | 0.049 |
| 混合 | 否 | 0.111 | **0.092** | 0.454 |
| **混合** | **是** | **0.205** | 0.035 | 0.073 |

怎么读：

- **校正让召回翻了近四倍**（批内 0.053 到 0.204），同时覆盖从 0.741 降到 0.073。两件事是同一件事的两面：校正之后，模型敢推热门了。
- **均匀随机负样本不受校正影响**，因为 $Q$ 是常数，减去它什么也不改变。
- 混合比单独用随机更好，因为批内负样本更难；加了校正后，混合与只用批内几乎相同。
- **冷门召回最高的反而是没有校正的混合**。若业务目标包含内容多样性，不要只看总体召回来选方案。

## 实验结论

Recall@10（论文表 2）：

| 模型 | 只算一次 | 每天更新 | 实时更新 |
| --- | --- | --- | --- |
| SASRec 式 | 0.198 | 0.216 | 0.251 |
| PinnerFormer | 0.229 | 0.243 | 0.264 |

- PinnerFormer 每天更新一次（0.243），已经接近 SASRec 实时更新的水平（0.251）。
- 正向行为的定义很讲究：保存、停留超过 10 秒的查看、超过 10 秒的跳转才算。只用隐藏、划过这类负反馈训练会带来噪声。

### 论文的消融

**训练目标**（召回@10 越高越好，P90 覆盖越大表示推荐越不集中）：

| 目标 | 召回@10 | P90 覆盖 |
| --- | --- | --- |
| 下一行为 | 0.186 | 0.050 |
| SASRec 式 | 0.198 | 0.048 |
| 全部行为，28 天 | 0.224 | 0.028 |
| 密集全部行为，14 天 | 0.223 | 0.043 |
| **密集全部行为，28 天** | **0.229** | 0.042 |

28 天的“全部行为”与“密集全部行为”，召回只差 0.005，覆盖却差了一半。密集目标的主要好处是**减少集中**。

**负样本与校正**：

| 负样本 | 不校正 | 校正 |
| --- | --- | --- |
| 随机 | 0.136 | 0.139 |
| 批内 | 0.071 | 0.167 |
| **混合** | 0.138 | **0.229** |

表中是召回@10。次序与上面的小实验基本相同，但论文里混合的优势更大。真实内容库有上亿条，只用批内样本，绝大多数内容从未当过负样本。

**特征**：去掉 PinSage 内容向量，召回从 0.229 掉到 0.142；去掉时间戳为 0.210；去掉页面、行为类型、停留时长或位置，都只掉 0.001 到 0.005。**内容表示决定了上限**，其他特征是补充。

**按目标分别训练**得到的向量各有所长，合在一起训练的单一向量（0.23）在总体召回上高于任何一个单目标向量（0.12 到 0.17）。

线上：首页使用时长 +1%，日活 +0.4%，保存 +7.5%；用作广告模型的特征，点击率 +7% 到 +10%。训练配置为批内 5000 个负样本、随机 8192 个，温度可学习但不低于 0.01。

## 对流失预测的启示

若下游是“未来 4 周是否衰减”，预训练的目标窗口也应覆盖未来数周。要注意 PinnerFormer 的目标是“会互动什么内容”，而流失关心“还会不会互动”。直接照搬会漏掉“什么都没发生”的窗口，应把活跃与否、活跃天数也做成目标。

## 注意

论文正文称，从实时改为每日批量后，Recall@10 下降 8.3%，SASRec 式单步目标下降 13.9%。按论文表格换算，前者约为 8.0%。

## 在谱系中的位置

与 [TAPES](tapes.md) 同属“改目标而不是改结构”，单步目标的对照是 [HSTU 与 ULTRA-HSTU](hstu.md) 这类下一动作预测。

## 自测

1. 为什么“预测一段时间”的向量比“预测下一步”的向量更耐放？
2. 正样本窗口取 28 天，训练数据的最后 28 天能不能用来出题？
3. 为什么用户向量和内容向量都要做 L2 归一化？

<details>
<summary>参考答案</summary>

1. 长期偏好变化慢，几天内仍然成立。下一步行为高度依赖当下情境，过几个小时就失效了。
2. 不能照常使用。这些位置的未来窗口不完整，正样本会偏向近期行为。应截断到有完整窗口的位置，验证集也要与训练集隔开同样的长度。
3. 归一化后内积等于余弦相似度，范围固定，可以直接用近邻检索；同时避免热门内容靠增大向量长度占便宜。尺度由温度 $\tau$ 控制。

</details>

## 参考资料

- 论文：[KDD 2022 PDF](https://ai.stanford.edu/~jure/pubs/pinnerformer-kdd22.pdf)
- 单步目标的代表 SASRec：[arXiv:1808.09781](https://arxiv.org/abs/1808.09781)
- 采样校正（logQ）的来源：[Google，RecSys 2019](https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/)

---

上一篇：[关系型深度学习](../20-tabular/relational-dl.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[HSTU 与 ULTRA-HSTU](hstu.md)
