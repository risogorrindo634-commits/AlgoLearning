# TIGER：给商品编一个有含义的号码，再逐位生成

> **一句话**：把商品内容压成几位由粗到细的码，相似的商品共享前几位。推荐变成“逐位写出下一件商品的号码”，新商品也能靠共享的前缀得到推荐。

- 家族：用户行为
- 时间：2023，发表于 NeurIPS 2023
- 原文：[Recommender Systems with Generative Retrieval](https://arxiv.org/abs/2305.05065)

## 要解决什么问题

通常的推荐模型给每件商品一个随机编号，再为每个编号学一个向量。商品上亿时有三个麻烦：

1. **向量表巨大**，占模型的绝大部分。
2. **互不相通**。跑鞋 A 学到的东西，不会自动传给跑鞋 B。
3. **新商品没有向量**，只能等积累点击。

[OneRec 与 PinRec](generative-rec.md) 讲的是工业系统怎样使用这个想法，本文讲它的起点。

## 推导

### 第一步：从内容到向量

标题、类别、品牌等文字送进预训练文本模型（论文用 Sentence-T5），得到 768 维向量 $x$。这一步**不需要任何用户行为**，所以新商品也能做。

### 第二步：残差量化

先用编码器把 $x$ 压成 32 维的 $z$，再逐层找最近的码：

```math
r_0=z,\qquad c_l=\arg\min_k\lVert r_{l-1}-e^{(l)}_k\rVert,\qquad r_l=r_{l-1}-e^{(l)}_{c_l}
```

第一层决定大致方位，后面各层修正剩下的误差。3 层、每层 256 个码，只存 768 个向量，却能表示 $256^3\approx1700$ 万种组合。

[▶ 动图：一层层逼近：残差量化](../../demos/tiger-rq.html)

1. 逐步播放。绿点是目标商品。第一层选中 3 号，30 件商品同属这一位；第二层后剩 11 件，第三层后剩 3 件。
2. 平均误差依次为 1.03、0.57、0.35，每层都更小。
3. 每层 2 个码时误差停在 0.82；8 个码时降到 0.15。码越多越准，但也越难学。

### 第三步：和编码器一起训练

论文的 RQ-VAE 让编码器、解码器和码本一起学：

```math
\mathcal L=\lVert x-\hat x\rVert^2+\sum_l\lVert\mathrm{sg}(r_{l-1})-e_{c_l}\rVert^2+\beta\lVert r_{l-1}-\mathrm{sg}(e_{c_l})\rVert^2
```

第一项要求能还原，第二项让码靠近数据，第三项（ $\beta=0.25$）让编码器的输出不要离码太远。 $\mathrm{sg}$ 表示不传梯度。码本先用 K 均值初始化，否则容易出现大量商品挤进少数几个码。

### 第四步：处理撞号

前三位完全相同的商品，用第四位编号 0、1、2……区分。这一位**没有语义**，只是序号。

### 第五步：逐位生成

用户历史变成一串码，模型依次输出下一件商品的每一位：

```math
P(\text{商品}\mid\text{历史})=\prod_{l=1}^{4}P(c_l\mid c_{<l},\text{历史})
```

推理用束搜索：每一位都保留概率最高的几条前缀。

[▶ 动图：逐位生成，边走边留几条候选](../../demos/tiger-beam.html)

1. 播放。每位保留 3 条，最后概率最高的是 002。3 条里有 1 条没有对应的商品，要跳过。
2. 只保留 1 条，得到的 012 是无效编号，而真正最好的 002 在中途已被丢掉。**第一位选错，后面无法补救**。
3. 保留 6 条，找回了 002，其中 3 条无效。
4. 温度调到 3，各条候选的概率更接近。论文用它来增加推荐的多样性。

### 第六步：为什么新商品能得到推荐

[▶ 动图：新商品没有记录，也能借到旧商品的经验](../../demos/tiger-share.html)

1. 播放。新跑鞋从没被买过。用语义码时，10 次学习后它的概率是 8.5%，高于每件球鞋和口红，因为它与其他跑鞋共用第一位。
2. 换成“每件商品一个编号”，它降到 5.0%，因为每次学习都在压低没被买的商品。
3. 但它的第二位从未当作正确答案出现过，学习力度调到 1 时也只有 5.7%。所以论文在生成时给新商品留一个固定名额，比例由参数 $\varepsilon$ 控制。

## 图解

```mermaid
flowchart LR
    C["商品文字"] --> T["文本模型"] --> Q["残差量化<br/>3 位语义码"] --> D["撞号时<br/>加第 4 位"]
    D --> H["用户历史<br/>变成一串码"]
    H --> G["Transformer<br/>逐位生成"]
    G --> B["束搜索"] --> V{"编号存在吗"}
    V -->|"是"| R["推荐"]
    V -->|"否"| X["跳过"]
```

## 手算例子

二维向量 $z=(2.3,1.1)$，每层两个码。

- 第一层码为 $(2,1)$ 和 $(-2,-1)$，选 0 号，残差 $(0.3,0.1)$。
- 第二层码为 $(0.25,0)$ 和 $(-0.25,0)$，选 0 号，残差 $(0.05,0.1)$。
- 编号 $(0,0)$，还原为 $(2.25,1)$，误差 $\sqrt{0.05^2+0.1^2}=0.112$。

**撞号的可能**：1 万件商品均匀分到 1700 万种组合，撞号很少。但真实商品会扎堆，实际撞号远多于均匀的情形。

## 从零实现

```python
import sys, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1); NI, NU, LEN, K = 800, 5500, 12, 16                 # 800 件商品，5500 位用户（后 1500 位只用于测试），每人 12 次；每层 16 个码

def world(seed=0):
    """商品属于 8 个大类、每类 8 个小类；内容向量体现类别。用户常在同小类里继续看，偶尔按固定路线换类。"""
    r = np.random.default_rng(seed); fine = r.integers(0, 64, NI); big = fine // 8; C, S = r.normal(size=(8, 32)), r.normal(size=(64, 32)) * .5; E = C[big] + S[fine] + .4 * r.normal(size=(NI, 32)); pop = r.gamma(.6, size=NI) + .05; go = np.stack([r.permutation(64) for _ in range(2)]); by = [np.where(fine == f)[0] for f in range(64)]; by = [b if len(b) else np.array([0]) for b in by]; U = []
    for _ in range(NU):
        f = r.integers(0, 64); s = []
        for _ in range(LEN): b = by[f]; s.append(r.choice(b, p=pop[b] / pop[b].sum())); f = f if r.random() < .5 else go[int(r.random() < .3)][f]
        U.append(s)
    return E, np.array(U), fine
def residual_ids(E, levels=3, seed=0):
    """残差量化：第一层找最近的码，剩下的误差交给下一层。论文用 RQ-VAE 联合学习编码器，这里直接对内容向量做。"""
    r = np.random.default_rng(seed); R = E.copy(); ids = []
    for _ in range(levels):
        C = R[r.choice(len(R), K, replace=False)]
        for _ in range(30): a = ((R[:, None] - C[None]) ** 2).sum(-1).argmin(1); C = np.stack([R[a == k].mean(0) if (a == k).any() else R[r.integers(len(R))] for k in range(K)])
        a = ((R[:, None] - C[None]) ** 2).sum(-1).argmin(1); R = R - C[a]; ids.append(a)
    return np.stack(ids, 1), (R ** 2).sum() / ((E - E.mean(0)) ** 2).sum()
def dedupe(ids):                                                            # 前几位完全相同的商品，用最后一位区分
    seen, last = {}, []
    for t in map(tuple, ids): last.append(seen.get(t, 0)); seen[t] = last[-1] + 1
    return np.c_[ids, last]

class Gen(nn.Module):
    """把历史商品的码依次排开，因果 Transformer 逐位生成下一件商品的码。"""
    def __init__(s, vocab, D, d=64): super().__init__(); s.D, s.V = D, vocab; s.e = nn.Embedding(vocab * D + 1, d); s.p = nn.Embedding(LEN * D + 1, d); s.t = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, .1, batch_first=True, norm_first=True), 2, enable_nested_tensor=False); s.o = nn.ModuleList([nn.Linear(d, vocab) for _ in range(D)])
    def hidden(s, x): x = torch.cat([torch.full((len(x), 1), s.V * s.D), x], 1); T = x.shape[1]; return s.t(s.e(x) + s.p(torch.arange(T)), mask=nn.Transformer.generate_square_subsequent_mask(T), is_causal=True)
def train(m, codes, S, steps=2000, seed=0):
    off = torch.arange(m.D) * m.V; opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=.01); g = np.random.default_rng(seed); m.train()
    for i in range(steps):
        for q in opt.param_groups: q["lr"] = 2e-3 * min(1, i / 100, 1.02 - i / steps)
        c = codes[torch.as_tensor(S[g.integers(0, len(S), 64)])]; x = (c + off).flatten(1); h = m.hidden(x[:, :-1]); y = c.flatten(1); L = sum(F.cross_entropy(m.o[d](h[:, d::m.D]).flatten(0, 1), y[:, d::m.D].flatten()) for d in range(m.D)) / m.D; opt.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
    m.eval(); return m
@torch.no_grad()
def beam(m, codes, S, width=20):
    """束搜索：每一位保留概率最高的若干条前缀。返回每位用户的候选码及无效比例。"""
    off = torch.arange(m.D) * m.V; x = (codes[torch.as_tensor(S)] + off).flatten(1); B = len(x); seq, lp = x[:, None], torch.zeros(B, 1)
    for d in range(m.D):
        W = seq.shape[1]; l = F.log_softmax(m.o[d](m.hidden(seq.flatten(0, 1))[:, -1]), -1).view(B, W, -1); s = (lp[..., None] + l).flatten(1); k = min(width, s.shape[1]); lp, j = s.topk(k, 1); seq = torch.cat([seq.gather(1, (j // m.V)[..., None].expand(-1, -1, seq.shape[-1])), (j % m.V + off[d])[..., None]], -1)
    return seq[..., -m.D:] - off, lp
def evaluate(m, codes, H, y, n=1500):
    table = {tuple(c): i for i, c in enumerate(codes.tolist())}; hit5 = hit10 = bad = tot = 0
    for a in range(0, n, 250):
        P, _ = beam(m, codes, H[a:a + 250])
        for p, t in zip(P.tolist(), y[a:a + 250]): it = [table.get(tuple(c), -1) for c in p]; bad += sum(i < 0 for i in it[:10]); tot += min(10, len(it)); it = [i for i in it if i >= 0]; hit5 += t in it[:5]; hit10 += t in it[:10]
    return hit5 / n, hit10 / n, bad / tot
if __name__ == "__main__":
    E, U, fine = world(); ids, left = residual_ids(E); sid = dedupe(ids); r = np.random.default_rng(3); rnd = dedupe(np.stack([r.integers(0, K, NI) for _ in range(3)], 1)); V = int(max(sid.max(), rnd.max())) + 1
    same = np.mean([np.mean(fine[ids[:, 0] == k] // 8 == np.bincount(fine[ids[:, 0] == k] // 8).argmax()) for k in range(K) if (ids[:, 0] == k).any()]); print(f"三层码后剩余误差 {left:.3f}；共用前三位的商品 {1 - len(set(map(tuple, ids))) / NI:.2f}；第一位相同的商品属于同一大类 {same:.2f}")
    for n in map(int, sys.argv[1:] or (400, 4000)):
        S, H, y = U[:n], U[-1500:, :-1], U[-1500:, -1]
        pop = np.bincount(S.ravel(), minlength=NI).argsort()[::-1]; print(f"训练 {n} 位用户  只猜热门 前10 {np.mean([t in pop[:10] for t in y]):.3f}")
        for nm, codes in (("每件商品一个编号", torch.arange(NI)[:, None]), ("随机码", torch.tensor(rnd)), ("语义码", torch.tensor(sid))):
            R = []
            for seed in range(2): torch.manual_seed(seed); m = Gen(NI if codes.shape[1] == 1 else V, codes.shape[1]); train(m, codes, S, 2000, seed); R.append(evaluate(m, codes, H, y))
            a = np.mean(R, 0); print(f"   {nm:10s} 参数 {sum(p.numel() for p in m.parameters()):6d}  命中前5 {a[0]:.3f}  前10 {a[1]:.3f}  无效码 {a[2]:.3f}", flush=True)
    if sys.argv[1:] == ["400"]: sys.exit()
    cold = set(np.random.default_rng(5).choice(NI, 60, replace=False).tolist()); keep = np.array([not (set(u) & cold) for u in U]); S = U[keep]; q = np.array([u[-1] in cold and not (set(u[:-1]) & cold) for u in U]); H, y = U[q][:, :-1], U[q][:, -1]
    torch.manual_seed(0); m = train(Gen(V, 4), torch.tensor(sid), S, 2000); P, _ = beam(m, torch.tensor(sid), H); pre = lambda c: tuple(c[:3]); byp = {}; [byp.setdefault(pre(c), []).append(i) for i, c in enumerate(sid.tolist())]
    h = np.mean([t in [i for c in dict.fromkeys(map(pre, p)) for i in byp.get(c, []) if i in cold][:10] for p, t in zip(P.tolist(), y)]); print(f"从未在训练里出现的 60 件商品：{len(y)} 次测试，只看生成的前三位能找回 {h:.3f}；随机猜 10 件 {10 / 60:.3f}（在这 60 件里）")
```

单线程 CPU 上约 40 分钟。800 件模拟商品，属于 8 个大类、64 个小类。与论文不同：直接对内容向量做残差 K 均值，没有训练 RQ-VAE；用只有解码器的小 Transformer。每层 16 个码，56% 的商品与别人前三位相同，第一位相同的商品全部属于同一大类。结果为 1500 位测试用户，2 个随机种子：

| 训练用户 | 编号方式 | 参数 | 命中前 5 | 命中前 10 | 无效编号 |
| --- | --- | --- | --- | --- | --- |
| 400 | 每件商品一个编号 | 171040 | 0.165 | 0.253 | 0 |
| | 随机码 | 78400 | 0.028 | 0.048 | 41.8% |
| | **语义码** | 78400 | **0.226** | **0.325** | 32.3% |
| 4000 | 每件商品一个编号 | 171040 | 0.423 | 0.632 | 0 |
| | 随机码 | 78400 | 0.224 | 0.309 | 0.1% |
| | **语义码** | 78400 | **0.459** | **0.669** | 0.2% |

只猜最热门的 10 件，命中率是 0.066 和 0.081。

- **语义码最好，而且数据越少优势越大**：400 位用户时命中前 10 为 0.325，普通编号 0.253；4000 位时 0.669 对 0.632。
- **好处来自语义，不来自“拆成几位”**。随机码的结构和参数完全相同，却最差，因为共享前缀的商品毫无关系。
- **参数少一半以上**。只有 800 件商品时已是如此，商品越多差距越大。
- **数据少时，约三分之一的候选是无效编号**，模型还没学会哪些组合存在；数据够了之后降到 0.2%。
- **新商品**：把 60 件商品从训练里完全去掉，只用生成的前三位去匹配，在这 60 件中取 10 件，命中率 0.494，随机猜是 0.167。普通编号无法做到这一点。
- 这份数据的下一次行为确实由类别决定，天然有利于语义码。行为与内容关系不大时，优势会缩小。

## 实验结论

- 亚马逊美妆数据上，NDCG@5 为 0.0321，Recall@5 为 0.0454，比最好的基线高约 29%。运动数据 0.0181，玩具数据 0.0371，后者高约 21%。
- **编号方式很关键**。美妆数据的 NDCG@5：随机编号 0.0205，局部敏感哈希 0.0259，残差量化 0.0321。
- **新商品**：给新商品留 10% 名额时，优于直接按内容向量找近邻。
- **多样性**：提高温度，前 10 个推荐的类别熵从 0.76 升到 1.38。
- **无效编号**：前 10 个结果里占 0.1% 到 1.6%，跳过即可。
- **代价**：论文承认束搜索比近似最近邻检索更贵。模型约 1300 万参数，数据集也只有一万多件商品，**工业规模的证据要看后来的 [OneRec](generative-rec.md)**。

## 用在流失预测时

1. 把行为对象换成语义码，用作事件流的输入，**不需要生成推荐也有用**：几百个码代替上百万个编号，少见的对象也有可用的表示。
2. 可以只取前一两位当作类别特征，放进提升树。
3. 码本更新之后，编号的含义会变。用旧编号训练的下游模型必须一起重训。

## 注意

1. 语义来自内容，不来自行为。文字相似但用途不同的商品会得到相近的编号。
2. 检查每一层码的使用率。集中在少数几个码时，层级就失去意义。
3. 文字质量差、行为与内容关系不大时，语义码可能不如普通编号，要用两者做对照。

## 在谱系中的位置

[SASRec](sasrec.md) 用编号向量，输出时与全部商品比较；TIGER 改成逐位生成。[GTS-LUM](gts-lum.md) 用谱聚类建树得到语义码，[OneRec](generative-rec.md) 用均衡 K 均值，并加入偏好对齐。

## 自测

1. 为什么用残差，而不是独立做三次聚类？
2. 第四位能不能也用语义码？
3. 新商品的内容向量可以算出编号，为什么仍然很难被推荐？

<details>
<summary>参考答案</summary>

1. 独立聚类三次会得到相近的结果，信息重复。用残差时，每一层都描述前面还没说清的部分，于是由粗到细。
2. 可以再加一层，但仍不能保证不撞号。序号能保证唯一，代价是没有含义。
3. 前几位能借用旧商品的经验，但最后完整的组合从没在训练里当过答案，模型给它的概率偏低。需要预留名额，或只匹配前几位再单独排序。

</details>

## 参考资料

- TIGER：[arXiv:2305.05065](https://arxiv.org/pdf/2305.05065)

---

上一篇：[时间间隔编码与目标解耦（TIN / TdPE）](time-interval.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[OneRec 与 PinRec](generative-rec.md)
