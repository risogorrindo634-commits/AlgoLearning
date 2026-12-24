# OneTrans：序列与特征交叉合一

> **一句话**：把行为序列和普通特征排成一条队，用同一个因果 Transformer 一起处理。

- 家族：用户行为
- 时间：2025-10
- 原文：[arXiv:2510.26104](https://arxiv.org/html/2510.26104)

## 要解决什么问题

传统流程先压缩序列、再做特征交叉，两步之间信息只能单向传一次，也难以统一扩展。

## 图解

```mermaid
flowchart TB
    S["行为序列"] --> ST["S-Token<br/>共享一套参数"]
    NS["用户、物品、上下文特征"] --> NT["NS-Token<br/>每个有独立参数"]
    ST --> Q["拼成一条队<br/>S 在前，NS 在后"]
    NT --> Q
    Q --> C["因果注意力<br/>NS 能看全部 S"]
    C --> P["金字塔<br/>越深查询越少"]
    P --> Y["点击率 / 转化率"]
    ST -.-> K["KV 缓存<br/>S 部分只算一次"]
    K -.-> C
```

## 一个序列装下所有特征

### 1. 两类 Token

| | S-Token | NS-Token |
| --- | --- | --- |
| 内容 | 行为序列，每个行为一个 | 用户、物品、上下文特征 |
| 参数 | 全部共享一套 Q/K/V 和 FFN | 每个 Token 一套 |
| 数量 | 上千 | 十几个 |

NS-Token 的切分有两种：人工分组，或者把所有特征过一个 MLP 再自动切成若干段。论文消融中自动切分更好，成为默认。

多条行为序列（点击、加购、购买）合并时，有时间戳就按时间交错并标明类型，没有就按意图强弱排列，中间用 `[SEP]` 隔开。

[▶ 动图：多条序列怎样合成一条](../../demos/ub-merge.html)

1. 按时间交错：一位用户的点击、加购、购买共 30 个行为，相邻两个类型不同的地方有 17 处，“点击之后购买”这样的先后关系直接可见。
2. 换成按意图排列，相邻处类型不同的只剩分隔符两侧。跨类型的先后关系要靠时间编码恢复。
3. 上下文只有 24 时，两种方式丢掉的东西不同：交错丢掉最早的行为，不分类型；按意图排列先丢点击，购买全部保留。上下文很紧、弱信号又多时，后者也有道理。

**为什么 NS 要有专属参数**。S-Token 都是“某个行为”，含义同类，共用一套投影是合理的先验，样本也多。NS-Token 一个是用户年龄，一个是商品价格，共用投影等于假设它们处在同一语义空间。参数代价很小：每个 NS 多一套 $O(d^2)$ 的矩阵，只有十几个 NS，而序列再长也不增加参数。

### 2. 因果掩码决定了能不能缓存

顺序是 S 在前、NS 在后：

- S 只看更早的 S，与候选物品无关，**每个请求算一次**，供几百个候选复用。
- NS 能看全部 S，以及排在前面的 NS。
- 用户下一次请求时，历史只多了几条新行为，只需计算增量，代价从 $O(L)$ 降到 $O(\Delta L)$。

论文试过让所有 Token 互看，效果差不多，却失去了缓存，因此选择因果。

**哪些计算与候选无关**。第 $l$ 层 S 位置的输出只依赖第 $l-1$ 层更早的 S，归纳下去，所有层的 S 都只依赖用户历史。因此每层的 $(K,V)$ 都能存下来。只要有一处让 S 看到 NS，这条依赖链就断了，而且从该层起全部失效。

[▶ 动图：OneTrans 的缓存](../../demos/ub-cache.html)

1. 1000 个行为、16 个 NS、500 个候选。不缓存要算 5.16 亿格，缓存后 913 万格，省 57 倍。
2. 候选数减到 10，只省 9 倍。候选越多，缓存越划算。
3. 勾选“允许 S 看到 NS”，两条曲线重合，缓存完全失效。

### 3. 金字塔

第 $l$ 层只让最近的 $L_l$ 个 S-Token 发起查询，键和值仍覆盖上一层保留下来的 Token。 $L_l$ 从 1500 逐层线性减少到 16。深层的计算集中在最近的行为，早期行为的信息已经在浅层被吸收。去掉金字塔，精度没有提高，训练计算量从 2.64 涨到 8.08 TFLOPs。

[▶ 动图：OneTrans 的金字塔](../../demos/ub-pyramid.html)

1. 1500 个行为经过 6 层，每层发起查询的个数线性减少到 16。S 侧的计算量是不裁剪的 33%。
2. 层数从 2 加到 8，这个比例从 26% 变为 33%，基本稳定。线性裁剪下，它趋近于 $\int_0^1(1-u)^2du=\frac13$。
3. 最后一层保留 400 个时升到 44%。

## 手算例子：缓存省多少

历史 1000 个 S-Token，16 个 NS-Token，500 个候选。只数注意力的分数个数：

| 方案 | 计算 |
| --- | --- |
| 不缓存 | $500\times1016^2\approx5.16$ 亿 |
| 缓存 S 侧 | $1000^2+500\times16\times1016\approx913$ 万 |

相差约 57 倍。

## 从零实现

```python
import math, torch, torch.nn as nn

print(f"不缓存 {500*1016**2:,}  缓存 {1000**2 + 500*16*1016:,}  倍数 {500*1016**2/(1000**2+500*16*1016):.0f}")

class Mixed(nn.Module):
    """S-Token 共享一套权重，NS-Token 各有一套。"""
    def __init__(self, a, b, n_ns):
        super().__init__(); self.s, self.ns = nn.Linear(a, b), nn.Parameter(torch.randn(n_ns, a, b)/a**.5)
    def S(self, x): return self.s(x)
    def NS(self, x): return torch.einsum("bnd,nde->bne", x, self.ns)

class Block(nn.Module):
    def __init__(self, d, n_ns, keep):
        super().__init__(); self.keep, self.d = keep, d; self.qkv, self.ff1, self.ff2 = Mixed(d, 3*d, n_ns), Mixed(d, 2*d, n_ns), Mixed(2*d, d, n_ns)
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
    def s_side(self, s):                                        # 只依赖用户历史
        q, k, v = self.qkv.S(self.n1(s)).chunk(3, -1); L = s.shape[1]; q = q[:, -self.keep:]      # 金字塔：只有尾部发起查询
        mask = torch.ones(L, L).tril().bool()[-self.keep:]
        a = (q @ k.transpose(1, 2)/math.sqrt(self.d)).masked_fill(~mask, -math.inf).softmax(-1)
        h = s[:, -self.keep:] + a @ v
        return h + self.ff2.S(torch.relu(self.ff1.S(self.n2(h)))), (k, v)
    def ns_side(self, x, cache):                                # 每个候选单独计算，复用缓存
        q, k, v = self.qkv.NS(self.n1(x)).chunk(3, -1); n = x.shape[1]; (ks, vs) = cache
        K, V = torch.cat([ks.expand(len(x), -1, -1), k], 1), torch.cat([vs.expand(len(x), -1, -1), v], 1)
        mask = torch.cat([torch.ones(n, ks.shape[1]), torch.ones(n, n).tril()], 1).bool()
        h = x + (q @ K.transpose(1, 2)/math.sqrt(self.d)).masked_fill(~mask, -math.inf).softmax(-1) @ V
        return h + self.ff2.NS(torch.relu(self.ff1.NS(self.n2(h))))

torch.manual_seed(0); blocks = nn.ModuleList(Block(32, 4, k) for k in (64, 32, 8))
hist, cand = torch.randn(1, 128, 32), torch.randn(500, 4, 32)   # 一个用户，500 个候选
with torch.no_grad():
    s, caches = hist, []
    for b in blocks: s, c = b.s_side(s); caches.append(c)       # 用户侧只算一次
    x = cand
    for b, c in zip(blocks, caches): x = b.ns_side(x, c)
    print(x.shape, [c[0].shape[1] for c in caches])             # 每层键值长度 128, 64, 32
    y = cand[7:8]                                               # 单独计算第 7 个候选，应与批量结果一致
    for b, c in zip(blocks, caches): y = b.ns_side(y, c)
    print("与单独计算一致", torch.allclose(x[7:8], y, atol=1e-5))
```

## 关键参数实验

用户有点击（弱信号）和购买（强信号）两类行为，兴趣会在中途变化，只有变化之后的行为有效。要判断候选是否符合**当前**兴趣，必须知道跨类型的先后。

```python
import torch, torch.nn as nn, torch.nn.functional as F
def data(n, L=30, C=12):                                    # 两条序列：点击（弱信号）与购买（强信号），各有时间；兴趣中途会变，只有晚于变化点的行为有效
    a, b = torch.randint(0, C, (n,)), torch.randint(0, C, (n,)); cut = torch.rand(n, 1)*.8 + .1; t = torch.rand(n, L).sort(1)[0]; kind = (torch.rand(n, L) < .25).long(); cur = torch.where(t > cut, b[:, None], a[:, None])
    it = torch.where(torch.rand(n, L) < torch.where(kind > 0, .8, .35), cur, torch.randint(0, C, (n, L))); c = torch.where(torch.rand(n) < .5, b, torch.where(torch.rand(n) < .5, a, torch.randint(0, C, (n,))))
    ns = torch.randn(n, 3); y = (torch.rand(n) < torch.sigmoid(2.4*(c == b).float() - 1.4 + .8*ns[:, 0]*(c % 2*2 - 1) - .6*F.relu(ns[:, 1]))).float(); return it, kind, t, c, ns, y
class Block(nn.Module):
    def __init__(s, d, k, mixed, h=4):                      # k 个 NS Token；mixed=True 时它们各有一套 QKV 与 FFN，S Token 共用一套
        super().__init__(); s.k, s.h, s.m = k, h, k + 1 if mixed else 1; f = lambda a, b: nn.Parameter(torch.randn(s.m, a, b)/a**.5); s.q, s.f1, s.f2 = f(d, 3*d), f(d, 2*d), f(2*d, d); s.n1, s.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
    def lin(s, x, W):
        if s.m == 1: return x @ W[0]
        return torch.cat([x[:, :-s.k] @ W[0], torch.einsum("bkd,kde->bke", x[:, -s.k:], W[1:])], 1)
    def forward(s, x, mask):
        B, L, d = x.shape; q, k, v = s.lin(s.n1(x), s.q).view(B, L, 3, s.h, -1).permute(2, 0, 3, 1, 4); x = x + F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B, L, d); return x + s.lin(F.gelu(s.lin(s.n2(x), s.f1)), s.f2)
class One(nn.Module):
    def __init__(s, order="time", mixed=True, causal=True, d=32):
        super().__init__(); s.o_, s.c_ = order, causal; s.e, s.kd, s.pos = nn.Embedding(12, d), nn.Embedding(2, d), nn.Embedding(40, d); s.g = nn.ModuleList([nn.Embedding(12, d)] + [nn.Linear(1, d) for _ in range(3)]); s.b = nn.ModuleList(Block(d, 4, mixed) for _ in range(2)); s.out = nn.Linear(d, 1)
    def forward(s, it, kind, t, c, ns):
        key = t if s.o_ == "time" else kind.float()*2 + t; j = key.argsort(1); x = s.e(it.gather(1, j)) + s.kd(kind.gather(1, j)); n = torch.stack([s.g[0](c)] + [s.g[i + 1](ns[:, i:i+1]) for i in range(3)], 1); x = torch.cat([x, n], 1); L = x.shape[1]; x = x + s.pos(torch.arange(L))
        m = torch.ones(L, L, dtype=torch.bool); m = m.tril() if s.c_ else m
        for b in s.b: x = b(x, m)
        return s.out(x[:, -4:].mean(1))[:, 0]
class Two(One):                                              # 两段式：先把序列压成一个向量（不看候选），再与其他特征一起过 MLP
    def __init__(s, d=32): super().__init__(d=d); s.mlp = nn.Sequential(nn.Linear(5*d, 96), nn.GELU(), nn.Linear(96, 1))
    def forward(s, it, kind, t, c, ns):
        j = t.argsort(1); x = s.e(it.gather(1, j)) + s.kd(kind.gather(1, j)); n = torch.stack([s.g[0](c)] + [s.g[i + 1](ns[:, i:i+1]) for i in range(3)], 1); z = torch.cat([x, torch.zeros_like(n)], 1) + s.pos(torch.arange(34)); m = torch.ones(34, 34, dtype=torch.bool).tril()
        for b in s.b: z = b(z, m)
        return s.mlp(torch.cat([z[:, 29:30], n], 1).flatten(1))[:, 0]
def auc(p, y): r = p.argsort().argsort().float() + 1; n1 = y.sum(); return ((r[y > 0].sum() - n1*(n1 + 1)/2)/(n1*(len(y) - n1))).item()
def run(seed, steps=600, two=False, **o):
    torch.manual_seed(seed); m = Two() if two else One(**o); opt = torch.optim.AdamW(m.parameters(), 2e-3)
    for s in range(steps): *x, y = data(256); l = F.binary_cross_entropy_with_logits(m(*x), y); opt.zero_grad(); l.backward(); opt.step()
    torch.manual_seed(99); *x, y = data(8000)
    with torch.no_grad(): return auc(m(*x), y), sum(p.numel() for p in m.parameters())
for name, o in {"按时间交错": {}, "NS 共用参数": dict(mixed=False), "先压缩再交叉": dict(two=True)}.items(): print(name, *run(0, steps=250, **o), flush=True)   # AUC，参数量
```

训练 600 步，3 个随机种子平均：

| 设置 | AUC | 参数量 |
| --- | --- | --- |
| **按时间交错，NS 专属参数，因果掩码** | **0.783** | 7.4 万 |
| 按行为类型排列 | 0.767 | 7.4 万 |
| NS 共用参数 | 0.779 | 1.7 万 |
| 全注意力 | 0.781 | 7.4 万 |
| 先把序列压成一个向量，再与其他特征交叉 | 0.774 | 9.0 万 |

怎么读：

- **按时间交错比按类型排列高 0.016**，是几项改动中影响最大的。只有交错之后，“哪些行为发生在兴趣变化之后”才一目了然。
- **因果与全注意力没有差别**，与论文一致。放弃双向不损失精度，却换来了缓存。
- NS 共用参数只低 0.004，参数却少了四分之三。这里只有 4 个 NS，真实系统的特征差别更大。
- 统一建模比两段式高 0.009。但上面的代码为了跑得快只训练 250 步，那时**两段式反而领先**（0.753 对 0.736）。统一模型要学的更多，训练不足时看不到好处。

## 实验结论

- 离线对 DCNv2+DIN 基线：OneTrans-L 的点击 AUC +1.53%，转化 AUC +1.14%。
- 计算量相近时（2.64 对 2.51 TFLOPs），小版本胜过“RankMixer + Transformer”的分离方案，说明**统一建模本身有价值**，不只是因为模型更大。
- 线上信息流：人均订单 +4.351%，GMV +5.685%，p99 延迟反而下降 3.91%。
- 大版本 3.3 亿参数，p99 延迟 13.2 毫秒，基线为 13.6 毫秒。

### 消融（相对 OneTrans-S 的变化，单位 %）

| 改动 | 点击 AUC | 点击 UAUC | 转化 AUC | 转化 UAUC | 参数量 |
| --- | --- | --- | --- | --- | --- |
| NS 用人工分组 | −0.10 | −0.30 | −0.12 | −0.10 | 7800 万 |
| 按意图排列，不用时间戳 | −0.09 | −0.22 | −0.20 | −0.21 | 9100 万 |
| 按意图排列，并去掉 `[SEP]` | −0.13 | −0.32 | −0.29 | −0.33 | 9100 万 |
| NS 共用参数 | −0.15 | −0.29 | −0.14 | −0.29 | 2400 万 |
| 全注意力 | 0.00 | +0.01 | −0.03 | +0.06 | 9100 万 |
| 去掉金字塔 | −0.05 | +0.06 | −0.04 | −0.42 | 9200 万 |

- 按意图排列时，再去掉最不起眼的 `[SEP]`，转化 AUC 从 −0.20% 进一步掉到 −0.29%。边界不清楚，模型会把一条序列的末尾和另一条的开头当成连续行为。
- NS 专属参数把参数量从 2400 万提高到 9100 万，换来 0.15%。
- 各项差别都在 0.3% 以内，**统一输入这件事本身**比任何一项细节都重要。

### 与分离方案比较

点击 AUC 相对 DCNv2+DIN 的提升：

| 方案 | 提升 |
| --- | --- |
| RankMixer + DIN | +0.27% |
| RankMixer + LONGER | +0.49% |
| RankMixer + Transformer | +0.57% |
| **OneTrans-S**（6 层，宽 256，2.64 TFLOPs） | +1.13% |
| **OneTrans-L**（8 层，宽 384，8.62 TFLOPs） | +1.53% |

### 工程优化各省多少

| 手段 | 效果 |
| --- | --- |
| 金字塔 | 训练时间 −28.7%，显存 −42.6% |
| KV 缓存 | p99 延迟 −29.6%，推理显存 −52.9% |
| FlashAttention | 训练时间 −50.1% |
| 半精度推理 | p99 延迟 −69.1% |

单项最大的收益来自半精度，而不是结构设计。商城场景人均订单 +2.577%、GMV +3.670%；冷启动商品的订单 +13.59%，这一项的提升最突出。

## 对比

| | [HSTU](hstu.md) | [RankMixer](rankmixer.md) | OneTrans |
| --- | --- | --- | --- |
| 行为序列 | 核心 | 先由别的模块压缩 | 直接输入 |
| 非序列特征 | 较弱 | 核心 | 作为 NS-Token |
| 混合方式 | 门控注意力 | 重排 | 标准因果注意力 |

对“宽表 + 事件流”的双流设想，OneTrans 提供了一个直接模板：事件流作 S-Token，面板语义组作 NS-Token。预测任务没有多个候选，缓存的好处会小一些，但增量更新历史的好处仍在。

## 注意

论文中全注意力与因果注意力效果相近，选择因果是为了缓存。

## 在谱系中的位置

专属参数的想法与 [RankMixer](rankmixer.md) 一致；统一序列的想法可对照 [HSTU 与 ULTRA-HSTU](hstu.md)。

## 自测

1. 如果 S-Token 可以看到候选物品，缓存为什么会失效？
2. NS-Token 之间也用因果掩码，会不会让排在前面的 NS 看不到后面的？
3. 用户新增 10 条行为时，金字塔结构的缓存能直接续用吗？

<details>
<summary>参考答案</summary>

1. S 侧的键和值会随候选物品变化，每个候选都要重算一遍，缓存就没有可复用的内容。
2. 会。论文实测与全互看效果相近。可以把最终读出放在最后一个 NS，或让多层堆叠来弥补。
3. 不能完全照搬。每层“最近的 $L_l$ 个”会随新行为整体后移，要么允许边界稍有偏差，要么重算受影响的部分。实现增量更新时要单独验证数值误差。

</details>

## 参考资料

- 论文：[arXiv:2510.26104](https://arxiv.org/html/2510.26104)

---

上一篇：[RankMixer](rankmixer.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[FAT](fat.md)
