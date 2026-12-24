# Alibaba LUM：三步式大用户模型

> **一句话**：先生成式预训练，再用“条件提问”取出用户兴趣，最后作为特征喂给原有排序模型。

- 家族：用户行为
- 时间：2025
- 原文：[arXiv:2502.08309](https://arxiv.org/html/2502.08309)

## 要解决什么问题

端到端生成式推荐扩展性好，但很难满足线上延迟，也用不上积累多年的特征工程。

## 图解

```mermaid
flowchart TB
    subgraph S1["第一步：构建知识"]
        SEQ["条件, 物品, 条件, 物品 …"] --> AR["自回归 Transformer"]
        AR --> NCE["在条件位置<br/>预测下一个物品<br/>InfoNCE"]
    end
    subgraph S2["第二步：查询知识"]
        Q["条件提问<br/>例：搜索场景 + 关键词"] --> U["用户在该条件下的兴趣向量"]
    end
    subgraph S3["第三步：使用知识"]
        D["传统排序模型"] --> Y["点击率"]
    end
    NCE --> Q
    U -->|"作为固定特征<br/>和相似度特征"| D
```

## 三步走，逐步拆解

### 1. 第一步：知识构建

序列写成 $\{c_1,i_1,c_2,i_2,\dots\}$。条件 $c$ 可以是场景编号、搜索词、时间等，物品 $i$ 包含物品的各种特征。损失只加在条件位置上：

```math
L=-\sum_k \log\frac{\exp(\mathrm{sim}(o_{c_k},e_{i_k}))}{\exp(\mathrm{sim}(o_{c_k},e_{i_k}))+\sum_{n\in \mathrm{Neg}}\exp(\mathrm{sim}(o_{c_k},e_n))}
```

$o_{c_k}$ 是条件位置的输出。物品上亿，因此用批内负样本代替全量 Softmax。短序列会打包成一条，减少填充。

**条件位置和物品位置在学不同的分布**。交替序列的联合概率可以拆成

```math
p(c_1,i_1,c_2,i_2,\dots)=\prod_k \underbrace{p(c_k\mid \text{过去})}_{\text{用户会去哪个场景}}\;\underbrace{p(i_k\mid c_k,\text{过去})}_{\text{在该场景会选什么}}
```

LUM 只训练后一项，因此推理时可以**自己指定** $c_k$，去问还没有发生的场景。

**不写条件会怎样**。没有条件 Token，模型只能给出按场景概率混合后的答案：

```math
p(i\mid\text{过去})=\sum_c p(c\mid\text{过去})\,p(i\mid c,\text{过去})
```

用户在四个场景各有所好，混合之后就成了一个哪里都不突出的平均兴趣。混合无法事后拆开，所以条件必须在预训练时写进序列。

**打包省了多少**。用户历史长短悬殊，按上限 4096 填充会浪费大部分计算。LUM 把几位用户的短序列首尾相接放进同一行，用掩码隔开。

[▶ 动图：填充与打包](../../demos/ub-packing.html)

1. 典型长度是上限的 15%：36 位用户放进 7 行，有效位置 91%，省下 81% 的计算。
2. 取消打包，要用 36 行，有效位置只有 18%。
3. 典型长度提高到 50%，只能省 36%。先按长度从大到小排好再放，用 21 行，省 42%。

论文中预训练时间从 151 小时降到 26 小时。实现时两处容易出错：位置编号要在每位用户开头重新从 0 开始，掩码要按用户分块。

### 2. 第二步：知识查询

同一段历史后面接不同的条件，就得到不同的兴趣向量：“在首页会点什么”“搜索连衣裙时会点什么”。

**分组查询**：历史只编码一次，多个查询并排放在后面，用掩码让它们互相看不见。论文报告推理因此加速 78%。

[▶ 动图：条件决定问出什么](../../demos/ub-lum-query.html)

1. 同一段历史，查询“首页”得到服饰，“搜索”得到数码，“直播”得到食品。
2. 把场景匹配强度调到 0，三个场景的答案都变成服饰。条件若没有在预训练中学会，就只是摆设。
3. 时间衰减调到 0.5，“直播”的答案变成服饰，因为早先的直播行为几乎被忽略，近期的占了上风。

[▶ 动图：LUM 的分组查询掩码](../../demos/ub-lum-mask.html)

1. 历史 8 个 Token、4 个查询。分开问需要 180 个注意力格，并排问只要 72 个。
2. 每个查询与单独提问的差别都是 0。
3. 勾选“改用普通因果掩码”，从第二个查询开始结果就不一样了。这种错误不会报错，只会让线上线下不一致。

### 3. 第三步：知识使用

- 把查询输出作为固定特征拼进排序模型。
- 计算它与目标物品的相似度，作为一个强特征。

大模型的参数在这一步不更新，排序模型保留原来的全部特征工程。

### 4. 为什么不端到端

| | 端到端生成式 | LUM 三步式 |
| --- | --- | --- |
| 线上延迟 | 随模型变大 | 结果缓存，与大模型规模无关 |
| 已有特征 | 往往被迫舍弃 | 全部保留 |
| 更新频率 | 两部分必须同步 | 大模型可以更新得慢 |
| 目标一致性 | 好 | 中间向量不是为最终任务优化的 |

## 手算例子：分组查询的掩码

历史 $h_1,h_2$，查询 $q_1,q_2$，允许看到的位置（1 表示可见）：

| | $h_1$ | $h_2$ | $q_1$ | $q_2$ |
| --- | --- | --- | --- | --- |
| $h_1$ | 1 | 0 | 0 | 0 |
| $h_2$ | 1 | 1 | 0 | 0 |
| $q_1$ | 1 | 1 | 1 | 0 |
| $q_2$ | 1 | 1 | **0** | 1 |

最后一行的 0 是关键。普通因果掩码会让 $q_2$ 看到 $q_1$，两次提问就会互相影响。两个查询的位置编号也要相同，否则结果与单独提问不一致。

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F
C, V, L = 3, 60, 12                                             # 场景数、物品数、行为数

class LUM(nn.Module):
    def __init__(self, d=48):
        super().__init__(); self.c, self.i, self.pos = nn.Embedding(C, d), nn.Embedding(V, d), nn.Embedding(64, d)
        l = nn.TransformerEncoderLayer(d, 4, 96, 0., "gelu", batch_first=True, norm_first=True)
        self.t = nn.TransformerEncoder(l, 2, enable_nested_tensor=False)
    def tok(self, c, i): return torch.stack([self.c(c), self.i(i)], 2).flatten(1, 2)   # c1,i1,c2,i2...
    def loss(self, c, i):
        x = self.tok(c, i); n = x.shape[1]
        h = self.t(x + self.pos(torch.arange(n)), mask=nn.Transformer.generate_square_subsequent_mask(n))
        o = F.normalize(h[:, ::2], dim=-1) @ F.normalize(self.i.weight, dim=-1).T / 0.1     # 只取条件位置
        return F.cross_entropy(o.flatten(0, 1), i.flatten())
    def query(self, c, i, qs):                                   # qs: B, Q 个条件，一次算完
        x = torch.cat([self.tok(c, i), self.c(qs)], 1); n, Q = 2*c.shape[1], qs.shape[1]
        pos = torch.cat([torch.arange(n), torch.full((Q,), n)])  # 所有查询共用同一个位置
        vis = torch.ones(n+Q, n+Q).tril().bool(); vis[n:, n:] = torch.eye(Q).bool()          # 查询之间互不可见
        return self.t(x + self.pos(pos), mask=~vis)[:, n:]

def data(b):
    """每个用户在每个场景下偏好不同的物品类别（共 6 类，每类 10 个）。"""
    pref = torch.randint(0, 6, (b, C)); c = torch.randint(0, C, (b, L))
    return pref, c, pref.gather(1, c)*10 + torch.randint(0, 10, (b, L))

torch.manual_seed(0); m = LUM(); opt = torch.optim.Adam(m.parameters(), 3e-3)
for _ in range(400):
    _, c, i = data(128); l = m.loss(c, i); opt.zero_grad(); l.backward(); opt.step()
with torch.no_grad():
    pref, c, i = data(1000); qs = torch.arange(C).expand(1000, -1)
    allq = m.query(c, i, qs); one = torch.cat([m.query(c, i, qs[:, j:j+1]) for j in range(C)], 1)
    print("分组查询与逐个查询一致", torch.allclose(allq, one, atol=1e-4))
    score = (F.normalize(allq, dim=-1) @ F.normalize(m.i.weight, dim=-1).T).view(1000, C, 6, 10).mean(-1)
    print("各场景偏好识别准确率", round((score.argmax(-1) == pref).float().mean().item(), 3), "（随机为 0.167）")
```

## 关键参数实验

6 种用户原型，每种在 4 个场景里各偏爱不同的一组物品，场景在序列中随机出现。预测最后一步的物品，指标是召回@5（共 40 个物品，乱猜为 0.125）。“错误条件”是查询时故意换成另一个场景。

```python
import torch, torch.nn as nn, torch.nn.functional as F
G = torch.Generator().manual_seed(5); FAV = torch.stack([torch.randperm(8, generator=G)[:4] for _ in range(6)])
def make(n, L=16):                                          # 6 种用户原型，每种在 4 个场景各偏爱一组物品（共 8 组，每组 5 个）；场景随机出现
    a, s = torch.randint(0, 6, (n,)), torch.randint(0, 4, (n, L)); g = FAV[a[:, None], s]; it = g*5 + torch.randint(0, 5, (n, L)); return s, torch.where(torch.rand(n, L) < .3, torch.randint(0, 40, (n, L)), it)
class LUM(nn.Module):
    def __init__(s, cond=True, d=48): super().__init__(); s.cond = cond; s.i, s.c, s.p = nn.Embedding(40, d), nn.Embedding(5, d), nn.Embedding(60, d); s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 96, 0., "gelu", batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
    def forward(s, sc, it):                                  # c1,i1,c2,i2,... 条件位置的输出预测紧随其后的物品
        c = s.c(sc if s.cond else torch.full_like(sc, 4)); z = torch.stack([c, s.i(it)], 2).flatten(1, 2) + s.p(torch.arange(2*sc.shape[1])); L = z.shape[1]; return s.enc(z, mask=torch.triu(torch.ones(L, L, dtype=torch.bool), 1))[:, 0::2]
def loss(m, sc, it, neg, cut):
    o = m(sc, it)[:, cut:]; y = it[:, cut:]
    if neg == 0: return F.cross_entropy((o @ m.i.weight.T).flatten(0, 1), y.flatten())
    o, y = o.flatten(0, 1), y.flatten(); j = torch.randint(0, len(y), (len(y), neg)); cnt = y.bincount(minlength=40).float()/len(y); lq = torch.log(cnt.clamp_min(1e-6)); s = torch.cat([(o*m.i(y)).sum(1, keepdim=True), torch.einsum("bd,bnd->bn", o, m.i(y[j])) - lq[y[j]] + torch.log(torch.tensor(1./40))], 1)
    s[:, 1:] = s[:, 1:].masked_fill(y[j] == y[:, None], -1e9); return F.cross_entropy(s, torch.zeros(len(y), dtype=torch.long))
def run(seed, cond=True, neg=0, steps=600):
    torch.manual_seed(seed); m = LUM(cond); opt = torch.optim.Adam(m.parameters(), 2e-3)
    for _ in range(steps): l = loss(m, *make(64), neg, 0); opt.zero_grad(); l.backward(); opt.step()
    torch.manual_seed(50); sc, it = make(2000)
    with torch.no_grad(): o = m(sc, it)[:, -1] @ m.i.weight.T; r = (o.topk(5, 1).indices == it[:, -1:]).any(1).float().mean().item(); w = m((sc + torch.cat([torch.zeros(2000, 15, dtype=torch.long), torch.ones(2000, 1, dtype=torch.long)], 1)) % 4, it)[:, -1] @ m.i.weight.T
    return r, (w.topk(5, 1).indices == it[:, -1:]).any(1).float().mean().item()
for name, o in {"带条件": {}, "不带条件": dict(cond=False), "每个位置 4 个负样本": dict(neg=4)}.items(): print(name, [round(v, 3) for v in run(0, steps=400, **o)])   # 正确条件、错误条件
```

训练 600 步，3 个随机种子平均：

| 设置 | 正确条件 | 错误条件 |
| --- | --- | --- |
| **带条件** | **0.522** | 0.119 |
| 不带条件 | 0.204 | 0.204 |
| 带条件，每个位置 4 个负样本 | 0.480 | 0.119 |
| 带条件，16 个负样本 | 0.530 | 0.117 |
| 带条件，128 个负样本 | 0.524 | 0.116 |

怎么读：

- **条件把召回从 0.204 提高到 0.522**，而 70% 的物品来自偏好组，上限约为 0.7，已经拿到大部分。
- **条件填错，比不填更糟**，0.119 与乱猜相当。模型忠实地回答了另一个问题。上线前要核对查询用的场景编号与训练时的含义是否一致。
- **负样本不必太多**。4 个略差，16 个就与全量 Softmax 打平。这里只有 40 个物品；物品上亿时需要更多，还要校正热门物品被抽中过多的问题，见 [PinnerFormer](pinnerformer.md)。

## 实验结论

| 场景 | 结果 |
| --- | --- |
| 工业排序 AUC | 0.7514，线上模型 0.7338，提升 0.0176 |
| 加到 DIN、DIEN、SIM、TWIN 上 | Amazon Books 提升 0.0053–0.0176，另两个公开数据集最小的提升只有 0.0016 |
| 公开数据 Amazon Books | 0.6727，HSTU 为 0.6712，差距很小 |
| 线上 | 点击率 +2.9%，每千次展示收入 +1.2% |

- 性能随模型规模增长到 70 亿参数仍在提升，线上延迟保持不变。
- 公开小数据集上的优势不明显，它的长处在于大规模工业数据和丰富的条件信息。

### 公开数据（AUC）

| 模型 | ML-1M | ML-20M | Amazon Books |
| --- | --- | --- | --- |
| SASRec | 0.7295 | 0.7166 | 0.6699 |
| HSTU | 0.7533 | 0.7463 | 0.6712 |
| DIN | 0.7455 | 0.7299 | 0.6139 |
| SIM | 0.7579 | 0.7341 | 0.6551 |
| TWIN | 0.7539 | 0.7331 | 0.6538 |
| **LUM** | **0.7615** | **0.7483** | **0.6727** |

### 工业数据的消融（AUC）

| 版本 | AUC |
| --- | --- |
| 线上排序模型 | 0.7338 |
| HSTU 端到端 | 0.7334 |
| 去掉条件 Token | 0.7416 |
| 只用查询输出作特征，不算相似度 | 0.7402 |
| **完整 LUM** | **0.7514** |
| 每位用户多个条件一起查 | 0.7545 |

- **相似度特征贡献了一多半**（0.7402 到 0.7514）。只把向量拼进去，排序模型要自己学会怎样与物品比较。
- **条件贡献 0.0098**，与上面小实验的方向一致。
- 端到端的 HSTU 与线上模型打平，说明丢掉已有特征的损失抵消了生成式的收益。

**规模规律**。召回与参数量 $P$、序列长度 $L$ 近似满足 $R=0.0068\log P+0.1741$ 与 $R=0.0147\log L+0.2326$。加长序列比加大参数更划算。

**代价**。端到端版本的推理比 LUM 慢 12 到 98 倍。分组查询把全量推理从 17 小时缩短到 3.6 小时。预训练时没有出现过的新场景怎样提问，论文没有解决。

## 迁移到用户预测任务

“条件提问”很适合多任务复用：把任务描述当作条件，例如“预测未来 4 周的活跃度”“预测对流量包的兴趣”，一份骨干服务多个下游。前提是预训练时就见过类似的条件，否则模型没有学过怎样回答。

## 注意

论文报告线上点击率提升 2.9%。结构刻意保持朴素，重点是范式。

## 在谱系中的位置

预训练与下游解耦的思路可对照 [NuFormer](nuformer.md) 2.0 的后期融合。

## 自测

1. 为什么不在物品位置也计算损失？
2. 大模型每周更新一次，排序模型每天更新，会出现什么问题？
3. 如果想预测“下周会不会流失”，能不能直接把它当作一个新条件去问？

<details>
<summary>参考答案</summary>

1. 物品位置要预测的是下一个条件，也就是用户接下来进入什么场景。论文关心的是给定条件下选什么物品，所以只在条件位置计损失。
2. 大模型更新后查询向量的含义会整体变动，排序模型还按旧含义使用。需要同时缓存新旧两版、逐步切换，或对向量做版本间对齐，见 [规模规律](scaling-laws.md) 中的表示漂移。
3. 不能指望零样本有效。模型只学过“场景到物品”的回答方式，没有见过这种条件。应在预训练或微调中加入同类条件和目标。

</details>

## 参考资料

- 论文：[arXiv:2502.08309](https://arxiv.org/html/2502.08309)
- 相关工作 HSTU 与 [官方代码](https://github.com/meta-recsys/generative-recommenders)，可用作第一步的骨干参考

---

上一篇：[HSTU 与 ULTRA-HSTU](hstu.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[Huawei GTS-LUM](gts-lum.md)
