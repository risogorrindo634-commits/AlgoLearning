# Huawei GTS-LUM：电信大用户模型

> **一句话**：把行为文本、关系图和资费表格先对齐融合，再交给小型语言模型建模用户序列。

- 家族：用户行为
- 时间：2025-04
- 原文：[arXiv:2504.06511](https://arxiv.org/html/2504.06511v1)

## 要解决什么问题

电信用户的信息分散在三种形态里：行为流水、用户属性表、行为之间的共现关系。单一编码器难以兼顾。

## 图解

```mermaid
flowchart TB
    B["行为文本"] --> SID["语义 ID<br/>文本向量 + 谱聚类建树"]
    G["行为共现图"] --> N2V["Node2Vec"]
    TB["套餐、终端等表格"] --> TG["TableGPT2"]
    SID --> QF
    N2V & TG --> QF["Q-Former<br/>可学习查询做交叉注意力"]
    QF --> PR["线性映射"]
    TM["15 分钟时间片<br/>+ 语义描述，如“早高峰”"] --> LLM
    PR --> LLM["TinyLlama-1.1B<br/>因果解码"]
    TGT["目标行为放在最前"] --> LLM
    LLM --> U["末位向量 = 用户表示"]
```

## 五个设计，逐个拆解

### 1. 语义 ID 怎样得到

1. 用 BGE-M3 把每种行为的文字描述变成向量。
2. 计算两两相似度，得到邻接矩阵。
3. 反复做谱聚类，形成一棵树。
4. 从根到叶的路径就是编号，例如 `3-1-4`。

“看短视频”和“看直播”可能共享前缀 `3-1`，模型见过一个，对另一个也有概念。普通编号没有这个好处。

[▶ 动图：语义 ID 的层级聚类](../../demos/ub-semantic-id.html)

1. 播放 3 层二分。“看短视频”是 1-1-1，“看直播”是 1-1-2，前两位相同；“打车”是 2-2-1，第一位就不同。
2. 层数减到 1，只剩两个编号，8 种行为共用一个，太粗。层数加到 4，几乎每个行为都有独立编号，共享又变少。
3. 分支数改为 4，两层就能分完。分支多、层数少，每一位的含义更具体，但前缀共享的机会减少。

**谱聚类在算什么**。把相似度矩阵 $A$ 看成一张图，想切成几块，使块间的边尽量少、每块又不能太小。这个离散问题很难，放宽成连续问题后，解就是归一化矩阵

```math
\tilde A=D^{-1/2}AD^{-1/2},\qquad D=\operatorname{diag}(A\mathbf 1)
```

的前几个特征向量。用这些特征向量当新坐标，再做一次普通 K-means。与直接对文本向量做 K-means 相比，它看的是**连通关系**：两个行为不直接相似，但有许多共同的邻居，也会分到一起。

### 2. 时间怎样输入

- 一天切成 96 个 15 分钟时间片，同一片内的行为共用时间编号。
- 每片附带文字描述，例如“工作日，早高峰”。
- 不同时间片之间插入 `[SEP]`。

用文字描述时间，是为了利用语言模型已有的常识：它知道早高峰意味着通勤。

[▶ 动图：时间片与目标位置](../../demos/ub-slots.html)

1. 默认 15 分钟一片，9 个行为落在 6 片，共 21 个 Token。
2. 改成 5 分钟，每个行为自成一片，Token 增加到 27 个；改成 240 分钟则只剩 4 片，相隔几小时的行为混在一起。
3. 取消“目标放最前”，历史行为就看不到目标，但计算结果可以给多个目标共用。

### 3. Q-Former：把多种来源压成固定数量的向量

一组可学习的查询向量通过交叉注意力读取图嵌入、表格嵌入，再与语义 Token 做自注意力。不管来源有多少，输出始终是固定个数，语言模型的输入长度因此可控。这一设计来自图文模型 BLIP-2。

**压缩会不会丢信息**。 $q$ 个查询读 $n$ 个输入，每个查询输出一个加权平均。计算量是 $O(qn)$，而后面语言模型每层的注意力从 $O(n^2)$ 变成 $O(q^2)$。输入里若有 $G$ 团不同内容， $q<G$ 时必有两团被混进同一个平均里。

[▶ 动图：Q-Former 的固定查询](../../demos/ub-qformer.html)

1. 4 个查询读 40 个 Token，语言模型的输入缩短到十分之一，丢失 1.8%。
2. 只用 2 个查询，丢失 21.6%。加到 8 个，丢失 0.7%，再加意义不大，因为输入里只有 5 团内容。
3. 输入加到 80 个 Token，4 个查询丢失 3.2%。语言模型的开销完全不变。
4. 注意力尖锐程度降到 1，丢失升到 10.6%：每个查询都在平均所有内容，彼此没有分工。

### 4. 目标行为放最前

普通做法把候选放在末尾，历史行为编码时看不到它。GTS-LUM 放在开头，因果掩码下每个历史行为都能“带着问题读历史”。代价是历史编码依赖目标，**无法在多个候选之间共享缓存**，与 [OneTrans](onetrans.md) 的选择正好相反。

### 5. 训练

阶段一训练 Q-Former 做跨模态对齐；阶段二用对比学习，下一行为为正样本，批内其他用户的目标为负样本。阶段二冻结语言模型，只训练 Q-Former 和投影层。论文报告的实验只覆盖阶段二。

## 手算例子：时间片编码

用户行为：8:03 刷新闻、8:10 看视频、12:20 点外卖。

- 时间片： $8{:}03\to 32$， $8{:}10\to 32$， $12{:}20\to 49$。
- 序列：`[工作日早高峰] 新闻 视频 [SEP] [工作日午间] 外卖`

前两个行为在同一片内，模型不强调它们的先后，只知道“同时段发生”。这减少了无意义的顺序噪声。

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

slot = lambda h, m: (h*60 + m)//15
print("时间片", slot(8, 3), slot(8, 10), slot(12, 20))

def semantic_ids(emb, depth=2, branch=2):
    """简化的层级语义 ID：每层按主方向二分（对应谱聚类建树）。"""
    ids = [[] for _ in emb]
    def split(idx, d):
        if d == 0 or len(idx) < branch: return
        z = emb[idx] - emb[idx].mean(0); side = (z @ torch.linalg.svd(z, full_matrices=False).Vh[0]) > 0
        for b in (0, 1):
            sub = [i for i, s in zip(idx, side.tolist()) if s == bool(b)]
            for i in sub: ids[i].append(b)
            split(sub, d-1)
    split(list(range(len(emb))), depth); return ids

torch.manual_seed(0)
centers = torch.tensor([[5., 5], [5., 3], [-5., 5], [-5., 3]]); emb = centers.repeat_interleave(2, 0) + 0.1*torch.randn(8, 2)
print("语义 ID", semantic_ids(emb))                          # 相近的行为共享前缀

class QFormer(nn.Module):
    """任意多个来源 -> 固定 nq 个向量。"""
    def __init__(self, d=32, nq=4, h=4):
        super().__init__(); self.q = nn.Parameter(torch.randn(1, nq, d)*.1)
        self.ca, self.sa = (nn.MultiheadAttention(d, h, batch_first=True) for _ in range(2)); self.o = nn.Linear(d, 64)
    def forward(self, src, sem):
        q = self.q.expand(len(src), -1, -1); q = q + self.ca(q, src, src, need_weights=False)[0]
        z = torch.cat([q, sem], 1); z = z + self.sa(z, z, z, need_weights=False)[0]
        return self.o(z[:, :q.shape[1]])
qf = QFormer()
print(qf(torch.randn(2, 3, 32), torch.randn(2, 5, 32)).shape, qf(torch.randn(2, 50, 32), torch.randn(2, 5, 32)).shape)

# 时间信息的作用：同样的行为，发生时段不同，含义不同
def data(b, n=10):
    a, t = torch.randint(0, 5, (b, n)), torch.randint(0, 96, (b, n))
    return a, t, ((a == 0) & (t < 32)).sum(1).ge(1).float()  # 只有凌晨到清晨的行为 0 才是信号
def run(use_t):
    torch.manual_seed(0); ea, et, f = nn.Embedding(5, 32), nn.Embedding(96, 32), nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, 32)); o = nn.Linear(32, 1)
    ps = [p for m in (ea, et, f, o) for p in m.parameters()]; opt = torch.optim.Adam(ps, 3e-3)
    g = lambda a, t: o(f(ea(a) + (et(t) if use_t else 0)).amax(1))[:, 0]
    for _ in range(500):
        a, t, y = data(256); l = F.binary_cross_entropy_with_logits(g(a, t), y); opt.zero_grad(); l.backward(); opt.step()
    a, t, y = data(5000); return round(((g(a, t) > 0) == y).float().mean().item(), 3)
print("有时间片", run(True), " 无时间片", run(False))
```

## 关键参数实验

点击概率取决于“历史中与目标同类、并且发生在相同时段的行为有几次”。模型必须同时匹配类别与时段，再数次数。指标是 AUC。

```python
import torch, torch.nn as nn, torch.nn.functional as F
def data(n, L=24, C=10):                                     # 点击概率取决于：历史中与目标同类、且发生在相同时段的行为有几次
    h, s = torch.randint(0, C, (n, L)), torch.randint(0, 6, (n, L)); c, now = torch.randint(0, C, (n,)), torch.randint(0, 6, (n,))
    same = torch.rand(n, L) < .3; h = torch.where(same, c[:, None], h)
    k = ((h == c[:, None]) & (s == now[:, None])).float().sum(1); return h, s, c, now, (torch.rand(n) < torch.sigmoid(1.6*(k - 1.2))).float()
class Net(nn.Module):
    def __init__(s, where="front", time="slot", d=32):
        super().__init__(); s.where, s.time = where, time; s.e, s.t, s.p = nn.Embedding(10, d), nn.Embedding(6, d), nn.Embedding(40, d); s.cls = nn.Parameter(torch.zeros(1, 1, d)); s.mark = nn.Parameter(torch.randn(1, 1, d)*.3)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 64, 0., "gelu", batch_first=True, norm_first=True), 2, enable_nested_tensor=False); s.o = nn.Sequential(nn.Linear(2*d, 32), nn.GELU(), nn.Linear(32, 1))
    def forward(s, h, sl, c, now):
        x = s.e(h) + (s.t(sl) if s.time == "slot" else 0); g = (s.e(c) + (s.t(now) if s.time == "slot" else 0))[:, None] + s.mark; q = s.cls.expand(len(h), -1, -1)
        seq = {"front": [g, x, q], "end": [x, g], "late": [x, q]}[s.where]; z = torch.cat(seq, 1); L = z.shape[1]; z = z + s.p(torch.arange(L))*(s.time != "none")
        z = s.enc(z, mask=torch.triu(torch.ones(L, L, dtype=torch.bool), 1))[:, -1]; return s.o(torch.cat([z, g[:, 0]], 1))[:, 0]
def auc(p, y): r = p.argsort().argsort().float() + 1; n1 = y.sum(); return ((r[y > 0].sum() - n1*(n1 + 1)/2)/(n1*(len(y) - n1))).item()
def run(seed, steps=700, **o):
    torch.manual_seed(seed); m = Net(**o); opt = torch.optim.Adam(m.parameters(), 2e-3)
    for _ in range(steps): *x, y = data(256); l = F.binary_cross_entropy_with_logits(m(*x), y); opt.zero_grad(); l.backward(); opt.step()
    torch.manual_seed(99); *x, y = data(6000)
    with torch.no_grad(): return auc(m(*x), y)
for name, o in {"目标在前": {}, "目标在后": dict(where="end"), "只有位置": dict(time="pos")}.items(): print(name, round(run(0, steps=500, **o), 3))
```

训练 700 步，3 个随机种子平均：

| 设置 | AUC |
| --- | --- |
| 目标在前，有时间片 | 0.745 |
| **目标在后，有时间片** | **0.817** |
| 目标不进序列，只在输出层相遇 | 0.715 |
| 目标在前，只有位置编号，没有时间片 | 0.593 |

怎么读：

- **时间信息决定成败**。去掉时间片，AUC 从 0.745 降到 0.593。规律本身依赖时段时，再好的结构也补不回来。
- **目标与历史早相遇更好**，两种进序列的做法都高于 0.715。
- **这里目标放最后更好，与论文相反**。放最后时，目标可以直接对全部历史做一次匹配，一层就够。放最前时，历史先各自读取目标，再由末尾的 Token 汇总，需要两步。论文的 11 亿参数模型层数多，历史逐层带着目标编码能学到更复杂的关系。小模型不要照搬这一条，两种都试。

## 实验结论

| 模型 | R@5 | NDCG@5 |
| --- | --- | --- |
| **GTS-LUM** | **4.94** | **4.56** |
| HLLM-1B | 3.89 | 3.22 |
| GTS-LUM 去掉时间戳处理 | 2.02 | – |

数据约 19.4 万训练用户、1.9 万测试用户，跨度 3 个月，任务是推荐 OTT 业务。

### 论文的三组消融（R@5）

| 改动 | R@5 |
| --- | --- |
| **完整 GTS-LUM** | **4.94** |
| 时间：全部去掉 | 2.02 |
| 时间：换成文字嵌入 | 3.36 |
| 时间：换成年月日分量嵌入 | 3.47 |
| 时间：换成位置编码 | 4.09 |
| Q-Former 输入：不用 Q-Former | 4.34 |
| Q-Former 输入：文本加业务编号 | 4.09 |
| Q-Former 输入：业务编号嵌入加文本 | 4.73 |
| 对照：HSTU 10 亿 | 2.09 |

目标位置的消融在 2 万用户的子集上进行：不放目标 3.13，放最后 3.43，**放最前 3.78**。

- 位置编码（4.09）比文字时间（3.36）更好。把时间写成文字并不天然占优，优势来自分片、文字描述和分隔符的组合。
- 用编号替换语义信息后，Q-Former 反而不如没有（4.09 对 4.34）。它的价值取决于喂给它什么。

## 读这篇论文时要保留的疑问

- **没有与提升树对比**，也没有流失、降档类任务。不能据此推断它在表格型预测上有优势。
- 去掉时间后效果降到不足一半，降幅异常大。可能时间确实关键，也可能模型的其他部分高度依赖这套格式，论文没有进一步区分。
- 数据规模不大，10 亿级语言模型是否必要，没有和小型主干做同等对比。

对自己的项目，最值得先试的不是整套架构，而是**时间片加语义描述**这一条，成本低，且容易做单因素消融。

## 注意

消融中去掉时间戳处理后，R@5 从 4.94 降到 2.02。论文只评测了 OTT 业务推荐，没有流失任务，也没有与强提升树对比。

## 在谱系中的位置

时间信息的重要性可与 [时间间隔编码与目标解耦（TIN / TdPE）](time-interval.md) 互相印证。

## 自测

1. 目标放在最前和放在最后，历史行为的编码有什么不同？
2. 去掉时间戳处理后 R@5 从 4.94 降到 2.02。要确认“时间确实关键”，还应补哪些对照？
3. 一个行为的文字描述写得很含糊，语义 ID 会出什么问题？

<details>
<summary>参考答案</summary>

1. 放在最前，因果掩码下每个历史行为都能看到目标，编码会带上目标信息。放在最后则只有末位能同时看到两边。
2. 例如只保留分隔符、只保留文字描述、把时间片随机打乱、换成普通时间嵌入。这样才能区分是时间信息本身有用，还是输入格式变化破坏了模型。
3. 它会被聚到错误的分支，与不相干的行为共享前缀，反而传递错误的知识。描述质量直接决定编号质量。

</details>

## 参考资料

- 论文：[arXiv:2504.06511](https://arxiv.org/html/2504.06511v1)
- Q-Former 出处 BLIP-2：[arXiv:2301.12597](https://arxiv.org/abs/2301.12597)
- 对照模型 HLLM：[arXiv:2409.12740](https://arxiv.org/abs/2409.12740)

---

上一篇：[Alibaba LUM](lum.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[NuFormer](nuformer.md)
