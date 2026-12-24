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

## 实验结论

| 场景 | 结果 |
| --- | --- |
| 工业排序 AUC | 0.7514，线上模型 0.7338，提升 0.0176 |
| 加到 DIN、DIEN、SIM、TWIN 上 | 提升 0.0053–0.0176 |
| 公开数据 Amazon Books | 0.6727，HSTU 为 0.6712，差距很小 |
| 线上 | 点击率 +2.9%，每千次展示收入 +1.2% |

- 性能随模型规模增长到 70 亿参数仍在提升，线上延迟保持不变。
- 公开小数据集上的优势不明显，它的长处在于大规模工业数据和丰富的条件信息。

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
