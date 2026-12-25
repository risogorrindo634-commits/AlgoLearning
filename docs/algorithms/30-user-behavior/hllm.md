# HLLM：让大语言模型读懂商品，再读懂人

> **一句话**：先用一个大语言模型把每件商品的文字读成一个向量，再用另一个大语言模型读这串向量，预测下一件。商品不再是一个随机编号，新品第一天就有意义。

- 家族：用户行为
- 时间：2024（字节跳动）
- 原文：[HLLM: Enhancing Sequential Recommendations via Hierarchical Large Language Models](https://arxiv.org/abs/2409.12740)

大语言模型做推荐有两条路。这一篇讲第一条：**当编码器**，输出向量，检索和排序的流程不变。第二条是让它直接写出推荐结果，见[语言模型直接推荐](llm-rec.md)。

## 要解决什么问题

[SASRec](sasrec.md) 一类模型给每件商品一个编号，再为编号学一个向量。这带来两个老问题：

- **冷启动**：新商品没有交互，向量就是随机数。
- **知识浪费**：模型不知道“登山杖”和“徒步鞋”有关，只能等足够多的人一起买过才学得到。

大语言模型已经从海量文本里学到了这些常识。最直接的用法是把用户历史写成一段话喂进去：50 件商品，每件 128 个 Token，就是 6400 个 Token。注意力的计算量与长度平方成正比，训练和上线都承受不起。

## 推导

### 第一步：拆成两层

HLLM 用两个独立的大语言模型：

1. **物品模型**：输入一件商品的标题、标签、描述，末尾加一个特殊标记 `[ITEM]`。取该位置最后一层的隐藏状态作为商品向量 $E$。
2. **用户模型**：输入一串商品向量 $E_1,\dots,E_n$，预测下一件的向量 $E'_{n+1}$。它**丢弃词嵌入表**，因为输入已经不是文字，但保留其余全部预训练权重。

[▶ 动图：先读懂每件商品，再读懂这个人](../../demos/hllm-flow.html)

1. 前 4 步逐件读商品，每段文字变成一组条形。第 5 步只读这 4 组条形，得到橙色的用户向量。
2. 最后一步给候选打分。第 3 件“登山 防水”从没卖过，却得分最高（0.95），因为它的文字和历史里的帐篷、徒步接近。
3. 把“越近越重要”调到 0，早年买过的煎锅分量变大，“登山 防水”的得分降到 0.86。

### 第二步：为什么省这么多

设历史有 $n$ 件商品，每件 $m$ 个 Token：

```math
\underbrace{(nm)^2}_{\text{摊平}}\quad\longrightarrow\quad\underbrace{n\,m^2}_{\text{每件内部}}+\underbrace{n^2}_{\text{商品之间}}
```

[▶ 动图：分层之后省了多少](../../demos/hllm-cost.html)

1. 默认 50 件、每件 128 个 Token，摊平要算 4096 万对，分层只要 82.2 万，约为 1/50。节省的倍数大致就是商品件数。
2. 第三步更关键：商品描述不随用户改变，向量可以在商品上架时算好存起来。线上只剩 2500 对，**与使用编号向量的模型完全相同**。
3. 代价是信息瓶颈。一件商品的全部含义被压进一个向量，用户模型再也看不到原文。

### 第三步：怎样训练

预测的是向量，不是词，所以用对比损失 InfoNCE。正样本是真正的下一件，负样本从其他用户那里抽：

```math
L_{gen}=-\sum_{j,i}\log\frac{e^{s(E'_{j,i},E_{j,i})}}{e^{s(E'_{j,i},E_{j,i})}+\sum_{k}e^{s(E'_{j,i},E_{j,i,k})}}
```

$s$ 是带可学习温度的相似度。这与[自监督三大范式](../00-foundations/ssl-paradigms.md)中的对比学习相同。

排序阶段要预测点击，再加一个分类损失，生成损失作为辅助：

```math
L_{dis}=\lambda L_{gen}+L_{cls}
```

候选放在哪里有两种选择。**早融合**把候选接在用户序列末尾一起读，更准，但每个候选都要重算；**晚融合**先算好用户向量，再与候选组合，便宜得多。论文上线用的是晚融合。

### 第四步：物品模型必须一起训练

一个很自然的想法是：语言模型已经很懂文字，冻结它，只取向量。论文的消融给出了否定的答案（Pixel200K，Recall@5）：

| 物品模型 | 用户模型 | Recall@5 |
| --- | --- | --- |
| 冻结 | 训练 | 0.588 |
| 训练 | 冻结 | 1.619 |
| 训练 | 训练 | **3.755** |
| 编号向量的 SASRec，同等规模 |  | 1.973 |

冻结的语言模型**连编号都不如**。语言模型的向量是为“接下来写什么词”服务的，两件商品在文字上相近，不代表会被同一个人买。

[▶ 动图：一件商品要卖多少次，编号才学得会](../../demos/hllm-cold.html)

1. 橙线是编号向量，从毫无信息开始，要约 48 次交互才追上冻结的文本。灰线是冻结的文本，起点好，但永远停在 0.50。
2. 蓝线是继续训练的文本：起点与灰线相同，之后随数据一起变好，**始终最低**。
3. 把“文本描述的偏差”降到 0.2，编号要 384 次才追得上，说明商品文字写得越好，优势越持久。

## 图解

```mermaid
flowchart LR
    subgraph IT["物品模型：商品上架时算一次"]
        T1["商品 1 的文字 + [ITEM]"] --> E1["向量 1"]
        T2["商品 2 的文字 + [ITEM]"] --> E2["向量 2"]
        T3["商品 n 的文字 + [ITEM]"] --> E3["向量 n"]
    end
    E1 --> U["用户模型<br/>没有词嵌入表"]
    E2 --> U
    E3 --> U
    U --> P["下一件的向量"]
    P -->|"内积检索"| R["召回"]
    P -->|"与候选组合"| K["排序"]
```

## 手算例子

两层都用平均代替，词向量只有两维（户外、厨房）：

- “登山 帐篷”： $[1,0]$ 与 $[1,0]$ 平均得 $[1,0]$。
- “平价 煎锅”： $[0,0]$ 与 $[0,1]$ 平均得 $[0,0.5]$。

最近一件权重 0.7，较早一件 0.3，且最近买的是帐篷，用户向量是 $0.7[1,0]+0.3[0,0.5]=[0.7,0.15]$。两个候选：

- 新品“登山 防水”向量 $[0.8,0]$，内积 $0.56$。
- “铸铁 煎锅”向量 $[0,0.95]$，内积 $0.14$。

InfoNCE 以新品为正样本、煎锅为负样本，损失为 $-\ln\frac{e^{0.56}}{e^{0.56}+e^{0.14}}=0.505$。

## 从零实现

大语言模型跑不动，但它带来的好处可以拆开验证。下面造 3000 件商品，每件有主题、风格、品牌三种属性，每种属性有 4 种不同的说法，外加无关词。“预训练”用一个小任务代替：让同一组属性的两种写法彼此接近，相当于“知道同义词”。20% 的商品从不在训练中出现。

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(2); r = np.random.default_rng(0); N, U, L, d = 3000, 4000, 12, 64
FA = [20, 12, 40]; SYN, NOISE = 4, 100; OFF = np.cumsum([0] + [f * SYN for f in FA]); VOC = OFF[-1] + NOISE            # 3 类属性，每个取值有 4 种说法，外加无关词
def write(attr, rr):                                                      # 把属性写成一段“商品描述”：每个属性随机挑一种说法，再混入 3 个无关词
    return np.concatenate([np.stack([OFF[j] + attr[:, j] * SYN + rr.integers(SYN, size=len(attr)) for j in range(3)], 1), OFF[-1] + rr.integers(NOISE, size=(len(attr), 3))], 1)
attr = np.stack([r.integers(f, size=N) for f in FA], 1); text = torch.tensor(write(attr, r)); cold = r.random(N) < .2; pop = 1 / (1 + r.permutation(N)) ** .7
bytopic = [np.where(attr[:, 0] == t)[0] for t in range(FA[0])]
def seqs(n, ban_cold):                                                    # 用户：主题有惯性，风格有固定偏好
    S = np.zeros((n, L), int)
    for u in range(n):
        t, sty = r.integers(FA[0]), r.integers(FA[1])
        for i in range(L):
            if r.random() > .8: t = (t + 1) % FA[0]                       # 兴趣按固定方向漂移
            c = bytopic[t]; w = pop[c] * np.where(attr[c, 1] == sty, 30., 1.) * (~cold[c] if ban_cold else 1); S[u, i] = r.choice(c, p=w / w.sum())
    return torch.tensor(S)
train_s, test_s = seqs(U, True), seqs(2000, False)

class ItemText(nn.Module):                                                # 物品编码器：读文本，输出 [ITEM] 向量
    def __init__(s): super().__init__(); s.e = nn.EmbeddingBag(VOC, d, mode="mean"); s.f = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
    def forward(s, ids): w = text[ids]; return s.f(s.e(w.flatten(0, -2)).view(*ids.shape, d))
class ItemID(nn.Module):
    def __init__(s): super().__init__(); s.e = nn.Embedding(N, d); nn.init.normal_(s.e.weight, std=.05)
    def forward(s, ids): return s.e(ids)
def pretrain():                                                           # 模拟“预训练带来的语言知识”：同一组属性的两种写法应该相近
    m = ItemText(); o = torch.optim.Adam(m.parameters(), 2e-3); q = np.random.default_rng(5)
    for _ in range(600):
        a = np.stack([q.integers(f, size=256) for f in FA], 1); x, y = (F.normalize(m.f(m.e(torch.tensor(write(a, q)))), dim=-1) for _ in range(2)); l = F.cross_entropy(x @ y.T / .1, torch.arange(256)); o.zero_grad(); l.backward(); o.step()
    return m

def run(item, frozen=False, seed=0, epochs=10):
    torch.manual_seed(seed); user = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, .1, batch_first=True, norm_first=True), 2, enable_nested_tensor=False); pos = nn.Parameter(torch.zeros(L, d)); mask = nn.Transformer.generate_square_subsequent_mask(L - 1); logt = nn.Parameter(torch.tensor(2.5))
    for p in item.parameters(): p.requires_grad_(not frozen)
    P = [*user.parameters(), pos, logt] + ([] if frozen else [*item.parameters()]); o = torch.optim.AdamW(P, 2e-3, weight_decay=1e-4); warm = torch.tensor(np.where(~cold)[0])
    enc = lambda s: F.normalize(user(item(s) + pos[:s.shape[1]], mask=mask), dim=-1)
    for _ in range(epochs):
        for b in torch.randperm(U).split(128):
            s = train_s[b]; h = enc(s[:, :-1]); neg = warm[torch.randint(len(warm), (512,))]; tg = F.normalize(item(s[:, 1:]), dim=-1); ng = F.normalize(item(neg), dim=-1)
            z = torch.cat([(h * tg).sum(-1, keepdim=True), h @ ng.T], -1) * logt.exp(); l = F.cross_entropy(z.flatten(0, 1), torch.zeros(z.shape[0] * z.shape[1], dtype=torch.long)); o.zero_grad(); l.backward(); o.step()   # InfoNCE
    user.eval()
    with torch.no_grad(): sc = enc(test_s[:, :-1])[:, -1] @ F.normalize(item(torch.arange(N)), dim=-1).T; y = test_s[:, -1]; hit = (sc.topk(20).indices == y[:, None]).any(1).numpy(); c = cold[y.numpy()]
    return hit[~c].mean(), hit[c].mean(), c.mean()

if __name__ == "__main__":
    import copy; torch.manual_seed(0); pre = pretrain()
    for name, f in [("商品编号", lambda: (ItemID(), False)), ("文本，随机初始化，冻结", lambda: (ItemText(), True)), ("文本，预训练，冻结", lambda: (copy.deepcopy(pre), True)), ("文本，随机初始化，一起训练", lambda: (ItemText(), False)), ("文本，预训练，一起训练", lambda: (copy.deepcopy(pre), False))]:
        v = [run(*f(), seed=k) for k in range(2)]; w, c, share = np.mean(v, 0); print(f"{name:<14} 老商品 Recall@20 {w:.3f}  新商品 {c:.3f}")
    print(f"测试目标中新商品占 {share:.0%}")
```

2 核 CPU 上约 2 分钟，两个种子平均：

| 商品向量从哪里来 | 老商品 Recall@20 | 新商品 Recall@20 |
| --- | --- | --- |
| 编号 | 0.507 | 0.011 |
| 文本，随机初始化，冻结 | 0.168 | 0.105 |
| 文本，预训练，冻结 | 0.376 | 0.423 |
| 文本，随机初始化，一起训练 | 0.494 | 0.253 |
| 文本，预训练，一起训练 | **0.594** | **0.489** |

- **新商品上，编号等于瞎猜**，任何文本方案都明显更好。
- 冻结的预训练文本在老商品上不如编号，与论文的消融方向一致，只是差距没有那么大。
- 预训练和一起训练各有贡献，两者都要。随机初始化的文本模型在新商品上只有 0.253，因为没见过的词仍然是随机向量。

这里商品的好坏完全由文字决定，是对文本方案最有利的设定。真实数据中，图片、价格、口碑往往没有写在描述里。

## 实验结论

- **公开数据**：Pixel8M 上 Recall@10 为 6.129，同等参数规模的编号模型 HSTU-1B 是 5.120，SASRec-1B 是 5.142。Amazon Books 上 6.97，HSTU-large 4.78；加大负样本后，1B 版 9.28，7B 版 9.39。
- **把编号模型放大没什么用，把文本模型放大有用**。SASRec 放大到 1B，Recall@10 只从 5.083 升到 5.142；物品模型从 1.1 亿参数增加到 11 亿，Recall@10 从 4.020 升到 5.239。用户模型从 400 万增加到 11 亿，只从 5.239 升到 5.331。**钱应该先花在读懂商品上**。
- **预训练数据越多越好**：预训练 Token 从 0 增加到 3 万亿，Recall@5 从 3.330 升到 3.755。用对话指令微调过的版本没有更好。
- **缓存有代价**：先微调好物品模型再冻结，只训练用户模型，Recall@10 是 5.218，完全微调是 6.106，仍高于 HSTU-1B 的 5.120。
- **线上**：晚融合的 1B 版本，关键指标 +0.705%，推理时间几乎不变。

## 用在流失预测时

1. 先确认**有没有值得读的文字**。只有“登录、点击、付费”这类事件编码时，大语言模型没有可以发挥的知识，普通的[序列模型](sasrec.md)更合适。
2. 有客服对话、反馈、文章标题时，可以只借用第一层：把文字变成向量，作为[提升树](../00-foundations/gbdt.md)或序列模型的输入。
3. 冻结的向量要先降维，并与“不用文字”的版本比较。论文说明冻结的向量可能连编号都不如。
4. 想微调又缺显存时，用 [LoRA](../60-optimization-transfer/lora.md)。

## 注意

1. 论文的比较中，HLLM 的参数和计算量远高于普通基线，提升不能全部归功于结构。
2. 文字质量直接决定上限。论文里，文字更短、字段更少时效果下降。
3. 在 HLLM 里再加入商品编号，Recall@5 从 5.201 略降到 5.154；加入时间戳则升到 5.779。
4. 商品描述更新后，缓存的向量要重算；物品模型更新后，**全部**向量都要重算。

## 在谱系中的位置

骨干是 [Transformer](../00-foundations/transformer.md)，用户侧延续 [SASRec](sasrec.md) 的“预测下一个”。同样处理商品编号问题的 [TIGER](tiger.md) 走了另一条路：把文字压成几位离散的码。[LUM](lum.md) 也把大模型当作特征提供者，但读的是编号而不是文字。让语言模型直接给出推荐，见[语言模型直接推荐](llm-rec.md)。

## 自测

1. 为什么用户模型要丢掉词嵌入表，却保留其他预训练权重？
2. 冻结的语言模型懂那么多知识，为什么推荐效果还不如编号？
3. 分层之后，哪些信息永远找不回来了？

<details>
<summary>参考答案</summary>

1. 它的输入是商品向量，不是词，词嵌入表用不上。其余层里学到的“怎样综合一串信息、预测下一个”仍然有用，论文中预训练的用户模型优于随机初始化。
2. 它的向量按“文字是否相似”组织，推荐需要按“是否会被同一个人喜欢”组织。只有一起训练，向量才会按后者重新排列。
3. 与具体用户有关的细节。同一件商品对有的人重要的是价格，对有的人重要的是材质，但它只有一个向量。早融合可以部分弥补，因为候选能与历史直接交互。

</details>

## 参考资料

- HLLM：[arXiv:2409.12740](https://arxiv.org/pdf/2409.12740)，官方代码：[bytedance/HLLM](https://github.com/bytedance/HLLM)
- 生成式推荐综述：[arXiv:2510.27157](https://arxiv.org/html/2510.27157v2)，第 6 节没有读到

---

上一篇：[OneRec 与 PinRec](generative-rec.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[语言模型直接推荐](llm-rec.md)
