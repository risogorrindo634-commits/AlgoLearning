# SASRec 主线：从 GRU4Rec 到 BERT4Rec

> **一句话**：把一个人的行为当成一句话，让模型不断回答“下一个会是什么”。

- 家族：用户行为
- 时间：GRU4Rec 2015；SASRec 2018；BERT4Rec 2019；gSASRec 2023
- 原文：[GRU4Rec](https://arxiv.org/abs/1511.06939) · [SASRec](https://arxiv.org/abs/1808.09781) · [BERT4Rec](https://arxiv.org/abs/1904.06690) · [gSASRec](https://arxiv.org/abs/2308.07192)

用户行为一族的很多文章都在改进“预测下一个行为”这件事：[PinnerFormer](pinnerformer.md) 改目标，[HSTU](hstu.md) 改注意力，[时间间隔编码](time-interval.md)改位置。这一篇讲它们共同的起点。

| 模型 | 骨干 | 训练目标 | 损失 |
| --- | --- | --- | --- |
| GRU4Rec | 循环网络 | 每一步预测下一个 | 与同批其他商品比大小 |
| SASRec | 因果自注意力 | 每一步预测下一个 | 一正一负的二元交叉熵 |
| BERT4Rec | 双向自注意力 | 完形填空 | 对全部商品做交叉熵 |
| gSASRec | 因果自注意力 | 每一步预测下一个 | 多个负样本，加校准 |

## 要解决什么问题

早期做法有两类。马尔可夫链只看最近一两个行为，简单但短视。协同过滤把历史当成一个集合，丢掉了先后。

真实行为两者都需要：买了手机之后很快会买手机壳，这是短期顺序；中间随手点了一包纸巾，不应该打断这条线索。模型要能**跳过无关行为，找到真正相关的那一个**。

## 第一步：GRU4Rec，用一个记忆向量概括过去

循环网络每来一个行为，就更新一次隐藏状态：

```math
z_t=\sigma(W_zx_t+U_zh_{t-1}),\qquad h_t=(1-z_t)\,h_{t-1}+z_t\,\hat h_t
```

门 $z_t$ 决定保留多少旧记忆。遇到无关的点击， $z_t$ 接近 0，记忆不变，这正是“跳过噪声”的能力。

它留下的两个工程做法至今仍在使用：

- **会话并行**：把不同会话排在不同行里同时推进，某一行结束就换上新会话，并把记忆清零。
- **批内负采样**：同一批里别人的正样本，就是我的负样本。热门商品出现得多，自然被更多地当作负样本。

局限在于记忆是一个固定长度的向量，而且必须按时间一步一步算，不能并行。

## 第二步：SASRec，让每个位置自己去找依据

### 结构

1. 商品向量加上可学习的位置向量。
2. 若干层因果自注意力加前馈网络，每个子层都有层归一化、dropout 和残差。
3. 第 $t$ 个位置的输出 $h_t$ 与每件商品的向量做内积，得到分数 $s_i=h_t^\top e_i$。

输入和输出共用同一张商品向量表。这一点非常重要：论文拆开之后，ML-1M 的 NDCG@10 从 0.5905 掉到 0.4557，是所有消融里最伤的一项。直观的理由是，共用时“被点过”和“被推荐”两种信号都在训练同一个向量，数据少时尤其划算。

### 因果掩码让一条序列变成很多道题

[▶ 动图：同一段历史，三种出题方式](../../demos/sas-targets.html)

1. 默认的 SASRec 模式下，6 个行为出 5 道题，每道题只能看到之前的行为，一次前向全部算完。
2. 切换到“只预测最后一个”，同样的计算量只得到 1 道题。
3. 切换到 BERT4Rec，把“第几轮”往后拖，挖空的位置会变，而且答案可以看到它**之后**的行为。

### 复杂度

时间 $O(n^2d+nd^2)$，但可以完全并行。论文在 ML-1M 上测得每轮 1.7 秒，GRU4Rec+ 是 30.7 秒。序列从 200 加到 500，训练时间从 341 秒涨到 1406 秒，NDCG 只从 0.587 升到 0.596。更长的历史怎样处理，见 [DIN → SIM → TWIN](din-sim.md) 和 [LONGER 与 HyFormer](longer-hyformer.md)。

## 第三步：BERT4Rec，换成完形填空

随机遮住比例为 $\rho$ 的商品，用左右两边的上下文还原：

```math
\mathcal L=\frac1{|S_m|}\sum_{m\in S_m}-\log P(v_m\mid S'_u)
```

- **为什么换**：作者认为单向限制了表示能力。而且 $n$ 个商品遮 $k$ 个，有 $C(n,k)$ 种出题方式，训练样本更多。
- **推理时怎么办**：在末尾放一个 `[mask]`。训练时最后一个位置常常不是被遮的那个，所以要额外加入“只遮最后一个”的样本，否则训练和考试不一致。
- **比例怎么选**：论文选出的 $\rho$ 在 Beauty 上是 0.6，在 ML-1M 上是 0.2。序列越长，比例应越小。

## 第四步：真正起作用的是损失函数

BERT4Rec 论文报告它全面胜过 SASRec。但两者同时有两处不同：双向还是单向，交叉熵还是负采样。2023 年有人只改后者，让 SASRec 也用交叉熵：

| NDCG@10 | SASRec 原版 | BERT4Rec | SASRec + 交叉熵 |
| --- | --- | --- | --- |
| ML-1M | 0.1341 | 0.1537 | **0.1821** |
| ML-20M | 0.1067 | 0.1703 | **0.1833** |
| Steam | 0.0506 | **0.0662** | 0.0641 |
| Beauty | 0.0126 | 0.0187 | **0.0327** |
| Yelp | 0.0115 | 0.0223 | **0.0246** |

五个数据集里四个反超，训练时间也更短。**差距大部分来自损失，不是双向注意力。**

### 为什么一个负样本不够

[▶ 动图：一次训练，哪些商品的分数会动](../../demos/sas-loss.html)

1. 看第 1 步。交叉熵推动全部 12 件商品，负采样只动了 2 件。
2. 播放到底。两边的排序都大致正确，但负采样给出的概率加起来是 4.76，不是 1。
3. 把负样本数调到 11，两者就几乎一样了。

### 过度自信从哪里来

设商品 $i$ 是下一个的真实概率为 $P$，它不是正样本时被抽为负样本的概率为 $\alpha=k/(N-1)$。单看这一件商品的期望损失：

```math
-P\log\sigma-\alpha(1-P)\log(1-\sigma)
```

对分数求导并令其为 0，得 $P(1-\sigma)=\alpha(1-P)\sigma$，于是

```math
\sigma^*=\frac{P}{P+\alpha(1-P)}
```

$\alpha=1$ 时 $\sigma^*=P$，完全校准。 $\alpha$ 极小时， $\sigma^*$ 几乎总是 1。

gSASRec 的办法是把正样本的概率取 $\beta$ 次方，也就是给正样本那一项乘 $\beta$。同样求导得到 $\sigma^*=\frac{\beta P}{\beta P+\alpha(1-P)}$，取 $\beta=\alpha$ 就恢复 $\sigma^*=P$。实际用参数 $t\in[0,1]$ 在两者之间调节。

[▶ 动图：负样本太少，模型会过度自信](../../demos/sas-overconf.html)

1. 默认 $t=0$，1 个负样本：第一名真实概率 0.095，模型给出 0.991，1000 件商品的概率加起来是 328。
2. 负样本增加到 256 个，总和降到 3.7，仍然偏高。
3. 把 $t$ 拉到 1，任何负样本数下总和都是 1。拉到 0.75 时，256 个负样本的总和是 1.7。

## 图解

```mermaid
flowchart LR
    H["行为序列"] --> E["商品向量 + 位置向量"]
    E --> G["GRU4Rec<br/>循环更新一个记忆"]
    E --> S["SASRec<br/>因果注意力，只看过去"]
    E --> B["BERT4Rec<br/>双向注意力，完形填空"]
    G --> D["与商品向量表做内积"]
    S --> D
    B --> D
    D --> Y["下一个商品的排序"]
    T["同一张商品向量表"] -.-> E
    T -.-> D
```

## 手算例子：两件商品为什么分不开

1000 件商品，1 个负样本， $\alpha=1/999$。甲的真实概率 0.10，乙是 0.05。

- 甲： $\sigma^*=\frac{0.10}{0.10+0.90/999}=0.991$
- 乙： $\sigma^*=\frac{0.05}{0.05+0.95/999}=0.981$

真实概率相差一倍，模型给出的只差 0.01。排序仍然正确，但训练中稍有噪声就会颠倒，而排在最前面的恰恰最重要。

## 从零实现

数据：200 件商品，每件有固定的“续集”，但有 20% 的行为是随手点的热门商品。要答对，模型必须跳过噪声，找到最近一次真正的线索。

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); N, L = 200, 20                                   # 商品数、历史长度

def data(users):                                                       # 每件商品有固定“续集”，但中间常被随便点的东西打断
    nxt = torch.randperm(N, generator=torch.Generator().manual_seed(1)); cur = torch.randint(0, N, (users,)); S = []
    for _ in range(L + 1):
        noise = torch.rand(users) < .2; pop = (N * torch.rand(users) ** 3).long()   # 20% 的噪声点击，集中在热门商品
        S.append(torch.where(noise, pop, nxt[cur])); cur = torch.where(noise, cur, nxt[cur])
    return torch.stack(S, 1) + 1                                       # 0 留给填充，N+1 留给 [mask]

class Encoder(nn.Module):
    def __init__(self, kind, d=48, layers=2):
        super().__init__(); self.kind = kind; self.E = nn.Embedding(N + 2, d); self.P = nn.Embedding(L + 1, d); nn.init.normal_(self.E.weight, std=.05)
        self.net = nn.GRU(d, d, batch_first=True) if kind == "gru" else nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 1, d, .1, batch_first=True, norm_first=True), layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d); self.b = nn.Parameter(torch.zeros(N + 2))
    def forward(self, s):
        if self.kind == "gru": return self.ln(self.net(self.E(s))[0])
        h = self.E(s) + self.P.weight[:s.shape[1]]
        m = nn.Transformer.generate_square_subsequent_mask(s.shape[1]) if self.kind == "causal" else None
        return self.ln(self.net(h, mask=m, is_causal=m is not None))
    def logits(self, h): return h @ self.E.weight.T + self.b            # 输入与输出共用一张商品表

def train(kind, loss, steps=1500, k=1):
    torch.manual_seed(0); m = Encoder(kind); opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(steps):
        s = Tr[torch.randint(0, len(Tr), (128,))]
        if kind == "cloze":                                            # BERT4Rec：随机遮 30%，另外总是遮最后一个
            M = torch.rand(s.shape) < .3; M[:, -1] = True
            l = F.cross_entropy(m.logits(m(s.masked_fill(M, N + 1))[M]), s[M])
        else:
            h, y = m(s[:, :-1]), s[:, 1:]
            if loss == "ce": l = F.cross_entropy(m.logits(h).flatten(0, 1), y.flatten())
            else:                                                      # 原版 SASRec：1 个正样本配 k 个随机负样本
                neg = torch.randint(1, N + 1, (*y.shape, k))
                sp = (h * m.E(y)).sum(-1) + m.b[y]; sn = (h[..., None, :] * m.E(neg)).sum(-1) + m.b[neg]
                l = -(F.logsigmoid(sp) + F.logsigmoid(-sn).sum(-1)).mean() / (k + 1)
        opt.zero_grad(); l.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        s = Te.clone()
        if kind == "cloze": s[:, -1] = N + 1; z = m.logits(m(s)[:, -1])
        else: z = m.logits(m(s[:, :-1])[:, -1])
        z = z[:, 1:N + 1]; y = Te[:, -1] - 1; r = (z > z.gather(1, y[:, None])).sum(1)
        ndcg = torch.where(r < 10, 1 / torch.log2(r + 2.), 0.).mean().item(); hit = (r < 1).float().mean().item()
        p = z.softmax(-1) if loss == "ce" else z.sigmoid()
    return ndcg, hit, p.sum(1).mean().item(), p.max(1).values.mean().item()

Tr, Te = data(6000), data(2000)
pop = torch.bincount(Tr.flatten(), minlength=N + 1)[1:].float(); r = (pop[None] > pop[Te[:, -1] - 1][:, None]).sum(1)
print(f"热门榜                NDCG@10 {torch.where(r < 10, 1/torch.log2(r+2.), 0.).mean():.3f}")
for name, a in {"GRU + 交叉熵": ("gru", "ce"), "SASRec + 交叉熵": ("causal", "ce"), "BERT4Rec 完形填空": ("cloze", "ce"),
                "SASRec + BCE(1 负)": ("causal", "bce"), "SASRec + BCE(32 负)": ("causal", "bce", 1500, 32)}.items():
    n, h, s, t = train(*a); print(f"{name:20s} NDCG@10 {n:.3f}  第一名命中 {h:.3f}  全部商品概率之和 {s:7.2f}  最高概率 {t:.2f}")
```

单线程 CPU 上约 5 分钟。一次运行的结果：

| 模型 | NDCG@10 | 第一名命中 | 概率之和 |
| --- | --- | --- | --- |
| 热门榜 | 0.071 | | |
| GRU + 交叉熵 | 0.820 | 0.786 | 1.00 |
| SASRec + 交叉熵 | 0.816 | 0.783 | 1.00 |
| BERT4Rec 完形填空 | 0.569 | 0.289 | 1.00 |
| SASRec + BCE，1 个负样本 | 0.660 | 0.419 | 30.67 |
| SASRec + BCE，32 个负样本 | 0.752 | 0.634 | 3.26 |

- 同样的网络，只把损失从 1 个负样本换成交叉熵，第一名命中率从 0.419 升到 0.783。
- GRU 与 SASRec 打平。这里只需记住一条线索，正是门控记忆擅长的事。
- 完形填空在相同步数下明显落后。它每步出的题更少，而且“看到后面”的题对预测未来帮助有限。训练更久会缩小差距，论文也报告它训练更慢。

这是人造的小数据，只说明机制。

## 实验结论

- SASRec 原文的 Hit@10：ML-1M 为 0.8245，最强基线 Caser 0.7886；平均领先最强基线 6.9%。
- 去掉位置向量，ML-1M 的 NDCG@10 从 0.5905 降到 0.5772，Beauty 反而略升。序列短而稀疏时，顺序没有那么重要。
- 两层足够，一层稍差，三层没有明显提升。
- gSASRec 在 ML-1M 上 NDCG@10 为 0.176，BERT4Rec 为 0.161，训练时间约为后者的四分之一。

**读这些数字要小心**：SASRec 和 BERT4Rec 原文都只与 100 个抽样的负商品比较，数值远高于对全部商品排序。所以上面两张表的量级不同，不能横向比较。

## 用在流失预测时

1. **沉默不会产生事件**。“下一个是什么”看不到“再也没有下一个”，需要改用[未来时间窗目标](pinnerformer.md)。
2. **位置不等于时间**。隔一天和隔一个月的两次点击，位置编号相同，见[时间间隔编码](time-interval.md)。
3. **概率之和是便宜的检查**。对全部候选求一次 sigmoid 之和，远大于 1 就说明分数不能当概率用。

## 注意

- 训练时去掉重复点击与否，会显著改变指标，比较论文前先看预处理。
- 商品极多时，全量交叉熵放不进显存，要用多个负样本加校准，或抽样 softmax。
- 完形填空预训练若用于预测未来，必须加入“只遮末尾”的样本。

## 在谱系中的位置

骨干来自 [Transformer](../00-foundations/transformer.md)，完形填空来自[自监督学习](../00-foundations/ssl-paradigms.md)。[HSTU](hstu.md) 改了注意力的形式，[PinnerFormer](pinnerformer.md) 改了目标，[生成式推荐](generative-rec.md)把商品编号换成语义编码后沿用同一套自回归训练。

## 自测

1. SASRec 去掉因果掩码，训练损失会怎样，线上效果会怎样？
2. 负样本从 1 个加到 32 个，为什么同时改善了排序和校准？
3. BERT4Rec 胜过原版 SASRec，能说明双向注意力更好吗？

<details>
<summary>参考答案</summary>

1. 每个位置能直接看到自己的答案，训练损失迅速接近 0，学到的只是“抄下一个输入”。线上没有未来可抄，效果很差。
2. 每步有更多商品收到“往下推”的信号，高分但错误的商品更快被纠正，所以排序更好。 $\alpha$ 变大， $\sigma^*$ 也更接近真实概率。
3. 不能。两者的损失也不同。控制损失之后，单向的 SASRec 在五个数据集中有四个更好。

</details>

## 参考资料

- GRU4Rec：[arXiv:1511.06939](https://arxiv.org/pdf/1511.06939)
- SASRec：[arXiv:1808.09781](https://arxiv.org/pdf/1808.09781)
- BERT4Rec：[arXiv:1904.06690](https://arxiv.org/pdf/1904.06690)
- 换损失后的对比《Turning Dross Into Gold Loss》：[arXiv:2309.07602](https://arxiv.org/pdf/2309.07602)
- gSASRec 与过度自信的证明：[arXiv:2308.07192](https://arxiv.org/pdf/2308.07192)

---

[返回目录](../../../README.md) ｜ 下一篇：[DIN → SIM → TWIN](din-sim.md)
