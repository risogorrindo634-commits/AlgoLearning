# DIN → SIM → TWIN：带着候选去读历史

> **一句话**：不要先把历史压成一个固定向量，而是拿着候选商品回头问：你过去的哪些行为和它有关？

- 家族：用户行为
- 时间：DIN 2017；SIM 2020；TWIN 2023
- 原文：[DIN](https://arxiv.org/abs/1706.06978) · [SIM](https://arxiv.org/abs/2006.05639) · [TWIN](https://arxiv.org/abs/2302.02352)

[SASRec](sasrec.md) 问“下一个是什么”，这一条线问“这一个会不会点”。候选已经给定，于是可以用它来筛选历史。

## 要解决什么问题

一个人的兴趣是多样的：买过衣服、耳机和猫粮。若把全部历史平均成一个向量，给他看耳机时，衣服和猫粮只会冲淡信号。向量长度固定，兴趣越多越挤。

三篇论文依次解决三个层次的问题：

| 论文 | 历史长度 | 核心问题 |
| --- | --- | --- |
| DIN | 几十到几百 | 不同候选应激活不同历史 |
| SIM | 最长 54,000 | 历史太长，逐条计算来不及 |
| TWIN | 一万到十万 | 粗筛和精排标准不一致，会漏掉重要行为 |

## 第一步：DIN 的目标注意力

用户向量随候选 $v_A$ 改变：

```math
v_U(A)=\sum_j a(e_j,v_A)\,e_j
```

$a(\cdot)$ 是一个小网络，输入两个向量以及它们的交互，输出一个权重。

### 为什么故意不做 softmax

标准注意力要求权重之和为 1，DIN 去掉了这条约束。设某人的历史 90% 是衣服、10% 是电子产品。给他看 T 恤时，激活的总量应当远大于看手机时。归一化之后，两种情况的权重都加到 1，“有多喜欢”就看不出来了。

[▶ 动图：注意力要不要除以总和](../../demos/din-weight.html)

1. 默认 18 件衣服、2 件电子。不归一化时，两种兴趣的强度是 16.0 和 1.8。
2. softmax 之后变成 1.00 和 0.86，差别几乎消失。
3. 把电子产品从 2 件调到 18 件，DIN 的强度从 1.8 增长到 16.0，softmax 的结果只从 0.86 变到 0.98。

[HSTU](hstu.md) 后来用逐点门控代替 softmax，出发点与此相同。

### 两个训练技巧

- **只正则化出现过的参数**。商品向量表有几亿行，每步只用到几千行，对全表做 L2 不现实。DIN 只对本批出现的行施加正则，并按出现次数 $n_j$ 相除，所以越罕见的商品受到的约束越强。在阿里数据上，这一项把相对提升从 6.08% 提高到 9.28%。
- **Dice 激活**。 $f(s)=p(s)s+(1-p(s))\alpha s$，其中 $p(s)$ 是按本批均值和方差标准化后的 sigmoid。拐点跟着数据分布移动，而不是固定在 0。

## 第二步：SIM，先搜再算

历史有几万条时，对每个候选逐条计算不可行。最直接的办法是只留最近几百条，但长期兴趣就丢了。SIM 把它变成搜索问题：

1. **粗筛（GSU）**：从全部历史里快速挑出与候选相关的一两百条。
2. **精排（ESU）**：对挑出的行为做多头目标注意力，并加入“距今多久”的编码。

粗筛有两种做法：

| | 硬搜索 | 软搜索 |
| --- | --- | --- |
| 规则 | 同类目 | 向量内积最大 |
| 工业数据 AUC | 0.6604 | 0.6625 |
| 线上代价 | 查一次索引 | 近似最近邻检索 |

两者差距很小，硬搜索却便宜得多，所以线上用的是硬搜索。它预先建好“用户 → 类目 → 行为列表”的索引，查询几乎不花时间，代价是 22 TB 的存储。

[▶ 动图：先检索，再精算](../../demos/din-search.html)

1. 默认这位用户 600 条之前买过运动用品，之后没再买。只看最近 100 条，找回 0 条。
2. 按类目检索，93 条全部找回，精排的计算量降为 1/22。
3. 把“多久没买”调到 0，最近 100 条也只找回 7%。长期兴趣本来就稀疏地散布在历史里。

## 第三步：TWIN，两个阶段用同一把尺子

粗筛用类目或内积，精排用目标注意力，两把尺子量的东西不同。TWIN 测了一次：以精排给全部历史打分得到的前 100 条为准，原来的粗筛只命中 **40 条**。

[▶ 动图：粗筛与精排用不同的尺子，会漏掉真正重要的行为](../../demos/din-twin.html)

1. 播放时两把尺子的相关性逐渐升高。相关系数为 0.6 时，命中 40 条，与论文的情形相当。
2. 即使相关系数到了 0.9，也只命中 68 条。**尾部的一致性比整体相关性难得多**。
3. 把放行数从 100 加到 300，相关系数 0.6 时命中 71 条。多放行可以弥补，但精排的计算量变成三倍。

### 怎样让昂贵的注意力跑得起一万条

目标注意力的主要开销在线性投影：每条行为的特征都要乘一次矩阵。TWIN 把行为特征拆成两类：

- **固有特征** $K_h$：视频编号、作者、时长。与谁看过无关，所以投影结果可以**预先算好并缓存**，线上只是查表。
- **交叉特征** $K_c$：点击时间、观看时长。因人而异，不能缓存。TWIN 把每个压缩成一个标量，直接作为偏置加到注意力分数上。

```math
\alpha=\frac{(K_hW^h)(q^\top W^q)^\top}{\sqrt{d_k}}+(K_cW^c)\beta
```

线性投影的瓶颈因此降低了 99.3%。于是粗筛可以直接使用和精排**相同结构、相同参数**的注意力。

## 图解

```mermaid
flowchart LR
    H["全部历史<br/>上万条"] --> G["粗筛 GSU<br/>SIM：同类目<br/>TWIN：同一个注意力"]
    C["候选商品"] --> G
    G --> T["约一百条<br/>相关行为"]
    T --> E["精排 ESU<br/>多头目标注意力"]
    C --> E
    E --> U["随候选变化的<br/>兴趣向量"]
    U --> M["与画像拼接<br/>输出点击率"]
```

## 手算例子

历史里 18 件衣服、2 件电子。对相同类目激活权重为 0.891，对不同类目为 0.125。

- 候选是衣服：同类目部分的强度 $18\times0.891=16.0$。
- 候选是电子： $2\times0.891=1.8$。

两者相差 9 倍，正好等于历史中件数之比。若做 softmax，两种情况的权重都必须加到 1，这个 9 倍就无处体现。

## 从零实现

点击概率由“1000 条历史里同类目行为出现了多少次”决定，次数越多越可能点。

```python
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
C, T, d = 40, 1000, 16                                                  # 类目数、历史长度、向量维度

def data(n, seed):                                                      # 点击概率由“全部历史里同类目行为的次数”决定
    g = torch.Generator().manual_seed(seed); H = torch.randint(0, C, (n, T), generator=g); c = torch.randint(0, C, (n,), generator=g)
    rate = torch.rand(n, 1, generator=g) * .06; H = torch.where(torch.rand(n, T, generator=g) < rate, c[:, None], H)
    cnt = (H == c[:, None]).sum(1).float(); y = (torch.rand(n, generator=g) < torch.sigmoid((cnt - 55) / 6)).float()
    return H, c, y

def select(H, c, how, k=100):                                           # GSU：从 1000 条里挑出至多 k 条，返回下标与有效标记
    if how == "all": return H, torch.ones_like(H, dtype=torch.bool)
    if how == "recent": return H[:, -k:], torch.ones(len(H), k, dtype=torch.bool)
    hit = (H == c[:, None]).float() + torch.arange(T) / T / 10; v, i = hit.topk(k, 1); return H.gather(1, i), v >= 1   # 同类目优先，越近越优先

class Net(nn.Module):
    def __init__(self, mode):
        super().__init__(); self.mode = mode; self.E = nn.Embedding(C, d)
        self.att = nn.Sequential(nn.Linear(4 * d, 32), nn.PReLU(), nn.Linear(32, 1)); self.out = nn.Sequential(nn.Linear(2 * d, 32), nn.PReLU(), nn.Linear(32, 1))
    def forward(self, h, m, c):
        e, q = self.E(h), self.E(c)[:, None].expand(-1, h.shape[1], -1)
        if self.mode == "mean": w = m.float() / m.sum(1, keepdim=True).clamp(min=1)
        else:
            a = self.att(torch.cat([e, q, e - q, e * q], -1)).squeeze(-1)
            w = a.masked_fill(~m, -1e9).softmax(1) * m if self.mode == "softmax" else torch.sigmoid(a) * m / 20       # DIN：不归一化
        return self.out(torch.cat([(w[..., None] * e).sum(1), q[:, 0]], -1)).squeeze(-1)

def run(mode, how, epochs=6):
    torch.manual_seed(0); net = Net(mode); opt = torch.optim.Adam(net.parameters(), 3e-3); (H, c, y), (Ht, ct, yt) = tr, te
    h, m = select(H, c, how); ht, mt = select(Ht, ct, how)
    for _ in range(epochs):
        for b in torch.randperm(len(y)).split(256): l = F.binary_cross_entropy_with_logits(net(h[b], m[b], c[b]), y[b]); opt.zero_grad(); l.backward(); opt.step()
    with torch.no_grad(): return roc_auc_score(yt, torch.cat([net(ht[b], mt[b], ct[b]) for b in torch.arange(len(yt)).split(500)]))

tr, te = data(8000, 0), data(3000, 1)
print("正例比例", round(tr[2].mean().item(), 3), " 理论上限 AUC", round(roc_auc_score(te[2], (te[0] == te[1][:, None]).sum(1)), 3))
for mode, how in [("mean", "all"), ("softmax", "all"), ("din", "all"), ("din", "recent"), ("softmax", "search"), ("din", "search")]:
    print(f"{ {'mean':'平均池化','softmax':'注意力 softmax','din':'DIN 不归一化'}[mode]:14s} { {'all':'全部 1000 条','recent':'最近 100 条','search':'同类目检索 100 条'}[how]:12s} AUC {run(mode, how):.3f}")
```

单线程 CPU 上约 3 分钟。结果：

| 怎样加权 | 看哪些历史 | AUC |
| --- | --- | --- |
| 理论上限（直接数次数） | 全部 | 0.940 |
| 平均池化 | 全部 1000 条 | 0.574 |
| softmax 注意力 | 全部 1000 条 | 0.778 |
| DIN 不归一化 | 全部 1000 条 | 0.873 |
| DIN 不归一化 | 最近 100 条 | 0.667 |
| softmax 注意力 | 同类目检索 | 0.492 |
| DIN 不归一化 | 同类目检索 | **0.936** |

- 检索之后效果不降反升，从 0.873 到 0.936。去掉九百条无关历史，等于去掉了大量噪声。
- 倒数第二行最有启发。检索之后留下的全是同一类目，softmax 一归一，无论留下 5 条还是 90 条，结果都一样，等于瞎猜。真实数据里同类目的商品仍有差别，还有时间信息，SIM 用的多头注意力不会这么极端，但**检索之后应当把“命中了多少条”作为特征传下去**。

## 实验结论

- DIN：阿里数据上 AUC 从 0.5970 到 0.6029，加上两个技巧到 0.6083。线上点击率最多提升 10.0%，千次展示收入提升 3.8%。
- SIM：淘宝数据 AUC 0.9416，DIN 为 0.9214；加入时间间隔后到 0.9501。线上点击率 +7.1%，千次展示收入 +4.4%。
- TWIN：快手数据 AUC 0.7962，SIM 硬搜索 0.7901，软搜索 0.7939。

各论文的数据和切分不同，AUC 不能跨论文比较。工业数据里 0.001 的提升通常就有业务意义。

## 用在用户行为预测时

流失预测没有“候选商品”，但可以自己构造查询：

- 用**最近一周的状态**作为查询，去历史里找相似的时期，看看那时之后发生了什么。
- 用**每一类行为**各作一次查询，得到多个兴趣强度，而不是一个混合向量。
- 先做硬搜索的基线：按行为类型分桶计数。它便宜，而且常常很强。

## 注意

1. 候选参与了历史的计算，所以用户向量不能提前缓存，每个候选都要重算。[LONGER](longer-hyformer.md) 重新设计了可缓存的结构。
2. 不归一化的强度会随历史长度增长。历史长短差别很大的人群要做长度校正，见 [LAIN](lain.md)。
3. 粗筛的召回率应单独监控。精排效果变差时，问题可能出在它根本没看到的行为上。

## 在谱系中的位置

与 [SASRec](sasrec.md) 并列为行为建模的两条主线。不归一化的思想延续到 [HSTU](hstu.md)；[LUM](lum.md) 把大模型的输出接到 DIN、SIM 这类排序模型上；[LONGER 与 HyFormer](longer-hyformer.md) 则取消两阶段，端到端读完整段历史。

## 自测

1. 历史长度翻倍而兴趣不变，DIN 的强度和 softmax 的结果各怎样变化？
2. 硬搜索在什么情况下会失败？
3. TWIN 为什么要把点击时间压缩成标量，而不是照常投影？

<details>
<summary>参考答案</summary>

1. DIN 的强度约翻倍，softmax 基本不变。前者保留了绝对数量，也因此更受长度影响。
2. 跨类目的相关性，例如买了手机之后看手机壳；类目划分过粗或标错时也会失败。
3. 点击时间对每个用户的每次行为都不同，不能预先算好共享。若照常投影，一万条行为就要做一万次矩阵乘法，又回到原来的瓶颈。

</details>

## 参考资料

- DIN：[arXiv:1706.06978](https://arxiv.org/pdf/1706.06978)
- SIM：[arXiv:2006.05639](https://arxiv.org/pdf/2006.05639)
- TWIN：[arXiv:2302.02352](https://arxiv.org/html/2302.02352v2)，线上实验一节没有读到
- 后续的更长版本 TWIN V2：[arXiv:2407.16357](https://arxiv.org/abs/2407.16357)

---

上一篇：[SASRec 主线](sasrec.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[LONGER 与 HyFormer](longer-hyformer.md)
