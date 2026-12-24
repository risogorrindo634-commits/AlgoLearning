# OneRec 与 PinRec：生成式推荐

> **一句话**：不再一层层筛选，直接由模型生成推荐结果，还能指定想要的效果。

- 家族：用户行为
- 时间：2025
- 原文：[OneRec arXiv:2502.18965](https://arxiv.org/abs/2502.18965) · [PinRec arXiv:2504.10507](https://arxiv.org/abs/2504.10507)

## 要解决什么问题

召回、粗排、精排各自优化，目标不一致，前面漏掉的内容后面补不回来。

## 图解

```mermaid
flowchart LR
    subgraph A["OneRec"]
        H1["用户历史"] --> EN["编码器"]
        EN --> DE["解码器<br/>稀疏 MoE"]
        DE --> SS["一次生成整个会话列表"]
        SS --> RM["奖励模型打分"]
        RM --> DPO["挑出好坏样本做 DPO"]
        DPO --> DE
    end
    subgraph B["PinRec"]
        H2["跨场景历史"] --> TR["Transformer"]
        OC["期望结果<br/>例：更多保存"] --> TR
        TR --> G["生成用于检索的表示"]
    end
```

## 从编号、生成到对齐

### 1. 语义 ID：把上亿内容变成几个词

直接让解码器从上亿内容里选一个，输出层就装不下。OneRec 用残差 K-means：

1. 多模态向量做第一次聚类，得到第一个码。
2. 用残差（原向量减聚类中心）做第二次聚类，得到第二个码。
3. 再做一次，共 3 层，每层 8192 个类。

一条视频就是 3 个 Token，组合数约 $5.5\times10^{11}$。OneRec 用**均衡** K-means，每类样本数严格相等，避免大部分内容挤进少数几个码（论文称为沙漏现象）。

**残差为什么越来越小**。第 $l$ 层对残差 $r_{l-1}$ 聚类，新残差是 $r_l=r_{l-1}-c_{a}$， $c_a$ 为所在类的均值。每个类内，减去均值后平方和不会增加，因此 $\sum\lVert r_l\rVert^2\le\sum\lVert r_{l-1}\rVert^2$ 逐层成立。码的个数是 $LK$，可表示的组合却有 $K^L$ 种。

[▶ 动图：残差量化生成语义 ID](../../demos/ub-rq.html)

1. 每层 4 个码、共 3 层：残差占比依次为 12.2%、3.8%、1.5%，12 个码字用出了 55 种编号。
2. 每层加到 8 个码，残差降到 0.2%。
3. 普通聚类中最热门的码占约 32% 的内容；勾选“均衡聚类”后每个码都是 25%，残差从 1.5% 升到 6.8%。均衡是用重建精度换训练稳定。

**编号怎样变成推荐**。解码器逐位输出，一条内容的概率是三个条件概率的乘积：

```math
p(a_1,a_2,a_3\mid u)=p(a_1\mid u)\,p(a_2\mid a_1,u)\,p(a_3\mid a_1,a_2,u)
```

全部枚举要算 $8192^3$ 个乘积，实际用**束搜索**：每一位只保留得分最高的 $B$ 个前缀。每层计算 $BK$ 个得分，总代价 $O(LBK)$。代价是可能错过最优：第一位概率不高、但后两位非常确定的编号，会在第一步就被丢掉。

[▶ 动图：束搜索](../../demos/ub-beam.html)

1. 束宽为 1 就是贪心，给出 1-3-2（概率 0.159），真正最优是 1-1-3（0.199）。
2. 束宽改为 2，就找到了最优编号。
3. 勾选“有些编号没有对应内容”，束宽 3 时留下的 3 个全是无效编号。真实系统里 $K^L$ 远大于内容数，要用前缀树限制，或者把束宽放大后过滤。

OneRec 测过每一位的预测熵：第一位 6.00，第二位 3.71，第三位只有 0.048。不确定性几乎全在第一位，定下大类之后，后面基本是确定的。提高推荐质量，主要靠把第一位预测好。

### 2. OneRec 的训练流程

- **编码器**：最多 256 个历史行为。
- **解码器**：自回归生成一个会话，训练时取 5 条视频，每条 3 个 Token。FFN 换成 24 个专家、每次激活 2 个的稀疏结构，推理时只有约 13% 的参数在工作。
- **训练样本**：只选高质量会话，即看完至少 5 条、总时长超过阈值，并有点赞或收藏等互动。

### 3. 迭代偏好对齐

DPO 需要“好的”和“差的”一对样本，而推荐场景一次只展示一个列表：

1. 当前模型用束搜索为用户生成 128 个候选会话。
2. 奖励模型给每个会话打分（观看时长、点赞等多个塔）。
3. 最高分为正例，最低分为负例，计算 DPO 损失：

```math
L_{DPO}=-\log\sigma\Big(\beta\big[\log\tfrac{p_\theta(S^+)}{p_{old}(S^+)}-\log\tfrac{p_\theta(S^-)}{p_{old}(S^-)}\big]\Big)
```

4. 更新后的模型成为下一轮的起点。

只对 1% 的样本做 DPO，就拿到约 95% 的最大收益，计算量是 5% 比例时的五分之一。

[▶ 动图：迭代偏好对齐](../../demos/ub-dpo.html)

1. 起点期望价值 0.42，一轮后 0.65，四轮后 0.95。
2. 奖励模型看错一个，第 8 轮的真实价值掉到 0.05，比不对齐还差得多。
3. $\beta$ 调到 0.1，每轮走得更小，八轮后为 0.92。

动图里最终概率集中到一个列表上。真实系统需要保留多样性，因此对齐的轮数和强度都要节制。

**这个损失在推什么**。记 $\Delta_\theta(S)=\log p_\theta(S)-\log p_{old}(S)$， $m=\Delta_\theta(S^+)-\Delta_\theta(S^-)$，对 $\theta$ 求导：

```math
\nabla L_{DPO}=-\beta\,\big(1-\sigma(\beta m)\big)\,\nabla\big[\log p_\theta(S^+)-\log p_\theta(S^-)\big]
```

$m$ 越大，前面的系数越小，已经分开的对就不再用力。 充分优化时， $\beta$ 大则系数很快饱和，模型停在旧模型附近， $\beta$ 小则允许走得更远；但每轮只走固定的几步时， $\beta$ 小意味着梯度小，反而走得近，这就是下面动图第 3 条看到的情形。它只比较两个样本，从不约束其他列表的概率，奖励模型的偏差因此会被直接写进策略。

### 4. PinRec 的结果条件

训练时把目标行为的真实类型（保存、点击、长点击）和发生场景作为条件嵌入输入输出头；推理时改填**希望得到**的类型。首页想多要保存，就把更多检索名额分给“保存”条件。

它生成的不是离散 ID，而是稠密向量，再去做近邻检索。训练时目标从未来最多 25 步内随机抽取，与 [PinnerFormer](pinnerformer.md) 的长窗口思想一脉相承。

## 手算例子：残差量化

一维向量 7.3，每层码本如下：

| 层 | 码本 | 选中 | 残差 |
| --- | --- | --- | --- |
| 1 | {0, 4, 8} | 8 | −0.7 |
| 2 | {−1, 0, 1} | −1 | 0.3 |
| 3 | {−0.3, 0, 0.3} | 0.3 | 0 |

编号为 (2, 0, 2)，重建值 $8-1+0.3=7.3$。9 个码字就能表示 27 种取值，越靠前的码含义越粗。

## 从零实现

```python
import torch, torch.nn.functional as F

# 一、残差量化
x, codes = 7.3, []
for book in ([0., 4., 8.], [-1., 0., 1.], [-.3, 0., .3]):
    b = torch.tensor(book); i = (b - x).abs().argmin().item(); codes.append(i); x = round(x - book[i], 4)
print("编号", codes, "剩余残差", x)

def kmeans(X, K, it=15):
    C = X[torch.randperm(len(X))[:K]].clone()
    for _ in range(it):
        a = torch.cdist(X, C).argmin(1)
        for k in range(K):
            if (a == k).any(): C[k] = X[a == k].mean(0)
    return C, torch.cdist(X, C).argmin(1)
torch.manual_seed(0); X = torch.randn(3000, 8) @ torch.randn(8, 16); r = X.clone(); ids = []
for l in range(3):
    C, a = kmeans(r, 16); r = r - C[a]; ids.append(a); print(f"第 {l+1} 层后残差占比 {r.pow(2).sum()/X.pow(2).sum():.3f}")
print("不同编号数", len(torch.stack(ids, 1).unique(dim=0)), "/ 3000")

# 二、用 DPO 迭代对齐：10 个候选列表，奖励模型给出偏好
reward = torch.linspace(0, 1, 10)[torch.randperm(10)]; logits = torch.zeros(10)
for rnd in range(4):
    old = logits.log_softmax(0).detach(); th = logits.clone().requires_grad_(True); opt = torch.optim.SGD([th], 2.)
    for _ in range(60):
        c = torch.multinomial(old.exp(), 4)                 # 束搜索的替代：采样 4 个候选
        w, l = c[reward[c].argmax()], c[reward[c].argmin()]; lp = th.log_softmax(0)
        loss = -F.logsigmoid((lp[w] - old[w]) - (lp[l] - old[l])); opt.zero_grad(); loss.backward(); opt.step()
    logits = th.detach(); print(f"第 {rnd+1} 轮 期望奖励 {(logits.softmax(0)*reward).sum():.3f}")

# 三、奖励模型有偏差时，对齐会放大偏差
bad = reward.clone(); bad[reward.argmin()] = 2.             # 奖励模型误把最差的当成最好
logits = torch.zeros(10)
for rnd in range(4):
    old = logits.log_softmax(0).detach(); th = logits.clone().requires_grad_(True); opt = torch.optim.SGD([th], 2.)
    for _ in range(60):
        c = torch.multinomial(old.exp(), 4); w, l = c[bad[c].argmax()], c[bad[c].argmin()]; lp = th.log_softmax(0)
        loss = -F.logsigmoid((lp[w] - old[w]) - (lp[l] - old[l])); opt.zero_grad(); loss.backward(); opt.step()
    logits = th.detach()
print("奖励模型有误时，真实奖励", round((logits.softmax(0)*reward).sum().item(), 3))
```

## 关键参数实验

1000 个物品，有两级类目加个体差异。用户历史是 8 个同兴趣的物品，模型生成目标物品的编号。命中率按“编号命中后，再从共用该编号的物品里随机挑一个”折算，避免多个物品共用编号的方案占便宜。

```python
import torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0); N, D = 1000, 16
top = torch.randn(8, D)*2; mid = torch.randn(8, 8, D)*1.; a, b = torch.randint(0, 8, (N,)), torch.randint(0, 8, (N,)); item = top[a] + mid[a, b] + .5*torch.randn(N, D)   # 两级类目加个体差异
def kmeans(x, K, it=30, balanced=False):
    c = x[torch.randperm(len(x))[:K]].clone()
    for _ in range(it):
        d = torch.cdist(x, c)
        if balanced:
            cap = -(-len(x)//K); z = torch.full((len(x),), -1); left = torch.ones(len(x), dtype=torch.bool)
            for k in torch.randperm(K): j = torch.where(left)[0]; p = j[d[j, k].argsort()[:cap]]; z[p] = k; left[p] = False
        else: z = d.argmin(1)
        c = torch.stack([x[z == k].mean(0) if (z == k).any() else x[torch.randint(0, len(x), (1,))[0]] for k in range(K)])
    return z, c
def ids(K=16, L=3, balanced=False, rand=False):
    r, out = item.clone(), []
    for _ in range(L): z, c = kmeans(r, K, balanced=balanced); out.append(z); r = r - c[z]
    z = torch.stack(out, 1); return z[torch.randperm(N)] if rand else z
def data(n):                                                 # 用户兴趣是一个方向；历史 8 个物品，目标是同兴趣的另一个物品
    u = item[torch.randint(0, N, (n,))]; p = (-.5*torch.cdist(u, item)**2/2).softmax(1); s = torch.multinomial(p, 9); return s[:, :8], s[:, 8]
class Gen(nn.Module):
    def __init__(s, K, L, h=128): super().__init__(); s.K, s.L = K, L; s.u = nn.Sequential(nn.Linear(D, h), nn.ReLU(), nn.Linear(h, h)); s.c = nn.ModuleList(nn.Embedding(K, h) for _ in range(L - 1)); s.o = nn.ModuleList(nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, K)) for _ in range(L))
    def step(s, h, l): return s.o[l](h).log_softmax(-1)
    def loss(s, H, z):
        h = s.u(item[H].mean(1)); t = 0
        for l in range(s.L): t = t - s.step(h, l).gather(1, z[:, l:l+1]).mean(); h = h + s.c[l](z[:, l]) if l < s.L - 1 else h
        return t
    @torch.no_grad()
    def beam(s, H, B, Z):                                    # 逐层保留最好的 B 个前缀，最后把编号还原成物品
        h = s.u(item[H].mean(1))[:, None]; sc = torch.zeros(len(H), 1); pre = torch.zeros(len(H), 1, 0, dtype=torch.long)
        for l in range(s.L):
            q = (sc[..., None] + s.step(h, l)).flatten(1); sc, i = q.topk(min(B, q.shape[1]), 1); par, code = i//s.K, i % s.K
            pre = torch.cat([pre.gather(1, par[..., None].expand(-1, -1, l)), code[..., None]], -1); h = h.gather(1, par[..., None].expand(-1, -1, h.shape[-1])) + (s.c[l](code) if l < s.L - 1 else 0)
        w = s.K**torch.arange(s.L); return (pre*w).sum(-1), (Z*w).sum(-1)
def run(B=(1, 4, 16, 64), K=16, L=3, steps=1200, **o):
    torch.manual_seed(1); Z = ids(K, L, **o); m = Gen(K, L); opt = torch.optim.Adam(m.parameters(), 2e-3)
    for _ in range(steps): H, y = data(256); l = m.loss(H, Z[y]); opt.zero_grad(); l.backward(); opt.step()
    torch.manual_seed(2); H, y = data(1500); out = []
    for b in B: c, all_ = m.beam(H, b, Z); size = (all_[y][:, None] == all_[None]).sum(1); hit = ((c[:, :10] == all_[y][:, None]).any(1).float()/size).mean().item(); legal = torch.isin(c[:, :10], all_).float().mean().item(); out.append((round(hit, 3), round(legal, 3)))
    uniq = len(set(map(tuple, Z.tolist()))); hot = Z[:, 0].bincount(minlength=K).max().item()/N; return out, uniq, round(hot, 3), round(l.item(), 2)
for name, o in {"语义编号": {}, "随机编号": dict(rand=True)}.items(): print(name, *run(B=(1, 4, 16), steps=800, **o))   # (命中率, 合法比例) × 束宽；不同编号数；最热首码占比；损失
```

训练 1200 步的结果（单个随机种子）：

| 编号方案 | 不同编号数 | 束宽 1 | 束宽 4 | 束宽 16 | 束宽 64 |
| --- | --- | --- | --- | --- | --- |
| 语义编号 $K=16,L=3$ | 322 | 0.053 | 0.161 | 0.283 | 0.283 |
| 同上，均衡聚类 | **498** | 0.056 | **0.186** | **0.385** | **0.385** |
| 同一批编号随机分给物品 | 322 | 0.021 | 0.069 | 0.186 | 0.186 |
| $K=32,L=2$ | 198 | 0.054 | 0.136 | 0.189 | 0.189 |
| $K=8,L=4$ | 283 | **0.058** | 0.162 | 0.244 | 0.244 |

怎么读：

- **编号有语义很重要**。编号的分布完全一样，只是打乱了对应关系，命中率就掉到三分之二以下。语义编号让相似内容共享前缀，学会一个就对另一个有帮助。
- **均衡聚类明显更好**。最热首码的占比从 13.4% 降到 6.3%，不同编号从 322 个增加到 498 个，共用编号的内容变少。这与上面 `ub-rq` 动图里“均衡牺牲重建精度”并不矛盾：重建差一点，换来的是更能区分内容。
- **束宽有上限**。命中率按前 10 个计算，束宽从 16 到 64 不再变化。
- 层数少、每层码多（ $32\times2$）能区分的内容最少，宽束下最差。

## 实验结论

**OneRec（快手，1% 流量）**

| 版本 | 总观看时长 | 平均观看时长 |
| --- | --- | --- |
| 1 亿参数 | +0.57% | +4.26% |
| 10 亿参数 | +1.21% | +5.01% |
| 10 亿 + 偏好对齐 | **+1.68%** | **+6.56%** |

**PinRec（Pinterest）**：搜索保存 +3.88%。去掉结果条件，召回下降 7.5%–12.6%。自回归 16 步相对 1 步，相关推荐场景的召回提高 71.4%。

### OneRec：对齐到底带来多少

下表是离线结果，每位用户生成若干会话，由奖励模型打分（swt 是会话观看时长，ltr 是点赞率）：

| 模型 | swt 平均 | swt 最高 | ltr 最高 |
| --- | --- | --- | --- |
| TIGER 10 亿 | 0.0873 | 0.1368 | – |
| OneRec 10 亿 | 0.0991 | 0.1529 | – |
| 加普通 DPO | 0.1014 | 0.1595 | – |
| 加 S-DPO | 0.1021 | 0.1575 | – |
| **加迭代偏好对齐** | **0.1025** | **0.1933** | **0.1203** |

- 迭代对齐主要提高**最好的那个**会话，平均值只从 0.0991 到 0.1025。难负例来自模型自己的低分输出，逼着它区分“好”与“更好”。
- 对齐样本的比例从 1% 提高到 5%，最高 swt 从 0.1933 到 0.2133，收益远小于五倍的计算量。
- 规模从 0.5 亿到 1 亿参数，指标提高 14.45%，之后每次放大只有 5% 到 6%。
- **奖励模型既出题又判卷**，离线分数偏乐观。论文也承认点赞这类互动指标的提升有限。 $\lambda$ 与 $\beta$ 的取值没有给出。

### PinRec：条件和多步各值多少

| 模型（召回@10） | 首页 | 相关推荐 | 搜索 |
| --- | --- | --- | --- |
| TIGER | 0.208 | 0.230 | 0.090 |
| PinRec，不带结果条件 | 0.608 | 0.521 | 0.350 |
| **PinRec，带结果条件** | **0.625** | **0.537** | **0.352** |

- 逐步生成越多越好，但很快变平。相对一步，4 / 8 / 16 步在首页的提升是 5.9% / 8.1% / 8.8%，在相关推荐是 42.9% / 57.1% / 71.4%。
- 生成的多个向量可能几乎相同，余弦相似度超过 0.9 的会合并，把名额让给别的兴趣。
- 训练目标取“未来一段时间内的任意一次”而不是“下一次”，长期召回提高约 60%，短期只降约 2%。
- 线上首页网格点击 +4.01%，内容覆盖 +17.3%；约 1 亿参数，中位延迟 40 毫秒。10 亿参数的版本再提高 2.2%，因成本太高没有上线。

## 与用户预测任务的关系

流失预测不需要生成列表，但有两点可以借鉴：

- **语义 ID** 可以把海量内容压缩成有层级的行为 Token，用作事件流的输入。
- **结果条件** 让一份骨干按需输出不同目标的预测，与 [LUM](lum.md) 的条件查询思路相同。

不建议为了“生成式”而生成。若最终只要一个概率，判别式读出更直接，也更容易校准。

## 注意

生成式方案工程改动大。对流失预测这类判别任务，更有参考价值的是条件控制的思想。

## 在谱系中的位置

前置见 [HSTU 与 ULTRA-HSTU](hstu.md)；条件提问的思路可对照 [Alibaba LUM](lum.md)。

## 自测

1. 奖励模型如果有偏差，DPO 会放大还是纠正它？
2. 语义 ID 的第一位预测错了，后面还能救回来吗？
3. 内容库每天新增大量视频，它们没有交互记录，能生成吗？

<details>
<summary>参考答案</summary>

1. 会放大。DPO 只会朝奖励模型偏好的方向优化，所以奖励模型需要不断用真实反馈校准。
2. 很难。后续编号都以第一位为条件，错误会一路传下去。束搜索保留多个第一位候选，正是为了降低这种风险。
3. 能，前提是可以由内容向量直接量化出编号。模型见过相同前缀，就能把已有偏好迁移过来。这是语义 ID 相对随机编号的主要好处。

</details>

## 参考资料

- OneRec：[arXiv:2502.18965](https://arxiv.org/pdf/2502.18965)
- PinRec：[arXiv:2504.10507](https://arxiv.org/pdf/2504.10507)
- 语义 ID 的起点 TIGER：[arXiv:2305.05065](https://arxiv.org/abs/2305.05065)
- DPO：[arXiv:2305.18290](https://arxiv.org/abs/2305.18290)

---

上一篇：[时间间隔编码与目标解耦（TIN / TdPE）](time-interval.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[CoLES 与 MLEM](coles-mlem.md)
