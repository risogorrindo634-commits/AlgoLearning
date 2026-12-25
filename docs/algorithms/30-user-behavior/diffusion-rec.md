# 扩散模型做推荐：加一点噪声，再学会擦掉它

> **一句话**：把用户的记录或商品的编号弄脏，训练网络把它还原。还原的过程就是在补上“这个人本来还会喜欢什么”。

- 家族：用户行为
- 时间：DiffRec 与 DreamRec 2023；LLaDA-Rec、MaskGR 2025；MDGR 2026
- 原文：[DiffRec](https://arxiv.org/abs/2304.04971) · [DreamRec](https://arxiv.org/abs/2310.20453) · [LLaDA-Rec](https://arxiv.org/abs/2511.06254) · [MaskGR](https://arxiv.org/abs/2511.23021)

三种做法的区别在于**对什么加噪**：

| 路线 | 加噪的对象 | 噪声 | 代表 |
| --- | --- | --- | --- |
| 交互向量 | 一个人买过哪些商品的 0/1 向量 | 高斯，很小 | DiffRec |
| 商品向量 | 下一件商品的向量 | 高斯，直到纯噪声 | DreamRec |
| 商品编号 | 下一件商品的几位语义码 | 遮住 | LLaDA-Rec、MaskGR、MDGR |

## 要解决什么问题

- 用户记录本身就不干净：有误点，也有很多喜欢但没机会看到的商品。
- [SASRec](sasrec.md) 一类方法要靠负样本训练，抽到的负样本很可能只是用户没看见的。
- [TIGER](tiger.md) 一类方法从左到右写编号，第一位写错，后面无法挽回。

## 推导

### 第一步：扩散的基本原理

**加噪**是固定的，没有参数。从干净数据 $x_0$ 出发，每步缩小一点信号，加一点高斯噪声。好处是可以**一步跳到第 $t$ 步**：

```math
x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\;\epsilon,\qquad\epsilon\sim N(0,I)
```

$\bar\alpha_t$ 从接近 1 逐渐变小，是“还剩多少信号”。

**去噪**要学。如果知道 $x_0$，从 $x_t$ 退回一步的分布可以直接算出来，是高斯分布，均值为：

```math
\mu=\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\,x_t+\frac{\sqrt{\bar\alpha_{t-1}}(1-\alpha_t)}{1-\bar\alpha_t}\,x_0
```

它是“现在的样子”和“干净的样子”的加权平均。使用时不知道 $x_0$，就训练网络去猜 $\hat x_\theta(x_t,t)$，代入上式，一步步退回去。训练目标因此非常朴素：

```math
L=E_{t,\epsilon}\big\Vert\hat x_\theta(x_t,t)-x_0\big\Vert^2
```

另一种连续路径的写法叫流匹配，见 [Sundial](../10-time-series/time-moe-sundial.md)。

### 第二步：DiffRec，噪声必须很小

DiffRec 的 $x_0$ 就是用户的交互向量，长度等于商品数。网络从弄脏的向量还原出干净的向量，没买过却得到高分的，就是推荐。

与图像扩散有一处关键区别。图像要从纯噪声生成任意图片，所以加噪到什么都看不见。推荐要的是**这个人**的结果，加成纯噪声就不知道他是谁了。DiffRec 因此只加很小的噪声，并且推理时直接从原始记录出发，不再额外加噪。

[▶ 动图：加一点噪声，再擦掉它](../../demos/drec-forward.html)

1. 默认噪声方差 0.1。原记录里只有绿点标出的 7 件，还原后，推荐的 3 件都属于这位用户的主要兴趣。
2. 把噪声方差调到 0.5，推荐全变成了游戏，与他无关。个人特征在加噪时已经丢失。
3. 方差保持 0.94，取消“推理时先加噪声”，推荐又回到户外和厨房。

### 第三步：为什么预测 $x_0$，不预测噪声

图像扩散通常让网络预测 $\epsilon$。两者可以互相换算，但误差放大的方式不同：

```math
\hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\hat\epsilon}{\sqrt{\bar\alpha_t}}
```

预测噪声意味着网络要为**每一件**商品猜出一个随机数，几万维都要猜，而交互向量里有用的信息只在很低的维度上。DiffRec 的消融中，改为预测噪声，ML-1M 的 Recall@20 从 0.1787 掉到 0.0266。

### 第四步：DreamRec，直接“梦见”理想的商品

DreamRec 对**下一件商品的向量**加噪，直到变成纯噪声，再在历史的引导下一步步还原。得到的向量是“理想商品”，不必真实存在，最后找离它最近的真实商品。训练只用正样本，不需要负样本。

历史怎样起作用？训练时有 10% 的机会把历史换成空标记，于是同一个网络既会“看着历史去噪”，也会“不看历史去噪”。使用时把两者的差别放大，叫**无分类器引导**：

```math
\tilde x=(1+w)\,\hat x_\theta(x_t,\text{历史},t)-w\,\hat x_\theta(x_t,\varnothing,t)
```

$w$ 越大，越强调“这个人与大众的不同”。

[▶ 动图：引导强度 w：听历史的，还是听大众的](../../demos/drec-cfg.html)

1. 播放。40 个蓝点从纯噪声逐渐聚到商品附近。默认 $w=1$ 时，85% 落在用户偏好的一类，命中 16 件不同的商品。
2. $w=-1$ 完全忽略历史，只有 13% 命中，结果反映的是大众热度。 $w=0$ 是 57%，23 件。
3. $w=3$ 命中 100%，但只剩 11 件。**引导强度在准确与多样之间取舍**。

动图里的去噪器是精确计算的。真实网络有误差，论文观察到 $w$ 过大时准确率也会下降。

### 第五步：离散扩散，把“加噪”换成“遮住”

语义编号是离散的码，加高斯噪声没有意义，于是把噪声换成**遮住**。训练时随机遮住目标的若干位，让网络根据历史和没遮的位来填；使用时从全部遮住开始，分几步填满。这与[掩码重建](../00-foundations/ssl-paradigms.md)是同一件事，区别在于遮住的比例从 0 到 100% 都要练，才能一步步生成。

它带来两个新的自由度：

- **顺序**：不必从左到右，每步先填最有把握的位。
- **并行**：一步填多位，步数更少。

并行的代价可以写清楚。同时填两位时，实际用的是：

```math
p(c_1,c_2)\approx p(c_1)\,p(c_2)
```

两位若有关联，各自最可能的取值拼起来可能根本不存在。

[▶ 动图：四位编号，先填哪一位](../../demos/drec-mask.html)

1. 每步先填颜色最深的一位，其余各位的概率随之更新。600 组数据中，找到最可能商品的比例是 84%。
2. 改成从左到右，降到 76%。
3. 保持先填有把握的，减到 2 步是 74%；1 步填完只有 53%，而且 41% 的编号**不存在**。

编号的切法也要跟着改。TIGER 的残差码由粗到细，第一位最重要，适合从左到右。LLaDA-Rec 和 MDGR 把向量切成几段，各自独立编码，各位地位平等，才适合任意顺序。MaskGR 则沿用残差编码，也得到了好结果，所以这一点还没有定论。

## 图解

```mermaid
flowchart TB
    subgraph A["DiffRec"]
        A1["交互向量"] -->|"加很小的噪声"| A2["稍微弄脏"] -->|"网络还原"| A3["没买过但得分高的"]
    end
    subgraph B["DreamRec"]
        B1["纯噪声"] -->|"历史引导，多步去噪"| B2["理想商品的向量"] -->|"找最近的"| B3["真实商品"]
    end
    subgraph C["LLaDA-Rec / MaskGR"]
        C1["四位全部遮住"] -->|"先填有把握的"| C2["部分填好"] -->|"再填其余"| C3["完整编号"]
    end
```

## 手算例子

一步加噪与还原。 $x_0=1$（买过）， $\bar\alpha_1=0.9$， $\bar\alpha_2=0.8$，抽到 $\epsilon=0.5$：

```math
x_2=\sqrt{0.8}\times1+\sqrt{0.2}\times0.5=0.894+0.224=1.118
```

网络猜 $\hat x_0=0.9$。这一步的 $\alpha_2=0.8/0.9=0.889$：

```math
\mu=\frac{\sqrt{0.889}\times0.1}{0.2}\times1.118+\frac{\sqrt{0.9}\times0.111}{0.2}\times0.9=0.527+0.474=1.001
```

两部分几乎各占一半，还原值从 1.118 回到接近 1。

## 从零实现

3000 位用户、600 件商品，每人有 3 类兴趣，另有 15% 是随便点的。藏起一部分真实兴趣作为测试，改变最大噪声，看 Recall@20。

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(2); r = np.random.default_rng(0); U, I, C = 3000, 600, 24
pop = 1 / (1 + r.permutation(I)) ** .8; cat = r.integers(C, size=I); X, Y = np.zeros((U, I), np.float32), np.zeros((U, I), np.float32)
for u in range(U):                                                        # 每人 3 个兴趣，15% 是误点；随机藏起 30% 作为测试
    k = r.choice(C, 3, replace=False); w = pop * (np.isin(cat, k) + .0); w = .85 * w / w.sum() + .15 * pop / pop.sum(); it = r.choice(I, r.integers(12, 40), replace=False, p=w); h = r.random(len(it)) < .3; X[u, it[~h]] = 1; Y[u, it[h & np.isin(cat[it], k)]] = 1
X, Y = torch.tensor(X), torch.tensor(Y)
def recall(S, K=20): S = S.masked_fill(X > 0, -1e9); t = S.topk(K).indices; ok = Y.sum(1) > 0; return (Y.gather(1, t).sum(1) / Y.sum(1).clamp(1, K))[ok].mean().item()

class Net(nn.Module):
    def __init__(s, T): super().__init__(); s.t = nn.Embedding(T + 1, 10); s.f = nn.Sequential(nn.Linear(I + 10, 200), nn.Tanh(), nn.Linear(200, I))
    def forward(s, x, t): return s.f(torch.cat([F.dropout(F.normalize(x, dim=-1), .3, s.training), s.t(t)], -1))

def diffrec(top, T=5, eps=False, seed=0, epochs=60):                      # top：最后一步的噪声方差 1−ᾱ_T
    torch.manual_seed(seed); var = torch.cat([torch.zeros(1), torch.linspace(top / 10, top, T)]) if top else torch.zeros(T + 1); ab = 1 - var; m = Net(T); o = torch.optim.AdamW(m.parameters(), 1e-3)
    for _ in range(epochs):
        for b in torch.randperm(U).split(200):
            t = torch.randint(1, T + 1, (len(b),)); n = torch.randn(len(b), I); xt = ab[t].sqrt()[:, None] * X[b] + var[t].sqrt()[:, None] * n; l = ((m(xt, t) - (n if eps else X[b])) ** 2).mean(); o.zero_grad(); l.backward(); o.step()
    m.eval()
    @torch.no_grad()
    def infer(T1):                                                        # 先加 T1 步噪声，再确定性地走 T 步反向过程
        x = ab[T1].sqrt() * X + var[T1].sqrt() * torch.randn(U, I)
        for t in range(T, 0, -1):
            tt = torch.full((U,), t); o_ = m(x, tt); x0 = (x - var[t].sqrt() * o_) / ab[t].sqrt() if eps else o_; a = ab[t] / ab[t - 1]
            x = (a.sqrt() * (1 - ab[t - 1]) * x + ab[t - 1].sqrt() * (1 - a) * x0) / var[t] if top else x0          # 后验均值
        return recall(x)
    return infer

if __name__ == "__main__":
    print(f"按热度 {recall(X.sum(0).expand(U, I)):.3f}")
    for top in (0, 1e-4, 1e-2, .1, .5, .9, .99):
        f = [diffrec(top, seed=k) for k in range(2)]; print(f"最大噪声方差 {top:<6} 直接用历史起步 {np.mean([g(0) for g in f]):.3f}  先加一半步数的噪声 {np.mean([g(2) for g in f]):.3f}  加满 {np.mean([g(5) for g in f]):.3f}")
    for T in (2, 20): print(f"T={T:<3} 方差 0.1  {np.mean([diffrec(.1, T, seed=k)(0) for k in range(2)]):.3f}")
    print(f"改为预测噪声，方差 0.1  {diffrec(.1, eps=True)(0):.3f}；方差 0.9  {diffrec(.9, eps=True)(0):.3f}")
```

2 核 CPU 上约 3 分钟，两个种子平均，按热度推荐是 0.131：

| 最大噪声方差 | 直接从历史出发 | 先加一半步数的噪声 | 加满 |
| --- | --- | --- | --- |
| 0（普通自编码器） | 0.533 | 0.533 | 0.533 |
| 0.0001 | 0.521 | 0.520 | 0.519 |
| 0.01 | 0.544 | 0.532 | 0.508 |
| **0.1** | **0.552** | 0.494 | 0.393 |
| 0.5 | 0.489 | 0.340 | 0.216 |
| 0.99 | 0.365 | 0.218 | 0.120 |

- 论文的三条设计都复现了：**噪声要小、推理时不加噪、预测 $x_0$**。改为预测噪声只有 0.088，比按热度还差。
- 步数几乎不影响：2 步 0.553，5 步 0.552，20 步 0.545。
- 但要看清楚：最好的 0.552 相对不加噪声的 0.533 只高 **0.019**。在这个设定里，它更像一个训练得更好的去噪自编码器，“扩散”本身的贡献有限。

## 实验结论

- **DiffRec**：Amazon-book 上 Recall@20 为 0.1010，变分自编码器 MultiVAE 是 0.0935；Yelp 是 0.0960 对 0.0945，差距很小。训练数据含真实误点时，ML-1M 上 MultiVAE 的 Recall@20 反而更高（0.1247 对 0.1236）。
- **DreamRec**：KuaiRec 上 HR@20 为 5.16%，最好的基线是 4.25%；另外两个数据集是 4.78% 对 4.45%、2.26% 对 2.03%。代价是去噪步数多，论文的搜索范围是 50 到 2000 步。
- **LLaDA-Rec**：Scientific 数据上 Recall@10 为 0.0474，TIGER 0.0446。去掉自适应束搜索、每位只取最可能的一个，Recall@5 从 0.0310 掉到 0.0077，说明**解码方法与模型同样重要**。
- **MaskGR**：Beauty 上 Recall@5 为 5.38%，TIGER 4.29%。只用 3 次前向，NDCG@5 就超过需要 4 次的 TIGER 13%。把残差码换成随机码，Recall@10 从 8.15% 掉到 5.53%。
- **MDGR**：线上广告实验中，广告收入 +1.20%，成交额 +3.69%。

## 用在流失预测时

1. 流失预测是判别任务，不需要生成，**不建议**直接套用扩散模型。
2. 可以借用的是训练技巧：对输入特征加很小的噪声或随机遮住，再要求还原，这就是[自监督预训练](../40-self-supervised/timemae.md)。[TimeDART](../40-self-supervised/timedart.md) 正是用扩散做时间序列预训练。
3. 需要“多种可能的未来”而不是一个数时，扩散和流匹配才有不可替代的用处，例如模拟用户未来几周的活动曲线。

## 注意

1. DiffRec 的输入长度等于商品数，商品上百万时难以承受，论文的 L-DiffRec 先聚类再压缩。它也不能处理训练后新增的商品。
2. DreamRec 不用负样本，不等于没有代价：训练和推理都慢，向量还可能坍缩到少数几个点，后续工作专门处理这个问题。
3. 离散扩散一般比逐位生成**步数少**，但每步要重算整段编号，不能像逐位生成那样复用缓存。比较时应看实际延迟，不是步数。
4. 这些论文的基线设置差别很大，MaskGR 与 LLaDA-Rec 报告的 TIGER 成绩来自不同的数据集和实现，不能互相比较。

## 在谱系中的位置

离散扩散建立在 [TIGER](tiger.md) 的语义编号上，与[语言模型直接推荐](llm-rec.md)的逐位书写互为对照。DiffRec 接近[掩码重建](../00-foundations/ssl-paradigms.md)的思路。“随机遮住、按任意顺序填”最早用在序列推荐里的是 [BERT4Rec](sasrec.md)。

## 自测

1. 图像扩散要加到纯噪声，DiffRec 为什么不行，DreamRec 为什么又可以？
2. 一步填完四位编号，速度最快，问题出在哪里？
3. 引导强度 $w=0$ 与 $w=-1$ 有什么不同？

<details>
<summary>参考答案</summary>

1. DiffRec 的个人信息就在被加噪的向量里，加成纯噪声就丢光了。DreamRec 加噪的是下一件商品，个人信息在历史里，作为条件始终完整地提供给网络。
2. 每一位单独取最可能的值，忽略了各位之间的关联，拼出来的编号可能不对应任何商品。
3. $w=0$ 是正常的有条件去噪，用到历史。 $w=-1$ 时两项相消，只剩不看历史的估计，得到的是大众口味。

</details>

## 参考资料

- DiffRec：[arXiv:2304.04971](https://arxiv.org/pdf/2304.04971)；DreamRec：[arXiv:2310.20453](https://arxiv.org/pdf/2310.20453)
- LLaDA-Rec：[arXiv:2511.06254](https://arxiv.org/html/2511.06254v1)；MaskGR：[arXiv:2511.23021](https://arxiv.org/pdf/2511.23021)
- MDGR：[arXiv:2601.19501](https://arxiv.org/html/2601.19501v2)，复杂度分析与离线数据表没有读到

---

上一篇：[语言模型直接推荐](llm-rec.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[CoLES 与 MLEM](coles-mlem.md)
