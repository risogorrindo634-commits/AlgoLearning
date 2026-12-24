# HSTU 与 ULTRA-HSTU：生成式序列转导

> **一句话**：去掉注意力里的 Softmax，保留“匹配了多少次”的强度，再用门控做特征交叉。

- 家族：用户行为
- 时间：ICML 2024；2026-02
- 原文：[arXiv:2402.17152](https://arxiv.org/abs/2402.17152) · [ULTRA-HSTU arXiv:2602.16986](https://arxiv.org/html/2602.16986)

## 要解决什么问题

Softmax 让权重和恒为 1，于是“看过 1 次同类内容”和“看过 100 次”得到的结果差不多，但这个次数恰恰代表偏好强度。

## 图解

```mermaid
flowchart TB
    X["行为序列"] --> N["归一化"]
    N --> P["一次线性投影 + SiLU<br/>拆成 U、V、Q、K"]
    P --> S["QKᵀ + 相对时间/位置偏置"]
    S --> A["SiLU<br/>（不做 Softmax）"]
    A --> AV["与 V 相乘后归一化"]
    P --> G["门控 U"]
    AV --> M["U ⊙ 结果"]
    G --> M
    M --> O["线性 + 残差"]
```

## 一层 HSTU，逐项拆解

### 1. 一层的计算

```math
\begin{aligned}
U,V,Q,K &= \mathrm{Split}\big(\mathrm{SiLU}(f_1(\mathrm{LN}(X)))\big)\\
A &= \mathrm{SiLU}\big(QK^\top + B_{p,t}\big)\\
Y &= X + f_2\big(\mathrm{Norm}(AV)\odot U\big)
\end{aligned}
```

整层只有两个线性变换 $f_1,f_2$，标准 Transformer 层在注意力之外有六个。激活显存因此从约 $33d$ 降到 $14d$，同样的显卡能堆两倍以上的深度。

### 2. 为什么不要 Softmax

论文给了两条理由：

1. **强度信息**。历史中与目标相关的行为数量，本身就是偏好强度，归一化会把它冲淡。
2. **词表不断变化**。在流式场景里，Softmax 假设的固定候选集合并不成立。

**次数为什么会消失**。设有 $n$ 个相关行为，分数都是 $s$，值都是 $v$，无关行为分数很低。Softmax 的输出是

```math
\frac{n\,e^{s}v}{n\,e^{s}+\epsilon}\approx v
```

$n$ 被约掉了。逐元素激活的输出是 $n\,\mathrm{SiLU}(s)\,v$，与次数成正比。

[▶ 动图：偏好强度的 Softmax 与 SiLU](../../demos/ub-intensity.html)

1. 相关行为从 1 次加到 9 次，Softmax 输出从 0.973 变为 0.999，SiLU 求和从 1.76 变为 15.85。
2. 绿线是求和之后再做归一化：1 次为 0.810，9 次为 0.998。归一化会抵消很大一部分强度，所以它在结构里的位置值得细究。
3. 把无关行为的分数从 −4 调到 1，Softmax 也能反映次数了，因为分母里有了可比较的对象。它表达的是**占比**，不是**次数**。

### 3. 相对偏置 $B_{p,t}$

由相对位置和时间差分桶后查表得到，各头共享。同样是“上一个行为”，隔 1 分钟和隔 1 个月查到的偏置不同。

[▶ 动图：HSTU 的时间偏置与窗口](../../demos/ub-hstu-bias.html)

1. 逐步播放：内容匹配、时间偏置、相加后过 SiLU。成段出现的行为里，相邻位置的时间偏置会突然跳变，位置编码无法表达这一点。
2. 衰减强度为 1 时，预测位置有 84% 的权重落在最近 7 天；调到 0 则只有 43%。
3. 最后一步是 ULTRA-HSTU 的局部加全局窗口，格数从 210 降到 119。绿框以外的格子不计算。

### 4. 与 $U$ 相乘有什么用

$\mathrm{Norm}(AV)$ 是从历史汇总来的特征， $U$ 是当前 Token 自身的特征。逐元素相乘等于显式的二阶交叉，取代了传统推荐模型里专门的特征交叉模块，也取代了 FFN，可以看成 SwiGLU 的变体。

### 5. 从逐曝光训练到生成式训练

传统排序模型为每次曝光重算一遍整个历史，同一用户的历史被编码了 $N$ 次。HSTU 把一个用户的整段序列作为一个样本，内容与动作交替排列，一次前向同时预测所有动作，训练成本降低 $O(N)$ 倍。

**代价怎样降下来的**。设一位用户有 $N$ 次行为。逐曝光训练时，每次曝光都要对前面的历史做一遍注意力，代价约为 $\sum_{n\le N}(n^2d+nd^2)=O(N^3d+N^2d^2)$。整段序列一次前向，代价是 $O(N^2d+Nd^2)$，正好少一个 $N$。

即便如此， $N^2$ 仍由少数超长用户主导。HSTU 再加一步**随机长度**（Stochastic Length）：长度 $n_i\le N^{\alpha/2}$ 的用户照常；更长的用户，以概率 $N^\alpha/n_i^2$ 使用完整历史，否则只抽 $N^{\alpha/2}$ 个行为。单个用户的期望注意力代价满足

```math
\frac{N^\alpha}{n_i^2}\,n_i^2+\Big(1-\frac{N^\alpha}{n_i^2}\Big)\big(N^{\alpha/2}\big)^2\;\le\;2N^\alpha
```

于是每位用户的代价从最多 $N^2$ 降到 $O(N^\alpha)$，而长历史偶尔仍完整出现，模型见过长距离的规律。

[▶ 动图：随机长度](../../demos/ub-stochlen.html)

1. $\alpha=1.6$、最长 4096：保留 34% 的 Token，注意力计算量只剩 11%。
2. $\alpha=1.4$：注意力只剩 2%。 $\alpha=2$ 等于不抽样。
3. 最大长度加到 8192，同样的 $\alpha$ 只剩 8%。序列越长越划算。

论文实测的 Token 删减比例：

| $\alpha$ | 1024 | 2048 | 4096 | 8192 |
| --- | --- | --- | --- | --- |
| 1.6 | 71.5% | 76.1% | 80.5% | 84.4% |
| 1.7 | 56.1% | 63.6% | 69.8% | 75.6% |
| 1.8 | 40.2% | 45.3% | 54.1% | 66.4% |

主要任务的 NE 变差不超过 0.002。这里“抽哪些行为”影响很小：贪心、按特征加权、随机三种抽法的 NE 为 0.495、0.494、0.495。

**线上推理**也有对应的办法。上千个候选若逐个拼到历史后面，历史要重算上千次。M-FALCON 把 $b_m$ 个候选并排放在同一段历史之后，用掩码让它们互不可见，代价从 $O(b_mn^2)$ 降为 $O((n+b_m)^2)$，历史部分还能缓存。论文称复杂度高 285 倍的模型，吞吐量仍是原来的 1.5 到 3 倍。

### 6. ULTRA-HSTU 的三项改动

| 改动 | 做法 | 效果 |
| --- | --- | --- |
| 输入 | 动作嵌入直接加到物品上，不再单独占位 | 序列减半，注意力代价约为四分之一 |
| 注意力 | 局部窗口 $K_1$ 加全局窗口 $K_2$ | 复杂度变为线性 |
| 拓扑 | 先用几层看全部历史，再截取近期继续加深 | 深度集中在最有用的部分 |

消融很有意思：去掉全局窗口，指标变差 0.35%；去掉局部窗口只变差 0.03%。远处的历史比想象中重要。候选物品的动作必须置零，否则等于泄漏标签。

## 手算例子

目标 Token 对历史的分数为：相关行为 2，无关行为 −4。相关行为的值为 1，无关为 0。

| 历史 | Softmax 输出 | SiLU 加权和 |
| --- | --- | --- |
| 1 个相关 + 9 个无关 | $\frac{e^2}{e^2+9e^{-4}}\approx0.978$ | $\mathrm{SiLU}(2)\times1=1.76$ |
| 9 个相关 + 1 个无关 | $\approx0.9997$ | $1.76\times9=15.9$ |

Softmax 几乎看不出 1 次和 9 次的区别，SiLU 相差 9 倍。

## 从零实现

```python
import math, torch, torch.nn as nn, torch.nn.functional as F

for n in (1, 9):
    s = torch.cat([torch.full((n,), 2.), torch.full((10-n,), -4.)]); v = (s > 0).float()
    print(n, "次相关  Softmax", round((s.softmax(0)*v).sum().item(), 4), " SiLU", round((F.silu(s)*v).sum().item(), 2))

class HSTU(nn.Module):
    def __init__(self, d, h=4, buckets=16, softmax=False, use_bias=True):
        super().__init__()
        self.h, self.sm, self.ub, self.ln = h, softmax, use_bias, nn.LayerNorm(d)
        self.f1, self.f2, self.norm = nn.Linear(d, 4*d, bias=False), nn.Linear(d, d), nn.LayerNorm(d)
        self.bias = nn.Embedding(buckets, 1); nn.init.zeros_(self.bias.weight)
    def forward(self, x, t):                                       # t: 每个行为的时间
        B, n, d = x.shape
        u, v, q, k = F.silu(self.f1(self.ln(x))).chunk(4, -1)
        sp = lambda a: a.view(B, n, self.h, d//self.h).transpose(1, 2)
        dt = (t[:, :, None] - t[:, None]).clamp_min(0)
        bucket = (torch.log2(dt + 1)).long().clamp_max(15)         # 时间差按对数分桶
        s = sp(q) @ sp(k).transpose(-1, -2)/math.sqrt(d//self.h) + self.ub*self.bias(bucket)[..., 0][:, None]
        causal = torch.ones(n, n).tril().bool()
        a = s.masked_fill(~causal, -math.inf).softmax(-1) if self.sm else F.silu(s) * causal
        o = (a @ sp(v)).transpose(1, 2).reshape(B, n, d)
        return x + self.f2((o if self.sm else self.norm(o)) * u)

# 任务：判断最近 8 天内，目标类别是否至少出现 2 次
def data(b, n=24):
    c = torch.randint(0, 4, (b, n)); c[:, -1] = 4                  # 最后一位是查询 Token
    t = torch.cumsum(torch.rand(b, n)*2, 1); near = (t[:, -1:] - t) <= 8
    return c, t, ((c == 0) & near).sum(1).ge(2).float()

def run(softmax, use_bias=True):
    torch.manual_seed(0); emb, l1, out = nn.Embedding(5, 32), HSTU(32, softmax=softmax, use_bias=use_bias), nn.Linear(32, 1)
    ps = [*emb.parameters(), *l1.parameters(), *out.parameters()]; opt = torch.optim.Adam(ps, 3e-3)
    f = lambda c, t: out(l1(emb(c), t)[:, -1])[:, 0]
    for _ in range(600):
        c, t, y = data(256); loss = F.binary_cross_entropy_with_logits(f(c, t), y)
        opt.zero_grad(); loss.backward(); opt.step()
    c, t, y = data(4000); return round(((f(c, t) > 0) == y).float().mean().item(), 3)
print("SiLU 无时间偏置", run(False, False), "  SiLU 有偏置", run(False), "  Softmax 有偏置", run(True))
```

在这个小任务上，时间偏置带来的提升很大，SiLU 与 Softmax 则几乎没有差别。小网络可以借助其他 Token 间接还原次数，两者的差距要在大规模长历史数据上才显现，见下面的论文结果。

## 关键参数实验

上一节的小任务看不出 Softmax 与 SiLU 的差别，因为只需要判断“是否至少 2 次”。换成直接要求输出**次数**：历史里同类行为有 0 到 40 次，训练时历史长度为 40 到 100，测试时换成 50、100、200、400。

```python
import torch, torch.nn as nn, torch.nn.functional as F
def data(n, L, C=20):                                        # 目标值与“历史中同类行为的次数”成正比；次数最多约 40
    k = torch.randint(0, min(L, 40) + 1, (n,)); h = torch.randint(1, C, (n, L)); h = torch.where(torch.rand(n, L).argsort(1) < k[:, None], 0, h); return h, k.float()/20
class Net(nn.Module):
    def __init__(s, act, norm, C=20, d=32): super().__init__(); s.act, s.norm = act, norm; s.e = nn.Embedding(C, d); s.q, s.k, s.v = (nn.Linear(d, d, bias=False) for _ in range(3)); s.u = nn.Linear(d, d); s.ln = nn.LayerNorm(d); s.o = nn.Sequential(nn.Linear(d, 32), nn.GELU(), nn.Linear(32, 1))
    def forward(s, h):
        x, t = s.e(h), s.e(torch.zeros(len(h), 1, dtype=torch.long)); a = s.q(t) @ s.k(x).transpose(1, 2)/32**.5
        a = a.softmax(-1) if s.act == "softmax" else F.silu(a)/(h.shape[1] if s.act == "mean" else 10); y = (a @ s.v(x))[:, 0]
        return s.o((s.ln(y) if s.norm else y)*s.u(t[:, 0]))[:, 0]
def run(act, norm, seed, steps=1200):
    torch.manual_seed(seed); m = Net(act, norm); opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(steps): h, y = data(256, int(torch.randint(40, 101, (1,)))); l = F.mse_loss(m(h), y); opt.zero_grad(); l.backward(); opt.step()
    torch.manual_seed(9)
    with torch.no_grad(): return [((m(h) - y)**2).mean().item()**.5*20 for h, y in (data(2000, L) for L in (50, 100, 200, 400))]
for name, a in {"Softmax": ("softmax", 0), "SiLU 求和": ("silu", 0), "SiLU 求和 + LayerNorm": ("silu", 1)}.items(): print(name, [round(v, 1) for v in run(*a, 0)])   # 长度 50、100、200、400 上的次数误差
```

数字是次数的均方根误差，3 个随机种子平均：

| 注意力 | 长度 50 | 长度 100 | 长度 200 | 长度 400 |
| --- | --- | --- | --- | --- |
| Softmax | 5.9 | 5.4 | 13.2 | 18.6 |
| **SiLU 求和** | **0.1** | **0.1** | **0.3** | **1.0** |
| SiLU 求和，再做 LayerNorm | 5.1 | 6.0 | 14.7 | 19.5 |
| SiLU 除以历史长度 | 5.1 | 6.1 | 13.8 | 19.1 |

怎么读：

- **Softmax 学到的是占比**。训练长度范围内误差已有 5 次以上，历史变长后，同样的次数占比变小，它就低估。
- **SiLU 求和学到的是次数**，长度放大到训练时的 4 倍，误差仍只有 1 次。
- **紧跟着做 LayerNorm，优势就全部消失**。归一化除掉了整体大小，而次数正好写在大小里。HSTU 的公式里恰好有 $\mathrm{Norm}(AV)$。完整模型还能借助残差、相对偏置和多个头间接保留一部分，但不要以为去掉 Softmax 就自动得到了强度。若次数对任务重要，最稳妥的做法是把它直接作为特征输入。

## 实验结论

合成数据 HR@10：Transformer 0.0442，去掉偏置且用 Softmax 的 HSTU 0.0617，去掉偏置的 HSTU 0.0893。

工业排序数据（归一化熵 NE，越低越好；E 为主要互动任务，C 为消费任务）：

| 版本 | E-task | C-task |
| --- | --- | --- |
| 无偏置 + Softmax | .5067 | .7931 |
| 无偏置 | .4980 | .7860 |
| Transformer++ | .4945 | .7822 |
| **完整 HSTU** | **.4937** | **.7805** |

- 去掉 Softmax 的收益明显，时间偏置的收益同样重要。
- 调好的 Transformer++ 与完整 HSTU 差距其实不大，HSTU 的另一半价值在速度：8192 长度时训练最多快 15.2 倍。
- 线上 E-task 提升 12.4%。

### 公开数据与规模

| HR@10 | SASRec | HSTU | HSTU-large |
| --- | --- | --- | --- |
| ML-1M | 0.2853 | 0.3097 | **0.3294** |
| ML-20M | 0.2906 | 0.3252 | **0.3567** |
| Amazon Books | 0.0292 | 0.0404 | **0.0469** |

- 工业检索任务的对数困惑度：Transformer 4.069，HSTU 去掉偏置 4.021，Transformer++ 4.015，**完整 HSTU 3.978**。排序任务上，普通 Transformer 训练中直接出现 NaN。
- 计算量每增加一个 $e$ 倍，排序主任务的 NE 降低约 0.0053。论文在 3 个数量级的范围内没有看到变平，这是它把推荐模型称为“基础模型”的主要依据。
- 用 Softmax 的版本要把学习率降到约十分之一才能稳定训练，对比时要注意各自是否调好。

### ULTRA-HSTU 的对照

相对 ULTRA-HSTU 的 NE 变差幅度，越小越好：

| 模型 | C-task | E-task |
| --- | --- | --- |
| HSTU | +0.43% | +0.04% |
| Transformer | +0.57% | +0.59% |
| STCA（只用目标做交叉注意力） | +0.94% | +0.74% |
| SASRec | +1.12% | +1.28% |
| DIN | +1.41% | +1.91% |

- **自注意力值得加深**。叠到 12 层，自注意力的 NE 改善 0.46%，只让目标读历史的交叉注意力改善 0.14%。
- 把动作并入物品 Token，训练计算量减少 32.5%，推理减少 63.5%。合计训练效率 5.3 倍，推理 21.4 倍。线上消费任务 +4.11%，互动任务 +2.27% 到 +8.2%。

## 使用提醒

- 去掉 Softmax 后，历史长度不同的用户数值范围差别很大，输出处的归一化不可省，也要注意它会抵消一部分强度信息。若强度特别重要，可以把有效历史长度作为额外输入，见 [LAIN](lain.md)。
- 收益主要来自上千步的长历史。只有十几步时，应作为一个待验证的对照，而不是默认选择。

## 注意

去掉 Softmax 后数值范围不受控，归一化的位置很重要。

## 在谱系中的位置

是 [Transformer 与自注意力](../00-foundations/transformer.md) 的变体；工业对照见 [Alibaba LUM](lum.md)、[OneTrans](onetrans.md)。

## 自测

1. 把同一段行为历史重复一遍，Softmax 注意力和 HSTU 的输出分别会怎么变？
2. 局部窗口去掉只差 0.03%，全局窗口去掉差 0.35%，能说明近期行为不重要吗？
3. HSTU 层为什么可以不要 FFN？

<details>
<summary>参考答案</summary>

1. Softmax 的权重会重新归一，忽略位置偏置时输出基本不变。HSTU 的求和会随匹配次数增大，但后面的归一化会抵消一部分幅度。
2. 不能。去掉局部窗口后，近期信息还能通过目标 Token、多层传递和截取近期的深层部分进入模型。消融测的是“在其他部分都保留时”的边际作用。
3. 门控乘法 $\mathrm{Norm}(AV)\odot U$ 已经提供了非线性和特征交叉，作用接近 SwiGLU。省下的线性层换成更深的堆叠，效果更好。

</details>

## 参考资料

- HSTU：[arXiv:2402.17152](https://arxiv.org/pdf/2402.17152)，公式见第 3 节，消融见表 2、表 5
- ULTRA-HSTU：[arXiv:2602.16986](https://arxiv.org/html/2602.16986)
- 官方代码：[meta-recsys/generative-recommenders](https://github.com/meta-recsys/generative-recommenders)

---

上一篇：[PinnerFormer](pinnerformer.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[Alibaba LUM](lum.md)
