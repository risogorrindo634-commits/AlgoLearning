# LAIN：照顾短历史用户

> **一句话**：把“历史有多长”作为条件告诉模型，让长短用户各得其所。

- 家族：用户行为
- 时间：2026-01
- 原文：[arXiv:2601.19142](https://arxiv.org/html/2601.19142)

## 要解决什么问题

把最大序列长度调大，长历史用户受益，短历史用户反而变差，因为训练信号被长序列主导，注意力也过分集中。

## 图解

```mermaid
flowchart LR
    L["有效历史长度 L"] --> SLE["长度编码<br/>可学习频率的 sin / cos"]
    SLE --> P["生成 4 个提示 Token<br/>拼到序列最前"]
    SLE --> QK["注入 Q 和 K"]
    L --> T["长度相关温度 τ<br/>越短越大"]
    P --> A["注意力"]
    QK --> A
    T --> A
    S["行为序列"] --> A
    A --> Y["点击率"]
```

## 问题与三个模块

### 1. 问题从何而来

把最大历史长度从 100 调到 1000，平均指标上升，但短历史用户反而变差。论文找到两个原因：

- **样本不均衡**：长历史用户产生更多训练样本，梯度由他们主导。
- **注意力极化**：为长序列学到的尖锐注意力，用在只有几条行为的用户身上，等于把判断押在一两条行为上。论文用基尼系数衡量集中程度，短序列上基线为 0.338–0.347，加入 LAIN 后为 0.318。

**把“被主导”写成公式**。设模型里有一个共用参数 $\theta$（例如注意力的尖锐程度），短、长两组用户各自的最优值是 $\theta_s,\theta_l$，损失近似为二次函数，曲率相同，两组样本数为 $n_s,n_l$。总损失的最优解是

```math
\theta^*=\frac{n_s\theta_s+n_l\theta_l}{n_s+n_l},\qquad \theta^*-\theta_s=\frac{n_l}{n_s+n_l}\,(\theta_l-\theta_s)
```

短历史用户多承担的损失与 $\big(\frac{n_l}{n_s+n_l}\big)^2$ 成正比。注意 $n$ 是**样本数**，不是用户数：57% 的用户历史很短，但长历史用户每人产生的样本多得多。只要 $\theta$ 能随长度变化，两边就能各取所需，这正是 LAIN 的出发点。

[▶ 动图：同一个参数，要听谁的](../../demos/ub-lain-share.html)

1. 短历史用户占 57%，长历史用户的样本是 15 倍。停下时短历史用户比自己的最优多损失 0.487，长历史用户只多 0.006。
2. 把倍数调到 1，变成 0.067 对 0.184，用户数多的一方说了算。
3. 勾选“把长度告诉模型”，两边都到达各自的最低点。

### 2. 三个模块

**长度编码（SLE）**：用可学习频率的正余弦把长度变成向量：

```math
f=[\sin(L\omega);\cos(L\omega)],\qquad h_{len}=\mathrm{MLP}(\mathrm{LN}(\mathrm{Linear}(f)))
```

不直接输入数字 $L$，原因与[数值嵌入](../20-tabular/numerical-embeddings.md)相同：便于表达非线性，例如“20 条以内差别很大，500 条以上都一样”。

**长度提示（LCP）**：由 $h_{len}$ 生成 4 个 Token 拼到序列最前。即使历史几乎为空，注意力也有内容可看。

**长度调制注意力（LMA）**：长度向量注入 Q 和 K，并调整温度。注意公式中 $\tau$ 在根号里：

```math
\alpha_{ij}=\mathrm{softmax}_j\Big(\frac{Q_i'\cdot K_j'}{\sqrt{d\,\tau}}\Big),\qquad \tau=1+\gamma\,\sigma(-\beta(L-L_0))
```

$L_0$ 是数据集平均长度。 $L\gg L_0$ 时 $\tau\to1$，与标准注意力相同； $L\ll L_0$ 时 $\tau\to1+\gamma$，分布变平。

[▶ 动图：LAIN 的长度温度](../../demos/ub-lain-temp.html)

1. 历史只有 3 条时， $\tau=3.92$，最大一条的权重从 91% 降到 71%，基尼系数从 0.60 降到 0.42。
2. 历史到 40 条时 $\tau=1.00$，与标准注意力重合。
3. $\beta$ 决定过渡的快慢：0.05 时 40 条历史仍有 $\tau=1.67$，1 时接近硬切换。

### 3. 短历史就一定该放平吗

不要把 LAIN 的方向当成普遍规律。下面的动图用一个简单的模拟，对不同历史长度分别测出最好的温度。

[▶ 动图：长短历史用户的取舍](../../demos/ub-lain-groups.html)

1. 固定 $\tau=1$，历史 3 条时恰好最优，80 条时为 96.1%，而最好的 $\tau=8$ 能到 99.3%。一个温度确实照顾不了所有人。
2. 但在这个模拟里，历史**越长**最好的 $\tau$ 反而越大，与 LAIN 的调整方向相反。原因是分数带噪声，行为越多，越容易出现一条碰巧得高分的无关行为。
3. 噪声调到 0.2，几乎不需要放平。

所以，LAIN 有效的前提是论文描述的那种情况：模型的分数主要由长历史用户训练出来，对短历史用户过于尖锐。换到自己的数据，应先按长度分组测出温度的影响，再决定方向。让 $\gamma$ 可以学成负值，是一个便宜的检验办法。

## 手算例子

分数（已除以 $\sqrt d$） $[4,1,0]$， $\gamma=3$：

| 用户 | $\tau$ | 实际分数 | 权重 |
| --- | --- | --- | --- |
| 长历史 | 1 | $[4,1,0]$ | $[0.94,0.05,0.02]$ |
| 短历史 | 4 | $[2,0.5,0]$ | $[0.74,0.16,0.10]$ |

短历史用户的判断不再完全依赖第一条行为。

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

s = torch.tensor([4., 1., 0.])
for tau in (1., 4.): print(tau, (s/tau**.5).softmax(0).round(decimals=2).tolist())

class LAIN(nn.Module):
    def __init__(self, V=20, d=32, k=4, L0=15., on=True):
        super().__init__(); self.d, self.k, self.on, self.L0 = d, k, on, L0
        self.e, self.t = nn.Embedding(V, d), nn.Embedding(V, d)
        self.om = nn.Parameter(torch.randn(16)*.3); self.enc = nn.Sequential(nn.Linear(32, d), nn.LayerNorm(d), nn.Linear(d, d), nn.GELU())
        self.pr, self.lq, self.lk = nn.Linear(d, k*d), nn.Linear(d, d), nn.Linear(d, d)
        self.Q, self.K, self.g, self.b = nn.Linear(d, d), nn.Linear(d, d), nn.Parameter(torch.tensor(1.)), nn.Parameter(torch.tensor(.3))
        self.o = nn.Sequential(nn.Linear(2*d, 64), nn.GELU(), nn.Linear(64, 1))
    def forward(self, seq, mask, tgt):                      # mask: True 表示真实行为
        x, q = self.e(seq), self.t(tgt); Q, K, tau = self.Q(q), self.K(x), 1.
        if self.on:
            L = mask.sum(1, keepdim=True).float(); h = self.enc(torch.cat([(L*self.om).sin(), (L*self.om).cos()], 1))
            P = self.pr(h).view(-1, self.k, self.d); x = torch.cat([P, x], 1)                      # 长度提示
            mask = torch.cat([torch.ones(len(x), self.k, dtype=torch.bool), mask], 1)
            Q, K = Q + self.lq(h), self.K(x) + self.lk(h)[:, None]                                 # 长度注入 Q、K
            tau = 1 + torch.sigmoid(-self.b*(L - self.L0))*F.softplus(self.g)                      # 短序列温度更高
        a = ((K @ Q[..., None])[..., 0]/(self.d*tau)**.5).masked_fill(~mask, -1e9).softmax(1)
        return self.o(torch.cat([(a[..., None]*x).sum(1), q], 1))[:, 0]

def data(b):
    """每人偏好一个 5 类中的大类。长历史用户行为更集中，短历史用户 60% 且样本占比低。"""
    short = torch.rand(b) < 0.25; L = torch.where(short, torch.randint(2, 6, (b,)), torch.randint(25, 41, (b,)))
    pref = torch.randint(0, 4, (b,)); noise = torch.rand(b, 40) < torch.where(short, .45, .3)[:, None]
    cat = torch.where(noise, torch.randint(0, 4, (b, 40)), pref[:, None]); seq = cat*5 + torch.randint(0, 5, (b, 40))
    tgt = torch.randint(0, 20, (b,)); p = torch.where(tgt//5 == pref, .85, .15)
    return seq, torch.arange(40) < L[:, None], tgt, (torch.rand(b) < p).float(), short

def auc(s, y): r = s.argsort().argsort().float() + 1; n = y.sum(); return ((r[y == 1].sum() - n*(n+1)/2)/(n*(len(y)-n))).item()
for on in (False, True):
    torch.manual_seed(0); m = LAIN(on=on); opt = torch.optim.Adam(m.parameters(), 2e-3)
    for _ in range(600):
        s, k, t, y, _ = data(256); l = F.binary_cross_entropy_with_logits(m(s, k, t), y); opt.zero_grad(); l.backward(); opt.step()
    torch.manual_seed(9); s, k, t, y, sh = data(20000)
    with torch.no_grad(): p = m(s, k, t)
    print("LAIN" if on else "基线", " 短历史 AUC", round(auc(p[sh], y[sh]), 4), " 长历史 AUC", round(auc(p[~sh], y[~sh]), 4))
```

在这个玩具任务上，LAIN **没有**胜过基线（短历史 AUC 约 0.728 对 0.731，差距在随机波动之内）。原因可能是任务太简单，普通注意力已经够用。所以这段代码只用来看清三个模块怎样接入，以及**评测要按历史长度分组**；效果请以下面的论文数字为准。

## 关键参数实验

把训练集里的短历史用户压到 5%，测试集长短各半。真实兴趣强度都一样，只是历史长度不同。同时加入“给短历史样本加权”作为最便宜的对照。除了分组 AUC，还看**合在一起的 AUC** 和短历史用户的对数损失，后者反映概率准不准。

```python
import torch, torch.nn as nn, torch.nn.functional as F
def users(n, share, C=16, M=60, g=None):                    # share：短历史用户占训练样本的比例
    short = torch.rand(n) < share; L = torch.where(short, torch.randint(2, 9, (n,)), torch.randint(30, M + 1, (n,))); pref = (torch.randn(n, C)*1.5).softmax(1)
    h = torch.multinomial(pref, M, replacement=True); c = torch.randint(0, C, (n,)); y = (torch.rand(n) < torch.sigmoid(2.2*(pref[torch.arange(n), c]*C - 1).clamp(-1, 2))).float(); return h, torch.arange(M)[None] < L[:, None], L, c, y
class Net(nn.Module):
    def __init__(s, slen=False, prompt=False, temp=False, d=32):
        super().__init__(); s.o_ = slen, prompt, temp; s.e = nn.Embedding(16, d); s.q, s.k = nn.Linear(d, d), nn.Linear(d, d); s.w = nn.Parameter(torch.randn(8)*.5); s.len = nn.Sequential(nn.Linear(16, d), nn.GELU(), nn.Linear(d, d)); s.pr = nn.Linear(d, 2*d); s.g = nn.Parameter(torch.tensor([0., .1])); s.out = nn.Sequential(nn.Linear(3*d if slen else 2*d, 64), nn.GELU(), nn.Linear(64, 1))
    def forward(s, h, m, L, c):
        sl, pr, tp = s.o_; x, t = s.e(h), s.e(c); z = torch.log(L.float())[:, None]*s.w; f = s.len(torch.cat([z.sin(), z.cos()], 1))
        if pr: x = torch.cat([s.pr(f).view(len(h), 2, -1), x], 1); m = torch.cat([torch.ones(len(h), 2, dtype=torch.bool), m], 1)
        a = (s.q(t)[:, None]*s.k(x)).sum(-1)/32**.5
        if tp: a = a/(1 + s.g[0]*torch.sigmoid(-s.g[1]*(L[:, None] - 20.))).clamp_min(.05)
        u = (a.masked_fill(~m, -1e9).softmax(1)[..., None]*x).sum(1); return s.out(torch.cat([u, t] + ([f] if sl else []), 1))[:, 0]
def auc(p, y): r = p.argsort().argsort().float() + 1; n1 = y.sum(); return ((r[y > 0].sum() - n1*(n1 + 1)/2)/(n1*(len(y) - n1))).item()
def run(seed, share, steps=1200, reweight=False, **o):
    torch.manual_seed(seed); D = users(20000, share); m = Net(**o); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4)
    for _ in range(steps):
        i = torch.randint(0, 20000, (256,)); h, mk, L, c, y = (v[i] for v in D); l = F.binary_cross_entropy_with_logits(m(h, mk, L, c), y, reduction="none"); w = torch.where(L < 10, .5/share, .5/(1 - share)) if reweight else 1.; opt.zero_grad(); (l*w).mean().backward(); opt.step()
    torch.manual_seed(77); h, mk, L, c, y = users(12000, .5)
    with torch.no_grad(): p = m(h, mk, L, c)
    ll = F.binary_cross_entropy_with_logits(p, y, reduction="none"); return auc(p[L < 10], y[L < 10]), auc(p[L > 10], y[L > 10]), auc(p, y), ll[L < 10].mean().item(), ll[L > 10].mean().item()
for name, o in {"基线": {}, "重加权": dict(reweight=True), "三项都加": dict(slen=True, prompt=True, temp=True)}.items(): print(name, [round(v, 3) for v in run(0, .05, steps=800, **o)])
```

3 个随机种子平均：

| 设置 | 短历史 AUC | 长历史 AUC | 合并 AUC | 短历史对数损失 |
| --- | --- | --- | --- | --- |
| 基线 | 0.652 | 0.792 | 0.714 | 0.691 |
| 基线，短历史样本加权 | 0.635 | 0.745 | 0.685 | 0.704 |
| 只把长度接到输出层 | 0.649 | 0.792 | 0.728 | 0.645 |
| 只加长度提示 | 0.650 | **0.795** | **0.729** | 0.640 |
| 只加长度温度 | 0.652 | 0.792 | 0.714 | 0.683 |
| 三项都加 | 0.649 | 0.793 | **0.729** | **0.639** |
| 对照：短历史占比改为 60%，基线 | 0.653 | 0.780 | 0.713 | 0.621 |

怎么读：

- **组内排序没有改善，概率却准了很多**。告诉模型长度之后，短历史用户的对数损失从 0.691 降到 0.639，合并 AUC 从 0.714 升到 0.729。模型学会的是“证据少就不要下重注”：历史只有 3 条时，把预测拉回平均水平。
- **短历史 AUC 低，是因为信息少**。训练集里短历史用户从 5% 提到 60%，这一组的 AUC 几乎不变。两条行为能给出的证据就这么多，再好的注意力也变不出来。
- **便宜的做法已经够用**：只把长度接到输出层，就拿到了大部分收益。温度调节在这里几乎没有作用。
- **加权反而有害**，两组都下降。它放大了少数样本的噪声。
- 只看分组 AUC 会以为 LAIN 完全没用，只看合并 AUC 又会以为它改善了每组的排序。两种指标要一起看。

## 实验结论

MicroVideo1.7M 上，历史少于 100 的用户（TWIN 为基线）：

| 指标 | TWIN | 加 LAIN | 变化 |
| --- | --- | --- | --- |
| AUC | 0.7108 | 0.7184 | +1.08% |
| GAUC | 0.6951 | 0.6986 | +0.51% |
| Logloss | 0.4120 | 0.4031 | −2.17% |

全体用户的最大提升是 1.15%（TWIN 在 EBNeRD-small 上），两个数字来自不同数据集，不要混用。这里的百分比是相对变化。

### 按长度分组，谁受益更多

| 历史长度 | TWIN | 加 LAIN | 相对提升 |
| --- | --- | --- | --- |
| 0–100 | 0.7108 | 0.7184 | +1.08% |
| 100–200 | 0.7212 | 0.7248 | +0.50% |
| 200 以上 | 0.7125 | 0.7238 | **+1.58%** |
| 全部 | 0.7158 | 0.7233 | +1.04% |

提升最大的其实是**长历史用户**，不是论文想照顾的短历史用户。结论更准确的说法是“让模型知道长度，各组都有改善”，“专门拯救短历史用户”并没有得到这张表的支持。

### 消融

| 版本 | AUC | GAUC | Logloss |
| --- | --- | --- | --- |
| **完整** | **0.7233** | **0.7093** | **0.4097** |
| 去掉长度提示 | 0.7228 | 0.7083 | 0.4107 |
| 去掉短历史分支 | 0.7226 | 0.7077 | 0.4137 |
| 去掉温度 | 0.7212 | 0.7082 | 0.4111 |
| 长度不注入 Q、K | 0.7195 | 0.7071 | 0.4148 |
| 去掉整个长度调制注意力 | 0.7189 | – | – |

长度注入 Q、K 贡献最大，4 个提示 Token 贡献最小。超参数在论文扫描的范围内，AUC 介于 0.7216 与 0.7248，与各模块的贡献是同一量级，所以换数据时调参与加模块同样重要。

## 用在流失预测上

- 用“有效在场周数”和“缺席比例”代替序列长度。
- 从最便宜的版本开始：只把长度编码拼进读出层；有效再加温度调制。
- 小心捷径：在场周数本身可能与流失标签高度相关，要分组检查模型是否只学到了“历史短就会流失”。

## 注意

它是插件式改造。论文中 TWIN 模型在短序列用户上的 AUC 相对提升 1.08%。

## 在谱系中的位置

“把干扰因素当条件输入”的思路与 [Sample Age](../60-optimization-transfer/sample-age.md) 相同。

## 自测

1. 温度变大时，注意力权重变得更尖还是更平？
2. 加入长度编码后，短历史用户的 AUC 提高了。怎样确认不是因为“历史短”本身就能预测标签？
3. 长度提示 Token 对空历史用户有什么特殊作用？

<details>
<summary>参考答案</summary>

1. 更平。分数被除以更大的数，差距缩小，权重更均匀。
2. 在每个长度组内部计算 AUC。组内长度几乎相同，长度捷径无法起作用。若组内没有提升，说明只是用上了捷径。
3. 没有它时，注意力在空序列上没有可看的内容，输出无意义。提示给出一个随长度变化的默认兴趣，相当于冷启动先验。

</details>

## 参考资料

- 论文：[arXiv:2601.19142](https://arxiv.org/html/2601.19142)
- 基线 TWIN：[arXiv:2302.02352](https://arxiv.org/abs/2302.02352)
- 条件调制的通用方法 FiLM：[arXiv:1709.07871](https://arxiv.org/abs/1709.07871)

---

上一篇：[FAT](fat.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[时间间隔编码与目标解耦（TIN / TdPE）](time-interval.md)
