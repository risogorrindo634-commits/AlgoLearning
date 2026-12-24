# PRAGMA：把银行流水做成一个通用底座

> **一句话**：每条流水是一组“字段名 + 字段值”，先在流水内部汇总，再在流水之间互看。遮住字段、整条流水或整类字段来预训练，然后用很少的参数适配各种金融任务。

- 家族：用户行为
- 时间：2026
- 原文：[PRAGMA: Revolut Foundation Model](https://arxiv.org/abs/2604.08649)

## 要解决什么问题

一家银行有许多预测任务：信用违约、欺诈、推荐、营销响应、客户价值。通常每个任务各有一支团队，各自从同一份流水里手工做特征。PRAGMA 想用一个预训练模型代替这些重复劳动。

难点是数据的形状：

1. 一条流水同时有类别（类型）、数值（金额）、文字（商户名）和时间。
2. 不同来源的流水字段不同：刷卡、转账、登录各有各的字段。
3. 一个人有成千上万条流水，逐字段排开会过长。

## 推导

### 第一步：字段名和字段值分开编码

```math
e=\mathrm{Emb}_{\text{字段名}}(k)+\mathrm{Emb}_{\text{字段值}}(v)+\text{时间编码}
```

- **数值**按分位数切成若干档，每档一个 Token。金额不怕极端值，也不需要假设分布。
- **文字**用子词切分。
- **类别**直接查表。

字段名必须参与，否则“第 3 档”出现在金额里和出现在次数里会变成同一个意思。

[▶ 动图：一条流水怎样变成 Token](../../demos/prag-token.html)

1. 播放。金额分 8 档时，42.5 元落在第 4 档，代表约 24 到 71 元。
2. 第三步，一条流水的 4 个 Token 汇总成 1 个向量，4 条流水从 16 个 Token 变成 4 个。
3. 把档数调到 3，不同大小的金额更容易挤进同一档。调到 20，区分更细，但每档样本更少。

### 第二步：两级编码

- **流水编码器**：只看一条流水内部，输出一个向量。
- **历史编码器**：各条流水的向量之间双向互看。
- 另有一个**资料编码器**处理静态信息，如账户类型和当前余额。

设 $n$ 条流水，每条 $m$ 个字段。逐字段排开，注意力的代价是 $(nm)^2$；分两级是 $nm^2+n^2$。 $n=1000,m=10$ 时，从 1 亿降到 110 万，约 1/90。

### 第三步：三种粒度的遮挡

预训练任务是完形填空，难点在于遮什么：

[▶ 动图：遮什么，决定了模型必须看哪里](../../demos/prag-mask.html)

1. **随机遮单个字段**（论文比例 15%）。同一条流水的其他字段还在，看商户就能猜类型，学到的主要是字段搭配。
2. **遮住整条流水**（10%）。同一列没有线索，只能根据前后流水推断，这才需要理解习惯。
3. **遮住整类字段**（10%）。整段历史都看不到金额，必须从其他字段推断金额水平。
4. 调高遮挡比例，前两种情况的可用线索变少，题目更难。

### 第四步：用低秩增量适配任务

预训练后冻结全部权重，每个线性层旁边加两个窄矩阵：

```math
W'=W+\alpha\,AB,\qquad A\in\mathbb R^{d\times r},\ B\in\mathbb R^{r\times d}
```

$B$ 初始为 0，起点与预训练模型完全相同。每个任务只需保存 $A,B$，占全部权重的 2% 到 4%。

[▶ 动图：只改一小部分参数，也能换任务](../../demos/prag-lora.html)

1. 播放。需要的改动有 2 个方向，宽度 2 就能完全表达，参数 48，全部微调是 144。
2. 宽度调到 1，还差 17%。
3. 宽度 2 不变，让新任务需要 6 个方向的改动，还差 20%。**新任务与预训练差别越大，需要的宽度越大**。

## 图解

```mermaid
flowchart TB
    E["每条流水<br/>字段名 + 字段值 + 时间"] --> EV["流水编码器<br/>一条一个向量"]
    EV --> H["历史编码器<br/>流水之间双向互看"]
    P["用户资料"] --> PE["资料编码器"] --> H
    H --> M["预训练：猜被遮住的内容"]
    H --> L["下游：冻结底座 + LoRA"]
    L --> T["信用、欺诈、推荐、营销、客户价值"]
```

## 手算例子

**分档**。金额范围 1 到 5000 元，按对数分 8 档，每档宽 $\ln5000/8=1.065$。 $\ln42.5=3.75$， $3.75/1.065=3.52$，落在第 4 档，范围 $e^{3.19}$ 到 $e^{4.26}$，即 24 到 71 元。论文按分位数切，每档人数相同；动图为了直观用了对数等距。

**LoRA 参数**。一个 $768\times768$ 的层有 589824 个参数。宽度 8 的两个窄矩阵有 $2\times768\times8=12288$ 个，占 2.1%。

## 从零实现

```python
import sys, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
torch.set_num_threads(1); T, KT, KM, KA = 24, 4, 12, 8                       # 每人 24 次事件；字段：类型 4 种、商户 12 类、金额分 8 档，外加距上次间隔分 6 档
FIELDS = [KT, KM, KA, 6]; OFF = np.cumsum([0] + FIELDS[:-1]); MASK = sum(FIELDS)

def users(n, seed):
    """每人有收入水平和生活方式；约三成的人从某时起进入“资金紧张”：小额借款变多、娱乐减少。流失取决于近期是否紧张，以及紧张时是否仍在消费。"""
    r = np.random.default_rng(seed); inc, sty = r.normal(size=n), r.integers(0, 3, n); on = np.where(r.random(n) < .4, r.integers(4, T, n), 99); base = np.array([[6, 1, 1, 3, 1, 1, 2, 1, 1, 1, 1, 1], [1, 6, 1, 1, 3, 1, 1, 2, 1, 1, 1, 1], [1, 1, 6, 1, 1, 3, 1, 1, 2, 1, 1, 1]], float); tight = base.copy(); tight[:, 6:9] *= 2.5; tight[:, 0:3] *= .5
    X = np.zeros((n, T, 4), int); m = np.zeros(n, int)
    for t in range(T):
        s = t >= on; P = np.where(s[:, None], tight[sty], base[sty]); P = P / P.sum(1, keepdims=True); rep = (r.random(n) < .35) & (t > 0); new = (r.random((n, 1)) > P.cumsum(1)).sum(1).clip(0, KM - 1); m = np.where(rep, m, new)
        ty = np.where(r.random(n) < np.where(s, .3, .08), 3, m % 3); amt = np.clip(np.round(3.5 + 1.3 * inc + .8 * (m % 4 - 1.5) - 1.2 * s + .8 * r.normal(size=n)), 0, KA - 1); gap = np.clip(np.round(1.5 + 1.2 * s + r.exponential(1, n)), 0, 5); X[:, t] = np.c_[ty, m, amt, gap]
    late = (on < 99) & (on <= T - 3); z = -2 + 2.2 * late + .8 * (late & (sty == 1)) - .5 * inc; return X, (r.random(n) < 1 / (1 + np.exp(-z))).astype(int)
class Model(nn.Module):
    """两级编码：先把一次事件的几个字段合成一个向量，再让事件之间互相看。"""
    def __init__(s, causal=False, d=64): super().__init__(); s.causal = causal; s.e = nn.Embedding(MASK + 1 + 3, d); s.ev = nn.Sequential(nn.Linear(4 * d, 128), nn.GELU(), nn.Linear(128, d)); s.p = nn.Embedding(T, d); s.t = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, 0., batch_first=True, norm_first=True), 2, enable_nested_tensor=False); s.o = nn.Linear(d, sum(FIELDS)); s.f = nn.ModuleList([nn.Linear(4 * d + d, d) for _ in range(4)])
    def forward(s, x): q = s.e(x).flatten(2); h = s.ev(q) + s.p(torch.arange(x.shape[1])); m = nn.Transformer.generate_square_subsequent_mask(x.shape[1]) if s.causal else None; return s.t(h, mask=m, is_causal=s.causal), q
def tok(X): return torch.tensor(X + OFF)
def pretrain(X, how, steps=1500):
    torch.manual_seed(0); m = Model(how == "预测下一次事件"); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.01); X = tok(X); off = torch.tensor(OFF)
    for i in range(steps):
        x = X[torch.randint(0, len(X), (128,))]
        if m.causal: h, _ = m(x); h = h[:, :-1]; L = sum(F.cross_entropy(m.o(h)[..., OFF[f]:OFF[f] + FIELDS[f]].flatten(0, 1), (x[:, 1:, f] - off[f]).flatten()) for f in range(4)) / 4
        else:
            M = torch.rand(x.shape) < .15                                   # 随机遮单个字段
            if how == "多粒度遮挡": M |= (torch.rand(len(x), T, 1) < .10) | (torch.rand(len(x), 1, 4) < .10)   # 再遮整次事件、整个字段
            h, q = m(torch.where(M, MASK, x)); L = sum(F.cross_entropy((s := m.f[f](torch.cat([q, h], -1)) @ m.e.weight[OFF[f]:OFF[f] + FIELDS[f]].T)[M[..., f]], (x[..., f] - off[f])[M[..., f]]) for f in range(4)) / 4
        opt.zero_grad(); L.backward(); opt.step()
    return m
def auc(s, y): o = np.argsort(np.argsort(s)) + 1; p = y == 1; return (o[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum())
class Head(nn.Module):
    def __init__(s, m): super().__init__(); s.m = copy.deepcopy(m); s.h = nn.Linear(128, 2); s.keep = False
    def forward(s, x): h, _ = s.m(x); return s.h(torch.cat([h.mean(1), h[:, -1]], -1))
class LoRA(nn.Module):
    """原权重冻结，只学一个低秩的增量。"""
    def __init__(s, l, r=4): super().__init__(); s.l, s.a, s.b = l, nn.Parameter(torch.randn(l.in_features, r) * .02), nn.Parameter(torch.zeros(r, l.out_features)); s.weight, s.bias, s.in_features, s.out_features = l.weight, l.bias, l.in_features, l.out_features
    def forward(s, x): return s.l(x) + 4 * x @ s.a @ s.b
def finetune(m, X, y, mode, seed, steps=400):
    torch.manual_seed(seed); H = Head(m)
    if mode != "全部微调":
        for p in H.m.parameters(): p.requires_grad_(False)
        if mode == "LoRA": H.m.ev[0], H.m.ev[2] = LoRA(H.m.ev[0]), LoRA(H.m.ev[2]); [(setattr(l, "linear1", LoRA(l.linear1)), setattr(l, "linear2", LoRA(l.linear2))) for l in H.m.t.layers]
    ps = [p for p in H.parameters() if p.requires_grad and p is not None]; ps = [p for p in ps]; opt = torch.optim.AdamW(ps, 1e-3 if mode == "全部微调" else 3e-3, weight_decay=.01); X, y = tok(X), torch.tensor(y); v = len(X) // 5; best = (9e9, None)
    for i in range(steps):
        b = torch.randint(v, len(X), (64,)); L = F.cross_entropy(H(X[b]), y[b]); opt.zero_grad(); L.backward(); opt.step()
        if i % 20 == 19:
            with torch.no_grad(): L = F.cross_entropy(H(X[:v]), y[:v]).item()
            if L < best[0]: best = (L, copy.deepcopy(H.state_dict()))
    H.load_state_dict(best[1]); return lambda Z: np.concatenate([(lambda o: (o[:, 1] - o[:, 0]).detach().numpy())(H(tok(Z[a:a + 1000]))) for a in range(0, len(Z), 1000)]), sum(p.numel() for p in ps)
def feats(X): one = lambda v, k: np.eye(k)[v].mean(1); r = X[:, -8:]; return np.c_[one(X[..., 0], KT), one(X[..., 1], KM), X[..., 2:].mean(1), X[..., 2:].std(1), one(r[..., 0], KT), one(r[..., 1], KM), r[..., 2:].mean(1), X[:, -1]]
if __name__ == "__main__":
    U, _ = users(30000, 0); Z, yz = users(10000, 99); P = {h: pretrain(U, h) for h in ("只遮单个字段", "多粒度遮挡", "预测下一次事件")}; print(f"正例比例 {yz.mean():.3f}", flush=True)
    for n in (300, 3000):
        rows = [("手工统计 + 提升树", None, None), ("从零训练", None, "全部微调"), *((h, P[h], "全部微调") for h in P), ("多粒度遮挡，只训分类头", P["多粒度遮挡"], "冻结"), ("多粒度遮挡，LoRA", P["多粒度遮挡"], "LoRA")]
        for nm, m, mode in rows:
            R, k = [], 0
            for s in range(3):
                X, y = users(n, 200 + s)
                if mode is None: q = HistGradientBoostingClassifier(max_iter=80, learning_rate=.06, max_leaf_nodes=8, min_samples_leaf=15, random_state=s).fit(feats(X), y).predict_proba(feats(Z))[:, 1]
                else: torch.manual_seed(s); f, k = finetune(m if m is not None else Model(), X, y, mode, s); q = f(Z)
                R.append(auc(q, yz))
            print(f"{n:4d} 条标签  {nm:14s} AUC {np.mean(R):.3f} ± {np.std(R):.3f}" + (f"  训练的参数 {k}" if k else ""), flush=True)
```

单线程 CPU 上约 20 分钟。这是**大幅缩小的示意**：3 万模拟用户，每人 24 条流水、4 个字段，约 20 万参数，没有文字和用户资料。流失取决于用户最近是否进入“资金紧张”状态。数值为 1 万人测试集上的 AUC，3 次抽样：

| 方法 | 训练的参数 | 300 条标签 | 3000 条标签 |
| --- | --- | --- | --- |
| 手工统计 + 提升树 | — | 0.742 ± 0.009 | 0.792 ± 0.001 |
| 从零训练 | 196192 | 0.737 ± 0.014 | 0.791 ± 0.001 |
| 只遮单个字段，全部微调 | 196192 | 0.748 ± 0.027 | 0.796 ± 0.003 |
| 多粒度遮挡，全部微调 | 196192 | 0.748 ± 0.022 | 0.796 ± 0.002 |
| 预测下一次事件，全部微调 | 196192 | 0.741 ± 0.022 | 0.794 ± 0.003 |
| 多粒度遮挡，只训分类头 | 258 | **0.779** ± 0.008 | **0.798** ± 0.002 |
| 多粒度遮挡，LoRA | 5634 | 0.771 ± 0.004 | 0.794 ± 0.007 |

- **标签少时，冻结底座最好**：300 条标签下，只训 258 个参数的分类头得到 0.779，比从零训练高 0.042；LoRA 是 0.771。全部微调只有 0.748，说明 300 条标签不足以安全地改动 20 万个参数。
- **标签多了，差别几乎消失**：3000 条标签时，手工统计加提升树是 0.792，最好的预训练做法 0.798。
- **遮挡的粒度在这里没有差别**，两种都是 0.748 和 0.796。这份数据的规律很简单，不足以检验论文为什么要三种粒度。
- **LoRA 没有胜过只训分类头**，与论文的方向相反。原因可能是下游任务与预训练内容很接近，不需要改动表示；论文的任务种类多，差别大。
- 随机波动在 300 条标签时达到 0.01 到 0.03，比不少方法之间的差距还大。

## 实验结论

训练数据是 2600 万用户、111 个国家、240 亿条流水、2070 亿个 Token，时间跨度 25 个月。模型有 1000 万、1 亿和 10 亿参数三种规模。

**论文只公布相对提升，没有公布绝对指标**，读下面的数字时要记住这一点。对照是公司内部各任务原有的模型：

| 任务 | 指标 | 相对提升 |
| --- | --- | --- |
| 信用违约 | PR-AUC | +130.2% |
| 营销响应 | 见原文 | +79.4% |
| 外部欺诈 | 召回率 | +64.7% |
| 产品推荐 | mAP | +40.5% |
| 客户价值 | ROC-AUC | +2.6% |

- **规模不总是有用**。从小模型到大模型，信用任务提高 35.2%；营销响应却不单调，中等规模反而降 1.8%。
- **预训练的价值因任务而异**。用同样结构从零训练作对照，营销响应提高 18.6%，客户价值只提高 0.4%。
- **LoRA 明显好于冻结后只取向量**，各任务提高 2.3% 到 72.9%。
- **历史比单条流水重要**。只看当前流水时欺诈召回低得多，加上完整历史后提高 85.6%。
- **静态资料有时有害**。加入后信用提高 31.8%，营销响应却降 3.0%。

## 用在流失预测时

1. **论文没有流失任务**。营销响应最接近，但不能把它的提升直接套用到流失上。
2. 值得借鉴的是三点：字段名参与编码、数值分档、遮住整条流水。这些在小模型上也能做。
3. 只有一两个任务、几十万用户时，手工特征加 [提升树](../00-foundations/gbdt.md) 仍应是第一选择。底座的价值在于任务很多，可以分摊成本。
4. 相对提升很大时，先问基线是什么、绝对数值是多少。

## 注意

1. 双向编码会看到后面的流水。预训练可以这样做，打分时历史必须截断在预测时点。
2. 用户资料通常只有当前快照，用在过去的样本上会泄漏未来。必须按时点还原。
3. 分位数的边界只能用训练期的数据计算。
4. 金融流水涉及隐私和监管，模型向量同样可能含有敏感信息，需要同等的权限控制。

## 在谱系中的位置

[NuFormer](nuformer.md) 同样做金融流水，但用自回归预测下一个 Token，再与表格特征融合；PRAGMA 用双向遮挡和两级编码。[TAPES](tapes.md) 关心该预测哪些字段，[CoLES 与 MLEM](coles-mlem.md) 用对比学习而不是填空。遮挡式预训练的原理见 [自监督学习](../00-foundations/ssl-paradigms.md)。

## 自测

1. 为什么只遮单个字段不够？
2. 两级编码会损失什么？
3. 信用任务 PR-AUC 提高 130%，能说明模型已经很准吗？

<details>
<summary>参考答案</summary>

1. 同一条流水的字段互相高度相关，模型可以只学搭配，不必理解前后流水之间的联系。
2. 不同流水的字段之间不能直接比较，例如“这一次的商户”与“上周的商户”。必须先压进各自的向量，细节可能丢失。
3. 不能。违约很少见，PR-AUC 的基数可能很小，从 0.05 到 0.115 也是提高 130%。论文没有给出绝对值。

</details>

## 参考资料

- PRAGMA：[arXiv:2604.08649](https://arxiv.org/pdf/2604.08649)

---

上一篇：[NuFormer](nuformer.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TAPES](tapes.md)
