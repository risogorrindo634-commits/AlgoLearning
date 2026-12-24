# NuFormer：金融行为基础模型

> **一句话**：把交易流水当作语言来预训练，再和表格模型融合，提升信用风险判断。

- 家族：用户行为
- 时间：2025；2.0 于 2026-12
- 原文：[1.0 arXiv:2507.23267](https://arxiv.org/html/2507.23267v3) · [2.0 arXiv:2612.30145](https://arxiv.org/html/2612.30145v1)

## 要解决什么问题

原始流水信息丰富但很长，表格特征精炼但丢了顺序。需要一种办法把两边都用上。

## 图解

```mermaid
flowchart TB
    TX["交易流水"] --> TOK["Token 化<br/>金额、日期、商户文本、事件年龄"]
    TOK --> BB
    subgraph BB["2.0 骨干，重复堆叠"]
        G1["Gated DeltaNet × 3"] --> A1["全注意力 × 1"]
    end
    TP["任务提示 Token"] --> BB
    BB --> L["α·下一 Token 损失<br/>+ β·任务损失"]
    BB --> EMB["冻结后导出用户向量"]
    TAB["表格特征"] --> DCN
    EMB --> DCN["后期融合：小型 DCNv2"]
    DCN --> Y["风险分数"]
    BB -.->|"蒸馏"| ST["Mini 学生模型"]
```

## 从一笔交易到一个风险分数

### 1. 事件怎样变成 Token

以一笔交易为例：

| 部分 | 1.0 | 2.0 |
| --- | --- | --- |
| 金额 | 正负号 + 21 个区间 | 方向 Token + 金额区间 Token |
| 日期 | 月、日、星期各一个 Token | 年龄 Token，即距预测日多久 |
| 商户 | 文本分词 | 文本分词 |
| 分隔 | 分隔符 | 连续事件共享公共 Token |

1.0 报告说，这样编码比直接写成文字省约 4 倍 Token。年龄 Token 让“3 天前”在任何日期都是同一个意思，避免模型记住具体日期。

[▶ 动图：一笔交易怎样变成 Token](../../demos/ub-txn.html)

1. 默认是 1.0 的写法。2048 个 Token 能装 146 笔，每天 4 笔就是 37 天。
2. 换成直接写文字，只能装 37 笔、9 天。论文测得文字约 55 个 Token 一笔，分字段编码约 14 个。
3. 换成 2.0 的写法，同一天的交易共用一个年龄 Token，在这个示意里能覆盖 106 天。逐步播放可以看到，第二笔起时间 Token 消失了。

**区间编码会丢多少精度**。把金额分成 $B$ 个等频区间，区间内的差别全部丢失。1.0 只用 21 个区间，对“大额还是小额”足够，对“是不是正好 999.99”就不够。2.0 还试过把数值写成符号加 7 位数字，用于回归类目标，精度高，但一个数要占 8 个 Token。这又回到同一个取舍：**精度和历史长度争夺同一份上下文**。

### 2. 数据源的 Token 预算

1.0 附录发现，来源 C 加入后反而掉分，因为它挤掉了上下文窗口里更有价值的交易。2.0 因此给每个来源分配 Token 预算，防止高频低价值事件淹没其他内容。**这是全篇对实践最有用的经验：上下文是稀缺资源，不是数据越多越好。**

[▶ 动图：上下文预算怎么分](../../demos/ub-budget.html)

1. 1000 个 Token、不做分配时，两个来源都只覆盖 4.8 天，因为高频的 C 占去了 96% 的位置。
2. 分给 A 60% 之后，A 覆盖 75 天，C 覆盖 2 天。在动图假设的信息价值下，总信息量从 0.35 升到 1.04，最优比例约为 70%。
3. 上下文加到 8000，最优比例降到约 35%。上下文越宽裕，低价值来源越值得多留一些。价值曲线是假设的，真实项目要用消融来测。

### 3. 骨干

3 层 [Gated DeltaNet](../00-foundations/linear-attention-deltanet.md) 接 1 层全注意力，循环堆叠。

| 版本 | 参数 | 组成 | 宽度 |
| --- | --- | --- | --- |
| 2.0 Mini | 1.3 亿 | 5 GDN + 1 注意力 | – |
| 2.0 | 5 亿 | 21 + 7 | 1024 |
| 2.1 | 20 亿 | 18 + 6 | 2048 |

预训练上下文从 1.0 的 2K 增加到 2.1 的 8K，微调用 32K。

### 4. 损失

```math
L=\alpha L_{\text{token}}+\beta L_{\text{task}}
```

分类任务的预训练只用 $L_{\text{token}}$；微调时两者等权。保留语言建模损失，可以防止模型在少量标签上遗忘已学到的通用规律。

### 5. 联合融合还是后期融合

- **1.0 联合融合**：Transformer 和 DCNv2 一起端到端训练，Transformer 用 LoRA 控制成本。
- **2.0 后期融合**：冻结解码器，缓存用户向量，只训练小型 DCNv2，比联合训练快 10–20 倍。

2.0 的转变说明，当骨干足够强，工程上的解耦比最后一点精度更有价值。

### 6. 为什么两路都弱，合起来却强

设两路的分数是 $s_1=r+e_1$、 $s_2=r+e_2$， $r$ 是真实风险，误差 $e_1,e_2$ 的方差为 $\sigma_1^2,\sigma_2^2$，相关系数为 $\rho$。最优加权平均的误差方差是

```math
\sigma^2_*=\frac{\sigma_1^2\sigma_2^2(1-\rho^2)}{\sigma_1^2+\sigma_2^2-2\rho\sigma_1\sigma_2}
```

误差独立时（ $\rho=0$），它比两者中较小的还小。误差完全一致时（ $\rho=1,\sigma_1=\sigma_2$），融合没有任何好处。所以衡量新模型的价值，不只看单独的 AUC，还要看它与现有模型**错得是否不同**。

[▶ 动图：序列与表格两路融合](../../demos/ub-fusion.html)

1. 默认设置下，仅表格 0.720，仅序列 0.693，按 45% 的序列权重混合得到 0.768，比更强的单路高 4.8 个百分点。
2. 两路信息重叠调到 100%，增益只剩 1.6 个百分点，来自平均掉各自的误差。
3. 表格模型误差调到 0，融合仍提高 2.5 个百分点，因为流水里有表格没有的信息。

### 7. 三种融合方式的计算图

| 方式 | 序列网络能否收到融合层的梯度 | 表格特征能否影响序列编码 | 上线方式 |
| --- | --- | --- | --- |
| 早期融合：表格特征写成 Token 放进序列 | 能 | 能 | 每次都要重算整段序列 |
| 联合融合：两路各自编码，读出层合并，一起训练 | 能 | 不能 | 重算序列 |
| 后期融合：冻结序列网络，只训练读出层 | 不能 | 不能 | 向量可以缓存 |

联合融合的优势在于**互补性可以学出来**。损失对序列输出 $h$ 的梯度是 $\partial L/\partial h=(p-y)\,\partial f/\partial h$， $p$ 已经包含了表格一路的判断。表格已经能判断对的样本， $p-y$ 接近 0，几乎不产生梯度；序列网络于是把容量用在表格判断不了的样本上。后期融合没有这条通路，序列网络只会重复学习一遍最明显的规律。

## 手算例子：预算怎么分

上下文 1000 个 Token。来源 A 每天 2 个事件，信息量高；来源 C 每天 50 个事件，信息量低，每个事件 4 个 Token。

- 按时间先后全放：每天用 208 个，只能覆盖 4.8 天，A 只留下约 10 个事件。
- 给 A 分 600、C 分 400：A 覆盖 75 天、150 个事件，C 覆盖 2 天。

后一种保留了长期的高价值历史。

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

A, C, tok = 2, 50, 4
print("不分配: 覆盖", round(1000/((A+C)*tok), 1), "天   分配: A 覆盖", 600//(A*tok), "天，C 覆盖", 400//(C*tok), "天")

def tokenize(amount, days_ago):
    """金额 -> 方向 + 对数区间；时间 -> 年龄桶。返回三个编号。"""
    return int(amount < 0), 2 + min(int(torch.log2(torch.tensor(abs(amount) + 1.))), 20), 23 + min(int(torch.log2(torch.tensor(days_ago + 1.))), 9)
print(tokenize(-35.0, 3), tokenize(-33.0, 3), tokenize(2000.0, 90))       # 相近的金额落在同一个 Token

class Delta(nn.Module):                                                    # 简化的 Gated DeltaNet 层
    def __init__(self, d):
        super().__init__(); self.n, self.kv, self.g, self.o = nn.LayerNorm(d), nn.Linear(d, 3*d), nn.Linear(d, 2), nn.Linear(d, d)
    def forward(self, x):
        z = self.n(x); q, k, v = self.kv(z).chunk(3, -1); q, k = F.normalize(F.silu(q), dim=-1), F.normalize(F.silu(k), dim=-1)
        a, b = (self.g(z) + torch.tensor([3., 0.])).sigmoid().chunk(2, -1); S = x.new_zeros(len(x), x.shape[-1], x.shape[-1]); out = []
        for t in range(x.shape[1]):
            S = S * a[:, t, None]; err = v[:, t] - (S @ k[:, t, :, None])[..., 0]
            S = S + b[:, t, None] * err[:, :, None] * k[:, t, None]; out.append((S @ q[:, t, :, None])[..., 0])
        return x + self.o(torch.stack(out, 1))

class Backbone(nn.Module):
    def __init__(self, vocab=12, d=32):
        super().__init__(); self.e = nn.Embedding(vocab, d); self.d = nn.ModuleList(Delta(d) for _ in range(3))
        self.a = nn.TransformerEncoderLayer(d, 4, 64, 0., "gelu", batch_first=True, norm_first=True)
        self.lm, self.task = nn.Linear(d, vocab), nn.Linear(d, 1)
    def forward(self, s):
        x = self.e(s)
        for l in self.d: x = l(x)                                          # 3 层线性注意力
        return self.a(x, src_mask=nn.Transformer.generate_square_subsequent_mask(s.shape[1]))   # 1 层全注意力

def data(b, n=16):                                                         # 11 号事件之后又出现 10 号，风险高
    s = torch.randint(0, 12, (b, n)); y = torch.zeros(b)
    for i in range(b):
        p = (s[i] == 11).nonzero(); y[i] = float(len(p) > 0 and (s[i, p[0, 0]:] == 10).any())
    return s, y

torch.manual_seed(0); m = Backbone(); opt = torch.optim.Adam(m.parameters(), 3e-3)
for _ in range(250):
    s, y = data(128); h = m(s)
    loss = 0.1*F.cross_entropy(m.lm(h[:, :-1]).flatten(0, 1), s[:, 1:].flatten()) + F.binary_cross_entropy_with_logits(m.task(h[:, -1])[:, 0], y)
    opt.zero_grad(); loss.backward(); opt.step()
s, y = data(3000); print("顺序事件识别准确率", round(((m.task(m(s)[:, -1])[:, 0] > 0) == y).float().mean().item(), 3), " 多数类占比", round(max(y.mean(), 1-y.mean()).item(), 3))
```

## 关键参数实验

2000 位有标签用户，违约风险由两部分组成：表格特征的台阶关系，以及流水里“末段支出相对前段的变化”和欠费事件。表格中只给出流水的粗略汇总。预训练使用更多无标签流水，任务是预测下一个事件。

```python
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
def data(n):                                                 # 风险 = 表格部分（带台阶） + 流水部分（末段支出相对前段的变化、欠费事件） 
    X = torch.randn(n, 8); r1 = 1.2*(X[:, 0] > .5).float() - .8*(X[:, 1] < -.3).float()*(X[:, 2] > 0).float() + .5*X[:, 3]
    lv = torch.randn(n, 1); tr = torch.randn(n, 1)*.8; t = torch.linspace(0, 1, 40); amt = lv + tr*F.relu(t - .6)*2.5 + .7*torch.randn(n, 40); late = (torch.rand(n, 40) < .04 + .10*(torch.rand(n, 1) < .3)).float()
    r2 = -1.3*tr[:, 0] + .35*late[:, -20:].sum(1); X[:, 4] = amt.mean(1) + .3*torch.randn(n); X[:, 5] = late.sum(1); y = (torch.rand(n) < torch.sigmoid(1.2*(r1 + r2) - 2.)).float(); return X, torch.stack([amt, late], -1), y
def auc(p, y): r = p.argsort().argsort().float() + 1; n1 = y.sum(); return ((r[y > 0].sum() - n1*(n1 + 1)/2)/(n1*(len(y) - n1))).item()
class Seq(nn.Module):
    def __init__(s, d=32): super().__init__(); s.i, s.p = nn.Linear(2, d), nn.Parameter(torch.randn(40, d)*.1); s.t = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 64, .1, "gelu", batch_first=True, norm_first=True), 2, enable_nested_tensor=False); s.pre = nn.Linear(d, 2)
    def h(s, E): return s.t(s.i(E) + s.p, mask=torch.triu(torch.ones(40, 40, dtype=torch.bool), 1))
    def forward(s, E): return s.h(E)[:, -1]
class Tab(nn.Module):
    def __init__(s, a, d=48): super().__init__(); s.w = nn.Linear(a, a); s.f = nn.Sequential(nn.Linear(a, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU()); s.o = nn.Linear(a + d, 1)
    def forward(s, x): c = x*s.w(x) + x; return s.o(torch.cat([c, s.f(x)], 1))[:, 0]      # 一层显式交叉加一个小 MLP，DCNv2 的简化
def fit(fn, ps, y, n, lr=2e-3, steps=300):
    opt = torch.optim.AdamW([dict(params=p, lr=l) for p, l in ps], weight_decay=1e-2); best = (0, 0, None)
    for s in range(steps):
        i = torch.randint(0, n, (128,)); l = F.binary_cross_entropy_with_logits(fn(i, True), y[i]); opt.zero_grad(); l.backward(); opt.step()
        if s % 50 == 49:
            with torch.no_grad(): p = torch.cat([fn(j, False) for j in torch.arange(n, len(y)).split(2000)]); best = max(best, (auc(p[:1000], y[n:n+1000]), auc(p[1000:], y[n+1000:]), p), key=lambda q: q[0])
    return best
def run(seed, n=2000):
    torch.manual_seed(seed); X, E, y = data(n + 5000); X = (X - X[:n].mean(0))/X[:n].std(0); te = y[n+1000:]; R = {}
    def pre():                                               # 无标签预训练：用更多用户的流水预测下一个事件
        m = Seq(); opt = torch.optim.AdamW(m.parameters(), 2e-3)
        for _ in range(250): _, e, _ = data(128); z = m.pre(m.h(e)); l = F.mse_loss(z[:, :-1, 0], e[:, 1:, 0]) + F.binary_cross_entropy_with_logits(z[:, :-1, 1], e[:, 1:, 1]); opt.zero_grad(); l.backward(); opt.step()
        return m
    import copy; m0 = pre(); g = HistGradientBoostingClassifier(max_iter=120, learning_rate=.05).fit(X[:n], y[:n]); pg = torch.tensor(g.predict_proba(X[n:])[:, 1]); R["提升树（表格）"] = auc(pg[1000:], te)
    t = Tab(8); a = fit(lambda i, tr: t(X[i]), [(t.parameters(), 2e-3)], y, n); R["表格网络"] = a[1]
    m = copy.deepcopy(m0); o = nn.Linear(32, 1); b = fit(lambda i, tr: (m.train(tr), o(m(E[i]))[:, 0])[1], [(m.parameters(), 5e-4), (o.parameters(), 3e-3)], y, n); R["序列网络（预训练后微调）"] = b[1]
    def scratch(): m = Seq(); o = nn.Linear(32, 1); return fit(lambda i, tr: (m.train(tr), o(m(E[i]))[:, 0])[1], [(m.parameters(), 1e-3), (o.parameters(), 3e-3)], y, n)
    R["序列网络（从零训练）"] = scratch()[1]
    rk = lambda p: p.argsort().argsort().float(); R["排名平均：提升树与序列"] = auc((rk(pg) + rk(b[2]))[1000:], te)
    m.eval(); Z = torch.cat([m(e) for e in E.split(2000)]).detach(); m0.eval(); Z0 = torch.cat([m0(e) for e in E.split(2000)]).detach()
    for name, z in (("后期融合：冻结，只预训练", Z0), ("后期融合：冻结，微调过", Z)): z = (z - z[:n].mean(0))/(z[:n].std(0) + 1e-6); u = Tab(40); R[name] = fit(lambda i, tr: u(torch.cat([X[i], z[i]], 1)), [(u.parameters(), 1e-3)], y, n)[1]
    m, u = copy.deepcopy(m0), Tab(40); R["联合融合"] = fit(lambda i, tr: (m.train(tr), u(torch.cat([X[i], m(E[i])], 1)))[1], [(m.parameters(), 5e-4), (u.parameters(), 1e-3)], y, n)[1]; return R
for name, v in run(0).items(): print(name, round(v, 3))
```

3 个随机种子平均的 AUC：

| 方案 | AUC |
| --- | --- |
| 提升树，只用表格 | 0.656 |
| 表格网络 | 0.679 |
| 序列网络，从零训练 | 0.695 |
| 序列网络，预训练后微调 | 0.723 |
| 两路分数的排名平均 | 0.746 |
| 后期融合，冻结，只预训练过 | 0.762 |
| 后期融合，冻结，微调过 | 0.766 |
| **联合融合** | **0.773** |

怎么读：

- **任何一种融合都胜过任何一条单路**，次序与论文一致：联合融合最高，后期融合接近，排名平均最简单也有明显收益。
- **预训练在标签少时有用**，从 0.695 到 0.723。
- 冻结之前要不要先微调，差别只有 0.004。这正是 2.0 选择后期融合的理由：精度损失很小，换来向量可以缓存、下游可以各自迭代。
- 这里提升树最弱，因为数据只有 2000 条，风险又主要藏在流水里。真实信贷数据有几百个精心设计的特征，提升树会强得多，不要把这个次序搬过去。

## 实验结论

**1.0（信用违约，相对生产用 LightGBM 的 AUC 变化）**

| 方案 | 变化 |
| --- | --- |
| 后期融合，读出层用 LightGBM | +0.97% |
| 后期融合，读出层用 DCNv2 | +0.97% |
| **联合融合** | **+1.25%** |

单路的结果在另一张消融表里，那张表的基准是**联合融合**而不是 LightGBM：只用表格低 0.96%，只用 Transformer 低 2.83%。两张表的训练数据量不同，不能直接相减。能确定的是：单独的序列模型远不如表格模型，**合在一起才胜出**，说明两边信息互补。

**2.0**

- 把特征加入巴西的表格模型，提升 0.65 到 4.36 个 AUC 百分点。
- 巴西信用卡从 1.0 到 2.1 累计约 3.4 个百分点。
- 混合骨干与全注意力的验证 AUC 相当，估算训练浮点运算少约 82%。在 16K 上下文时吞吐高约 13%，但 4K 和 8K 时反而是全注意力更快。
- Mini 学生模型的融合 AUC 只低 0.03%，序列推理吞吐是 4.4 倍。

作者也说明，线上部署结果是回顾性估计，不能证明信贷策略改变带来的因果效果。

### 融合方式的完整消融

1.0 论文在 1000 万行的子集上做消融，**以联合融合为基准**，下表是其他方案相对它的 AUC 变化：

| 方案 | 变化 |
| --- | --- |
| **联合融合** | 0 |
| 骨干换成 Qwen3 0.6B，输入为文字 | −0.41% |
| 骨干换成 Qwen3 4B，输入为文字 | −0.43% |
| 早期融合 | −0.51% |
| 骨干换成 GPT-2，输入为文字 | −0.91% |
| 只用表格 | −0.96% |
| 只用 Transformer | −2.83% |

- **通用语言模型大 7 倍也没有更好**（0.6B 与 4B 几乎相同）。瓶颈在编码方式：文字写法装不下足够多的交易。
- 参数从 2400 万加到 3.3 亿，相对提升树的增益从 +0.37% 变为 +0.62%。规模有用，但收益递减。
- 同一套骨干用在其他任务上：另一市场的风险 +1.81%，贷款 +2.23%，收入预测 F1 +7.54%，消费额 $R^2$ +6.85%。

### 2.0：迁移、蒸馏与预训练量

- **跨国迁移**。在巴西数据上预训练，用到哥伦比亚增益 +0.46 个百分点，用到墨西哥 +3.00 个百分点。目标市场越缺数据，迁移越值钱。
- **蒸馏**。Mini 单独的序列推理快 5.53 倍，序列 AUC 低 0.07%；Nano 快 35 倍，低 0.63%。
- **预训练量**。从 4 亿加到 40 亿 Token，下游提高 2.09 到 2.44 个百分点，仍未见顶。
- **从开源语言模型的权重开始训练**，比随机初始化在测试期高 0.96 个百分点。验证期只高 0.55，说明它主要改善了随时间漂移后的稳健性。这是我根据两个数字的解读。

**数据源的组合**（1.0 附录 A，2400 万参数，嵌入交给提升树，相对 A、B、C 三个来源全用的信用增益）：只用 A 为 +3.92%，A 加 B 为 **+4.95%**，A 加 C 为 −1.47%，只用 C 为 −111.64%。最好的组合不是全用，C 单独几乎没有信号，加进来只会挤占上下文。

标签成熟需要 6 个月，所以最近半年的用户只能参与预训练，不能参与微调。

## 另一项研究给出的参照

《How Much Do Foundation Models Add to Gradient Boosting on Financial Event Sequences?》（[arXiv:2611.18914](https://arxiv.org/html/2611.18914)）比较了 27 种方法：

- 冻结的自监督嵌入加进提升树，很少带来提升。
- 微调后的序列网络**单独**使用，在 21 个设置中的 10 个胜过提升树基线。
- 把两者的排名平均，21 个中有 19 个胜出。
- 标签越多、表格特征越丰富，增益越小。在两份专有数据上只有 +0.7 和 +0.8 个百分点。

若项目要求“只能用单个网络”，应预期增益低于这些融合结果。

## 注意

2.0 报告的 +0.65 到 +4.36 个 AUC 百分点，是把 NuFormer 特征加入表格模型后的增益，不是序列单网直接胜过提升树。1.0 的消融里，仅用 Transformer（−2.83%）反而不如仅用表格网络（−0.96%），两者都以联合融合为基准。1.0 还发现加入低价值数据源会挤占上下文并拉低效果。

## 在谱系中的位置

骨干来自 [线性注意力与 Gated DeltaNet](../00-foundations/linear-attention-deltanet.md)；融合思路可对照 [Alibaba LUM](lum.md)；事件目标设计可对照 [TAPES](tapes.md)。

## 自测

1. 既然流水包含全部信息，为什么仍要融合表格特征？
2. 为什么用“距预测日多久”而不是具体日期编码时间？
3. 微调时保留语言建模损失，但下游标签很多时，它可能带来什么副作用？

<details>
<summary>参考答案</summary>

1. 表格特征包含上下文窗口装不下的长期统计和外部信息，而且已经过提炼，标签有限时更容易利用。
2. 具体日期在部署时一定是训练中没见过的新值。相对年龄在任何日期含义都相同，可以迁移到未来。
3. 它会占用容量去预测与任务无关的内容。标签充足时应调低其权重 $\alpha$，并用验证集确认。

</details>

## 参考资料

- 1.0：[arXiv:2507.23267](https://arxiv.org/html/2507.23267v3)，数据源反例见附录 A
- 2.0：[arXiv:2612.30145](https://arxiv.org/html/2612.30145v1)
- 独立对照研究：[arXiv:2611.18914](https://arxiv.org/html/2611.18914)
- DCNv2：[arXiv:2008.13535](https://arxiv.org/abs/2008.13535)

---

上一篇：[Huawei GTS-LUM](gts-lum.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[PRAGMA](pragma.md)
