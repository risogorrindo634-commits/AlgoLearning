# MTS-JEPA 与按间隔条件化的 T-JEPA

> **一句话**：在潜空间里预测“下一段时间”，一个同时看粗细两种粒度，一个可以指定跳过多长时间。

- 家族：自监督
- 时间：2026
- 原文：[MTS-JEPA arXiv:2602.04643](https://arxiv.org/html/2602.04643v1) · [遥感 T-JEPA arXiv:2610.05731](https://arxiv.org/html/2610.05731v1)

## 要解决什么问题

异常来临前，细节变化和整体趋势都可能是信号。观测间隔还常常不均匀。

## 图解

```mermaid
flowchart LR
    subgraph A["MTS-JEPA"]
        W1["当前窗口（细）"] --> OE["在线编码器"]
        W2["下一窗口<br/>（细 + 粗）"] --> TE["目标编码器 EMA"]
        OE --> CB["软码本<br/>128 个原型"]
        CB --> PF["细粒度预测"]
        CB --> PC["粗粒度预测"]
        TE --> KL["比较码字分布<br/>KL 散度"]
        PF & PC --> KL
    end
    subgraph B["遥感 T-JEPA"]
        SI["时刻 i 的影像"] --> E2["编码器"]
        DT["间隔 Δt"] --> AD["AdaLN 调制预测器"]
        E2 --> AD
        AD --> ZJ["时刻 j 的潜表示"]
    end
```

## 两种分辨率加一个码本

### 1. 两种分辨率

输入窗口长 100，切成 5 个长 20 的块，得到**细粒度视图**；把整窗按 5 点平均，得到 1 个长 20 的块，即**粗粒度视图**。

- 细粒度预测：下一窗口的每个块分别是什么状态。
- 粗粒度预测：下一窗口整体是什么状态。

短暂尖峰只在细视图可见，缓慢漂移在粗视图更清楚。

**平均为什么能凸显漂移**。噪声独立、标准差为 $\sigma$ 时， $k$ 点平均后噪声变为 $\sigma/\sqrt k$，而缓慢变化的信号几乎不变，信噪比提高 $\sqrt k$ 倍。只持续 $m<k$ 点的尖峰则被摊薄为 $m/k$，信噪比变为原来的 $\frac{m}{k}\sqrt k=\frac{m}{\sqrt k}$ 倍， $k>m^2$ 时反而更难看见。

[▶ 动图：细视图抓尖峰，粗视图抓漂移](../../demos/ssl-twoscale.html)

1. 选“缓慢漂移”。误报率同为 5% 时，细视图发现 32%，粗视图发现 91%。
2. 选“短暂尖峰”，细视图 82%，粗视图 65%，优势反过来。
3. 把每几点平均从 10 改成 25，观察尖峰在粗视图里被摊得更薄。没有一种分辨率能通吃，所以两种都要。

### 2. 软码本瓶颈

编码器输出与 128 个原型算余弦相似度，除以温度 0.1 做 softmax，得到一个分布：

```math
p_k=\frac{\exp(\cos(h,c_k)/\tau)}{\sum_j\exp(\cos(h,c_j)/\tau)}
```

预测目标就变成“下一窗口在 128 种状态上的分布”，用 KL 散度衡量。相比直接回归向量，这有两个好处：输出限制在概率单纯形内，数值不会任意缩放；离散状态与“正常、预警、异常”的概念天然接近。

温度 0.1 的作用：余弦相似度只在 $[-1,1]$ 之间，直接做 softmax 时，128 个码的概率会非常接近。除以 0.1 后分数范围变成 $[-10,10]$，才可能出现清楚的偏好。

**温度到底改变了什么**。两个码的概率之比只由余弦差与温度决定：

```math
\frac{p_a}{p_b}=\exp\Big(\frac{\cos_a-\cos_b}{\tau}\Big)
```

余弦差 0.2 时， $\tau=1$ 的比值是 1.22， $\tau=0.1$ 是 7.4， $\tau=0.02$ 是 22026。再看上限：即使表示与某个码完全重合、与其余 127 个码完全相反， $\tau=1$ 时最大概率也只有

```math
\frac{e^{1}}{e^{1}+127\,e^{-1}}=0.055
```

所以温度为 1 的 128 码码本**无论怎样训练都说不出肯定的答案**。反过来，温度太低就退回硬分配，预测稍微偏一点，KL 就会很大。

[▶ 动图：温度决定码本说得多肯定](../../demos/ssl-temp.html)

1. 默认 $\tau=0.1$、32 个码：分布相当于用了 3.1 个码，预测偏一点时 KL 为 1.326。
2. $\tau=1$ 时相当于 30.8 个码，KL 只有 0.008。目标几乎是均匀分布，预测对错都没有区别。
3. $\tau=0.02$ 时只剩 1.0 个码，KL 升到 10.63。
4. $\tau=0.1$ 不变，码数加到 128，相当于用了 8.6 个。码越多越拥挤，同一个温度会变得更“犹豫”。

**KL 损失为什么比回归稳定**。对预测的分数求导得到 $p_k-q_k$，每个分量都在 $-1$ 到 1 之间，与表示的长度无关。均方误差的梯度与误差的大小成正比，一个离群窗口就能主导整批。代价是码本只记得“像哪几个码”，窗口之间的细微差别被抹掉。

### 3. 双重熵约束

码本也会坍缩，形式有两种，需要两项约束：

| 坍缩形式 | 约束 |
| --- | --- |
| 所有样本用同一个码 | 让**批平均分布**的熵尽量大 |
| 每个样本均匀使用所有码 | 让**单个样本分布**的熵尽量小 |

另有重建损失作锚点，防止编码器丢掉输入信息。目标编码器用 EMA（0.996）更新。

两项约束合起来，就是最大化样本与码之间的互信息：

```math
I(\text{样本};\text{码})=H(\bar p)-\frac1N\sum_nH(p_n)
```

第一项要求“整体上什么码都有人用”，第二项要求“知道是哪个样本后，码就确定了”。

[▶ 动图：两项熵约束，防两种坍缩](../../demos/ssl-codebook.html)

1. 播放默认权重：单样本熵从 0.96 降到 0.01，全体熵从 1.03 升到 1.10，60 个样本分散到三个角。
2. 把“全体要均匀”调到 0，样本挤向少数码，码本只相当于 2.1 个在用。
3. 把“单样本要确定”调到 0，单样本熵停在 1.01，所有点挤在三角形中心，码没有携带信息。

## 手算例子

3 个码，两个样本：

| 情形 | 样本 1 | 样本 2 | 样本熵均值 | 批平均的熵 |
| --- | --- | --- | --- | --- |
| 健康 | $[1,0,0]$ | $[0,1,0]$ | 0 | $\ln2=0.69$ |
| 坍缩一 | $[1,0,0]$ | $[1,0,0]$ | 0 | 0 |
| 坍缩二 | $[\frac13,\frac13,\frac13]$ | 同左 | 1.10 | 1.10 |

只看其中一个熵都会漏判一种坍缩，两者一起看才能分辨。

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

H = lambda p: -(p*(p + 1e-9).log()).sum(-1)
for name, p in (("健康", [[1., 0, 0], [0, 1., 0]]), ("坍缩一", [[1., 0, 0]]*2), ("坍缩二", [[1/3]*3]*2)):
    p = torch.tensor(p); print(name, round(H(p).mean().item(), 2), round(H(p.mean(0)).item(), 2))

class M(nn.Module):
    def __init__(self, ch=3, L=20, d=48, K=16):
        super().__init__(); self.L = L; self.enc = nn.Sequential(nn.Linear(ch*L, 96), nn.GELU(), nn.Linear(96, d))
        self.book = nn.Parameter(torch.randn(K, d)); self.fine, self.coarse = nn.GRU(d, d, batch_first=True), nn.Linear(d, d)
        self.pos, self.dec = nn.Parameter(torch.randn(1, 5, d)), nn.Linear(d, ch*L)
    def code(self, h, book=None): return (F.normalize(h, dim=-1) @ F.normalize(self.book if book is None else book, dim=-1).T/.1).softmax(-1)
    def views(self, x):                                                  # x: B,100,C → 5 个细块，1 个粗块
        return x.unfold(1, self.L, self.L).flatten(2), F.avg_pool1d(x.transpose(1, 2), 5).flatten(1)

def data(b):
    """第一窗口末尾的小漂移预示第二窗口异常。"""
    y = (torch.rand(b) < .3).float(); t = torch.arange(200)/10; x = torch.stack([(t + 6.283*torch.rand(b, 1) + k).sin() for k in range(3)], -1) + .1*torch.randn(b, 200, 3)
    x[:, 60:100, 0] += (y*.2)[:, None]*torch.linspace(0, 1, 40); x[:, 100:, 1] += (y*1.5)[:, None]
    return x[:, :100], x[:, 100:], y

def train(ent):
    import copy; torch.manual_seed(0); m = M(); tg = copy.deepcopy(m); opt = torch.optim.Adam(m.parameters(), 1e-3)
    kl = lambda q, p: (q*((q + 1e-9).log() - (p + 1e-9).log())).sum(-1).mean()
    for _ in range(500):
        a, b, _ = data(128); fa, _ = m.views(a); fb, cb = m.views(b); h = m.enc(fa)
        with torch.no_grad(): qf, qc = tg.code(tg.enc(fb)), tg.code(tg.enc(cb))
        s = h.mean(1); pf = m.code(m.fine(m.pos.expand(len(a), -1, -1), s[None].contiguous())[0]); pc = m.code(m.coarse(s))
        l = kl(qf, pf) + kl(qc, pc) + F.mse_loss(m.dec(h), fa); z = m.code(h)
        if ent: l = l + .5*H(z).mean() - 1.*H(z.flatten(0, 1).mean(0))
        opt.zero_grad(); l.backward(); opt.step()
        with torch.no_grad():
            for u, v in zip(tg.parameters(), m.parameters()): u.lerp_(v, .02)
    a, _, y = data(4000)
    with torch.no_grad(): h = m.enc(m.views(a)[0]); z = m.code(h); f = h.flatten(1)
    X = torch.cat([f, torch.ones(4000, 1)], 1); w = torch.linalg.lstsq(X[:2000].T @ X[:2000] + torch.eye(X.shape[1]), X[:2000].T @ y[:2000, None]).solution[:, 0]
    s, t = X[2000:] @ w, y[2000:]; r = s.argsort().argsort().float() + 1; n = t.sum()
    return f"实际使用的码数约 {H(z.flatten(0, 1).mean(0)).exp():.1f}/16  预警 AUC {((r[t == 1].sum() - n*(n+1)/2)/(n*(2000-n))).item():.3f}"
print("有熵约束", train(True)); print("无熵约束", train(False))
```

两种设置在这个小任务上没有差别：预警 AUC 都接近 1，码字也都用满。漂移信号规则、噪声小，本来就容易预测；重建损失和 EMA 已经足以防止坍缩。代码用来说明各项损失怎样组合，不能作为熵约束有效的证据。真正需要核对的是论文的消融和你自己数据上的码字使用率。

## 关键参数实验

30% 的样本在当前窗口带有预警信号，一半是缓慢漂移，一半是短暂尖峰；预警之后，下一个窗口才真正异常。预训练不看标签，再用 1000 条标签拟合线性头。

```python
import copy, torch, torch.nn as nn, torch.nn.functional as F
H = lambda p: -(p*(p + 1e-9).log()).sum(-1)
def data(b):                                                 # 四种状态决定波形；预警信号有两种：细小的漂移，或短暂的尖峰
    y = (torch.rand(b) < .3).float(); k = torch.randint(0, 2, (b,)).float(); t = torch.arange(200)/10; f = .6 + .5*torch.randint(0, 3, (b, 1)); x = torch.stack([(f*t + 6.283*torch.rand(b, 1) + j).sin() for j in range(3)], -1) + .5*torch.randn(b, 200, 3)
    x[:, 50:100, 0] += (y*k*.7)[:, None]*torch.linspace(0, 1, 50); i = torch.randint(50, 97, (b,)); x[torch.arange(b)[:, None], i[:, None] + torch.arange(3), 1] += (y*(1 - k)*2.2)[:, None]; x[:, 100:, 2] += (y*1.5)[:, None]; return x[:, :100], x[:, 100:], y
class M(nn.Module):
    def __init__(s, K=16, L=20, d=48): super().__init__(); s.L = L; s.enc = nn.Sequential(nn.Linear(3*L, 128), nn.GELU(), nn.Linear(128, d)); s.book = nn.Parameter(torch.randn(K, d)); s.mix = nn.GRU(d, d, batch_first=True); s.fine, s.coarse, s.dec = nn.Linear(d, 5*d), nn.Linear(d, d), nn.Linear(d, 3*L)
    def code(s, h, tau): return (F.normalize(h, dim=-1) @ F.normalize(s.book, dim=-1).T/tau).softmax(-1)
    def views(s, x): return x.unfold(1, s.L, s.L).flatten(2), F.avg_pool1d(x.transpose(1, 2), 5).flatten(1)
def auc(p, y): r = p.argsort().argsort().float() + 1; n1 = y.sum(); return ((r[y > 0].sum() - n1*(n1 + 1)/2)/(n1*(len(y) - n1))).item()
def run(seed, book=True, ent=(.5, 1.), coarse=True, rec=1., pred=1., tau=.1, K=16, steps=400):
    torch.manual_seed(seed); m = M(K); g = copy.deepcopy(m); opt = torch.optim.Adam(m.parameters(), 1e-3); kl = lambda q, p: (q*((q + 1e-9).log() - (p + 1e-9).log())).sum(-1).mean()
    for _ in range(steps):
        a, b, _ = data(128); fa, ca = m.views(a); fb, cb = m.views(b); h = m.enc(fa); s = m.mix(h)[1][0] + (m.enc(ca) if coarse else 0); pf, pc = m.fine(s).view(len(a), 5, -1), m.coarse(s)
        with torch.no_grad(): tf, tc = g.enc(fb), g.enc(cb)
        if book: lp = kl(g.code(tf, tau).detach(), m.code(pf, tau)) + coarse*kl(g.code(tc, tau).detach(), m.code(pc, tau))
        else: lp = F.mse_loss(pf, tf) + coarse*F.mse_loss(pc, tc)
        l = pred*lp + rec*F.mse_loss(m.dec(h), fa)
        if book and ent: z = m.code(h, tau).flatten(0, 1); l = l + ent[0]*H(z).mean() - ent[1]*H(z.mean(0))
        opt.zero_grad(); l.backward(); opt.step()
        with torch.no_grad(): [u.lerp_(v, .02) for u, v in zip(g.parameters(), m.parameters())]
    a, _, y = data(5000)
    with torch.no_grad(): fa, ca = m.views(a); h = m.enc(fa); X = torch.cat([m.code(h, tau).flatten(1) if book else h.flatten(1)] + ([m.code(m.enc(ca), tau) if book else m.enc(ca)] if coarse else []) + [m.mix(h)[1][0]], 1); used = H(m.code(h, tau).flatten(0, 1).mean(0)).exp().item()
    X = torch.cat([(X - X.mean(0))/(X.std(0) + 1e-3), torch.ones(5000, 1)], 1); n = 1000; w = torch.linalg.solve(X[:n].T @ X[:n] + 50*torch.eye(X.shape[1]), X[:n].T @ (y[:n] - y[:n].mean())); return auc(X[n:] @ w, y[n:]), used
for name, o in {"完整": {}, "去掉码本": dict(book=False), "去掉粗视图": dict(coarse=False), "只要求单样本确定": dict(ent=(.5, 0.)), "去掉预测": dict(pred=0.), "不训练": dict(steps=0)}.items(): print(name, [round(v, 3) for v in run(0, **o)])
```

3 个随机种子平均，共 16 个码：

| 设置 | 预警 AUC | 相当于在用的码数 |
| --- | --- | --- |
| **完整** | 0.817 | 15.9 |
| 不训练 | 0.675 | 14.7 |
| 去掉预测 | 0.722 | 16.0 |
| 去掉粗视图 | 0.798 | 16.0 |
| 去掉码本，直接回归向量 | **0.875** | |
| 去掉重建 | 0.828 | 16.0 |
| 去掉熵约束 | 0.810 | 15.1 |
| 只要求单样本确定 | 0.799 | 3.6 |
| 只要求批平均均匀 | 0.812 | 16.0 |
| 去掉重建与熵约束 | 0.816 | 14.6 |
| 温度 1.0 | 0.807 | 16.0 |
| 温度 0.03 | 0.792 | 16.0 |
| 4 个码 | 0.803 | 4.0 |
| 64 个码 | 0.792 | 61.2 |

怎么读：

- **预测下一窗口是主要来源**。去掉它，AUC 从 0.817 降到 0.722。只有重建和熵约束，等于在描述现在，不知道什么会带来异常。
- **只要求单样本确定，码本就会坍缩**，16 个码只剩 3.6 个在用。这正是第 3 节动图里的情形。
- **码本在这里反而拖后腿**。直接回归向量得到 0.875，比完整做法高 0.058。漂移的幅度是连续的，压成码字会丢掉它。
- 去掉重建或熵约束，变化都在 0.01 左右，不足以下结论。EMA 目标在这个任务里已经足够稳定。

## 实验结论

任务是用当前窗口预测**下一窗口**是否异常，而不是检测当前异常：

| 数据集 | F1 | AUC |
| --- | --- | --- |
| MSL | 33.58 | 66.08 |
| SMAP | 33.64 | 65.41 |
| SWaT | 72.89 | 84.95 |
| PSM | 61.61 | 77.85 |

去掉码本后结果接近随机。MSL 与 SMAP 的 F1 只有 33 左右，说明提前预警本身很难。

### 消融：论文里去掉每一项的后果

每格为 F1 / AUC：

| 设置 | MSL | SMAP | SWaT | PSM |
| --- | --- | --- | --- | --- |
| 完整 | 33.58 / 66.08 | 33.64 / 65.41 | 72.89 / 84.95 | 61.61 / 77.85 |
| 去掉码本 | 21.82 / 43.02 | 21.69 / 51.00 | 11.51 / 50.00 | 53.03 / 46.61 |
| 去掉重建 | 25.96 / 52.68 | 25.15 / 52.80 | 14.77 / 53.30 | 53.03 / 69.84 |
| 去掉 KL，改用其他距离 | 29.01 / 53.90 | 28.71 / 60.19 | 67.33 / 79.95 | 54.93 / 70.83 |
| 去掉粗视图 | 28.77 / 63.16 | 30.39 / 61.34 | 71.62 / 83.60 | 60.79 / 71.72 |
| 去掉码本损失 | 31.62 / 58.93 | 31.53 / 62.06 | 72.64 / 82.63 | 60.83 / 75.85 |

- 论文里去掉码本，AUC 掉到 50 上下，等于随机，说明表示已经坍缩。小实验里去掉码本却最好。差别在于那里没有坍缩：任务简单，EMA 就够用了。**码本的价值是防坍缩，不是提高上限**。如果你的模型没有码本也不坍缩，应当先试不加。
- 重建同样是防坍缩的关键，SWaT 上去掉它，F1 从 72.89 掉到 14.77。
- 基线并不弱：SWaT 上 iTransformer 的 F1 为 70.49，TS-JEPA 为 71.95，与 72.89 的差距很小。MSL 上召回率的标准差达到 15.68，单次结果不可靠。
- 码数固定为 128，论文没有扫过码数和 EMA 动量，也没有报告实际使用的码数。换到自己的数据时，这几项要自己试。

## 迁移到流失预警

- 流失的定义往往是“未来一段时间不再活跃”，与“预测下一窗口的状态”在形式上一致。
- 批平均熵要求各状态被均匀使用，而流失用户通常是少数。约束过强会硬把正常用户拆成很多状态，应降低权重或按已知比例设定目标分布。
- 不规则采样的时间信息可以参考遥感 T-JEPA：把时间间隔编码后经 AdaLN 调制各层。该文打乱时间间隔后，检索 R@1 从 87.5% 降到 30%。

## 注意

MTS-JEPA 靠码本、熵约束、重建损失和 EMA 防坍塌，并没有使用 SIGReg，任务是异常预测。第二篇的数据是卫星影像，迁移到用户行为只是思路借鉴。

## 在谱系中的位置

与 [LeJEPA 与 SIGReg](lejepa.md) 的防坍塌方式对照；条件预测的完整形态是 [LeWorldModel](../50-world-models/leworldmodel.md)。

## 自测

1. 打乱 Δt 后预测准确率大跌，说明模型学到了什么？
2. 批平均的熵很高，能不能说明码本健康？
3. 目标是提前 3 天预警，粗视图应当每几点平均？

<details>
<summary>参考答案</summary>

1. 模型确实在用间隔信息决定“往前推多远”，学到了随时间变化的转移，而不只是静态相似度。
2. 不能。每个样本都均匀使用所有码时，批平均的熵同样最大。必须同时确认单个样本的熵很低。
3. 先看前兆持续多久。平均的长度应与前兆的持续时间接近：太短压不住噪声，太长会把前兆摊薄。可以用历史事件做一次扫描来确定。

</details>

## 参考资料

- 论文：[arXiv:2602.04643](https://arxiv.org/abs/2602.04643)
- 遥感时间序列 T-JEPA：[arXiv:2610.05731](https://arxiv.org/abs/2610.05731)
- 码本均衡思想的早期工作 SwAV：[arXiv:2006.09882](https://arxiv.org/abs/2006.09882)

---

上一篇：[T-JEPA](t-jepa.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[LeJEPA 与 SIGReg](lejepa.md)
