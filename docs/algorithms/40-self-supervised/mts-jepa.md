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

## 实验结论

任务是用当前窗口预测**下一窗口**是否异常，而不是检测当前异常：

| 数据集 | F1 | AUC |
| --- | --- | --- |
| MSL | 33.58 | 66.08 |
| SMAP | 33.64 | 65.41 |
| SWaT | 72.89 | 84.95 |
| PSM | 61.61 | 77.85 |

去掉码本后结果接近随机。MSL 与 SMAP 的 F1 只有 33 左右，说明提前预警本身很难。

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
