# MMoE 与 PLE：多个任务怎样共用一个模型

> **一句话**：让每个任务用自己的门去挑选专家，再给每个任务留一些别人碰不到的专家，既能互相帮助，又不互相拖累。

- 家族：优化、漂移与迁移
- 时间：MMoE 2018；PLE（渐进分层提取）2020
- 原文：[MMoE](https://research.google/pubs/modeling-task-relationships-in-multi-task-learning-with-multi-gate-mixture-of-experts/) · [PLE 论文信息](https://www.paperswithcode.com/paper/progressive-layered-extraction-ple-a-novel)

> 这里的 PLE 是 Progressive Layered Extraction，与[表格学习里的 PLE](../20-tabular/numerical-embeddings.md)（分段线性编码）只是重名。

## 要解决什么问题

业务很少只关心一个目标。流失、活跃天数、消费金额往往要同时预测。各训一个模型，成本高，稀疏的任务还学不好。共用一个模型，会遇到两种麻烦：

- **负迁移**：任务之间不相关甚至冲突时，合在一起反而都变差。
- **跷跷板**：一个任务提升，另一个任务下降。PLE 论文在腾讯视频的数据上发现，许多多任务模型都是这样，很难让**每个**任务都胜过单独训练。

[▶ 动图：跷跷板：一头升，一头降](../../demos/mtl-seesaw.html)

1. 播放，任务一的权重从 0 升到 1，蓝点沿曲线滑动。**调权重只能在曲线上选位置，不能让曲线本身变好**。
2. 权重为 0.3 时，完全共享的误差是 0.39 / 0.15，其中任务一不如单独训练的 0.35；有专属参数的结构是 0.31 / 0.19，两头都赢。
3. 把“任务冲突程度”调到 0，完全共享最好。没有冲突时，专属参数只是浪费数据。

这是按公式画出的示意，用来说明概念。

## 推导

### 第一步：底层共享

最朴素的做法是共用底层 $f$，每个任务有自己的塔 $h^k$：

```math
y^k=h^k(f(x))
```

$f$ 只有一个输出，两个任务必须接受同一份表示。

### 第二步：混合专家，但只有一个门

把 $f$ 拆成 $n$ 个专家，用门 $g(x)$ 加权。这叫 OMoE：

```math
y^k=h^k\Big(\sum_{i=1}^ng(x)_if_i(x)\Big)
```

专家多了，混合结果仍然只有一份，问题没有解决。

### 第三步：MMoE，一个任务一个门

```math
g^k(x)=\mathrm{softmax}(W_g^kx),\qquad y^k=h^k\Big(\sum_{i=1}^ng^k(x)_if_i(x)\Big)
```

只增加了很少的参数，每个任务却能得到不同的混合。任务相似时，两个门自然趋同；任务冲突时，门可以各选各的专家。

[▶ 动图：两个任务共用一个方向，只能互相迁就](../../demos/mtl-compromise.html)

1. 默认底层共享，两个任务需要的方向相差 90°。播放到底，误差停在 0.48 和 0.52，两支箭头重合在中间。
2. 切换到“单门 OMoE”，结果类似。专家再多，只有一份混合也没用。
3. 切换到“多门 MMoE”，两支箭头各自到位，门的权重明显不同。
4. 把夹角调到 0，四种结构没有差别。

### 第四步：CGC，把“可以分开”变成“必须分开”

MMoE 只是**允许**各选各的，没有保证。PLE 论文观察到，实际训练后 MMoE 没有哪个专家的权重变成 0，两个任务始终在同一批专家上拉扯。

CGC（定制门控）直接规定归属：任务 $k$ 有自己的专家，外加一组共享专家，它的门只能看到这两部分：

```math
g^k(x)=\mathrm{softmax}(W_g^kx)\;S^k(x),\qquad S^k=[\,\text{任务 }k\text{ 的专家},\ \text{共享专家}\,]
```

共享专家负责共性，专属专家不受其他任务的梯度影响。

### 第五步：PLE，分层逐步分离

再把 CGC 叠起来。下层除了每个任务的门，还有一个共享门，能看到该层的**所有**专家。上层的门以下层的输出作为选择依据。

[▶ 动图：两层提取：谁能看到谁](../../demos/mtl-ple.html)

1. 默认 PLE。播放到最后，上层左右两侧各有专属专家，下层全部变绿：两个任务都能通过共享通道影响它们。
2. 切换到 CGC，只有中间的共享专家是绿色。
3. 切换到 MMoE，全部是绿色。

这符合直觉：底层特征适合共用，越靠近输出，任务差异越大，越应该分开。

### 损失也要按任务的样本空间算

分享率只对“看过的视频”有意义，点击之前的样本不该参与。PLE 论文让每个任务只在自己的样本上求平均：

```math
L_k=\frac{1}{\sum_i\delta_k^i}\sum_i\delta_k^i\,\mathrm{loss}(\hat y_k^i,y_k^i)
```

任务权重随训练轮数变化： $\omega_k^{(t)}=\omega_{k,0}\,\gamma_k^t$。样本空间不一致的另一种处理方式见 [ESMM 与 PCGrad](esmm-pcgrad.md)。

## 图解

```mermaid
flowchart BT
    X["输入特征"] --> A["任务一的专家"]
    X --> S["共享专家"]
    X --> B["任务二的专家"]
    A --> G1["任务一的门"]
    S --> G1
    S --> G2["任务二的门"]
    B --> G2
    G1 --> T1["任务一的塔<br/>流失"]
    G2 --> T2["任务二的塔<br/>消费"]
```

## 手算例子

两个专家输出 $f_1=[2,0]$， $f_2=[0,4]$。

- 任务一的门分数 $(1,0)$，softmax 得 $(0.731,0.269)$，混合为 $[1.46,1.08]$。
- 任务二的门分数 $(0,1)$，得 $(0.269,0.731)$，混合为 $[0.54,2.92]$。

若只有一个门，两个任务只能同时拿到其中一份，或介于两者之间的一份。

## 从零实现

按 MMoE 论文的方式生成两个回归任务，用权重向量的夹角余弦控制相关性。任务一有 3000 条标签，**任务二只有 300 条**，模拟稀疏任务。六个专家总数固定，结构只由一张“谁能用谁”的表决定。

```python
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
D, H = 32, 16

def data(n, corr, seed):                                                # 两个任务的权重向量夹角余弦为 corr（MMoE 论文的合成方式）
    r = np.random.default_rng(7); u = np.linalg.qr(r.normal(size=(D, 2)))[0].T; w = np.stack([u[0], corr * u[0] + (1 - corr**2)**.5 * u[1]])
    r = np.random.default_rng(seed); X = r.normal(size=(n, D)); z = X @ w.T; Y = z + np.sin(3 * z + 1) + r.normal(size=(n, 2)) * .3; return torch.tensor(X, dtype=torch.float32), torch.tensor(Y / 1.3, dtype=torch.float32)

expert = lambda i=D: nn.Sequential(nn.Linear(i, H), nn.ReLU())
class Model(nn.Module):
    """share[k][e]=1 表示任务 k 可以使用专家 e；一张表就能写出四种结构。"""
    def __init__(self, share, gate="multi", layers=1):
        super().__init__(); self.mask = torch.tensor(share, dtype=torch.float32); K, E = self.mask.shape; self.kind = gate; self.L = layers
        self.ex = nn.ModuleList(nn.ModuleList(expert(D if l == 0 else H) for _ in range(E)) for l in range(layers)); G = K + (layers > 1)              # 多层时，共享专家也需要一个门
        self.g = nn.ModuleList(nn.ModuleList(nn.Linear(D if l == 0 else H, E) for _ in range(G)) for l in range(layers)); self.t = nn.ModuleList(nn.Sequential(nn.Linear(H, 16), nn.ReLU(), nn.Linear(16, 1)) for _ in range(K))
    def forward(self, x, detail=False):
        K, E = self.mask.shape; h = [x] * (K + (self.L > 1)); own = [next((k for k in range(K) if self.mask[k, e] == 1 and self.mask[:, e].sum() == 1), K) for e in range(E)]
        for l in range(self.L):
            f = torch.stack([ex(h[min(own[e], len(h) - 1)]) for e, ex in enumerate(self.ex[l])], 1); new, W = [], []                               # 专属专家读自己任务的上一层，共享专家读共享的
            for k in range(len(h) if l < self.L - 1 else K):
                m = self.mask[k] if k < K else torch.ones(E); s = self.g[l][0 if self.kind == "one" else k](h[k]); w = (s.masked_fill(m == 0, -1e9)).softmax(-1) if self.kind != "none" else (m / m.sum()).expand(len(x), E)
                new.append((w[..., None] * f).sum(1)); W.append(w.mean(0))
            h = new
        y = torch.cat([t(v) for t, v in zip(self.t, h)], 1); return (y, W) if detail else y

STRUCT = {"各自单独": dict(share=[[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]]), "各自单独 两层": dict(share=[[1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]], layers=2), "底层共享": dict(share=[[1] * 6] * 2, gate="none"), "单门 OMoE": dict(share=[[1] * 6] * 2, gate="one"),
          "多门 MMoE": dict(share=[[1] * 6] * 2), "CGC": dict(share=[[1, 1, 0, 0, 1, 1], [0, 0, 1, 1, 1, 1]]), "PLE 两层": dict(share=[[1, 1, 0, 0, 1, 1], [0, 0, 1, 1, 1, 1]], layers=2)}

def fit(cfg, tr, te, seed, few=300, steps=1500):                         # 任务二只有前 few 条样本有标签
    torch.manual_seed(seed); m = Model(**cfg); opt = torch.optim.Adam(m.parameters(), 3e-3); has = torch.arange(len(tr[0])) < few
    for s in range(steps): i = torch.randint(0, len(tr[0]), (128,)); e = (m(tr[0][i]) - tr[1][i])**2; k = has[i].float(); l = e[:, 0].mean() + (e[:, 1] * k).sum() / k.sum().clamp(min=1); opt.zero_grad(); l.backward(); opt.step(); opt.param_groups[0]["lr"] = 3e-3 * (1 - s / steps)
    with torch.no_grad(): y, W = m(te[0], True); return ((y - te[1])**2).mean(0).numpy(), W

if __name__ == "__main__":
    import sys
    for corr in ([float(sys.argv[1])] if len(sys.argv) > 1 else (1., 0.)):
        tr, te = data(3000, corr, 0), data(5000, corr, 1)
        for n, c in STRUCT.items(): e = np.stack([fit(c, tr, te, s)[0] for s in range(3)]); print(f"相关 {corr:.1f}  {n:10s} 任务一 {e[:, 0].mean():.3f}  任务二 {e[:, 1].mean():.3f}  不同种子的波动 {e.mean(1).std():.3f}", flush=True)
```

单线程 CPU 上每种相关性约 2 分钟。均方误差，三个种子平均：

| 结构 | 完全相关：任务一 | 任务二（稀疏） | 不相关：任务一 | 任务二（稀疏） |
| --- | --- | --- | --- | --- |
| 各自单独 | 0.149 | 0.610 | 0.149 | 0.609 |
| 各自单独，两层 | **0.101** | 0.596 | **0.101** | 0.619 |
| 底层共享 | 0.164 | **0.390** | 0.124 | **0.568** |
| 单门 OMoE | 0.244 | 0.490 | 0.227 | 0.659 |
| 多门 MMoE | 0.187 | 0.531 | 0.202 | 0.637 |
| CGC | 0.145 | 0.608 | 0.150 | 0.622 |
| PLE，两层 | 0.104 | 0.458 | 0.110 | 0.593 |

- **任务相关时，共享对稀疏任务帮助巨大**：0.610 降到 0.390。但任务一从 0.149 变差到 0.164，正是跷跷板。
- **PLE 最均衡**。稀疏任务从 0.596 降到 0.458，任务一几乎没有损失（0.101 对 0.104）。与它公平比较的是同样两层的“各自单独”，不是第一行。
- **MMoE 在这里不理想**。门本身也要学，数据少时增加了难度；专家又小，softmax 加权后有效宽度变窄。
- **CGC 单层几乎没有帮助到稀疏任务**，它的门偏向使用专属专家。
- 任务不相关时，共享的收益所剩无几。

## 实验结论

- **MMoE**：合成数据上，任务相关性越低，底层共享越差，MMoE 受影响最小。线上相对底层共享，参与度 +0.25%，满意度 +2.65%。
- **PLE**，腾讯视频的两个任务：

| 模型 | 完播率 AUC | 观看比例 MSE |
| --- | --- | --- |
| 单任务 | 0.6787 | 0.1321 |
| 底层共享 | 0.6740 | 0.1320 |
| MMoE | 0.6803 | 0.1319 |
| CGC | **0.6832** | 0.1320 |
| PLE | 0.6831 | **0.1307** |

- 线上四周，相对单任务模型，总观看次数和时长：底层共享 −1.65% / −1.79%，MMoE +1.94% / +1.73%，PLE +4.17% / +3.57%。

## 用在流失预测时

1. 先画一张任务相关性表。流失与活跃天数高度相关，适合共享；流失与“是否投诉”可能方向不同。
2. **让稠密任务帮稀疏任务**。活跃天数人人都有标签，付费流失样本少，这是多任务收益最大的场景。
3. 每个任务都与**单独训练的同等大小模型**比较，而不是只看平均分。
4. 表格特征上已有很强的提升树时，多任务网络未必胜出，要一起比较。

## 注意

1. 门可能退化，把几乎全部权重压在一个专家上。训练时应监控门的分布，必要时对门做 dropout。
2. 专家数量增加的同时，要保持总参数量可比，否则分不清收益来自结构还是规模。
3. 任务超过四五个时，专属专家的数量随任务数增长，需要合并相似任务。

## 在谱系中的位置

与 [RankMixer](../30-user-behavior/rankmixer.md) 里的专家混合是同一个部件，只是这里的门按任务区分。共享参数、各带少量专属部分的思路，与 [BatchEnsemble](../00-foundations/batchensemble.md) 相通，后者服务于集成。结构解决不了的梯度冲突和样本空间问题，见 [ESMM 与 PCGrad](esmm-pcgrad.md)。多目标的用户预训练见 [TAPES](../30-user-behavior/tapes.md)。

## 自测

1. 单门的混合专家为什么解决不了任务冲突？
2. MMoE 在理论上可以学成 CGC 的样子，为什么还要规定归属？
3. 多任务模型的平均 AUC 上升了，可以上线吗？

<details>
<summary>参考答案</summary>

1. 两个任务拿到的混合结果完全相同，仍然是同一份表示，只能折中。
2. 需要某些门权重恰好为 0，梯度下降很难自己走到，论文在实践中也没有观察到。直接规定更可靠。
3. 不一定。可能是一个任务大涨、另一个小跌。要逐个任务与单独训练比较，并确认下降的那个是否可以接受。

</details>

## 参考资料

- MMoE：[论文 PDF](https://datawhalechina.github.io/torch-rechub/zh/file/3219819.3220007_zvaZg_CZ6z.pdf)
- PLE：[论文 PDF](https://csse.szu.edu.cn/staff/panwk/recommendation/IRT-SupplementaryInformation-MTR/PLE.pdf)

---

上一篇：[Sample Age](sample-age.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[ESMM 与 PCGrad](esmm-pcgrad.md)
