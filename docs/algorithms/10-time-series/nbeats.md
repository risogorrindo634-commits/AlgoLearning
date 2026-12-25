# N-BEATS：一层层减掉已经解释的部分

> **一句话**：只用全连接层。每一块输出两样东西：对输入的还原，和对未来的预测。还原从输入里减掉，剩下的交给下一块；所有预测加起来就是答案。

- 家族：时间序列
- 时间：2019（ICLR 2020）
- 原文：[N-BEATS](https://arxiv.org/abs/1905.10437)

## 要解决什么问题

2018 年的 M4 预测竞赛有 10 万条序列，冠军是“统计模型 + 神经网络”的混合方法，纯机器学习方法全部输给简单的统计基线。当时的看法是：深度学习不适合这类数据，必须加入人工设计的季节、趋势成分。

N-BEATS 要验证两件事：

1. 不加任何时间序列知识，**纯深度学习**能不能赢。
2. 如果想看懂预测，能不能让网络**直接输出趋势和季节**，而精度不下降。

## 推导

### 第一步：一块网络，两个输出

每一块先过 4 层全连接，得到两组系数 $\theta^b$、 $\theta^f$，再乘上基底，得到两条曲线：

```math
\hat x_\ell=\sum_i\theta^b_{\ell,i}\,v^b_i,\qquad \hat y_\ell=\sum_i\theta^f_{\ell,i}\,v^f_i
```

- $\hat x_\ell$（backcast）：这一块对历史的还原，表示“我解释了哪些部分”。
- $\hat y_\ell$（forecast）：同一个成分延伸到未来的样子。

### 第二步：双重残差

```math
x_{\ell+1}=x_\ell-\hat x_\ell,\qquad \hat y=\sum_\ell\hat y_\ell
```

第一条是**减**：已经解释的部分拿走，下一块只看剩余。第二条是**加**：各块预测汇总。

这与 [GBDT](../00-foundations/gbdt.md) 很像：每一步都拟合前面剩下的残差。区别是 GBDT 逐棵训练、训完固定，N-BEATS 的所有块一起训练，而且减的是**输入**的残差，不是答案的残差。

[▶ 动图：一块解释一点，剩下的交给下一块](../../demos/nb-residual.html)

1. 播放。第一块画出趋势，减掉之后只剩季节；第二块画出季节，减掉之后只剩噪声。后两块几乎没有贡献，最终误差 0.48。
2. 取消勾选“减去已解释的部分”。每一块看到的都是原样输入，同一件事被解释两遍，预测加倍，误差变成 4.82。
3. 把噪声调到 1.2，误差升到 1.42，但分工不变。

动图里每一块直接用最小二乘拟合。真实网络一起训练，去掉减法也能学会分工，不会差这么多，见下面的实验。

### 第三步：选基底

**通用版**：基底也由网络学习，等于直接输出曲线，没有任何假设。

**可解释版**：基底写死，前几块只能画趋势，后几块只能画季节。

```math
\text{趋势：}\ \hat y(t)=\sum_{i=0}^{p}\theta_i\,t^i,\qquad
\text{季节：}\ \hat y(t)=\sum_{k}\theta_k\cos(2\pi kt)+\theta'_k\sin(2\pi kt)
```

趋势的次数 $p$ 只取 2 或 3，曲线因此只能缓慢变化。

[▶ 动图：基底决定曲线能长成什么样](../../demos/nb-basis.html)

1. 播放。先逐步提高多项式次数，再逐组加入谐波。最终历史误差 0.26，未来误差 0.42。换 40 组噪声重算，未来误差平均 0.35。
2. 次数调到 6，历史误差只降到 0.25，40 组噪声下的未来误差却升到 2.24。**历史拟合得好，不代表延伸得好**。
3. 谐波只留 1 组，季节里较快的起伏画不出来，平均误差 0.56。
4. 勾选“第 30 个月水平突变”，平均误差升到 2.43。低次多项式画不出台阶，**写死的基底只适合符合假设的数据**。

### 第四步：大规模集成

论文的最终结果来自 180 个模型的中位数：3 种损失、6 种历史长度（预测长度的 2 到 7 倍），再乘上不同的初始化。

[▶ 动图：许多个不完美的预测，取中位数](../../demos/nb-ensemble.html)

1. 播放。单个模型平均误差 1.15，30 个取中位数后只有 0.24。
2. 把跑飞的比例调到 0.3，中位数误差 0.29，平均数误差 0.48。**中位数不怕少数模型跑飞**。
3. 把共有的误差调到 1.5，30 个模型的中位数仍有 1.39。所有模型都犯的错，集成无法消除。

所以集成成员要尽量不同。论文用不同的损失和历史长度来制造差别，而不只是换随机种子。

## 图解

```mermaid
flowchart LR
    X["历史 x₁"] --> B1["第 1 块"]
    B1 -->|"还原"| M1(("−"))
    X --> M1
    M1 -->|"剩余 x₂"| B2["第 2 块"]
    B2 -->|"还原"| M2(("−"))
    M1 --> M2
    M2 -->|"剩余 x₃"| B3["……"]
    B1 -->|"预测"| S(("＋"))
    B2 -->|"预测"| S
    B3 -->|"预测"| S
    S --> Y["未来"]
```

## 手算例子

历史是 $[2,5,4,7]$，预测后两步。

1. **趋势块**：最小二乘直线是 $2.4+1.4t$（ $t=0,1,2,3$）。还原为 $[2.4,3.8,5.2,6.6]$，延伸到 $t=4,5$ 是 $[8.0,9.4]$。
2. **相减**：剩余 $[-0.4,1.2,-1.2,0.4]$。
3. **季节块**（周期 2，偶数步与奇数步符号相反）：幅度是 $\frac14(-0.4-1.2-1.2-0.4)=-0.8$，还原为 $[-0.8,0.8,-0.8,0.8]$，延伸是 $[-0.8,0.8]$。
4. **相加**：预测 $[7.2,10.2]$，剩余 $[0.4,0.4,-0.4,-0.4]$，留给后面的块。

## 从零实现

```python
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1); H, L = 12, 48                                      # 看 48 个月，预测 12 个月

def series(n, seed, jump=False):
    """趋势（可弯曲）+ 周期 12 的季节 + 噪声，返回历史、未来、未来的真实趋势。"""
    r = np.random.default_rng(seed); t = np.arange(L + H) / (L + H); lv, a, b = 10 + 3 * r.normal(size=(n, 1)), 5 * r.normal(size=(n, 1)), 5 * r.normal(size=(n, 1)); tr = lv + a * t + b * t ** 2
    if jump: k = r.integers(12, L - 6, (n, 1)); tr = tr + (np.arange(L + H)[None] >= k) * 4 * r.normal(size=(n, 1))    # 中途水平突变，多项式画不出来
    m = np.arange(L + H) % 12; p = r.normal(size=(n, 12)).cumsum(1); p = p - np.linspace(0, 1, 12)[None] * p[:, -1:]; p = (p - p.mean(1, keepdims=True)) * r.uniform(.3, 1.2, (n, 1)); s = p[:, m]
    y = tr + s + .5 * r.normal(size=tr.shape); f = lambda v: torch.tensor(v, dtype=torch.float32); return f(y[:, :L]), f(y[:, L:]), f(tr[:, L:])

class Block(nn.Module):
    """四层全连接，输出两组系数：一组还原输入（backcast），一组预测未来（forecast）。基底决定曲线能长成什么样。"""
    def __init__(s, kind, w=128):
        super().__init__(); s.net = nn.Sequential(*[l for i in range(4) for l in (nn.Linear(L if i == 0 else w, w), nn.ReLU())]); tb, tf = torch.arange(L) / L - 1, torch.arange(H) / L
        if kind == "趋势": B = lambda t: torch.stack([t ** k for k in range(3)])
        elif kind == "季节": B = lambda t: torch.stack([g(2 * np.pi * k * t * L / 12) for k in range(1, 7) for g in (torch.cos, torch.sin)])
        if kind == "通用": s.b, s.f = nn.Linear(w, L), nn.Linear(w, H)
        else: s.register_buffer("Bb", B(tb)); s.register_buffer("Bf", B(tf)); k = len(s.Bb); s.tb, s.tf = nn.Linear(w, k), nn.Linear(w, k); s.b, s.f = (lambda h: s.tb(h) @ s.Bb), (lambda h: s.tf(h) @ s.Bf)
    def forward(s, x): h = s.net(x); return s.b(h), s.f(h)
class NBeats(nn.Module):
    def __init__(s, kinds, residual=True): super().__init__(); s.m = nn.ModuleList([Block(k) for k in kinds]); s.k, s.r = kinds, residual
    def forward(s, x, parts=False):
        c = x.mean(1, keepdim=True); x = x - c; out = []
        for m in s.m:
            b, f = m(x); out.append(f)
            if s.r: x = x - b                                                # 已经解释掉的部分减去，剩下的交给下一块
        return (c + sum(out), out) if parts else c + sum(out)
class MLP(nn.Module):
    def __init__(s, w=256): super().__init__(); s.n = nn.Sequential(*[l for i in range(4) for l in (nn.Linear(L if i == 0 else w, w), nn.ReLU())], nn.Linear(w, H))
    def forward(s, x): c = x.mean(1, keepdim=True); return c + s.n(x - c)
def fit(make, D, V, seed, steps=1500):
    torch.manual_seed(seed); m = make(); opt = torch.optim.Adam(m.parameters(), 1e-3); best = (9e9, None)
    for i in range(steps):
        for q in opt.param_groups: q["lr"] = 1e-3 * (.5 ** (i // (steps // 5)))
        b = torch.randint(0, len(D[0]), (256,)); l = F.l1_loss(m(D[0][b]), D[1][b]); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
        if i % 100 == 99:
            with torch.no_grad(): v = F.l1_loss(m(V[0]), V[1]).item()
            if v < best[0]: best = (v, {k: a.clone() for k, a in m.state_dict().items()})
    m.load_state_dict(best[1]); return m
MODELS = {"普通 MLP": MLP, "通用 N-BEATS，6 块": lambda: NBeats(["通用"] * 6), "通用，去掉残差": lambda: NBeats(["通用"] * 6, False), "可解释 N-BEATS": lambda: NBeats(["趋势"] * 3 + ["季节"] * 3), "可解释，去掉残差": lambda: NBeats(["趋势"] * 3 + ["季节"] * 3, False)}
if __name__ == "__main__":
    for world, jump in (("平滑趋势 + 季节", False), ("趋势中途突变", True)):
        T = series(5000, 9, jump); V = series(1000, 8, jump); t = np.arange(L); print(f"[{world}] 噪声本身造成的误差下限 {.5 * np.sqrt(2 / np.pi):.3f}；重复去年同月 {F.l1_loss(T[0][:, -12:], T[1]):.3f}")
        for n in (300, 5000):
            D = series(n, 1, jump)
            for nm, mk in MODELS.items():
                ms = [fit(mk, D, V, s) for s in range(3)]
                with torch.no_grad(): P = [m(T[0]) for m in ms]; e = [F.l1_loss(p, T[1]).item() for p in P]; en = F.l1_loss(torch.stack(P).median(0).values, T[1]).item(); ex = ""
                if "可解释" in nm:
                    with torch.no_grad(): _, o = ms[0](T[0], True); tr = T[0].mean(1, keepdim=True) + sum(o[:3]); ex = f"  趋势部分与真实趋势的差 {F.l1_loss(tr, T[2]):.3f}"
                print(f"   {n:4d} 条序列  {nm:14s} 参数 {sum(p.numel() for p in ms[0].parameters()):6d}  单个 {np.mean(e):.3f} ± {np.std(e):.3f}  3 个取中位数 {en:.3f}{ex}", flush=True)
```

看 48 个月，预测 12 个月。两种合成数据：趋势平滑的，以及趋势中途突然跳变的。训练 1500 步，3 个随机种子，单线程 CPU 共约 50 分钟，与其他任务同时运行。噪声本身造成的误差下限是 0.399。

**平滑趋势 + 季节**（重复去年同月：1.598）

| 模型 | 300 条：单个 | 300 条：3 个取中位数 | 5000 条：单个 | 5000 条：3 个取中位数 | 趋势部分与真实趋势的差（300 / 5000 条） |
| --- | --- | --- | --- | --- | --- |
| 普通 MLP | 0.626 ± 0.001 | 0.604 | 0.540 ± 0.001 | 0.533 | 不适用 |
| 通用 N-BEATS，6 块 | **0.599** ± 0.003 | 0.589 | **0.537** ± 0.002 | 0.531 | 不适用 |
| 通用，去掉残差 | 0.602 ± 0.004 | 0.589 | 0.538 ± 0.001 | **0.530** | 不适用 |
| 可解释 N-BEATS | 0.601 ± 0.000 | **0.583** | 0.544 ± 0.003 | 0.535 | 0.489 / 0.457 |
| 可解释，去掉残差 | 0.603 ± 0.004 | 0.587 | 0.545 ± 0.001 | 0.534 | 0.499 / 0.459 |

**趋势中途突变**（重复去年同月：1.687）

| 模型 | 300 条：单个 | 300 条：3 个取中位数 | 5000 条：单个 | 5000 条：3 个取中位数 | 趋势部分与真实趋势的差（300 / 5000 条） |
| --- | --- | --- | --- | --- | --- |
| 普通 MLP | 0.896 ± 0.002 | 0.865 | 0.667 ± 0.003 | 0.649 | 不适用 |
| 通用 N-BEATS，6 块 | **0.865** ± 0.004 | **0.847** | **0.652** ± 0.000 | **0.637** | 不适用 |
| 通用，去掉残差 | 0.866 ± 0.007 | 0.849 | 0.662 ± 0.002 | 0.649 | 不适用 |
| 可解释 N-BEATS | 0.876 ± 0.004 | 0.849 | 0.664 ± 0.005 | 0.643 | 0.742 / 0.561 |
| 可解释，去掉残差 | 0.880 ± 0.003 | 0.855 | 0.675 ± 0.000 | 0.654 | 0.740 / 0.557 |

- **残差连接带来的好处很小**。平滑数据上去掉它几乎没有变化；突变数据、5000 条时，误差从 0.652 升到 0.662，可解释版从 0.664 升到 0.675。这里只有 6 块，论文用 30 组、更深时差别更明显。
- **取中位数总是有用**，每一行都比单个模型低 0.006 到 0.031。只花了 3 倍算力，收益就超过换结构。
- **可解释版与通用版相差不大**。平滑数据、300 条时两者相当；数据多时通用版略好。
- **趋势部分不等于真实趋势**。可解释版拆出的趋势与真实趋势平均相差 0.46 到 0.74，大于噪声带来的误差。预测准，不代表拆分也准。
- 与普通 MLP 相比，N-BEATS 在样本少或有突变时好 2% 到 4%，数据充足且平滑时几乎没有差别。

## 实验结论

- **M4 竞赛**（综合得分 OWA，越低越好）：N-BEATS 0.795，冠军 0.821，最好的统计方法 0.861，最好的纯机器学习方法 0.915。
- **M3 与 TOURISM**：误差 12.37 与 18.47，对照分别是 12.71 与 19.35。
- **可解释不牺牲精度**：论文的对比里，30 组的通用版 sMAPE 10.937，先趋势后季节的可解释版 10.986，几乎一样。
- **深度有用**：通用版从 1 组加到 30 组，sMAPE 从 11.154 降到 10.937。
- **残差连接有用**：去掉之后，M4 的 OWA 升到 1.030，不如简单基线。
- **集成的规模**：180 个模型减到 18 个，得分只差不到 0.5%。

这些优势来自**完整的集成**。只训练一个模型，不能期待同样的名次。

## 用在流失预测时

1. 用户的活跃曲线可以拆成“趋势 + 每周规律 + 剩余”。趋势部分的斜率是很好的流失特征，也容易向业务方解释。
2. 可解释版要求趋势平滑。用户突然离开正是一种突变，写死的趋势会把它抹成缓慢下滑，**预警会偏晚**。
3. 它只看一条序列本身。需要用到促销、属性时，用 [TFT](deepar-tft.md) 或 [TimeXer](timexer.md)。
4. 做集成时，先让历史长度和损失不同，再考虑换随机种子。

## 注意

1. 可解释版的“趋势”是模型的划分，不是数据的真相。同一条曲线可以有多种拆法，两个种子给出的拆分可能不同。
2. 多次项会快速发散，次数不要超过 3。
3. 短序列、低频率数据是它的强项。长序列、多变量的情况，后来的 [DLinear](dlinear.md)、[PatchTST](patchtst.md) 更常用。

## 在谱系中的位置

它是第一个在 M4 上超过统计方法的纯深度模型，也说明了**全连接层就够强**。[DLinear](dlinear.md) 把同一思路推到极端，只留线性层和趋势分解。[TimeMixer](timemixer.md) 在多个尺度上做分解再混合。[TTM](ttm.md) 用全连接结构做底座。同期的概率预测路线见 [DeepAR 与 TFT](deepar-tft.md)。

## 自测

1. backcast 不参与最终输出，为什么还要它？
2. 训练时没有给 backcast 任何监督，它怎么知道该还原什么？
3. 数据有突变时，可解释版为什么更容易出错？

<details>
<summary>参考答案</summary>

1. 它决定下一块看到什么。减去已解释的部分，后面的块才能专注于剩余。
2. 它的梯度来自后面各块的预测误差。减得合适，后面更容易预测，损失就更低。因此它不一定是忠实的还原，只是“对后续有用”的还原。
3. 基底只有低次多项式和周期函数，画不出台阶。突变会被分摊到趋势和季节里，两者都被带偏。

</details>

## 参考资料

- N-BEATS：[arXiv:1905.10437](https://arxiv.org/pdf/1905.10437)

---

上一篇：[时序分类的预训练模型](ts-classification.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[DeepAR 与 TFT](deepar-tft.md)
