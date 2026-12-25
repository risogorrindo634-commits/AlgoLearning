# 知识蒸馏：让小模型学大模型的犹豫

> **一句话**：真实标签只说“是哪一类”，大模型的概率还说了“其他几类各有多像”。让小模型去拟合这些概率，比直接学标签学得更多。

- 家族：迁移与优化
- 时间：2015
- 原文：[Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)

## 要解决什么问题

训练时可以集成十个大模型，花几天也没关系。上线要在几毫秒内给出结果，机器有限。能不能把集成的效果**装进一个小模型**？

直接用真实标签训练小模型，往往差一截。原因不全是它太小，也因为真实标签里的信息太少。一位用户最终留下了，标签就是“留存”，不会告诉你他其实差一点就离开。

## 推导

### 第一步：软标签

大模型（老师）对每位用户输出各类的概率。小模型（学生）去拟合这组概率，用交叉熵：

```math
\mathcal L_{\text{软}}=-\sum_c p^{\text{老师}}_c\log q^{\text{学生}}_c
```

它比硬标签多出的信息有两部分：

- 这个样本**有多不确定**。
- 其余类别**谁更像**。论文把它称为“暗知识”。

[▶ 动图：一个硬标签是掷一次骰子，一个软标签是看到骰子的形状](../../demos/kd-variance.html)

1. 播放。40 位用户。用真实标签拟合，每批曲线都不一样，平均误差 0.14；用老师的概率拟合，误差 0.04。
2. 用户数加到 400，真实标签的误差降到 0.05，优势几乎消失。**软标签在数据少时最有用**。
3. 把老师自己的误差调到 0.3，学生的误差变成 0.17，不如用真实标签。老师的错误会原样传给学生。

一个硬标签相当于掷了一次骰子，软标签相当于直接看到骰子各面的概率，方差小得多。

### 第二步：温度

老师训练得很好时，输出常是 0.97、0.03、0.0001。后面几个数虽有差别，对交叉熵却几乎没有影响。用温度 $T$ 把它们放大：

```math
p_c=\frac{e^{z_c/T}}{\sum_j e^{z_j/T}}
```

训练时老师和学生用同一个 $T$，上线时学生改回 $T=1$。

[▶ 动图：温度：把老师的犹豫放大来看](../../demos/kd-temp.html)

1. 播放。 $T=1$ 时“续费”占 96.9%，“降级”2.6%，“离开”0.01%。 $T=4$ 时变成 52.4%、21.3%、4.8%，各类的差别显现出来。
2. $T=20$ 时五类在 16% 到 26% 之间，又几乎分不开了。
3. 把“老师有多确定”调到 2， $T=4$ 就已经过高。**合适的温度取决于老师有多自信**。

### 第三步：为什么要乘 $T^2$

对学生的 logit $z_c$ 求梯度：

```math
\frac{\partial\mathcal L}{\partial z_c}=\frac1T\,(q_c-p_c)
```

温度很高时， $e^{z/T}\approx1+z/T$。设 logit 的均值为 0，类别数为 $N$，老师的 logit 是 $v_c$：

```math
\frac{\partial\mathcal L}{\partial z_c}\approx\frac{1}{N\,T^2}\,(z_c-v_c)
```

两个结论：

- 梯度按 $1/T^2$ 缩小，所以损失要**乘回 $T^2$**，否则换温度等于换学习率。
- 高温时，蒸馏就是**让学生的 logit 去拟合老师的 logit**，用均方误差。 $T$ 低时则会忽略那些远低于平均的 logit，它们可能只是噪声。

### 第四步：与真实标签混合

```math
\mathcal L=\lambda\,T^2\,\mathcal L_{\text{软}}(T)+(1-\lambda)\,\mathcal L_{\text{硬}}(T=1)
```

论文发现硬标签的权重应当较小。

### 第五步：没见过的类别

[▶ 动图：没见过的类别，也能从老师那里学到](../../demos/kd-dark.html)

1. 播放。学生的训练数据里没有一个“离开”的用户，却认出了 94%。续费和降级用户的软标签里，都带有“离现在这里有多像离开”的线索。
2. 取消“用老师的概率”，认出 0%。
3. 把温度调到 1，认出 88%。
4. 再把偏置加 8，全部认出，但总准确率掉到 41%，别的用户也被当成要离开。

## 图解

```mermaid
flowchart LR
    X["用户数据"] --> T["老师<br/>大模型或集成"] -->|"除以 T，softmax"| P["软标签"]
    X --> S["学生<br/>小模型"] -->|"除以 T，softmax"| Q["学生概率"]
    P --> L["软损失 × T²"]
    Q --> L
    S -->|"T = 1"| H["硬损失"]
    Y["真实标签"] --> H
    L --> A["加权相加"]
    H --> A
    U["没有标签的用户"] -.->|"也能用"| T
```

## 手算例子

三类，老师的 logit 是 $[4,2,0]$。

- $T=1$： $e^4,e^2,e^0=54.6,\,7.39,\,1$，和为 63.0，概率 $[0.867,0.117,0.016]$。
- $T=4$： $e^1,e^{0.5},e^0=2.72,\,1.65,\,1$，和为 5.37，概率 $[0.506,0.307,0.186]$。

学生目前的 logit 是 $[0,0,0]$，概率都是 0.333。 $T=4$ 时对第一类的梯度是 $\frac14(0.333-0.506)=-0.043$，乘回 $T^2=16$ 后是 $-0.69$。硬标签的梯度是 $0.333-1=-0.667$，两者大小相当，可以直接相加。

## 从零实现

```python
import copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
torch.set_num_threads(1); D, C = 16, 6; g0 = torch.Generator().manual_seed(3); A, B = torch.randn(48, D, generator=g0) / D ** .5 * 2, torch.randn(C, 48, generator=g0) / 48 ** .5 * 7

def users(n, seed): g = torch.Generator().manual_seed(seed); x = torch.randn(n, D, generator=g); p = (torch.tanh(x @ A.T) @ B.T).softmax(1); return x, torch.multinomial(p, 1, generator=g)[:, 0], p      # 下一步会做 6 件事中的哪一件
def mlp(w, L=2): return nn.Sequential(*[l for i in range(L) for l in (nn.Linear(D if i == 0 else w, w), nn.ReLU())], nn.Linear(w, C))
def soft(z, t, T): return -(t.clamp_min(1e-9).log() / T).softmax(1).mul(F.log_softmax(z / T, 1)).sum(1).mean() * T * T       # 乘 T²，让梯度大小不随温度变化
def fit(m, X, loss, Xv, vl, steps=4000, lr=2e-3, wd=1e-4):
    opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=wd); best = (9e9, None)
    for i in range(steps):
        for q in opt.param_groups: q["lr"] = lr * (1.02 - i / steps)
        b = torch.randint(0, len(X), (128,)); l = loss(m(X[b]), b); opt.zero_grad(); l.backward(); opt.step()
        if i % 100 == 99:
            with torch.no_grad(): v = vl(m(Xv)).item()
            if v < best[0]: best = (v, copy.deepcopy(m.state_dict()))
    m.load_state_dict(best[1]); return m
def score(z, E): x, y, p = E; q = z.softmax(1); return (q.argmax(1) == y).float().mean().item(), -(p * q.clamp_min(1e-9).log()).sum(1).mean().item()
if __name__ == "__main__":
    X, Y, _ = users(20000, 0); Xv, Yv, _ = users(1000, 1); U, _, _ = users(60000, 2); E = users(20000, 9); ce = lambda Yq: (lambda z, b: F.cross_entropy(z, Yq[b])); vce = lambda z: F.cross_entropy(z, Yv); print("理想上限 准确率 %.3f 对数损失 %.3f" % score(E[2].log(), E), flush=True); T_ = []
    for s in range(8): torch.manual_seed(s); T_.append(fit(mlp(256), X, ce(Y), Xv, vce, 3000))
    @torch.no_grad()
    def ens(x): return torch.stack([m(x).softmax(1) for m in T_]).mean(0)
    with torch.no_grad(): print("单个大网络 准确率 %.3f 对数损失 %.3f" % tuple(np.mean([score(m(E[0]), E) for m in T_], 0)))
    gb = HistGradientBoostingClassifier(max_iter=200, learning_rate=.06, early_stopping=True, random_state=0).fit(X.numpy(), Y.numpy()); gbp = lambda x: torch.tensor(gb.predict_proba(x.numpy()), dtype=torch.float32)
    print("老师：8 个大网络平均 准确率 %.3f 对数损失 %.3f；参数 %d" % (*score(ens(E[0]).log(), E), 8 * sum(p.numel() for p in T_[0].parameters()))); print("老师：提升树 准确率 %.3f 对数损失 %.3f" % score(gbp(E[0]).log(), E), flush=True)
    tx, tu, gx, gu = ens(X), ens(U), gbp(X), gbp(U); no = Y != 3; Xn, Yn, tn = X[no], Y[no], tx[no]; vn = Yv != 3
    def run(nm, mk, only=None):
        R = []
        for s in range(3):
            torch.manual_seed(s); m = mk()
            with torch.no_grad(): z = m(E[0]); R.append(score(z, E) + ((z.argmax(1)[E[1] == 3] == 3).float().mean().item(),))
        r = np.mean(R, 0); print(f"  {nm:26s} 准确率 {r[0]:.3f}  对数损失 {r[1]:.3f}" + (f"  第 4 类被认出的比例 {r[2]:.3f}" if only else ""), flush=True); return m
    S = lambda: mlp(32); vs = lambda T, t: (lambda z: soft(z, t, 1)); tv = ens(Xv); print(f"学生：宽 32，参数 {sum(p.numel() for p in S().parameters())}")
    for n in (1000, 20000):
        print(f"[学生只看到 {n} 条]"); a, y, t = X[:n], Y[:n], tx[:n]
        run("只用真实标签", lambda: fit(S(), a, ce(y), Xv, vce)); run("标签平滑 0.1", lambda: fit(S(), a, lambda z, b: F.cross_entropy(z, y[b], label_smoothing=.1), Xv, vce))
        for T in (1, 2, 5, 20): run(f"只学老师，T={T}", lambda: fit(S(), a, lambda z, b: soft(z, t[b], T), Xv, vs(T, tv)))
        run("只学老师最可能的一类", lambda: fit(S(), a, lambda z, b: F.cross_entropy(z, t[b].argmax(1)), Xv, vce))
        run("老师 + 真实标签各一半，T=2", lambda: fit(S(), a, lambda z, b: .5 * soft(z, t[b], 2) + .5 * F.cross_entropy(z, y[b]), Xv, vce))
    print("[另加 6 万条没有标签的用户]"); run("学 8 个大网络，T=2", lambda: fit(S(), U, lambda z, b: soft(z, tu[b], 2), Xv, vs(2, tv))); run("学提升树，T=2", lambda: fit(S(), U, lambda z, b: soft(z, gu[b], 2), Xv, vs(2, gbp(Xv))))
    print("[学生的训练数据里删去全部第 4 类]")
    run("只用真实标签", lambda: fit(S(), Xn, ce(Yn), Xv[vn], lambda z: F.cross_entropy(z, Yv[vn])), 1); m = run("只学老师，T=2", lambda: fit(S(), Xn, lambda z, b: soft(z, tn[b], 2), Xv[vn], lambda z: soft(z, tv[vn], 2)), 1)
    best = max(np.arange(0, 3, .1), key=lambda c: -abs(((m(Xv) + torch.eye(C)[3] * float(c)).argmax(1) == 3).float().mean().item() - (tv.argmax(1) == 3).float().mean().item()))
    with torch.no_grad(): z = m(E[0]) + torch.eye(C)[3] * float(best); print(f"  再把第 4 类的偏置加 {best:.1f}          准确率 {score(z, E)[0]:.3f}  对数损失 {score(z, E)[1]:.3f}  第 4 类被认出的比例 {(z.argmax(1)[E[1] == 3] == 3).float().mean():.3f}（老师 {(ens(E[0]).argmax(1)[E[1] == 3] == 3).float().mean():.3f}）")
```

预测用户下一步会做 6 件事中的哪一件，结果本身有随机性。老师在 2 万条标签上训练；学生是宽 32 的小网络，1798 个参数，约为老师的 1/320。3 个随机种子，单线程 CPU 约 15 分钟。

先看对照：知道真实概率时的上限是准确率 0.842；单个大网络 0.757，8 个平均的老师 0.772；提升树 0.701。

| 学生怎样训练 | 只看到 1000 条：准确率 / 对数损失 | 看到 20000 条：准确率 / 对数损失 |
| --- | --- | --- |
| 只用真实标签 | 0.670 / 0.878 | 0.714 / 0.743 |
| 标签平滑 0.1 | 0.670 / 0.874 | 0.714 / 0.778 |
| 只学老师， $T=1$ | 0.690 / **0.813** | 0.724 / **0.720** |
| 只学老师， $T=2$ | 0.695 / 0.833 | **0.725** / 0.727 |
| 只学老师， $T=5$ | 0.700 / 0.818 | 0.721 / 0.743 |
| 只学老师， $T=20$ | **0.703** / 0.817 | 0.720 / 0.750 |
| 只学老师最可能的一类 | 0.680 / 0.909 | 0.711 / 0.813 |
| 老师与真实标签各一半， $T=2$ | 0.687 / 0.844 | 0.720 / 0.738 |

| 另外两项 | 准确率 | 对数损失 |
| --- | --- | --- |
| 学 8 个大网络，用 6 万条没有标签的用户 | **0.726** | **0.724** |
| 学提升树，同样 6 万条 | 0.705 | 0.761 |

| 学生的数据里删去全部第 4 类 | 准确率 | 对数损失 | 第 4 类被认出的比例 |
| --- | --- | --- | --- |
| 只用真实标签 | 0.646 | 2.579 | 0 |
| 只学老师， $T=2$ | 0.716 | 0.747 | 0.510 |
| 再把第 4 类的偏置加 0.7 | 0.723 | 0.727 | 0.659 |

- **数据越少，软标签越有用**。1000 条时准确率提高 2 到 3.3 个百分点，2 万条时约 1 个百分点。
- **光有老师的答案不够，要有它的犹豫**。只学老师最可能的一类，对数损失 0.909，比直接用真实标签还差。
- **温度在这里影响不大**，1 到 20 之间准确率只差 1 个百分点左右。老师本身不算过分自信，低温时已经能看到类别间的差别。
- **标签平滑不能代替蒸馏**。它对所有人一样地抹平，没有带来“谁更像谁”的信息。
- **小网络学不到老师的水平**。用上 6 万条无标签数据，学生仍停在 0.726，老师是 0.772，差距来自容量。
- **学生可以超过提升树老师**：0.705 对 0.701，差距在误差范围附近。老师的上限更低，学出来的学生也更差。
- **没见过的类别确实能学到**。老师自己能认出第 4 类的 0.744，学生从没见过，也认出 0.510，调整偏置后到 0.659。

## 实验结论

- **手写数字**：老师在 1 万张测试图上错 67 个，小网络直接训练错 146 个，蒸馏后错 74 个。
- **没见过的数字**：训练时删去全部的 3，学生总共错 206 个；调整 3 的偏置之后错 109 个，测试集里的 3 认对 98.6%。
- **语音识别**：单个模型的帧准确率 58.9%，10 个模型的集成 61.1%，蒸馏出的单个模型 60.8%，**保留了集成 80% 以上的提升**。
- **只给 3% 的数据**：硬标签 44.5%，而且要提前停止；软标签 57.0%，会自己收敛。软标签起到了正则化的作用。

## 用在流失预测时

1. 离线用提升树加大网络的集成当老师，线上用一个小网络当学生，延迟固定，也便于部署到手机端。
2. **没有标签的用户也能用**。最近 30 天的新用户还不知道是否流失，老师可以先给出概率，学生就能在最新的数据上训练。
3. 老师可以使用上线时拿不到的特征，例如人工客服的记录，学生只用线上有的特征去拟合。但**不能用预测日之后的信息**，那是泄漏。
4. 老师必须先校准。流失率 3% 的业务里，老师把概率整体高估一倍，学生会照单全收。
5. 给老师打分时，要用老师没有训练过的样本，或者用交叉验证。老师在训练集上往往过于自信，软标签退化成硬标签。

## 注意

1. 老师的偏见也会传给学生，对少数群体尤其要单独检查，见 [Group DRO](group-dro-tent.md)。
2. 二分类只有一个数，软标签只剩“有多不确定”，没有“其他类谁更像”，收益比多分类小。
3. 温度、权重、学生大小要一起调。先从 $T$ 取 2 到 5、软标签权重 0.9 开始。

## 在谱系中的位置

[LoRA](lora.md) 不改变模型大小，只减少要训练的参数；蒸馏得到一个真正更小的模型。[TTM](../10-time-series/ttm.md) 走的是另一条路，直接训练小模型。自监督里的“老师与学生”见 [自监督的几种范式](../00-foundations/ssl-paradigms.md)，那里的老师是学生自己的滑动平均，不是另一个更强的模型。[TabM](../20-tabular/tabm.md) 则让集成本身变便宜，不需要蒸馏。

## 自测

1. 为什么数据越多，软标签的优势越小？
2. 忘记乘 $T^2$，把 $T$ 从 2 改成 10 会发生什么？
3. 老师准确率 100%、概率全是 0 或 1，蒸馏还有用吗？

<details>
<summary>参考答案</summary>

1. 软标签的主要好处是减少标签的随机性。样本足够多时，这种随机性自己就平均掉了。
2. 软损失的梯度缩小约 25 倍。与硬标签混合时，软标签等于消失；单独使用时，等于学习率降了 25 倍。
3. 在 $T=1$ 时没有额外信息。若能拿到 logit，提高温度仍可能看到类别之间的差别；另外，老师可以给没有标签的数据打标，这一点仍然有用。

</details>

## 参考资料

- Knowledge Distillation：[arXiv:1503.02531](https://arxiv.org/pdf/1503.02531)

---

上一篇：[LoRA](lora.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[可塑性丧失与 Shrink-and-Perturb](plasticity.md)
