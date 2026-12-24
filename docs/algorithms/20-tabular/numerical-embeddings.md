# PLE 与 PLR：给数字做嵌入

> **一句话**：不要把一个数直接乘权重，先把它展开成一个向量，网络才容易学会阈值和突变。

- 家族：表格学习
- 时间：NeurIPS 2022
- 原文：[arXiv:2203.05556](https://arxiv.org/abs/2203.05556)

## 要解决什么问题

神经网络偏爱平滑函数，而表格里常见“过了 20 次就完全不同”这种台阶。一个标量输入很难拐出尖锐的弯。

## 图解

```mermaid
flowchart TB
    X["标量 x，例如 7"] --> A["PLE：分段线性编码"]
    X --> B["PLR：周期编码"]
    A --> A1["按分位点切箱<br/>0–5 | 5–10 | 10–20"]
    A1 --> A2["已过的箱填 1<br/>所在箱填比例，未到填 0<br/>得到 1, 0.4, 0"]
    A2 --> L1["线性层"]
    B --> B1["乘可学习频率 c"]
    B1 --> B2["sin 与 cos"]
    B2 --> B3["线性层 + ReLU"]
    L1 & B3 --> E["数值嵌入向量"]
```

## 从“乘一个权重”到“走过了哪几段”

### 1. 问题出在哪里

MLP 第一层算的是 $w x+b$，标量 $x$ 只能沿一条直线影响每个神经元。要表达“20 次以下和以上完全不同”，网络需要很大的权重才能拐出陡坡，而正则化和初始化都在阻止大权重。数值嵌入先把 $x$ 展开成向量，让后面的线性层就能画出折线。

### 2. PLE：分段线性编码

边界 $b_0<b_1<\dots<b_T$，第 $t$ 个分量：

```math
e_t = \begin{cases} 1 & x \ge b_t \\ \dfrac{x-b_{t-1}}{b_t-b_{t-1}} & b_{t-1}\le x<b_t \\ 0 & x<b_{t-1}\end{cases}
```

（第一个和最后一个箱不截断，允许外推。）

后面接线性层 $\sum_t w_te_t$，得到的是一条**折线**， $w_t$ 就是走完第 $t$ 箱的增量。相比 one-hot 分箱，它保留了箱内的大小顺序，箱边界处也不会跳变。

两种定边界的方法：

- **分位点**：每箱样本数相同，不需要标签。
- **目标感知**：用单特征决策树拟合标签，叶子边界就是箱边界。箱数少而精，但用到了标签，只能在训练集上拟合。

**为什么得到的正是折线**。对编码求导： $x$ 在第 $t$ 箱内时，只有 $e_t$ 在变，其余分量不动，所以

```math
\frac{d}{dx}\sum_s w_se_s(x)=\frac{w_t}{b_t-b_{t-1}}
```

每一箱的斜率由一个权重独立决定。原来的标量输入只有一个斜率，现在有 $T$ 个，而且互不牵制。

[▶ 动图：PLE 分段线性编码](../../demos/tab-ple.html)

1. 播放默认设置。目标是“超过 10 次才上升”的台阶，直线的均方根误差为 0.223，6 箱的 PLE 为 0.087。
2. 数据改成“90% 为 0”。分位点几乎全落在 0 上，去重后只剩 1 箱，PLE 退化成直线，误差 0.214。
3. 切箱方式改成“零单独一位”，误差回到 0.122。用户行为数据大多是这种分布。
4. 把箱数降到 2，PLE 反而比直线差。边界没有落在台阶附近时，箱少了没有意义。

### 3. PLR：周期编码

```math
v=[\sin(2\pi c_1x),\dots,\cos(2\pi c_kx)],\qquad \mathrm{PLR}(x)=\mathrm{ReLU}(Wv)
```

频率 $c$ 可学习，初始从 $\mathcal N(0,\sigma^2)$ 采样。 $\sigma$ 是最重要的超参：太小则函数过于平滑，太大则相邻的 $x$ 编码毫无关系，等于背答案。论文同时指出，周期编码后必须再接可学习的线性层才有效，而且应该**每列单独一套**，混合各列的傅里叶特征反而有害。

**σ 控制的是“多近算相似”**。对随机频率 $c\sim\mathcal N(0,\sigma^2)$，两个输入的编码内积的期望是

```math
\mathbb E\big[\cos 2\pi c(x-x')\big]=\exp\!\big(-2\pi^2\sigma^2(x-x')^2\big)
```

这是一个高斯核，宽度约为 $1/(2\pi\sigma)$。 $\sigma$ 大一倍，“相似”的范围就缩小一半。调 $\sigma$ 等于在选核宽度。

[▶ 动图：PLR 的频率尺度](../../demos/tab-plr.html)

1. 拖动进度条， $\sigma$ 从 0.02 增到 6.4，曲线从几乎是直线变成在训练点之间乱跳。
2. 默认 40 个频率时，与真实规律的误差在 $\sigma=0.4$ 处最低（0.016），训练误差却在 $\sigma=6.4$ 处最低（0.002）。只看训练误差一定会选错。
3. 频率个数调到 4，任何 $\sigma$ 都不够好。

### 4. 频谱偏好：换输入为什么能加快训练

神经网络训练时先学低频、后学高频，这个现象叫频谱偏好。输入先变成高频分量之后，原来的高频规律在新空间里变得平缓，梯度下降就能很快学到。

[▶ 动图：三种数值输入的训练过程](../../demos/tab-embed-train.html)

三个相同大小的网络在浏览器里现场训练：

1. “窄台阶”第 20 步时，误差分别是标量 0.150、PLE 0.114、PLR 0.033。标量输入在 300 步后仍然画不直台阶的顶部。
2. “快速起伏”差距更大，第 40 步为 0.340、0.043、0.005。
3. “近似直线”时三者相同。**嵌入不会凭空带来好处，它解决的是不平滑的问题**。

### 5. 两者怎么选

| | PLE | PLR |
| --- | --- | --- |
| 对缩放平移 | 不敏感 | 敏感，要先做分位数或稳健缩放 |
| 极端值 | 末箱承接 | 容易产生无意义的高频 |
| 关键超参 | 箱数、边界 | $\sigma$、频率个数 |
| 需要看训练数据 | 要拟合边界 | 不需要 |

## 手算例子

边界 $[0,5,10,20]$：

| $x$ | 编码 |
| --- | --- |
| 3 | $[0.6,0,0]$ |
| 7 | $[1,0.4,0]$ |
| 15 | $[1,1,0.5]$ |

若学到的权重是 $w=[0,0,6]$，函数在 10 以前恒为 0，之后每增加 1 上升 0.6，恰好表达“超过 10 次才有意义”。

### 零值过多时会怎样

某列 90% 是 0，其余在 1 到 100 之间。取 10 个分位箱，前 9 个边界都是 0，去重后只剩一两个箱，1 和 100 的区别只能靠一条直线表达。把零单独拿出来，只在非零值上分箱，10 个箱就全都有用。下面的代码可以看到差异。

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

def ple(x, b):                                          # x: B   b: T+1 个边界
    e = (x[:, None] - b[:-1]) / (b[1:] - b[:-1])
    lo = torch.full_like(b[1:], 0.); hi = torch.full_like(b[1:], 1.)
    lo[0], hi[-1] = -float("inf"), float("inf")         # 首尾允许外推
    return e.clamp(lo, hi)

print(ple(torch.tensor([3., 7., 15.]), torch.tensor([0., 5., 10., 20.])))

class PLR(nn.Module):
    def __init__(self, k=32, d=32, sigma=1.0):
        super().__init__(); self.c = nn.Parameter(torch.randn(k)*sigma); self.l = nn.Linear(2*k, d)
    def forward(self, x):
        v = 2*torch.pi*self.c*x[:, None]; return F.relu(self.l(torch.cat([v.sin(), v.cos()], -1)))

# 台阶函数 + 细节起伏：比较三种输入方式
def fit(make, x, y, steps=600):
    torch.manual_seed(0); emb, d = make()
    net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 1))
    ps = list(net.parameters()) + (list(emb.parameters()) if isinstance(emb, nn.Module) else [])
    opt = torch.optim.Adam(ps, 3e-3)
    for _ in range(steps):
        loss = F.mse_loss(net(emb(x))[:, 0], y); opt.zero_grad(); loss.backward(); opt.step()
    return round(loss.item(), 4)

torch.manual_seed(1); x = torch.randn(4000); y = (x > 0.5).float() + 0.3*torch.sin(12*x)
q = torch.quantile(x, torch.linspace(0, 1, 33))
print("标量", fit(lambda: (lambda v: v[:, None], 1), x, y))
print("PLE ", fit(lambda: (lambda v: ple(v, q), 32), x, y))
print("PLR ", fit(lambda: (PLR(), 32), x, y))

# 零膨胀列：普通分位箱与非零条件分位箱
z = torch.where(torch.rand(4000) < 0.9, 0., torch.rand(4000)*99 + 1)
plain = torch.quantile(z, torch.linspace(0, 1, 11)).unique()
cond = torch.quantile(z[z > 0], torch.linspace(0, 1, 11))
print("普通分箱剩余箱数", len(plain) - 1, " 非零条件分箱", len(cond) - 1)
```

## 实验结论

论文用集成后的平均排名比较（越低越好）：

| 模型 | 平均排名 |
| --- | --- |
| **MLP + PLR** | **3.0** |
| ResNet + PLR | 3.2 |
| CatBoost | 3.6 |
| Transformer + PLR | 3.9 |
| XGBoost | 4.6 |
| 普通 MLP | 8.5 |

- 加入数值嵌入后，简单的 MLP 不输 Transformer。表格任务里，“怎样输入数字”往往比“用什么主干”更重要。
- 按时间切分的工业基准 [TabReD](https://arxiv.org/html/2406.19380v4) 上，MLP-PLR 的优势依然存在，它和提升树是综合表现最好的两类。很多其他技巧在那里失效了。
- 代价是第一层参数大增，因为每列都变成了 32 维甚至更多。

## 注意

如果某列 98% 都是 0，按分位点切箱会让多数箱挤在 0 上。源文档因此提出“先判断是否为零，再只对非零值切箱”，这是待验证的设想。PLR 对极端值敏感，要先缩放。

## 在谱系中的位置

被 [TabM](tabm.md) 和 [RealMLP](realmlp.md) 采用，也出现在 [NuFormer](../30-user-behavior/nuformer.md) 1.0 的表格分支里。

## 自测

1. 用图中的分箱，x=15 的 PLE 编码是什么？
2. PLE 的箱边界用全部数据（含测试集）的分位点来定，会有什么问题？
3. 某列的取值跨 1 到 100 万，直接用 PLR 会怎样？

<details>
<summary>参考答案</summary>

1. 1, 1, 0.5。前两箱已走完，第三箱 10–20 走了一半。
2. 测试集的分布信息进入了模型。分位点方法泄漏较轻，目标感知方法若用到测试标签则是严重泄漏。边界必须只用训练集拟合，并和模型一起保存。
3. $2\pi cx$ 会极大，相差 1 的两个值编码毫无关系，等于随机噪声。要先做分位数变换或取对数再缩放。

</details>

## 参考资料

- 论文：[arXiv:2203.05556](https://arxiv.org/pdf/2203.05556)
- 官方代码包，可直接安装使用：[yandex-research/rtdl-num-embeddings](https://github.com/yandex-research/rtdl-num-embeddings)
- TabReD 时间切分基准：[arXiv:2406.19380](https://arxiv.org/html/2406.19380v4)

---

上一篇：[TiRex](../10-time-series/tirex.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[RealMLP](realmlp.md)
