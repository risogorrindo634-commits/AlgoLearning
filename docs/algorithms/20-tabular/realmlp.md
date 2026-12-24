# RealMLP：把细节做对的 MLP

> **一句话**：结构仍是普通 MLP，靠一整套预处理、初始化和训练细节追近提升树。

- 家族：表格学习
- 时间：NeurIPS 2024
- 原文：[arXiv:2407.04491](https://arxiv.org/abs/2407.04491)

## 要解决什么问题

很多“新架构胜过 MLP”的结论，其实是拿没调好的 MLP 做对比。把默认配置认真做好，MLP 能走多远？

## 图解

```mermaid
flowchart TB
    X["原始特征"] --> R["稳健缩放 + 平滑截断"]
    R --> E["数值嵌入<br/>周期编码变体"]
    E --> S["可学习缩放层<br/>每列一个系数<br/>相当于软特征选择"]
    S --> M["3 层 MLP<br/>参数化激活函数"]
    M --> Y["预测"]
    T["训练配方<br/>多周期学习率、分组学习率<br/>标签平滑、最佳轮次"] -.-> M
```

## 三组改动，逐项说明

### 1. 输入处理

1. **稳健缩放**：减中位数，除以四分位距。少数极端值不会影响尺度。
2. **平滑截断**： $f(x)=\dfrac{x}{\sqrt{1+(x/3)^2}}$。小值几乎不变，再大也不超过 $\pm3$，而且处处可导。
3. **类别特征**：取值不超过 8 种用 one-hot，更多则用嵌入。

[▶ 动图：稳健缩放与平滑截断](../../demos/tab-smoothclip.html)

1. 默认有 3 个约 400 的极端值。普通标准化把 60 个正常值挤进宽度 0.18 的窄缝，网络几乎看不出它们的差别。
2. 稳健缩放把正常值展开到 3.44，但最大值达到 100。
3. 平滑截断后，正常值仍有 2.99 的宽度，最大值不超过 3。
4. 把极端值个数调成 0，三种方法差别不大。这项预处理的价值就在于脏数据。

截断为什么用这个公式： $x$ 很小时 $f(x)\approx x$， $x\to\infty$ 时 $f(x)\to3$，导数 $f'(x)=(1+x^2/9)^{-3/2}$ 始终为正。因此两个极端值仍有大小之分，不会像硬截断那样变得完全相同。

### 2. 网络

| 组件 | 做法 | 为什么 |
| --- | --- | --- |
| 数值嵌入 PBLD | 只用余弦加可学习相位，接线性层，再拼上原值，每列输出 4 维 | 比 PLR 省参数，保留原值让线性关系易学 |
| 缩放层 | 每列乘一个可学习系数，学习率放大 6 倍 | 相当于软特征选择，无用列会被压小 |
| 主干 | 3 层、每层 256 | 表格任务不需要很深 |
| NTK 参数化 | $z=\frac{1}{\sqrt d}Wx+b$ | 学习率不必随宽度重调 |
| 参数化激活 | $(1-\alpha)x+\alpha\,\sigma(x)$ | 让网络自己决定要多少非线性 |

**缩放层与学习率倍数**。设第 $i$ 列乘以系数 $s_i$，第一层权重为 $W$，有效权重是 $s_iW_{\cdot i}$。只改一个 $s_i$ 就能整列放大或关闭，而没有缩放层时，要让 $W$ 的一整列一起变小。Adam 每步对每个参数的改动量大致等于学习率，所以给 $s$ 更大的学习率，就是允许“整列开关”比“单个权重”变得更快。

[▶ 动图：可学习缩放层](../../demos/tab-scaling.html)

1. 12 列只有前两列有用。倍数为 6 时，有用列与无用列的系数之比最终为 2.7；倍数为 1 时只有 1.6。
2. 测试准确率的提升不大：不用缩放层 84.8%，倍数 1 和 6 都在 86% 左右。这与论文里“去掉它误差增加 1% 左右”的量级相符，不要期待单项改动带来飞跃。

### 3. 训练

- **coslog4 学习率**：4 个周期的余弦，每个周期越来越长。学习率反复降到 0，相当于在一次训练里得到多个候选模型，再取验证集最好的一轮。
- **Adam 的 $\beta_2$ 取 0.95** 而不是 0.999。二阶矩估计更新更快，适应学习率的剧烈变化。
- 分类用 0.1 的标签平滑，回归把目标标准化。
- dropout 和权重衰减在训练后半段逐渐降到 0。

**为什么 $\beta_2$ 这么重要**。Adam 的步长是 $m/\sqrt v$， $v$ 是梯度平方的滑动平均，大约记住最近 $1/(1-\beta_2)$ 步。0.999 记住约 1000 步，0.95 只记住约 20 步。学习率每次重启，梯度大小都会突变，记得太久就会用过时的尺度做归一化。

[▶ 动图：Adam 的 β₂ 与多周期学习率](../../demos/tab-adam.html)

1. 最上面是 coslog4 学习率，4 个周期一个比一个长。
2. 第 150 步梯度缩小到 1/10。到第 400 步， $\beta_2=0.999$ 的归一化步长仍只有 0.15，0.95 已经恢复到 0.95。
3. 把 $\beta_2$ 换成 0.99，恢复到 0.31，介于两者之间。

## 手算例子

某列中位数 10、四分位距 5，数值 1000：

- 普通标准化受它影响，其他值会被挤在 0 附近。
- 稳健缩放： $(1000-10)/5=198$，平滑截断： $198/\sqrt{1+66^2}\approx3.00$。
- 正常值 12： $0.4\to0.4/\sqrt{1.018}\approx0.396$，几乎不变。

## 从零实现

```python
import math, torch, torch.nn as nn, torch.nn.functional as F

def robust_smooth_clip(x, ref):
    q1, med, q3 = torch.quantile(ref, torch.tensor([.25, .5, .75]), dim=0)
    z = (x - med) / (q3 - q1).clamp_min(1e-6)
    return z / (1 + (z / 3)**2).sqrt()

def coslog4(t): return 0.5 * (1 - math.cos(2*math.pi*math.log2(1 + 15*t)))   # 4 个周期

class PBLD(nn.Module):
    def __init__(self, n, k=16, out=4, sigma=0.1):
        super().__init__()
        self.f, self.b = nn.Parameter(torch.randn(n, k)*sigma), nn.Parameter(torch.rand(n, k)*2*math.pi - math.pi)
        self.W, self.c = nn.Parameter(torch.randn(n, k, out-1)/k**.5), nn.Parameter(torch.zeros(n, out-1))
    def forward(self, x):                                       # B, n -> B, n*out
        v = torch.cos(2*math.pi*self.f*x[..., None] + self.b)
        return torch.cat([torch.einsum("bnk,nko->bno", v, self.W) + self.c, x[..., None]], -1).flatten(1)

class NTKLinear(nn.Module):
    def __init__(self, a, b): super().__init__(); self.W, self.b = nn.Parameter(torch.randn(b, a)), nn.Parameter(torch.zeros(b))
    def forward(self, x): return x @ self.W.T / x.shape[1]**.5 + self.b

class PAct(nn.Module):
    def __init__(self, d): super().__init__(); self.a = nn.Parameter(torch.ones(d))
    def forward(self, x): return (1 - self.a)*x + self.a*F.selu(x)

class RealMLP(nn.Module):
    def __init__(self, n, out, h=128):
        super().__init__()
        self.emb, self.scale = PBLD(n), nn.Parameter(torch.ones(n*4)); L, d = [], n*4
        for _ in range(3): L += [NTKLinear(d, h), PAct(h), nn.Dropout(0.15)]; d = h
        self.net = nn.Sequential(*L, NTKLinear(h, out))
    def forward(self, x): return self.net(self.emb(x) * self.scale)

torch.manual_seed(0)
X = torch.randn(3000, 12); X[:, 5:] *= 50; X[::97, 3] = 1e4      # 量纲不一，还有异常值
y = ((X[:, 0] > 0.3) ^ (X[:, 1] > 0)).long()                      # 只有两列有用
Z = robust_smooth_clip(X, X[:2000]); m = RealMLP(12, 2)
print("最大绝对值", round(Z.abs().max().item(), 3))
g = [dict(params=[m.scale], k=6.)]; g.append(dict(params=[p for p in m.parameters() if p is not m.scale], k=1.))
opt = torch.optim.AdamW(g, lr=1e-2, betas=(0.9, 0.95), weight_decay=0.02); E = 600
for s in range(E):
    for pg in opt.param_groups: pg["lr"] = 2e-2 * pg["k"] * coslog4(s / E)
    i = torch.randint(0, 2000, (256,)); loss = F.cross_entropy(m(Z[i]), y[i], label_smoothing=0.1)
    opt.zero_grad(); loss.backward(); opt.step()
m.eval(); print("测试准确率", round((m(Z[2000:]).argmax(1) == y[2000:]).float().mean().item(), 3))
s = m.scale.detach().abs().view(12, 4).mean(1)
print("缩放系数  有用列", round(s[:2].mean().item(), 2), " 无用列", round(s[2:].mean().item(), 2))
```

## 实验结论

逐项去掉后，误差增加多少（论文表 B.1）：

| 去掉的部分 | 分类 | 回归 |
| --- | --- | --- |
| $\beta_2$ 改回 0.999 | +2.0% | **+22.8%** |
| PBLD 换成 PLR | +4.2% | **+19.0%** |
| 标签平滑 | +1.8% | – |
| 缩放层 | +1.4% | +1.0% |
| 参数化激活 | +0.5% | +4.8% |
| 数据相关初始化 | +0.9% | +1.2% |

回归任务里，一个优化器超参的影响超过大多数结构改动，这是全篇最值得记住的一行。

与提升树相比，RealMLP 在作者自选的元测试集上略优；在 Grinsztajn 基准上，分类不如 CatBoost，回归相当。TabReD 的作者则发现，改进训练配方在时间切分数据上大多帮助不大，所以迁移到业务数据时要重新验证。

## 注意

收益是许多小改动的累加，没有单一的关键组件。照搬时应整套使用。

## 在谱系中的位置

数值编码来自 [PLE 与 PLR](numerical-embeddings.md)；同为 MLP 底座的 [TabM](tabm.md) 走的是集成路线。

## 自测

1. 为什么默认超参要在一批数据集上调、在另一批上测？
2. 为什么 NTK 参数化要除以 $\sqrt d$，而不是把初始权重缩小 $\sqrt d$ 倍？
3. 标签平滑 0.1 用在需要准确概率的任务上，要注意什么？

<details>
<summary>参考答案</summary>

1. 防止默认值恰好迎合用来调参的那批数据。只有在没见过的数据集上仍然好，才算真正的好默认值。
2. 前向结果相同，但梯度不同。写在前向里时，权重本身是 1 的量级，Adam 每步改动固定大小，相对改动量不随宽度变化，因此学习率不必重调。
3. 它会把预测拉离 0 和 1，正类率很低时偏差尤其明显。若下游要用概率值，应当关闭它或事后校准。

</details>

## 参考资料

- 论文：[arXiv:2407.04491](https://arxiv.org/pdf/2407.04491)
- 官方实现，带 sklearn 接口：[dholzmueller/pytabkit](https://github.com/dholzmueller/pytabkit)

---

上一篇：[PLE 与 PLR](numerical-embeddings.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TabM](tabm.md)
