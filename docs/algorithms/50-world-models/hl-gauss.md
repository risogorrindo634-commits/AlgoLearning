# HL-Gauss：把回归改成分类

> **一句话**：不直接预测一个数，而是预测它落在各个区间的概率，标签用小高斯抹开。

- 家族：世界模型与分布目标
- 时间：ICML 2024
- 原文：[arXiv:2403.03950](https://arxiv.org/abs/2403.03950)

## 要解决什么问题

均方误差对大误差极其敏感，网络越大训练越不稳定。分类损失的梯度更平稳。

## 图解

```mermaid
flowchart LR
    Y["标量目标 y"] --> G["以 y 为中心的窄高斯"]
    G --> B["在每个区间上积分<br/>得到软标签"]
    X["输入"] --> N["网络"]
    N --> S["Softmax 得到<br/>各区间概率"]
    B --> CE["交叉熵"]
    S --> CE
    S --> E["推理：概率 × 区间中心<br/>求和还原成数值"]
```

## 回归改写成分类

### 1. 三种构造目标分布的方法

把取值范围 $[v_{min},v_{max}]$ 分成 $m$ 个箱，标量目标 $y$ 可以这样变成分布：

| 方法 | 做法 | 特点 |
| --- | --- | --- |
| Two-Hot | 概率分给最近的两个箱 | 期望准确，不利用相邻箱的关系 |
| **HL-Gauss** | 以 $y$ 为中心的高斯，每箱取积分 | 相邻箱都有概率，天然平滑 |
| C51 | 建模完整回报分布 | 需要分布式贝尔曼更新 |

### 2. 公式

```math
p_i=\frac{\Phi\big(\frac{r_i-y}{\sigma}\big)-\Phi\big(\frac{l_i-y}{\sigma}\big)}{\Phi\big(\frac{v_{max}-y}{\sigma}\big)-\Phi\big(\frac{v_{min}-y}{\sigma}\big)}
```

$l_i,r_i$ 是第 $i$ 箱的左右边界， $\Phi$ 是标准正态的累积分布函数。分母处理范围截断。训练用交叉熵，预测取各箱中心的加权平均。

### 3. $\sigma$ 怎样选

论文建议固定比值 $\sigma/\text{箱宽}=0.75$，概率大约覆盖 6 个箱。这样改变箱数时，不必重新调 $\sigma$。比值太小会退化成 one-hot，太大则目标过于模糊。

[▶ 动图：把 2.3 写成一组概率](../../demos/wm-hlgauss.html)

1. 播放默认设置，对照下方手算表：5 个箱的概率为 0.008、0.135、0.463、0.341、0.053，还原值 2.296。
2. 把 $\sigma$/箱宽改成 0.1，概率几乎集中在一个箱，还原值变成 2.023，被箱中心吸了过去。
3. 改成 5，概率铺满全部范围，还原值也是 2.023，但原因相反：两侧被截断后偏向中间。
4. 把 $y$ 拖到 0，还原值变成 0.369。取值范围必须留出余量，否则边界附近有系统偏差。

### 4. 为什么有效

论文把可能原因逐一拆开验证：

- **梯度有界**：交叉熵对 logit 的梯度是 $\hat p-p$，每个分量不超过 1；均方误差的梯度与误差成正比，一个离群目标就能带偏网络。
- **表示更好**：训练后冻结网络做线性探针，分类损失的表示更有用。
- **更能适应目标变化**：目标不断移动时，性能下降更慢。

收益主要来自交叉熵本身，而不是“建模了回报的随机性”。

**两种梯度的推导**。均方误差 $\frac12(\hat y-y)^2$ 对输出的梯度是 $\hat y-y$，没有上限。交叉熵 $-\sum_ip_i\log\hat p_i$ 经过 softmax 后，对第 $i$ 个 logit 的梯度是

```math
\frac{\partial L}{\partial z_i}=\hat p_i-p_i\in[-1,1]
```

目标从 5 变成 5000 时，均方误差的梯度扩大约 1000 倍，交叉熵的梯度最多从一个箱移到另一个箱。

[▶ 动图：同一批带离群值的数据，三种损失](../../demos/wm-robust.html)

1. 默认 5% 离群、幅度 20。单个样本的梯度最大值：均方误差 88，HL-Gauss 0.85。
2. 后 300 步的平均误差依次是 0.306、0.010、0.007。截断已经解决了绝大部分问题，HL-Gauss 只再好一点。
3. 离群比例调到 0，三者都能学好。换损失之前，先确认问题确实来自离群或移动的目标。

## 手算例子

箱中心为 0、1、2、3、4，箱宽 1， $\sigma=0.75$， $y=2.3$：

| 箱 | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| Two-Hot | 0 | 0 | 0.70 | 0.30 | 0 |
| HL-Gauss | 0.008 | 0.135 | 0.463 | 0.341 | 0.053 |

HL-Gauss 的期望约 2.30，与目标几乎一致。

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

class HLGauss:
    def __init__(self, lo, hi, m, ratio=.75):
        self.e = torch.linspace(lo, hi, m+1); self.c = (self.e[1:] + self.e[:-1])/2; self.s = ratio*(hi-lo)/m
    def encode(self, y):
        cdf = torch.special.ndtr((self.e - y.clamp(self.e[0], self.e[-1])[..., None])/self.s)
        return cdf.diff(dim=-1)/(cdf[..., -1:] - cdf[..., :1])
    def decode(self, logits): return logits.softmax(-1) @ self.c
    def loss(self, logits, y): return -(self.encode(y)*logits.log_softmax(-1)).sum(-1).mean()

h = HLGauss(-.5, 4.5, 5); p = h.encode(torch.tensor(2.3)); print([round(v, 3) for v in p.tolist()], " 期望", round((p @ h.c).item(), 3))

def run(kind):
    out = []
    for seed in range(3):
        torch.manual_seed(seed); hl = HLGauss(-3., 3., 41)
        f = nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 41 if kind == "hl" else 1)); opt = torch.optim.Adam(f.parameters(), 1e-3)
        g = lambda x: (3*x[:, 0]).sin() + x[:, 1]*x[:, 2]
        for _ in range(1000):
            x = torch.rand(128, 4)*2 - 1; y = g(x); bad = torch.rand(128) < .05; y = torch.where(bad, 40*torch.randn(128), y)   # 5% 离群目标
            o = f(x); l = hl.loss(o, y) if kind == "hl" else F.mse_loss(o[:, 0], y.clamp(-3, 3) if kind == "clip" else y)
            opt.zero_grad(); l.backward(); opt.step()
        x = torch.rand(5000, 4)*2 - 1
        with torch.no_grad(): o = f(x); q = hl.decode(o) if kind == "hl" else o[:, 0]
        out.append((q - g(x)).pow(2).mean().item())
    return round(sum(out)/3, 4)
print("均方误差", run("mse"), "  目标截断 + 均方误差", run("clip"), "  HL-Gauss", run("hl"))
```

三种损失的误差约为 0.169、0.009、0.011。中间一列是必要的对照：HL-Gauss 的有限范围本身就相当于截断了离群值。在这个小任务上，**截断加均方误差与 HL-Gauss 相当，甚至略好**，好处几乎全部来自截断。论文中的优势出现在目标不断移动的强化学习里，不能直接推广到普通回归。

## 实验结论

- Atari 在线学习：HL-Gauss 优于均方误差，也优于 C51；Two-Hot 反而不如均方误差。
- 与稀疏专家网络合用，归一化得分的四分位均值再提高约 30%。
- 语言智能体（Wordle）提高约 40%，机器人操作提高约 67%，国际象棋也有明显提升。
- 模型变大时，均方误差训练的价值网络常常变差，分类损失可以保持提升。

## 使用提醒

1. 必须先确定取值范围。长尾金额可先做 $\log(1+y)$，再在对数空间分箱。
2. 对数空间的期望还原后偏低（琴生不等式），需要均值的任务要校准。
3. 普通监督回归中提升通常小于强化学习，应与 Huber 损失对照。
4. 对[深度生存分析](../60-optimization-transfer/deephit.md)的启发：时间本来就分箱，可以给事件时间的 one-hot 标签加上高斯平滑；但删失样本仍须按生存似然处理。

## 注意

区间范围必须预先设定，超出范围的值无法表示。高斯宽度太小会退化成硬标签，太大会抹掉差异。

## 在谱系中的位置

相近的两点编码见 [DreamerV3](dreamerv3.md) 和 [TD-MPC2](td-mpc2.md)；另一种输出分布的方式是 [Chronos 系列](../10-time-series/chronos.md) 的分位数头。

## 自测

1. 和普通 one-hot 分箱相比，高斯软标签多告诉了模型什么？
2. 为什么论文里 Two-Hot 反而不如均方误差，HL-Gauss 却更好？
3. 预测用户下月消费，取值从 0 到 10 万，能不能直接均匀分 100 个箱？

<details>
<summary>参考答案</summary>

1. 告诉模型区间之间的远近关系。预测到相邻区间的惩罚比预测到很远的区间更小，也减轻了边界附近的量化误差。
2. Two-Hot 只涉及最近的两个箱，没有告诉模型更远的箱之间的次序。HL-Gauss 把概率分给一串相邻的箱，相近目标的标签大部分重叠，泛化更平滑。这是论文的解释，细节仍在研究中。
3. 不合适。每箱宽 1000 元，绝大多数用户会落进第一个箱。应先做对数变换再分箱，并单独处理零值，还原到原空间后检查均值是否偏低。

</details>

## 参考资料

- 论文：[arXiv:2403.03950](https://arxiv.org/abs/2403.03950)
- 直方图损失的早期分析：[arXiv:1806.04613](https://arxiv.org/abs/1806.04613)
- C51：[arXiv:1707.06887](https://arxiv.org/abs/1707.06887)

---

上一篇：[LeJEPA 与 SIGReg](../40-self-supervised/lejepa.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[DreamerV3](dreamerv3.md)
