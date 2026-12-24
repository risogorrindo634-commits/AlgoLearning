# LeWorldModel：JEPA 式世界模型

> **一句话**：两个损失就能从像素端到端学会世界模型：预测下一潜状态，加上 SIGReg 防坍塌。

- 家族：世界模型与分布目标
- 时间：2026-03
- 原文：[arXiv:2603.19312](https://arxiv.org/html/2603.19312v2)

## 要解决什么问题

已有端到端 JEPA 世界模型要平衡六七项损失，或者依赖预训练好的视觉编码器。

## 图解

```mermaid
flowchart TB
    O1["第 t 帧"] --> E1["编码器 ViT-Tiny"]
    E1 --> Z1["z(t)"]
    A["动作 a(t)"] -->|"AdaLN 注入"| P["因果预测器"]
    Z1 --> P
    P --> ZH["预测的 z(t+1)"]
    O2["第 t+1 帧"] --> E2["同一编码器"]
    E2 --> Z2["真实的 z(t+1)"]
    ZH --> L1["预测损失 MSE"]
    Z2 --> L1
    Z1 & Z2 --> L2["SIGReg<br/>保持高斯分布"]
```

## 两个网络、两项损失

### 1. 两个网络

- **编码器**：ViT-Tiny，约 500 万参数。取类别标记，再过一层带批归一化的投影。投影必不可少：ViT 最后的层归一化会限制向量长度，使分布无法调整成高斯。
- **预测器**：6 层 Transformer，约 1000 万参数，因果掩码。动作通过 AdaLN 注入，并以零初始化，训练初期动作不产生影响，之后逐渐加强。

### 2. 只有两项损失

```math
L=\underbrace{\|\hat z_{t+1}-z_{t+1}\|^2}_{\text{预测}}+\lambda\,\underbrace{\mathrm{SIGReg}(Z)}_{\text{防坍缩}},\qquad\lambda=0.1
```

此前同类方法 PLDM 需要六七项损失和对应系数，网格搜索代价很高。这里只剩一个 $\lambda$，可以二分查找。没有 EMA 教师，也没有停止梯度，编码器和预测器端到端一起训练。SIGReg 的原理见 [LeJEPA](../40-self-supervised/lejepa.md)。

**为什么没有约束就会坍缩**。令编码器输出常数 $c$、预测器也输出 $c$，预测项恰好为 0，已经是全局最小。加上 SIGReg 后，常数编码的统计量达到最大，这个解的总损失很高，只能去寻找既有变化又可预测的编码。

$\lambda$ 只有一个，太小时表示逐渐缩小，太大时编码器只顾凑高斯，忽略预测。

**$\lambda$ 有一个门槛**。把编码器整体乘以 $c$，记 $u=c^2$。预测误差与 $u$ 成正比，写作 $uP$。表示为 $N(0,u)$ 时，SIGReg 在 $u=1$ 附近近似为 $\kappa(1-u)^2$， $\kappa$ 是由批大小和积分权重决定的常数。总损失对 $u$ 求导并令其为 0：

```math
P-2\lambda\kappa(1-u)=0\quad\Rightarrow\quad u^\star=1-\frac{P}{2\lambda\kappa}
```

- $\lambda$ 越小，表示缩得越多。 $\lambda<\frac{P}{2\kappa}$ 时这个近似下的最优解是 $u=0$，也就是坍缩。
- $P$ 是单位尺度下无法预测的部分。**环境越随机，需要的 $\lambda$ 越大**，从别人的论文里照搬数值不可靠。
- 监控表示的标准差就能判断：明显低于 1，说明 $\lambda$ 偏小。

### 3. 规划

给定目标画面 $o_g$，在隐空间里用交叉熵方法（CEM）找动作序列，使终点最接近目标：

```math
\min_{a_{1:H}}\|\hat z_H-z_g\|^2
```

执行前几步后重新规划。不需要奖励函数，给一张目标图片即可。

**代价怎样写会影响执行**。如果只要求最后一步到达，且目标很近，那么“先绕一圈再到达”和“直接过去”代价相同，第一个动作就不确定。而滚动规划每次恰好只执行开头几步。解决办法有三种：多执行几步再重新规划、对沿途每一步都计代价，或者缩短规划步数。

[▶ 动图：只看观测和动作，学会走到目标](../../demos/wm-lewm.html)

1. 播放默认设置。右侧方格没有折叠，隐空间的距离反映真实距离，30 组测试成功率 97%。
2. 选 $\lambda=0$，方格缩成一点，成功率 7%。
3. 代价改成“只看最后一步”，编码不变，成功率降到 37%，小车在目标附近打转。
4. 保持“只看最后一步”，再把规划步数减到 1，成功率变成 100%。终点就是下一步时，两种代价没有区别。

[▶ 动图：把抽样分布一步步搬到目标上](../../demos/wm-cem.html)

1. 播放默认设置，6 轮后均值到达 1.20，标准差接近 0。重复 300 次，仍有 11% 没有收敛到位。
2. 目标改到 4、精英数改为 2，均值停在 1.96，标准差已经是 0，**过早收敛**，再多迭代也没有用。
3. 恢复默认，把标准差下限调到 0.3，没有收敛到位的比例从 11% 降到 0。下限让搜索保持活动能力。

### 4. 用“惊讶”检查模型懂了什么

训练好之后，每一步都能计算预测与实际的差距 $\lVert\hat z_{t+1}-z_{t+1}\rVert^2$。平时它有一个稳定的水平，违反规律时会突然变大。它不需要标签，可以用来做异常检测，也能反过来检查表示里记了什么。

[▶ 动图：小球突然瞬移，模型会惊讶吗](../../demos/wm-surprise.html)

1. 默认第 12 步瞬移 0.6：惊讶程度 0.59，平时平均 0.03，高出 47 个标准差。
2. 换成“只改变颜色”，只高出 2.4 个标准差。颜色不影响运动，隐状态几乎没有记它。
3. 把平时的预测误差从 0.02 调到 0.2，同样的瞬移只高出 2.1 个标准差。**能不能发现异常，取决于平时预测得有多准。**

用在用户行为上时要小心：没有报警，可能是没有异常，也可能是这类变化根本不在表示里。

## 手算例子：CEM 的一轮

一维世界 $z'=z+a$， $z_0=0$，目标 $z_g=1.2$，规划一步：

1. 从 $N(0,1)$ 抽 5 个动作：−0.8、0.1、0.9、1.5、−0.3。
2. 与目标的距离平方：4.0、1.21、0.09、0.09、2.25。
3. 取最好的 2 个：0.9 和 1.5。均值 1.2，标准差 0.3。
4. 下一轮从 $N(1.2,0.3^2)$ 抽样，继续收窄。

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

a = torch.tensor([-.8, .1, .9, 1.5, -.3]); c = (a - 1.2)**2; e = a[c.topk(2, largest=False).indices]; print([round(v, 2) for v in c.tolist()], round(e.mean().item(), 2), round(e.std(correction=0).item(), 2))

def sigreg(z, M=128):
    A = F.normalize(torch.randn(z.shape[1], M), dim=0); t = torch.linspace(-5, 5, 17); g = torch.exp(-t**2/2); x = (z @ A)[..., None]*t
    return len(z)*torch.trapezoid(((x.cos().mean(0) - g)**2 + x.sin().mean(0)**2)*g, t, dim=-1).mean()

grid = torch.stack(torch.meshgrid(torch.linspace(-1, 1, 12), torch.linspace(-1, 1, 12), indexing="ij"), -1).view(-1, 2)
render = lambda p: torch.exp(-((p[:, None] - grid)**2).sum(-1)/.08)      # 位置 → 12×12 的“图像”
move = lambda p, a: (p + .25*a).clamp(-1, 1)

def train(lam):
    torch.manual_seed(0); enc = nn.Sequential(nn.Linear(144, 128), nn.GELU(), nn.Linear(128, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Linear(128, 8))
    pred = nn.Sequential(nn.Linear(10, 128), nn.GELU(), nn.Linear(128, 8)); opt = torch.optim.Adam([*enc.parameters(), *pred.parameters()], 1e-3)
    for _ in range(1500):
        p = torch.rand(256, 2)*2 - 1; a = torch.rand(256, 2)*2 - 1; z = enc(torch.cat([render(p), render(move(p, a))])); z0, z1 = z.chunk(2)
        l = (z0 + pred(torch.cat([z0, a], 1)) - z1).pow(2).mean() + lam*sigreg(z)/50; opt.zero_grad(); l.backward(); opt.step()
    return enc.eval(), pred

@torch.no_grad()
def cem(enc, pred, p, g, every, H=6, N=200, K=20, it=4):                      # 每个环境同时规划
    B = len(p); zg, mu, sd = enc(render(g)), torch.zeros(B, H, 2), torch.ones(B, H, 2)*.7
    for _ in range(it):
        A = (mu[:, None] + sd[:, None]*torch.randn(B, N, H, 2)).clamp(-1, 1); z = enc(render(p))[:, None].expand(-1, N, -1)
        J = 0.
        for t in range(H): z = z + pred(torch.cat([z, A[:, :, t]], -1)); d = (z - zg[:, None]).pow(2).sum(-1); J = J + d if every else d
        i = J.topk(K, 1, largest=False).indices; E = A.gather(1, i[..., None, None].expand(-1, -1, H, 2)); mu, sd = E.mean(1), E.std(1) + .02
    return mu[:, 0]
for lam in (.1, 0.):
    enc, pred = train(lam)
    for every in (True, False):                                         # 每一步都计代价，或只看最后一步
        torch.manual_seed(4); p, g = torch.rand(100, 2)*1.6-.8, torch.rand(100, 2)*1.6-.8; d0 = (p-g).norm(dim=1).mean()
        for _ in range(10): p = move(p, cem(enc, pred, p, g, every))
        with torch.no_grad(): sd = enc(render(torch.rand(1000, 2)*2-1)).std(0).mean()
        d = (p-g).norm(dim=1); print(f"λ={lam}  {'逐步代价' if every else '终点代价'}  表示标准差 {sd:.3f}  距离 {d0:.2f} → {d.mean():.3f}  成功率 {(d < .15).float().mean():.2f}")
```

运行结果（起始平均距离 0.83，距离小于 0.15 算成功，不同机器的末位数字会略有差别）：

| 设置 | 表示标准差 | 成功率 |
| --- | --- | --- |
| $\lambda=0.1$，逐步代价 | 0.914 | 0.88 |
| $\lambda=0.1$，终点代价 | 0.914 | 0.36 |
| $\lambda=0$，逐步代价 | 0.004 | 0.01 |

模型从未见过“位置”这个变量，只看图像和动作，也没有任何奖励。去掉 SIGReg 后表示坍缩，规划完全失效。

同一个模型，只换规划的代价，成功率就从不到 0.4 变为接近 0.9。**规划失败不等于模型没学好**，要分开排查。

## 关键参数实验

画面是 12×12 的光点图，动作让光点平移，隐空间规划把它移到目标位置。成功的标准是最终距离小于 0.08，比上一节更严。另外检查两件事：能否从隐状态线性读出位置，以及有效秩。

```python
import torch, torch.nn as nn, torch.nn.functional as F
def sigreg(z, M=64): A = F.normalize(torch.randn(z.shape[1], M), dim=0); t = torch.linspace(-5, 5, 17); g = torch.exp(-t**2/2); x = (z @ A)[..., None]*t; return len(z)*torch.trapezoid(((x.cos().mean(0) - g)**2 + x.sin().mean(0)**2)*g, t, dim=-1).mean()
grid = torch.stack(torch.meshgrid(torch.linspace(-1, 1, 12), torch.linspace(-1, 1, 12), indexing="ij"), -1).view(-1, 2); render = lambda p: torch.exp(-((p[..., None, :] - grid)**2).sum(-1)/.08); move = lambda p, a: (p + .25*a).clamp(-1, 1)
def train(seed, lam=.1, d=8, roll=1, ema=False, steps=500):
    torch.manual_seed(seed); enc = nn.Sequential(nn.Linear(144, 128), nn.GELU(), nn.Linear(128, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Linear(128, d)); pred = nn.Sequential(nn.Linear(d + 2, 128), nn.GELU(), nn.Linear(128, d)); opt = torch.optim.Adam([*enc.parameters(), *pred.parameters()], 1e-3)
    for _ in range(steps):
        p = [torch.rand(256, 2)*2 - 1]; A = torch.rand(roll, 256, 2)*2 - 1; [p.append(move(p[-1], a)) for a in A]; Z = enc(render(torch.cat(p))).chunk(roll + 1); z, l = Z[0], 0.
        for t in range(roll): z = z + pred(torch.cat([z, A[t]], 1)); l = l + (z - (Z[t + 1].detach() if ema else Z[t + 1])).pow(2).mean()/roll
        l = l + lam*sigreg(torch.cat(Z[:2]))/50; opt.zero_grad(); l.backward(); opt.step()
    return enc.eval(), pred
@torch.no_grad()
def success(enc, pred, H=6, N=150, K=15, it=3, every=True, n=100):
    torch.manual_seed(4); p, g = torch.rand(n, 2)*1.6 - .8, torch.rand(n, 2)*1.6 - .8; zg = enc(render(g))[:, None]
    for _ in range(10):
        mu, sd = torch.zeros(n, H, 2), torch.ones(n, H, 2)*.7; z0 = enc(render(p))[:, None]
        for _ in range(it):
            A = (mu[:, None] + sd[:, None]*torch.randn(n, N, H, 2)).clamp(-1, 1); z, J = z0.expand(-1, N, -1), 0.
            for t in range(H): z = z + pred(torch.cat([z, A[:, :, t]], -1)); c = (z - zg).pow(2).sum(-1); J = J + c if every else c
            i = J.topk(K, 1, largest=False).indices; E = A.gather(1, i[..., None, None].expand(-1, -1, H, 2)); mu, sd = E.mean(1), E.std(1) + .02
        p = move(p, mu[:, 0])
    return ((p - g).norm(dim=1) < .08).float().mean().item()
@torch.no_grad()
def inspect(enc, pred): p = torch.rand(2000, 2)*2 - 1; z = enc(render(p)); X = torch.cat([z + .02*torch.randn_like(z), torch.ones(2000, 1)], 1); w = torch.linalg.lstsq(X[:1000], p[:1000]).solution; r2 = 1 - (X[1000:] @ w - p[1000:]).pow(2).mean().item()*3; s = torch.linalg.svdvals(z - z.mean(0)); s = s/s.sum().clamp_min(1e-9); return r2, torch.exp(-(s*(s + 1e-12).log()).sum()).item()
print("设置  成功率  位置 R²  有效秩")
for name, o in {"默认：λ=0.1，8 维": {}, "λ=0": dict(lam=0.), "λ=10": dict(lam=10.), "2 维": dict(d=2)}.items(): m = train(0, **o); print(name, round(success(*m), 2), [round(v, 2) for v in inspect(*m)])
m = train(0); [print(name, round(success(*m, **o), 2)) for name, o in {"规划 1 步": dict(H=1), "规划 12 步": dict(H=12), "只看终点": dict(every=False), "只抽 20 条": dict(N=20, K=4)}.items()]
```

代码中的 SIGReg 除以了 50，所以 $\lambda$ 的数值不能与论文直接比较。3 个随机种子平均：

| 训练设置 | 成功率 | 位置 R² | 有效秩 |
| --- | --- | --- | --- |
| **默认： $\lambda=0.1$，8 维** | 0.80 | 0.97 | 6.97 |
| $\lambda=0$ | 0.02 | 0.16 | 6.86 |
| $\lambda=0.01$ | 0.94 | 1.00 | 3.63 |
| $\lambda=1$ | 0.54 | 0.85 | 7.97 |
| $\lambda=10$ | 0.22 | 0.32 | 7.98 |
| 2 维 | **0.97** | 0.99 | 2.00 |
| 4 维 | 0.85 | 0.81 | 4.00 |
| 32 维 | 0.82 | 1.00 | 8.35 |
| 128 维 | 0.88 | 1.00 | 10.85 |
| 训练时滚动 3 步 | 0.91 | 0.99 | 5.54 |
| 目标停梯度， $\lambda=0$ | 0.54 | 0.92 | 5.77 |
| 目标停梯度， $\lambda=0.1$ | 0.35 | 0.66 | 7.93 |

模型不变，只改规划：

| 规划设置 | 成功率 |
| --- | --- |
| 6 步，沿途都计代价，抽 150 条 | 0.80 |
| 1 步 | 0.83 |
| 3 步 | 0.87 |
| 12 步 | 0.63 |
| 6 步，只看终点 | 0.13 |
| 只抽 20 条 | 0.37 |
| 只抽 20 条，迭代 10 轮 | 0.44 |

怎么读：

- **真实自由度只有 2，却要求 8 维都是标准高斯，多出来的维度只能装杂乱的内容**。有效秩越接近 8，成功率越低： $\lambda=10$ 时有效秩 7.98，成功率只有 0.22。把输出改成 2 维，成功率 0.97。这正是论文在 Two-Room 上遇到的问题。
- **$\lambda$ 要在两种失败之间选**：等于 0 会坍缩，过大则忽略预测。这里最好的是 0.01。
- 训练时多滚动几步，成功率从 0.80 升到 0.91。规划时就要滚动多步，训练目标与用法一致更好。
- 停梯度在这里更差。目标不再配合预测器，表示更难变得可预测。
- 抽样太少时，多迭代补不回来，0.37 只升到 0.44。

## 实验结论

- 单张 GPU 几小时即可训练，规划速度约为 DINO-WM 的 48 倍，因为每帧只用 1 个 Token。
- PushT 推方块任务成功率比 PLDM 高 18 个百分点。
- 在非常简单的 Two-Room 环境上反而较弱。作者推测，环境本身维度太低，很难匹配高维各向同性高斯。
- 物理常识测试：物体瞬间移动时，模型的“惊讶”显著上升；颜色改变则不明显。

### 隐状态里有什么

用线性探针从隐状态读出 Push-T 的物理量，误差越低越好：

| 物理量 | LeWM | PLDM | DINO-WM |
| --- | --- | --- | --- |
| 小车位置 | **0.052** | 0.090 | 1.888 |
| 方块位置 | 0.029 | 0.122 | **0.006** |
| 方块角度 | 0.187 | 0.446 | **0.050** |

- 三项都好于同类的 PLDM。用大规模预训练特征的 DINO-WM 对方块看得更准，代价是每帧的 Token 数约为 200 倍。
- OGBench 的方块任务上，DINO-WM 的成功率也略高。
- 切片数与积分点数影响很小；编码器换成 ResNet-18 结果接近。
- 作者承认的局限：规划步数短，需要动作标签，数据必须覆盖足够多的情形。附录里的消融数字没有读到，这里不引用。

## 对用户建模的启发与边界

1. Two-Room 的结果提醒：**数据内在维度很低时，SIGReg 可能适得其反**。先用较小的表示维度。
2. 若要预测“发券或推送后用户会怎样”，可以把干预当作动作。但观测数据中的动作并非随机分配，模型学到的是相关而非因果，用于决策前需要随机实验或因果校正。

## 注意

约 1500 万参数，单卡几小时可训练。实验都是机器人控制类任务，用于用户行为时要把“动作”换成时间间隔或外部事件，效果有待验证。

## 在谱系中的位置

由 [LeJEPA 与 SIGReg](../40-self-supervised/lejepa.md) 和世界模型两条线汇合而成，对照 [DreamerV3](dreamerv3.md)、[TD-MPC2](td-mpc2.md)。

## 自测

1. 去掉 SIGReg 后，预测损失最容易以什么方式降到零？
2. SIGReg 要求编码服从各向同性高斯，而环境只有 2 个自由度，编码有 192 维，会发生什么？
3. 怎样判断规划失败是模型的问题还是规划器的问题？

<details>
<summary>参考答案</summary>

1. 编码器把所有画面都映射成同一个向量，预测永远正确，但表示不含任何信息。
2. 2 维流形无法填满 192 维高斯，编码器会用弯曲或噪声去凑，预测因此变难。这与论文中 Two-Room 表现较弱的推测一致，应先减小编码维度。
3. 用真实环境代替模型来滚动同一个规划器。如果仍然失败，问题在代价、步数或抽样；如果成功，问题在模型的多步预测。

</details>

## 参考资料

- 论文：[arXiv:2603.19312](https://arxiv.org/abs/2603.19312)
- 对比方法 DINO-WM：[arXiv:2411.04983](https://arxiv.org/abs/2411.04983)
- 对比方法 PLDM：[arXiv:2502.14819](https://arxiv.org/abs/2502.14819)
- 代码：[lucas-maes/le-wm](https://github.com/lucas-maes/le-wm)

---

上一篇：[TD-MPC2](td-mpc2.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[RevIN 与 SAN](../60-optimization-transfer/revin-san.md)
