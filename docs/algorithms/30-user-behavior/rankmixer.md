# RankMixer：不用注意力的特征混合

> **一句话**：用一次无参数的“换座位”代替注意力，再给每个 Token 配自己的 FFN。

- 家族：用户行为
- 时间：2025-07
- 原文：[arXiv:2507.15551](https://arxiv.org/html/2507.15551)

## 要解决什么问题

排序模型的特征差异极大，例如用户年龄和视频标签。在它们之间算点积相似度意义不大，而且显卡利用率低。

## 图解

```mermaid
flowchart TB
    F["数百个特征"] --> G["按语义分组<br/>拼接后切成 T 个 Token"]
    G --> S["每个 Token 切成 H 份"]
    S --> M["第 h 份全部拼在一起<br/>得到新的 Token"]
    M --> N1["残差 + 归一化"]
    N1 --> P1["Token 1 专属 FFN"]
    N1 --> P2["Token 2 专属 FFN"]
    N1 --> PT["Token T 专属 FFN"]
    P1 & P2 & PT --> O["池化 → 多任务输出"]
```

## 重排加专属网络

### 1. 从特征到 Token

几百个特征按语义分组（用户画像、视频内容、行为序列汇总、交叉统计……），组内嵌入拼接成长向量，再切成 $T$ 段，各自投影到宽度 $D$。1 亿参数版本用 $T=16,D=768$，10 亿版本用 $T=32,D=1536$，都只有 2 层。

为什么不一个特征一个 Token：几百个 Token 会让每个 Token 分到的计算太少；反过来全部揉成一个 Token，又退化成普通 MLP。

### 2. 多头 Token 混合

每个 Token 切成 $H$ 份。把所有 Token 的第 $h$ 份拼起来，成为新的第 $h$ 个 Token：

```math
s^h=\mathrm{Concat}\big(x_1^h,x_2^h,\dots,x_T^h\big)
```

取 $H=T$ 时，输出仍是 $T$ 个宽为 $D$ 的 Token，可以直接做残差。整个操作只是一次 `transpose`，没有参数，也没有浮点乘法。

[▶ 动图：多头 Token 混合](../../demos/ub-tokenmix.html)

1. 播放到第 2 步，小块按转置移动。编号“2.3”是原 Token 2 的第 3 段，它移到了新 Token 3 的第 2 段。
2. 取消“启用混合”，每个 Token 只含自己的内容。
3. $T=4,D=768$ 时，自注意力每层约需 1890 万次浮点运算，重排是 0。代价是混合方式固定，不能随样本变化。

### 3. 为什么不用自注意力

- 注意力用内积衡量相似度，前提是各 Token 在同一语义空间。用户年龄与视频标签的内积没有自然含义。
- $T\times T$ 的分数矩阵带来额外的显存读写，显卡算力用不满。
- 论文实测注意力在这里既慢，效果也不更好。

### 4. 专属 FFN 与稀疏专家

每个 Token 有自己的两层 FFN。这与 MMoE 不同：MMoE 的各专家看到同样的输入，这里每个 FFN 的输入和参数都不同。

扩到 10 亿参数后，把 FFN 换成稀疏混合专家。两个技巧防止专家训练不足：用 ReLU 门控让不同 Token 激活不同数量的专家；训练时用两个路由器，推理时只用稀疏的那个。

[▶ 动图：混合与专属网络的作用](../../demos/ub-rankmixer-fit.html)

用随机隐藏单元代替训练好的 FFN，直接求最优输出层：

1. “跨组乘积”：256 个隐藏单元时，混合加专属的误差是 0.57，不混合是 1.31，后者比什么都不学还差。两个因子不在同一个 Token 里，不可能算出乘积。
2. “组内乘积”：不混合反而更好（0.11 对 0.51），因为混合把同组信息拆散了。真实模型保留残差连接，两条路都在，这里为了看清楚去掉了残差。
3. “各组规则不同”：专属 FFN 的误差是 0.28，共享是 0.65。

## 手算例子

$T=H=2$， $D=4$：

- 原 Token： $x_1=[a_1,a_2\,|\,a_3,a_4]$， $x_2=[b_1,b_2\,|\,b_3,b_4]$。
- 混合后： $s_1=[a_1,a_2,b_1,b_2]$， $s_2=[a_3,a_4,b_3,b_4]$。

每个新 Token 都同时含有两个原 Token 的内容，接下来的 FFN 就能计算 $a$ 与 $b$ 的交互。再混合一次，信息传遍全部维度。

## 从零实现

```python
import torch, torch.nn as nn, torch.nn.functional as F

def mix(x):                                             # B,T,D，要求 T 整除 D，H = T
    B, T, D = x.shape
    return x.view(B, T, T, D//T).transpose(1, 2).reshape(B, T, D)
print(mix(torch.tensor([[[1, 2, 3, 4], [11, 12, 13, 14]]]))[0].tolist())

class PerTokenFFN(nn.Module):
    def __init__(self, T, D, r=2):
        super().__init__(); w = lambda a, b: nn.Parameter(torch.randn(T, a, b)/a**.5)
        self.a, self.b, self.ba, self.bb = w(D, r*D), w(r*D, D), nn.Parameter(torch.zeros(T, r*D)), nn.Parameter(torch.zeros(T, D))
    def forward(self, x):                               # 每个 Token 用自己的矩阵，一次 einsum 并行算完
        return torch.einsum("btd,tde->bte", F.gelu(torch.einsum("btd,tde->bte", x, self.a) + self.ba), self.b) + self.bb

class RankMixer(nn.Module):
    def __init__(self, n, T=4, D=32, layers=2, use_mix=True):
        super().__init__(); self.T, self.g, self.um = T, n//T, use_mix
        self.inp = nn.Parameter(torch.randn(T, n//T, D)/(n//T)**.5)
        self.f = nn.ModuleList(PerTokenFFN(T, D) for _ in range(layers)); self.n = nn.ModuleList(nn.LayerNorm(D) for _ in range(2*layers))
        self.out = nn.Linear(D, 1)
    def forward(self, x):
        z = torch.einsum("btg,tgd->btd", x.view(len(x), self.T, self.g), self.inp)
        for i, f in enumerate(self.f):
            if self.um: z = self.n[2*i](z + mix(z))
            z = self.n[2*i+1](z + f(z))
        return self.out(z.mean(1))[:, 0]

def run(use_mix):
    torch.manual_seed(0); m = RankMixer(16, use_mix=use_mix); opt = torch.optim.Adam(m.parameters(), 3e-3)
    for _ in range(400):
        x = torch.randn(512, 16); y = x[:, 0]*x[:, 13]     # 两个因子分别在第 1 组和第 4 组
        l = F.mse_loss(m(x), y); opt.zero_grad(); l.backward(); opt.step()
    return round(l.item(), 3)
print("有混合", run(True), " 无混合", run(False), "（目标方差约 1）")
```

没有混合步骤时，两个因子始终在各自的通道里，最后只是相加，永远学不到乘积。

## 实验结论

离线（相对 DLRM-MLP 的“看完”任务 AUC 提升）：

| 模型 | 提升 |
| --- | --- |
| DHEN | +0.18% |
| Wukong | +0.29% |
| HiFormer | +0.48% |
| RankMixer 1 亿 | +0.64% |
| RankMixer 10 亿 | **+0.95%** |

- 显卡算力利用率从 4.5% 提高到 45%。参数增大很多而延迟基本不变，靠的是这一点。
- 抖音线上活跃天数约 +0.29%，使用时长 +1.08%。
- 扩展深度、宽度、Token 数的效果几乎相同，总参数量才是关键；其中加宽最利于提高算力利用率。

## 迁移到用户面板

面板的几十个语义组天然就是 Token。专属 FFN 避免“活跃次数”和“间隔天数”两类列互相干扰，是最值得先试的部分。参数随组数线性增长，数据不够时，可以用一个共享 FFN 加每组一个低秩增量来折中。

## 注意

论文报告显卡算力利用率从 4.5% 提升到 45%。Token 划分依赖对特征语义的理解。

## 在谱系中的位置

[OneTrans](onetrans.md) 把序列建模也并进来；[FAT](fat.md) 则保留注意力并做字段感知。

## 自测

1. 混合步骤没有参数，那么特征之间的“交互”是在哪一步真正学到的？
2. $H=T$ 才能直接做残差。若 $H\ne T$ 会怎样？
3. 把两个无关的特征组合并进同一个 Token，会有什么后果？

<details>
<summary>参考答案</summary>

1. 在专属 FFN 里。重排把不同 Token 的片段放进同一个向量，FFN 的非线性变换才让它们真正相互作用。
2. 输出会变成 $H$ 个宽为 $TD/H$ 的 Token，与输入形状不同，不能相加。要么加投影，要么放弃残差。
3. 它们共用一个 FFN，互相争夺容量，回到了所有特征混在一起的老问题。分组应当按语义，并让各组的信息量大致均衡。

</details>

## 参考资料

- 论文：[arXiv:2507.15551](https://arxiv.org/html/2507.15551)
- Token 混合思想的源头 MLP-Mixer：[arXiv:2105.01601](https://arxiv.org/abs/2105.01601)
- 特征交叉的扩展规律 Wukong：[arXiv:2403.02545](https://arxiv.org/abs/2403.02545)

---

上一篇：[TAPES](tapes.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[OneTrans](onetrans.md)
