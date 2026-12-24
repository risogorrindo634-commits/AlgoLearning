# 线性注意力与 Gated DeltaNet

> **一句话**：不保存全部历史，只维护一张固定大小的“记忆表”，每来一个 Token 就改写其中对应的一条。

- 家族：基础构件
- 时间：2020 – 2024
- 原文：[Gated DeltaNet arXiv:2412.06464](https://arxiv.org/abs/2412.06464) · [DeltaNet 并行化 arXiv:2406.06484](https://arxiv.org/abs/2406.06484)

## 要解决什么问题

[Transformer](transformer.md) 每生成一步，都要把当前查询与全部历史比较，历史越长越慢，显存也越占越多。循环网络每步代价固定，但难以并行训练，长期记忆也差。这一篇要回答：**能否既像 Transformer 那样并行训练，又像循环网络那样常数代价推理？** 以及，付出的代价是什么。

## 第一步：去掉 Softmax，交换计算顺序

把因果注意力的 Softmax 去掉：

```math
o_t=\sum_{i\le t}v_i\,(k_i^\top q_t)=\Big(\underbrace{\sum_{i\le t}v_ik_i^\top}_{S_t}\Big)q_t
```

只是用了乘法结合律，含义却变了：

| | 左边 | 右边 |
| --- | --- | --- |
| 要保存 | 所有 $k_i,v_i$，随长度增长 | 一个 $d\times d$ 的 $S_t$，大小固定 |
| 每步代价 | $O(td)$ | $O(d^2)$ |
| 训练时 | 矩阵乘法，可并行 | 也可以逐步更新 |

Softmax 里的指数把每个 $(q,k)$ 绑在一起，不能拆开，所以必须先去掉它。原始论文用特征映射 $\phi(k)$ 保证分数为正，后来的方法多数直接使用归一化后的 $k$。

[▶ 动图：交换计算顺序](../../demos/linear-attention-order.html)

绿色方块是中间结果。先算 $QK^\top$ 时它随序列长度变大，先算 $K^\top V$ 时始终是 $d\times d$。把 $n$ 拖到比 $d$ 还小，线性注意力反而更贵，这就是短序列不需要它的原因。

### $S_t$ 是一张联想记忆表

写入一条： $S=vk^\top$。用同一个键读取： $Sk=v(k^\top k)=v$（ $k$ 为单位向量）。用正交的键读取：结果为 0。所以矩阵可以同时存多条互不干扰的键值对，条件是**键相互正交**。 $d$ 维空间最多只有 $d$ 个正交方向，这就是容量上限。

## 第二步：只累加会出什么问题

设键 $k$ 先写入 5，后来更新为 7。累加的结果是 $S k=5+7=12$，既不是旧值也不是新值。用户兴趣、账户状态这类**会变化的量**，累加必然出错。

最直接的补救是整体衰减： $S_t=\alpha_tS_{t-1}+v_tk_t^\top$（Mamba2、GLA 等）。问题是所有条目一起忘：为了忘掉旧的“体育”，也忘掉了没有变化的“音乐”。

## 第三步：Delta 规则，只写入差值

先读出旧值，再写入“新值减旧值”：

```math
S_t=S_{t-1}+\beta_t\,\big(v_t-S_{t-1}k_t\big)\,k_t^\top
```

验证： $\beta=1$ 时， $S_tk_t=S_{t-1}k_t+(v_t-S_{t-1}k_t)=v_t$，读出的恰好是新值。对与 $k_t$ 正交的键， $S_tk'=S_{t-1}k'$，完全不受影响。

### 三种等价的理解

1. **字典改写**：查旧值，写差量。
2. **在线学习**： $S$ 是一个小线性模型，损失 $\frac12\lVert Sk_t-v_t\rVert^2$ 对 $S$ 的梯度是 $(Sk_t-v_t)k_t^\top$，上式就是学习率为 $\beta_t$ 的一步随机梯度下降，也就是 1960 年 Widrow–Hoff 的 LMS 规则。模型在推理时不断训练自己内部的一个小模型。
3. **投影**：整理得 $S_t=S_{t-1}(I-\beta_tk_tk_t^\top)+\beta_tv_tk_t^\top$。 $\beta=1$ 时， $I-kk^\top$ 把 $S$ 中 $k$ 方向的旧内容投影掉，再写入新内容。

## 第四步：加上门控

Delta 规则每次只改一个方向，遇到话题切换，要很多步才能清空旧内容。Gated DeltaNet 把两者相乘：

```math
S_t=\alpha_t\,S_{t-1}\,(I-\beta_tk_tk_t^\top)+\beta_tv_tk_t^\top,\qquad o_t=S_tq_t
```

$\alpha_t,\beta_t\in(0,1)$ 都由当前输入算出。用在线学习的语言说， $\alpha_t$ 是自适应的权重衰减， $\beta_t$ 是自适应的学习率。

| 方法 | 更新 | 能整体忘 | 能定点改 |
| --- | --- | --- | --- |
| 线性注意力 | $S+vk^\top$ | 否 | 否 |
| Mamba2、GLA | $\alpha S+vk^\top$ | **是** | 否 |
| DeltaNet | $S(I-\beta kk^\top)+\beta vk^\top$ | 否 | **是** |
| Gated DeltaNet | $\alpha S(I-\beta kk^\top)+\beta vk^\top$ | **是** | **是** |

## 图解

```mermaid
flowchart TB
    S0["旧状态 S(t-1)<br/>一张键值记忆表"] --> G["门控遗忘<br/>整体衰减 α"]
    X["新 Token"] --> KV["键 k 与新值 v"]
    G --> RD["用 k 读出旧值"]
    KV --> RD
    RD --> D["差值 = 新值 - 旧值"]
    KV --> D
    D --> W["只改写 k 对应的条目<br/>写入强度 β"]
    G --> W
    W --> S1["新状态 S(t)"]
    S1 --> O["用查询 q 读出结果"]
```

## 看三种规则怎样记住用户兴趣

[▶ 动图：线性注意力与 Delta 规则](../../demos/deltanet-memory.html)

操作建议：

1. 默认键正交。看到“体育”第二次写入时，橙柱变成 12，蓝柱准确落在虚线上。
2. 把 $\alpha$ 调到 0.5，绿柱对旧值忘得更快，但没有更新过的“音乐”也一起消失。
3. 把键的相似度调到 0.4。写入一个主题会带动其他主题，**Delta 规则也不再完美**。这就是键不正交时的干扰。

## 手算例子

$k_A=[1,0]$， $k_B=[0,1]$，值为标量，状态写成 $[S_A,S_B]$， $\beta=1$。

| 时刻 | 事件 | 线性注意力 | 衰减 $\alpha=0.8$ | DeltaNet |
| --- | --- | --- | --- | --- |
| 1 | A 写入 5 | [5, 0] | [5, 0] | [5, 0] |
| 2 | B 写入 3 | [5, 3] | [4, 3] | [5, 3] |
| 3 | A 改为 7 | **[12, 3]** | [10.2, 2.4] | **[7, 3]** |

## 容量与干扰：测一测

状态维度 $d=32$。先给 $m$ 个随机键各写一个值，再随机改写若干次，最后全部读回。误差为 1.0 表示和完全没记住一样。

```python
import torch
torch.manual_seed(0); d = 32
def write(K, V, rule, alpha=1.):
    S = torch.zeros(K.shape[0], 1, d)                                      # 批量：每组一个状态
    for t in range(K.shape[1]):
        k, v = K[:, t], V[:, t]; S = alpha * S; err = v[:, None] - (S @ k[..., None])[..., 0] if rule == "delta" else v[:, None]
        S = S + err[..., None] * k[:, None]
    return S
def test(m, updates):
    """m 个随机键，先各写一次，再随机改写 updates 次，最后全部读回。"""
    B = 200; key = torch.nn.functional.normalize(torch.randn(B, m, d), dim=-1); idx = torch.cat([torch.arange(m).expand(B, m), torch.randint(0, m, (B, updates))], 1)
    val = torch.randn(B, m + updates); truth = torch.zeros(B, m).scatter_(1, idx[:, :m], val[:, :m])
    for t in range(m, m + updates): truth.scatter_(1, idx[:, t:t+1], val[:, t:t+1])
    K = key.gather(1, idx[..., None].expand(-1, -1, d)); r = lambda *a: round(((torch.einsum("bod,bmd->bm", write(K, val, *a), key) - truth)**2).mean().item(), 2)
    return f"{r('add'):6.2f}  {r('add', .95):6.2f}  {r('delta'):6.2f}"
print("键数 改写次数  累加   衰减0.95  Delta   （1.0 等于完全没记住）")
for m, u in ((8, 0), (8, 32), (8, 128), (24, 32), (64, 32)): print(f"{m:4d} {u:6d}   {test(m, u)}")
```

| 键数 | 改写次数 | 累加 | 衰减 0.95 | Delta |
| --- | --- | --- | --- | --- |
| 8 | 0 | 0.22 | 0.19 | **0.12** |
| 8 | 32 | 5.26 | 1.05 | **0.20** |
| 8 | 128 | 19.58 | 1.06 | **0.22** |
| 24 | 32 | 3.09 | 0.81 | **0.55** |
| 64 | 32 | 3.41 | **0.97** | 1.11 |

三点结论：

- 反复改写时，累加的误差不断增长，Delta 基本稳定。
- 即使不改写，累加也有误差，来源是随机键之间并不正交。
- **键数超过维度后，Delta 也失效**，甚至略差于衰减。没有任何更新规则能突破 $d\times d$ 状态的容量。

[▶ 动图：固定大小的记忆能装多少东西](../../demos/deltanet-capacity.html)

在浏览器里重复上面的实验，自己改变三个量：

1. 把改写次数从 32 调到 0，累加的误差大幅下降，说明它怕的是反复改写。
2. 把维度从 16 调到 32，虚线右移，Delta 规则能准确记住的键随之变多。
3. 衰减 $\alpha=1$ 时与累加完全重合； $\alpha$ 越小忘得越快，早写入的键也跟着丢失。

## 怎样并行训练：论文的关键贡献

Delta 规则 2021 年就有人用在注意力上，但每一步都要读上一步的状态，看起来只能逐步循环，在显卡上慢得无法用于大模型。2024 年的论文解决了它。

### 推导

记第 $t$ 步的写入向量为 $u_t=\beta_t(v_t-S_{t-1}k_t)$，则 $S_t=S_0+\sum_{i\le t}u_ik_i^\top$。代回 $u_t$ 的定义：

```math
u_t=\beta_t\Big(v_t-S_0k_t-\sum_{i<t}u_i\,(k_i^\top k_t)\Big)
```

每个 $u_t$ 只依赖前面的 $u_i$，系数是键之间的内积。写成矩阵， $A$ 为严格下三角， $A_{ti}=\beta_t\,k_t^\top k_i$：

```math
(I+A)\,U=\mathrm{diag}(\beta)\,(V-KS_0^\top)
```

这是一个**三角线性方程组**，有现成的高效解法。逐步循环变成了三次矩阵运算：算 $KK^\top$，解方程，算输出 $O=\mathrm{tril}(QK^\top)U+QS_0^\top$。最后这个式子形式上就是没有 Softmax 的普通注意力，只是把 $V$ 换成了 $U$。

$KK^\top$ 的大小是长度的平方，所以把序列切块：块内用上面的公式，块之间只传递一个 $d\times d$ 的状态。

```python
import torch

def sequential(K, V, beta):
    """逐步更新：S ← S + β (v − S k) kᵀ。返回每一步的状态。"""
    S, out = torch.zeros(V.shape[1], K.shape[1], dtype=K.dtype), []
    for k, v, b in zip(K, V, beta): S = S + b * torch.outer(v - S @ k, k); out.append(S)
    return torch.stack(out)

def parallel(K, V, beta, Q, S0=None):
    """一块内一次算完。S_t = S0 + Σ_{i≤t} u_i k_iᵀ，其中 u 由一个三角方程组解出。"""
    n = len(K); A = torch.tril(K @ K.T, -1) * beta[:, None]                 # A[t, i] = β_t k_tᵀk_i，i < t
    rhs = beta[:, None] * (V - (K @ S0.T if S0 is not None else 0))        # β_t (v_t − S0 k_t)
    U = torch.linalg.solve_triangular(torch.eye(n, dtype=K.dtype) + A, rhs, upper=False, unitriangular=True)
    O = torch.tril(Q @ K.T) @ U + (Q @ S0.T if S0 is not None else 0)      # o_t = S_t q_t，形式上就是没有 Softmax 的注意力
    return O, U.T @ K + (S0 if S0 is not None else 0)

torch.manual_seed(0); n, d = 256, 32; f = torch.float64
K = torch.nn.functional.normalize(torch.randn(n, d, dtype=f), dim=1); V, Q, beta = torch.randn(n, d, dtype=f), torch.randn(n, d, dtype=f), torch.rand(n, dtype=f)
S = sequential(K, V, beta); ref = torch.einsum("tij,tj->ti", S, Q)
O, end = parallel(K, V, beta, Q); print("整段并行 与逐步循环的最大差异", f"{(O - ref).abs().max():.1e}")
S0, outs = None, []                                                       # 分块：每块 64 个，块间只传一个 d×d 状态
for i in range(0, n, 64): o, S0 = parallel(K[i:i+64], V[i:i+64], beta[i:i+64], Q[i:i+64], S0); outs.append(o)
print("分块并行 与逐步循环的最大差异", f"{(torch.cat(outs) - ref).abs().max():.1e}")
```

两种并行算法与逐步循环的差异都在 $10^{-14}$ 量级，是双精度浮点误差。论文中的推导使用数值线性代数的 WY 表示（合并一串 Householder 变换），与这里等价。

## 实验结论

论文在 13 亿参数、1000 亿 Token 的语言模型上比较：

| 指标 | Mamba2 | DeltaNet | Gated DeltaNet | 混合 H1 |
| --- | --- | --- | --- | --- |
| 常识推理均分 | 54.89 | 52.14 | 55.32 | 56.40 |
| 8K 单针检索 | 30.4 | **98.8** | 91.8 | – |

- 单针检索要在长文中找回一条信息。没有 Delta 规则的 Mamba2 只有 30.4，说明整体衰减难以精确保存单条信息。
- 加入门控后，这项从 98.8 降到 91.8，常识推理却提高 3 分以上。遗忘会损失一点精确记忆，换来的是更好的整体表现。

### 为什么常与全注意力混合

状态容量有限，精确回忆终究不如保存全部历史。每隔几层放一层全注意力（或滑动窗口注意力），可以用较少的代价补回这项能力。[NuFormer](../30-user-behavior/nuformer.md) 2.0 用 3 层 Gated DeltaNet 配 1 层全注意力。

## 用在用户行为上意味着什么

- 状态天然适合表示“截至目前的习惯”。同一个主题反复出现时，需要的正是改写而不是累加。
- 来一条新行为，只需更新一次状态，不必重算整段历史，适合在线服务。
- **序列只有几十步时没有速度优势**。此时采用它的唯一理由是归纳偏置，需要与普通注意力对照证明。
- 计数类信号（累计登录次数）恰好需要累加。Delta 规则会把重复写入当成“没有新信息”，应把计数作为显式特征提供。

## 注意

1. $k$ 必须归一化。 $\beta\lVert k\rVert^2>2$ 时，迭代会发散，与学习率过大是同一回事。
2. 训练用分块并行，推理用逐步更新，**两套代码必须用单元测试核对一致**。
3. 状态要用足够的精度保存。半精度下长序列会积累误差。

## 在谱系中的位置

它从 [Transformer](transformer.md) 去掉 Softmax 而来，在用户行为中由 [NuFormer](../30-user-behavior/nuformer.md) 2.0 采用。同属“循环状态”思路的还有 xLSTM，见 [TiRex](../10-time-series/tirex.md)。

## 自测

1. 去掉“减旧值”这一步，同一个键连续写入 10 次会发生什么？
2. 为什么 Softmax 注意力不能写成固定大小的状态？
3. 三角方程组里的 $A$ 为什么是**严格**下三角？

<details>
<summary>参考答案</summary>

1. 同一条信息会被累加 10 次，读出的值约为原来的 10 倍，还会按键的相似度干扰其他条目。
2. $\exp(q^\top k)$ 不能拆成有限维的 $\phi(q)^\top\psi(k)$，所以无法把所有 $k_i$ 预先合并成一个与 $q$ 无关的有限矩阵。
3. 第 $t$ 步写入前读取的是 $S_{t-1}$，只包含 $i<t$ 的写入，不包含自己。

</details>

## 参考资料

- Gated DeltaNet：[arXiv:2412.06464](https://arxiv.org/abs/2412.06464)
- DeltaNet 并行化：[arXiv:2406.06484](https://arxiv.org/abs/2406.06484)
- 线性注意力，《Transformers are RNNs》：[arXiv:2006.16236](https://arxiv.org/abs/2006.16236)
- Delta 规则进入注意力，《Linear Transformers Are Secretly Fast Weight Programmers》：[arXiv:2102.11174](https://arxiv.org/abs/2102.11174)
- 作者的系列讲解：[DeltaNet Explained](https://sustcsonglin.github.io/blog/2024/deltanet-1/)，并行推导见[第二篇](https://sustcsonglin.github.io/blog/2024/deltanet-2)
- 代码：[NVlabs/GatedDeltaNet](https://github.com/NVlabs/GatedDeltaNet)、[fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention)

---

上一篇：[Transformer 与自注意力](transformer.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[BatchEnsemble](batchensemble.md)
