# Transformer 与自注意力

> **一句话**：让序列里的每个位置都去“查询”其他位置，按相关程度把信息加权取回来。

- 家族：基础构件
- 时间：NeurIPS 2017
- 原文：[arXiv:1706.03762](https://arxiv.org/abs/1706.03762)

## 要解决什么问题

2017 年之前，序列建模主要靠循环网络：把历史压缩进一个固定长度的状态，一步一步往后传。它有两个结构性缺陷：

1. **信息瓶颈**。第 1 步的内容要影响第 1000 步，必须在状态里存活 999 次更新，梯度也要连乘 999 次，很容易消失或爆炸。
2. **无法并行**。第 $t$ 步必须等第 $t-1$ 步算完，显卡的并行能力用不上。

自注意力让任意两个位置**一步直达**，并且所有位置同时计算。代价是要显式存下所有历史，计算量随长度平方增长。

## 从一个问题出发推导注意力

### 1. 软字典查询

普通字典：给出键，取回对应的值。如果键不完全匹配怎么办？可以按相似程度加权取回所有值：

```math
\mathrm{out}(q)=\sum_i\alpha_iv_i,\qquad \alpha_i=\frac{\exp(q^\top k_i)}{\sum_j\exp(q^\top k_j)}
```

这就是注意力的全部核心。它与统计学中的核回归（Nadaraya–Watson 估计）形式相同：用查询点附近的样本加权平均来预测，区别是这里的“附近”由网络自己学。

### 2. 为什么要 Q、K、V 三套投影

同一个 Token 承担三种角色，需要的信息不同：

- **Q**：我在找什么。“付费”可能在找“之前有没有加购”。
- **K**：别人凭什么找到我。
- **V**：找到我之后，我交出什么内容。

若 $Q=K$，分数矩阵必定对称，“A 关注 B”与“B 关注 A”只能一样强，不符合大多数关系。

### 3. 为什么除以 $\sqrt{d_k}$

设 $q,k$ 的各维独立、均值 0、方差 1，则 $\mathrm{Var}(q^\top k)=\sum_i\mathrm{Var}(q_ik_i)=d_k$。维度越高，分数的波动越大，Softmax 越接近只选一个。Softmax 的雅可比矩阵是 $\mathrm{diag}(p)-pp^\top$， $p$ 接近 one-hot 时它趋近于 0，梯度传不回来。除以 $\sqrt{d_k}$ 使方差恒为 1。

直接测量：

```python
import torch
torch.manual_seed(0)
for d in (4, 64, 1024):
    q, k = torch.randn(2000, 1, d), torch.randn(2000, 16, d); s = (q @ k.transpose(1, 2))[:, 0]
    for name, z in (("不缩放", s), ("除以 √d", s / d**.5)):
        z = z.clone().requires_grad_(True); p = z.softmax(-1); g = torch.autograd.grad(-p[:, 0].clamp_min(1e-30).log().sum(), z)[0]
        J = (p * (1 - p)).sum(-1).mean()                                   # Softmax 雅可比矩阵的迹，越小梯度越难传回
        print(f"d={d:4d} {name:6s} 分数标准差 {z.std():6.2f}  最大权重 {p.max(-1).values.mean():.2f}  雅可比迹 {J:.3f}")
```

| $d$ | 不缩放：最大权重 / 雅可比迹 | 缩放后 |
| --- | --- | --- |
| 4 | 0.43 / 0.709 | 0.24 / 0.868 |
| 64 | 0.84 / 0.223 | 0.25 / 0.866 |
| 1024 | 0.96 / **0.054** | 0.25 / 0.868 |

缩放之后，这些量不再随维度变化，初始化时每个维度大小的模型都从相似的状态出发。

[▶ 动图：缩放与维度](../../demos/transformer-scale.html)

1. 播放时维度从 4 增大到 1024。蓝柱（缩放后）始终分散，橙柱（不缩放）逐渐全部挤到一个键上。
2. 看下图的梯度总量：蓝线是水平的，橙线趋近 0。
3. 换几组随机向量，结论不变。
4. 调低温度 $T$，缩放后的权重也会变尖。温度与 $\sqrt{d}$ 作用在同一个位置，区别是 $\sqrt{d}$ 只负责抵消维度的影响， $T$ 用来主动选择想要多尖。

### 4. 矩阵形式

所有位置同时查询：

```math
\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V
```

$M$ 是掩码，未来位置取 $-\infty$，其余取 0。

## 图解

```mermaid
flowchart TB
    X["输入 Token 序列"] --> Q["Q：我在找什么"]
    X --> K["K：我能提供什么"]
    X --> V["V：我的内容"]
    Q --> S["相似度 QKᵀ / √d"]
    K --> S
    M["因果掩码（可选）<br/>挡住未来位置"] -.-> S
    S --> SM["Softmax<br/>每行权重和为 1"]
    SM --> A["加权求和"]
    V --> A
    A --> R1["残差相加"]
    R1 --> F["逐位置 FFN"]
    F --> R2["残差相加"]
    R2 --> O["输出，进入下一层"]
```

## 看它怎样处理一串用户行为

[▶ 动图：自注意力逐步计算](../../demos/transformer-attention.html)

操作建议：

1. 选“付费”作查询，逐步看到它主要取回“加购”和自己的信息。
2. 换成“投诉”，观察同样的 K 和 V，因为 Q 不同，取回的内容完全不同。
3. 取消“除以 √d”，权重立刻变得更尖锐。这里 $d$ 只有 4，维度更大时差别会更悬殊。
4. 选“登录”并取消因果掩码，它会看到还没发生的“付费”。做预测任务时，这就是信息泄漏。

## 手算例子

两个 Token， $d_k=1$， $Q=[1,2]^\top$， $K=[1,0]^\top$， $V=[10,20]^\top$，不加掩码。

- 分数 $`QK^\top=\begin{bmatrix}1&0\\2&0\end{bmatrix}`$。
- 第一行 Softmax： $[0.731,0.269]$，输出 $0.731\times10+0.269\times20=12.69$。
- 第二行 Softmax： $[0.881,0.119]$，输出 $11.19$。
- 加因果掩码后，第一个 Token 只能看自己，输出变为 10，第二个不变。

## 多头注意力

一个头每次只能给出一种关注分布。多头把宽度 $d$ 切成 $h$ 份，各自做注意力再拼接：

| 步骤 | 形状 | 含义 |
| --- | --- | --- |
| 输入 $X$ | $n\times d$ | 每行一个 Token |
| $Q,K,V$ | $h\times n\times d_k$， $d_k=d/h$ | 每个头各有一套投影 |
| $QK^\top$ | $h\times n\times n$ | 第 $i$ 行是位置 $i$ 对所有位置的打分 |
| 权重乘 $V$ | $h\times n\times d_k$ | 每个头取回的信息 |
| 拼接后投影 | $n\times d$ | 混合各头，回到原宽度 |

总计算量与单头相同，但能同时关注多种关系。研究者在语言模型里发现过分工明确的头，例如“归纳头”：找到当前词上次出现的位置，把它后面的词抄过来。下文的代码会训练出具有这种能力的模型。

**省显存的变体**：推理时要缓存每个头的 K 和 V。MQA 让所有头共用一套 K、V；GQA 折中，每几个头共用一套。

## 位置编码

### 为什么必须有

对输入做任意排列 $P$，不带位置信息和掩码的自注意力满足 $\mathrm{Attn}(PX)=P\,\mathrm{Attn}(X)$：输出只是跟着重排，数值不变。“先投诉后付费”与“先付费后投诉”对它没有区别。

### 几种方案

| 方法 | 做法 | 优点 | 缺点 |
| --- | --- | --- | --- |
| 可学习编码 | 每个位置一个向量，加在输入上 | 简单 | 超过训练长度就没有定义 |
| 正弦编码 | 用不同频率的正余弦 | 不需要训练 | 位置与内容混在一起 |
| 相对偏置 | 在分数上加一个只与距离有关的数 | 可直接用真实时间间隔 | 每层每头都要算 |
| **RoPE** | 旋转 Q 和 K | 分数天然只依赖相对位置 | 远超训练长度时仍需调整 |

### RoPE 推导

把向量每两维看成一个平面向量，位置 $m$ 处旋转角度 $m\theta$，旋转矩阵记作 $R(m\theta)$。由于旋转矩阵满足 $R(a)^\top R(b)=R(b-a)$：

```math
\big(R(m\theta)q\big)^\top\big(R(n\theta)k\big)=q^\top R\big((n-m)\theta\big)k
```

点积只剩下 $n-m$。绝对位置操作得到了相对位置的效果，也没有增加参数。不同的维度对使用不同频率 $\theta_i=10000^{-2i/d}$：高频分辨相邻位置，低频分辨远近。

[▶ 动图：旋转位置编码](../../demos/transformer-rope.html)

播放时两个向量一起转，夹角不变。把 $\theta$ 调大，右侧曲线变得很密，说明单个高频会让不同距离得到相同分数，所以必须组合多个频率。

## 一个完整的层

现代实现（常见于开源语言模型）与 2017 年原版的差别：

| 部件 | 原版 | 现在常用 | 理由 |
| --- | --- | --- | --- |
| 归一化位置 | 残差相加之后 | 进入子层之前（Pre-Norm） | 残差是一条没有阻挡的直通路，深层更稳，不依赖预热 |
| 归一化类型 | LayerNorm | RMSNorm | 去掉减均值，更便宜，效果相当 |
| FFN | ReLU，放大 4 倍 | SwiGLU，放大约 8/3 倍 | 参数量相同，门控的表达力更强 |
| 位置编码 | 正弦 | RoPE | 见上 |

**FFN 做什么**：注意力只对 V 做加权平均，对 V 而言是线性的；每个位置上的非线性加工由 FFN 完成。它通常占总参数的三分之二左右，也被解释为一种键值记忆：第一层判断“是否出现某种模式”，第二层写入对应内容。

**残差的作用**：没有残差和 FFN 时，堆叠纯注意力会使所有 Token 迅速变得相同，因为反复加权平均就是在抹平差异。

[▶ 动图：一层 Transformer 的数据流](../../demos/transformer-block.html)

1. 改动“加购”，黑框标出每一步受影响的行。只有第 ③ 步注意力会让影响扩散到别的行。
2. 取消因果掩码，前面的“浏览”也会变化。做预测时这就是未来信息泄漏。
3. 关闭注意力，影响永远停在一行，模型退化成对每个行为单独处理。
4. 关闭 FFN，信息仍能流动，但每个位置只能对取回的内容做加权求和，缺少非线性加工。

## 计算代价与加速

| 层 | 每层计算量 | 必须顺序执行的步数 | 任意两点的最长路径 |
| --- | --- | --- | --- |
| 自注意力 | $O(n^2d)$ | $O(1)$ | $O(1)$ |
| 循环网络 | $O(nd^2)$ | $O(n)$ | $O(n)$ |
| 卷积（核宽 $k$） | $O(knd^2)$ | $O(1)$ | $O(\log_kn)$（空洞卷积） |

$n<d$ 时，注意力比循环网络还便宜。26 周的短序列不必担心平方项，真正的瓶颈是“周数乘特征数”那种展平后的长序列。

**KV 缓存**。逐个生成时，过去位置的 K、V 不会改变，存下来即可。每步代价从重算整个三角形降为只算一行。

[▶ 动图：KV 缓存](../../demos/transformer-kvcache.html)

只有**因果**注意力能这样做。双向注意力里新 Token 会改变旧位置的输出，缓存失效。[OneTrans](../30-user-behavior/onetrans.md) 正是为了缓存而坚持使用因果掩码。

**FlashAttention**。它不减少计算量，结果也完全相同，只是把 $n\times n$ 的矩阵分块放进显卡的高速缓存，算完即丢，不写回显存。显存占用从 $O(n^2)$ 降到 $O(n)$。PyTorch 的 `scaled_dot_product_attention` 会自动调用。

## 从零实现：RoPE、因果注意力、SwiGLU 与 KV 缓存

任务设计：序列后半段与前半段完全相同。前半段是随机的，谁也猜不出；后半段只要会“查找并抄写”就能全对。这个任务能分辨模型是真的学会了使用上下文，还是只记住了频率。

```python
import math, torch, torch.nn as nn, torch.nn.functional as F

def rope(x, pos, base=10000.):
    """x: (..., n, d)。把相邻两维看成平面向量，按 位置×频率 旋转。"""
    d = x.shape[-1]; th = pos[:, None] * base ** (-torch.arange(0, d, 2) / d)       # n, d/2
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a*th.cos() - b*th.sin(), a*th.sin() + b*th.cos()], -1).flatten(-2)

class Attention(nn.Module):
    def __init__(self, d, h): super().__init__(); self.h = h; self.qkv, self.o = nn.Linear(d, 3*d, bias=False), nn.Linear(d, d, bias=False)
    def forward(self, x, cache=None):
        B, n, d = x.shape; start = 0 if cache is None else cache[0].shape[2]
        q, k, v = self.qkv(x).view(B, n, 3, self.h, d//self.h).permute(2, 0, 3, 1, 4)     # 各 B,h,n,dk
        pos = torch.arange(start, start + n).float(); q, k = rope(q, pos), rope(k, pos)
        if cache is not None: k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
        s = q @ k.transpose(-1, -2) / math.sqrt(d // self.h)                              # B,h,n,总长
        s = s.masked_fill(~torch.ones(start + n, start + n).tril().bool()[start:], -math.inf)
        return self.o((s.softmax(-1) @ v).transpose(1, 2).reshape(B, n, d)), (k, v)

class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__(); self.n1, self.n2, self.att = nn.RMSNorm(d), nn.RMSNorm(d), Attention(d, h); m = 8*d//3
        self.up, self.gate, self.down = nn.Linear(d, m, bias=False), nn.Linear(d, m, bias=False), nn.Linear(m, d, bias=False)
    def forward(self, x, cache=None):
        a, cache = self.att(self.n1(x), cache); x = x + a; y = self.n2(x)
        return x + self.down(F.silu(self.gate(y)) * self.up(y)), cache                    # SwiGLU

class GPT(nn.Module):
    def __init__(self, V, d=48, h=4, L=2): super().__init__(); self.e = nn.Embedding(V, d); self.b = nn.ModuleList(Block(d, h) for _ in range(L)); self.n = nn.RMSNorm(d); self.out = nn.Linear(d, V, bias=False)
    def forward(self, ids, caches=None):
        x, new = self.e(ids), []
        for i, b in enumerate(self.b): x, c = b(x, caches[i] if caches else None); new.append(c)
        return self.out(self.n(x)), new

# 任务：序列后半段重复前半段。要答对，模型必须学会“找到上次出现的位置，抄它后面那个词”
torch.manual_seed(0); V, H = 20, 12; net = GPT(V); opt = torch.optim.AdamW(net.parameters(), 3e-3)
def data(b): a = torch.randint(0, V, (b, H)); return torch.cat([a, a], 1)
for step in range(601):
    x = data(128); loss = F.cross_entropy(net(x[:, :-1])[0].flatten(0, 1), x[:, 1:].flatten()); opt.zero_grad(); loss.backward(); opt.step()
    if step % 200 == 0:
        with torch.no_grad(): t = data(500); p = net(t[:, :-1])[0].argmax(-1); print(f"第 {step} 步 前半段准确率 {(p[:, :H-1] == t[:, 1:H]).float().mean():.2f}  后半段 {(p[:, H:] == t[:, H+1:]).float().mean():.2f}")

with torch.no_grad():
    x = data(2); full, _ = net(x); caches, inc = None, []
    for i in range(x.shape[1]): o, caches = net(x[:, i:i+1], caches); inc.append(o)
    print("KV 缓存逐个生成与整段计算一致", torch.allclose(full, torch.cat(inc, 1), atol=1e-4))
    y = x.clone(); y[:, 10:] = 0; print("改动未来不影响过去", torch.allclose(full[:, :10], net(y)[0][:, :10], atol=1e-5))
    q, k = torch.randn(2, 1, 8); r = [(rope(q, torch.tensor([float(m)])) @ rope(k, torch.tensor([float(n)])).T).item() for m, n in ((5, 2), (105, 102))]
    print("RoPE 点积只依赖相对位置", [round(v, 4) for v in r])
```

结果：

- 前半段准确率停在 0.05，即 1/20 的随机水平。这是正确的表现。若它明显高于 0.05，说明有信息泄漏。
- 后半段在 200 步以内达到 1.00。
- 三项检查全部通过：缓存与整段计算一致；改动未来不影响过去；RoPE 点积只依赖相对位置。

后两项值得成为习惯。凡是声称“只用历史”的模型，都可以用“篡改未来，看过去的输出变不变”来检验。

## 用在时间序列与用户行为上

| 决策 | 选项 | 影响 |
| --- | --- | --- |
| 什么是一个 Token | 时间段、变量、单元格、事件 | 决定注意力能发现哪种关系 |
| 是否因果 | 是或否 | 固定窗口分类可用双向；要在线增量更新就用因果 |
| 时间怎样表示 | 序号或真实间隔 | 间隔不均匀时，只用序号会丢信息，见[时间间隔编码](../30-user-behavior/time-interval.md) |
| 怎样读出 | 最后一个 Token、平均、专用查询 | 用户长短不一时，对填充位置做平均会出错 |

## 注意

1. **权重和恒为 1**。即使没有任何相关历史，模型也被迫关注某个位置；匹配到 1 次和 10 次，也可能给出相同的输出。[HSTU](../30-user-behavior/hstu.md) 改用不归一化的激活，保留了强度。
2. **填充位置必须掩码**。漏掉时不会报错，只会悄悄变差。
3. **注意力权重不等于解释**。权重高只说明信息取回得多，不说明它导致了结果。
4. **数据少时不占优势**。它几乎没有内置假设，例如“相邻更重要”，这些都要从数据里学。在小规模时间序列上，线性模型或浅层混合器经常更好。

## 在谱系中的位置

时序、表格、用户行为三个家族的分歧，很大程度上是“把什么当成 Token”：时间段（[PatchTST](../10-time-series/patchtst.md)）、变量（[iTransformer](../10-time-series/itransformer.md)）、单元格（[TabPFN](../20-tabular/tabpfn.md)）或事件（[HSTU 与 ULTRA-HSTU](../30-user-behavior/hstu.md)）。平方复杂度的问题由[线性注意力与 Gated DeltaNet](linear-attention-deltanet.md) 处理。

## 自测

1. 因果掩码加在 Softmax 之前还是之后？为什么？
2. 为什么双向注意力不能使用 KV 缓存？
3. 去掉位置编码但保留因果掩码，模型还能感知顺序吗？

<details>
<summary>参考答案</summary>

1. 之前。把未来位置的分数设为负无穷，Softmax 后权重恰好为 0，其余权重仍然和为 1。放在之后会破坏归一化。
2. 新 Token 加入后，旧位置也能看到它，旧位置的输出以及下一层的 K、V 都会改变，缓存失效。
3. 能，但较弱。第 $t$ 个位置只能看到 $t$ 个 Token，可见数量本身泄露了位置，多层之后可以间接推断顺序。

</details>

## 参考资料

- Vaswani 等：[arXiv:1706.03762](https://arxiv.org/abs/1706.03762)。缩放原因在 3.2.1 节脚注，复杂度在表 1。
- RoPE：[arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
- Pre-Norm 的分析：[arXiv:2002.04745](https://arxiv.org/abs/2002.04745)
- SwiGLU：[arXiv:2002.05202](https://arxiv.org/abs/2002.05202)
- FlashAttention：[arXiv:2205.14135](https://arxiv.org/abs/2205.14135)
- MQA 与 GQA：[arXiv:1911.02150](https://arxiv.org/abs/1911.02150)、[arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
- 逐行注释的实现：[The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)
- 图解入门：[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- 极简代码：[karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)

---

上一篇：[CatBoost](catboost.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[线性注意力与 Gated DeltaNet](linear-attention-deltanet.md)
