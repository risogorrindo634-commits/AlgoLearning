# OneTrans：序列与特征交叉合一

> **一句话**：把行为序列和普通特征排成一条队，用同一个因果 Transformer 一起处理。

- 家族：用户行为
- 时间：2025-10
- 原文：[arXiv:2510.26104](https://arxiv.org/html/2510.26104)

## 要解决什么问题

传统流程先压缩序列、再做特征交叉，两步之间信息只能单向传一次，也难以统一扩展。

## 图解

```mermaid
flowchart TB
    S["行为序列"] --> ST["S-Token<br/>共享一套参数"]
    NS["用户、物品、上下文特征"] --> NT["NS-Token<br/>每个有独立参数"]
    ST --> Q["拼成一条队<br/>S 在前，NS 在后"]
    NT --> Q
    Q --> C["因果注意力<br/>NS 能看全部 S"]
    C --> P["金字塔<br/>越深查询越少"]
    P --> Y["点击率 / 转化率"]
    ST -.-> K["KV 缓存<br/>S 部分只算一次"]
    K -.-> C
```

## 一个序列装下所有特征

### 1. 两类 Token

| | S-Token | NS-Token |
| --- | --- | --- |
| 内容 | 行为序列，每个行为一个 | 用户、物品、上下文特征 |
| 参数 | 全部共享一套 Q/K/V 和 FFN | 每个 Token 一套 |
| 数量 | 上千 | 十几个 |

NS-Token 的切分有两种：人工分组，或者把所有特征过一个 MLP 再自动切成若干段。论文消融中自动切分更好，成为默认。

多条行为序列（点击、加购、购买）合并时，有时间戳就按时间交错并标明类型，没有就按意图强弱排列，中间用 `[SEP]` 隔开。

### 2. 因果掩码决定了能不能缓存

顺序是 S 在前、NS 在后：

- S 只看更早的 S，与候选物品无关，**每个请求算一次**，供几百个候选复用。
- NS 能看全部 S，以及排在前面的 NS。
- 用户下一次请求时，历史只多了几条新行为，只需计算增量，代价从 $O(L)$ 降到 $O(\Delta L)$。

论文试过让所有 Token 互看，效果差不多，却失去了缓存，因此选择因果。

**哪些计算与候选无关**。第 $l$ 层 S 位置的输出只依赖第 $l-1$ 层更早的 S，归纳下去，所有层的 S 都只依赖用户历史。因此每层的 $(K,V)$ 都能存下来。只要有一处让 S 看到 NS，这条依赖链就断了，而且从该层起全部失效。

[▶ 动图：OneTrans 的缓存](../../demos/ub-cache.html)

1. 1000 个行为、16 个 NS、500 个候选。不缓存要算 5.16 亿格，缓存后 913 万格，省 57 倍。
2. 候选数减到 10，只省 9 倍。候选越多，缓存越划算。
3. 勾选“允许 S 看到 NS”，两条曲线重合，缓存完全失效。

### 3. 金字塔

第 $l$ 层只让最近的 $L_l$ 个 S-Token 发起查询，键和值仍覆盖上一层保留下来的 Token。 $L_l$ 从 1500 逐层线性减少到 16。深层的计算集中在最近的行为，早期行为的信息已经在浅层被吸收。去掉金字塔，精度没有提高，训练计算量从 2.64 涨到 8.08 TFLOPs。

[▶ 动图：OneTrans 的金字塔](../../demos/ub-pyramid.html)

1. 1500 个行为经过 6 层，每层发起查询的个数线性减少到 16。S 侧的计算量是不裁剪的 33%。
2. 层数从 2 加到 8，这个比例从 26% 变为 33%，基本稳定。线性裁剪下，它趋近于 $\int_0^1(1-u)^2du=\frac13$。
3. 最后一层保留 400 个时升到 44%。

## 手算例子：缓存省多少

历史 1000 个 S-Token，16 个 NS-Token，500 个候选。只数注意力的分数个数：

| 方案 | 计算 |
| --- | --- |
| 不缓存 | $500\times1016^2\approx5.16$ 亿 |
| 缓存 S 侧 | $1000^2+500\times16\times1016\approx913$ 万 |

相差约 57 倍。

## 从零实现

```python
import math, torch, torch.nn as nn

print(f"不缓存 {500*1016**2:,}  缓存 {1000**2 + 500*16*1016:,}  倍数 {500*1016**2/(1000**2+500*16*1016):.0f}")

class Mixed(nn.Module):
    """S-Token 共享一套权重，NS-Token 各有一套。"""
    def __init__(self, a, b, n_ns):
        super().__init__(); self.s, self.ns = nn.Linear(a, b), nn.Parameter(torch.randn(n_ns, a, b)/a**.5)
    def S(self, x): return self.s(x)
    def NS(self, x): return torch.einsum("bnd,nde->bne", x, self.ns)

class Block(nn.Module):
    def __init__(self, d, n_ns, keep):
        super().__init__(); self.keep, self.d = keep, d; self.qkv, self.ff1, self.ff2 = Mixed(d, 3*d, n_ns), Mixed(d, 2*d, n_ns), Mixed(2*d, d, n_ns)
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
    def s_side(self, s):                                        # 只依赖用户历史
        q, k, v = self.qkv.S(self.n1(s)).chunk(3, -1); L = s.shape[1]; q = q[:, -self.keep:]      # 金字塔：只有尾部发起查询
        mask = torch.ones(L, L).tril().bool()[-self.keep:]
        a = (q @ k.transpose(1, 2)/math.sqrt(self.d)).masked_fill(~mask, -math.inf).softmax(-1)
        h = s[:, -self.keep:] + a @ v
        return h + self.ff2.S(torch.relu(self.ff1.S(self.n2(h)))), (k, v)
    def ns_side(self, x, cache):                                # 每个候选单独计算，复用缓存
        q, k, v = self.qkv.NS(self.n1(x)).chunk(3, -1); n = x.shape[1]; (ks, vs) = cache
        K, V = torch.cat([ks.expand(len(x), -1, -1), k], 1), torch.cat([vs.expand(len(x), -1, -1), v], 1)
        mask = torch.cat([torch.ones(n, ks.shape[1]), torch.ones(n, n).tril()], 1).bool()
        h = x + (q @ K.transpose(1, 2)/math.sqrt(self.d)).masked_fill(~mask, -math.inf).softmax(-1) @ V
        return h + self.ff2.NS(torch.relu(self.ff1.NS(self.n2(h))))

torch.manual_seed(0); blocks = nn.ModuleList(Block(32, 4, k) for k in (64, 32, 8))
hist, cand = torch.randn(1, 128, 32), torch.randn(500, 4, 32)   # 一个用户，500 个候选
with torch.no_grad():
    s, caches = hist, []
    for b in blocks: s, c = b.s_side(s); caches.append(c)       # 用户侧只算一次
    x = cand
    for b, c in zip(blocks, caches): x = b.ns_side(x, c)
    print(x.shape, [c[0].shape[1] for c in caches])             # 每层键值长度 128, 64, 32
    y = cand[7:8]                                               # 单独计算第 7 个候选，应与批量结果一致
    for b, c in zip(blocks, caches): y = b.ns_side(y, c)
    print("与单独计算一致", torch.allclose(x[7:8], y, atol=1e-5))
```

## 实验结论

- 离线对 DCNv2+DIN 基线：OneTrans-L 的点击 AUC +1.53%，转化 AUC +1.14%。
- 计算量相近时（2.64 对 2.51 TFLOPs），小版本胜过“RankMixer + Transformer”的分离方案，说明**统一建模本身有价值**，不只是因为模型更大。
- 线上信息流：人均订单 +4.351%，GMV +5.685%，p99 延迟反而下降 3.91%。
- 大版本 3.3 亿参数，p99 延迟 13.2 毫秒，基线为 13.6 毫秒。

## 对比

| | [HSTU](hstu.md) | [RankMixer](rankmixer.md) | OneTrans |
| --- | --- | --- | --- |
| 行为序列 | 核心 | 先由别的模块压缩 | 直接输入 |
| 非序列特征 | 较弱 | 核心 | 作为 NS-Token |
| 混合方式 | 门控注意力 | 重排 | 标准因果注意力 |

对“宽表 + 事件流”的双流设想，OneTrans 提供了一个直接模板：事件流作 S-Token，面板语义组作 NS-Token。预测任务没有多个候选，缓存的好处会小一些，但增量更新历史的好处仍在。

## 注意

论文中全注意力与因果注意力效果相近，选择因果是为了缓存。

## 在谱系中的位置

专属参数的想法与 [RankMixer](rankmixer.md) 一致；统一序列的想法可对照 [HSTU 与 ULTRA-HSTU](hstu.md)。

## 自测

1. 如果 S-Token 可以看到候选物品，缓存为什么会失效？
2. NS-Token 之间也用因果掩码，会不会让排在前面的 NS 看不到后面的？
3. 用户新增 10 条行为时，金字塔结构的缓存能直接续用吗？

<details>
<summary>参考答案</summary>

1. S 侧的键和值会随候选物品变化，每个候选都要重算一遍，缓存就没有可复用的内容。
2. 会。论文实测与全互看效果相近。可以把最终读出放在最后一个 NS，或让多层堆叠来弥补。
3. 不能完全照搬。每层“最近的 $L_l$ 个”会随新行为整体后移，要么允许边界稍有偏差，要么重算受影响的部分。实现增量更新时要单独验证数值误差。

</details>

## 参考资料

- 论文：[arXiv:2510.26104](https://arxiv.org/html/2510.26104)

---

上一篇：[RankMixer](rankmixer.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[FAT](fat.md)
