# 线性注意力与 Gated DeltaNet

> **一句话**：不保存全部历史，只维护一张固定大小的“记忆表”，每来一个 Token 就改写其中对应的一条。

- 家族：基础构件
- 时间：2020 – 2024
- 原文：[Gated DeltaNet arXiv:2412.06464](https://arxiv.org/abs/2412.06464)

## 要解决什么问题

标准注意力要拿当前位置和所有历史位置比较，序列越长越贵。线性注意力把历史压进固定大小的矩阵，每步成本不变，但朴素做法只会往里累加，旧信息会越堆越乱。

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

## 看图讲解

1. 状态 S 可以看成一张键到值的软字典。
2. 新 Token 带来键 k 和值 v，先查一下这个键原来存的是什么。
3. 只写入“新值减旧值”这部分差量，这就是 Delta 规则，避免重复累加。
4. 门控 α 决定整体忘多少，适合处理场景切换；β 决定这次写多重。

## 关键公式

```math
S_t = \alpha_t S_{t-1}\,(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top, \qquad o_t = S_t q_t
```

## 注意

固定大小的状态装不下无限信息，精确回看某个历史位置时不如全注意力。所以实践中常混合使用。

## 在谱系中的位置

[NuFormer](../30-user-behavior/nuformer.md) 2.0 用 3 层 Gated DeltaNet 配 1 层全注意力。同属“循环状态”思路的还有 xLSTM，见 [TiRex](../10-time-series/tirex.md)。

## 自测

去掉“减旧值”这一步，同一个键连续写入 10 次会发生什么？

<details>
<summary>参考答案</summary>

同一条信息会被累加 10 次，读出的值变成原来的约 10 倍，还会干扰其他键。

</details>

---

上一篇：[Transformer 与自注意力](transformer.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[BatchEnsemble](batchensemble.md)
