# Transformer 与自注意力

> **一句话**：让序列里的每个位置都去“查询”其他位置，按相关程度把信息加权取回来。

- 家族：基础构件
- 时间：NeurIPS 2017
- 原文：[arXiv:1706.03762](https://arxiv.org/abs/1706.03762)

## 要解决什么问题

循环网络必须一步步传递信息，长距离依赖容易丢失，也难以并行。自注意力让任意两个位置一步直达。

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
    A --> R1["残差 + 归一化"]
    R1 --> F["逐位置 FFN"]
    F --> R2["残差 + 归一化"]
    R2 --> O["输出，进入下一层"]
```

## 看图讲解

1. 每个 Token 投影出 Q、K、V 三个向量。
2. Q 和所有 K 做点积，得到“该关注谁”的分数。
3. Softmax 把分数变成和为 1 的权重，再对 V 加权求和。
4. 注意力负责位置之间交换信息，FFN 负责每个位置内部加工信息，两者交替堆叠。

## 关键公式

```math
\mathrm{Attn}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right)V
```

## 注意

Softmax 强制权重和为 1，因此会丢掉“总共匹配到多少次”的绝对强度，[HSTU 与 ULTRA-HSTU](../30-user-behavior/hstu.md) 就是针对这一点改的。计算量随序列长度平方增长，[线性注意力与 Gated DeltaNet](linear-attention-deltanet.md) 针对这一点改。

## 在谱系中的位置

时序、表格、用户行为三个家族的分歧，很大程度上是“把什么当成 Token”：时间段（[PatchTST](../10-time-series/patchtst.md)）、变量（[iTransformer](../10-time-series/itransformer.md)）、单元格（[TabPFN](../20-tabular/tabpfn.md)）或事件（[HSTU 与 ULTRA-HSTU](../30-user-behavior/hstu.md)）。

## 自测

因果掩码加在 Softmax 之前还是之后？为什么？

<details>
<summary>参考答案</summary>

之前。把未来位置的分数设为负无穷，Softmax 后权重恰好为 0，其余权重仍然和为 1。放在之后会破坏归一化。

</details>

---

上一篇：[GBDT](gbdt.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[线性注意力与 Gated DeltaNet](linear-attention-deltanet.md)
