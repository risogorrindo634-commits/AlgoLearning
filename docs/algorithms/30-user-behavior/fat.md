# FAT：字段感知 Transformer

> **一句话**：让注意力知道“这是谁和谁在交互”，每对字段有自己的强度系数。

- 家族：用户行为
- 时间：2025-11
- 原文：[arXiv:2511.12081](https://arxiv.org/html/2511.12081)

## 要解决什么问题

标准 Transformer 对所有 Token 用同一套投影，等于默认“年龄看城市”和“城市看品牌”遵循同样规则。

## 图解

```mermaid
flowchart TB
    E["字段 Token<br/>嵌入 + 字段偏置"] --> QKV["字段专属 Q / K / V"]
    BASE["共享基矩阵 M 个"] --> HY["超网络<br/>按字段选 top-K 个基加权"]
    HY --> QKV
    HY --> FFN
    QKV --> S["相似度 × 字段对系数 w(i,j)"]
    S --> A["Softmax 加权"]
    A --> FFN["字段专属 FFN"]
    FFN --> Y["求和池化 → 点击率"]
```

## 看图讲解

1. 去掉位置编码，改用字段偏置，因为特征没有先后顺序。
2. 每个字段有自己的投影矩阵，每对字段再乘一个标量，且方向不对称。
3. 字段太多时，专属矩阵存不下，于是由少量共享基矩阵组合出来。

## 关键公式

```math
s(i,j) = \big(q_i^\top k_j\big)\, w_{f_i, f_j}, \qquad W^{(f)} = \sum_{m \in \text{top-}K} \alpha^{(f)}_m B_m
```

## 注意

训练完成后可以预先算好每个字段的矩阵，推理时没有超网络开销。

## 在谱系中的位置

与 [RankMixer](rankmixer.md) 解决同一问题，路线相反：一个改进注意力，一个去掉注意力。

## 自测

直接给每对字段一个完整矩阵，参数量会是什么量级？

<details>
<summary>参考答案</summary>

字段数的平方乘以维度的平方，即 F²d²。1000 个字段、维度 64 时约 40 亿个参数。

</details>

---

上一篇：[OneTrans](onetrans.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[LAIN](lain.md)
