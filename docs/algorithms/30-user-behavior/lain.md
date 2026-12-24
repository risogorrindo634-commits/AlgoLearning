# LAIN：照顾短历史用户

> **一句话**：把“历史有多长”作为条件告诉模型，让长短用户各得其所。

- 家族：用户行为
- 时间：2026-01
- 原文：[arXiv:2601.19142](https://arxiv.org/html/2601.19142)

## 要解决什么问题

把最大序列长度调大，长历史用户受益，短历史用户反而变差，因为训练信号被长序列主导，注意力也过分集中。

## 图解

```mermaid
flowchart LR
    L["有效历史长度 L"] --> SLE["长度编码<br/>可学习频率的 sin / cos"]
    SLE --> P["生成 4 个提示 Token<br/>拼到序列最前"]
    SLE --> QK["注入 Q 和 K"]
    L --> T["长度相关温度 τ<br/>越短越大"]
    P --> A["注意力"]
    QK --> A
    T --> A
    S["行为序列"] --> A
    A --> Y["点击率"]
```

## 看图讲解

1. 长度经过傅里叶特征变成连续向量。
2. 由它生成提示 Token，相当于提前告诉模型“这是个新用户”。
3. 短序列用更高的温度，让注意力更平缓，不至于押注在一两条行为上。

## 关键公式

```math
\alpha_{ij} = \mathrm{softmax}_j\!\left(\frac{Q'_i \cdot K'_j}{\sqrt{d\,\tau(L)}}\right), \qquad \tau(L) = 1 + \gamma\,\sigma\big(-\beta(L-L_0)\big)
```

## 注意

它是插件式改造。论文中 TWIN 模型在短序列用户上的 AUC 相对提升 1.08%。

## 在谱系中的位置

“把干扰因素当条件输入”的思路与 [Sample Age](../60-optimization-transfer/sample-age.md) 相同。

## 自测

温度变大时，注意力权重变得更尖还是更平？

<details>
<summary>参考答案</summary>

更平。分数被除以更大的数，差距缩小，权重更均匀。

</details>

---

上一篇：[FAT](fat.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[时间间隔编码与目标解耦（TIN / TdPE）](time-interval.md)
