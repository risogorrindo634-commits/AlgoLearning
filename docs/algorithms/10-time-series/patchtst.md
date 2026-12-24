# PatchTST：把时间序列切成“词”

> **一句话**：把相邻的若干时间点打包成一个 Token，并让每个变量各走各的。

- 家族：时间序列
- 时间：ICLR 2023
- 原文：[arXiv:2211.14730](https://arxiv.org/abs/2211.14730)

## 要解决什么问题

单个时间点几乎没有语义，把每个点当 Token 又会让序列过长。多变量混在一起时，噪声大的变量还会干扰别人。

## 图解

```mermaid
flowchart TB
    M["多变量序列<br/>F 个变量"] --> CI["拆成 F 条单变量序列<br/>（通道独立）"]
    CI --> N["实例归一化"]
    N --> P["切 Patch<br/>每段若干时间点"]
    P --> E["线性投影 + 位置编码"]
    E --> T["Transformer 编码器<br/>所有变量共享权重"]
    T --> H["展平 + 线性头"]
    H --> Y["该变量的未来值"]
```

## 看图讲解

1. 先把多变量序列拆开，每个变量单独过同一个模型。
2. 每条序列切成可以重叠的小段，每段投影成一个 Token。Token 数约等于长度除以步长。
3. Transformer 只在同一变量的不同时间段之间做注意力。
4. 自监督版本会遮住一部分 Patch 再重建。

## 关键公式

```math
N_{\text{patch}} \approx \left\lfloor \frac{L - P}{S} \right\rfloor + 2
```

## 注意

通道独立抗噪，但完全放弃了变量之间的联动。变量强耦合时要另想办法。公式里的 +2 来自论文在序列末尾补一段再切分。

## 在谱系中的位置

相反的选择是 [iTransformer](itransformer.md)。Patch 思想被 [TimesFM](timesfm.md)、[Moirai](moirai.md)、[Chronos 系列](chronos.md)、[Toto 2.0](toto.md) 普遍继承。

## 自测

历史只有 12 步、Patch 长度取 4，模型实际能看到几个 Token？这会带来什么问题？

<details>
<summary>参考答案</summary>

不重叠切分时只有 3 个（论文的末尾补齐会再多一个）。Token 太少，注意力几乎没有可学的时间结构，短历史要用更小的 Patch 或重叠切分。

</details>

---

上一篇：[自监督三大范式](../00-foundations/ssl-paradigms.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[iTransformer](itransformer.md)
