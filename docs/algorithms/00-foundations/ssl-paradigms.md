# 自监督三大范式：对比、重建、潜空间预测

> **一句话**：没有标签时，用数据自己出题。三种范式的区别在于“题目的答案是什么”。

- 家族：基础构件
- 时间：2018 – 2023
- 原文：[MAE arXiv:2111.06377](https://arxiv.org/abs/2111.06377) · [I-JEPA arXiv:2301.08243](https://arxiv.org/abs/2301.08243)

## 要解决什么问题

标签少而贵，原始数据多而便宜。自监督先从原始数据学出表示，再用少量标签微调。选错题目，学到的东西可能对下游毫无帮助。

## 图解

```mermaid
flowchart TB
    D["无标签数据"] --> C1["对比学习"]
    D --> R1["掩码重建"]
    D --> J1["潜空间预测 JEPA"]
    C1 --> C2["同源的两个视图拉近<br/>不同源的推远"]
    C2 --> C3["擅长：稳定身份<br/>风险：丢掉变化信息"]
    R1 --> R2["遮住一部分<br/>还原原始数值"]
    R2 --> R3["擅长：保留细节<br/>风险：学噪声、走捷径"]
    J1 --> J2["遮住一部分<br/>预测它的潜表示"]
    J2 --> J3["擅长：抽象状态<br/>风险：表示坍塌"]
```

## 看图讲解

1. 对比学习问“这两段是不是来自同一个对象”，代表是 [CoLES 与 MLEM](../30-user-behavior/coles-mlem.md)。
2. 掩码重建问“被遮住的原始值是多少”，代表是 MAE 和 [TimeMAE](../40-self-supervised/timemae.md) 的思想来源。
3. JEPA 问“被遮住部分的抽象含义是什么”，目标由另一个编码器给出，不必还原每个数值。
4. JEPA 有个平凡解：编码器对所有输入输出同一个常数，预测永远正确。防坍塌手段因此成为它的核心问题。

## 注意

《When Does Self-Supervised Learning Transfer to Time-Series Tasks?》（[arXiv:2605.19462](https://arxiv.org/abs/2605.19462)）在同等参数和数据预算下比较后发现：自监督对异常检测收益大，对分类微调有帮助，对预测任务几乎没有收益。预训练不保证有用。

## 在谱系中的位置

JEPA 分支见 [T-JEPA](../40-self-supervised/t-jepa.md)、[MTS-JEPA 与按间隔条件化的 T-JEPA](../40-self-supervised/mts-jepa.md)、[LeJEPA 与 SIGReg](../40-self-supervised/lejepa.md) 和 [LeWorldModel](../50-world-models/leworldmodel.md)。

## 自测

为什么重建任务没有“输出常数就能满分”的问题，而 JEPA 有？

<details>
<summary>参考答案</summary>

重建的答案是固定的原始数据，输出常数对不上。JEPA 的答案也由网络产生，网络可以把题目和答案一起变成常数。

</details>

---

上一篇：[BatchEnsemble](batchensemble.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[PatchTST](../10-time-series/patchtst.md)
