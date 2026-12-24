# TabM：一个网络里的 32 个 MLP

> **一句话**：一次前向给出 k 份预测，各自算损失，推理时取平均。

- 家族：表格学习
- 时间：ICLR 2025
- 原文：[arXiv:2410.24210](https://arxiv.org/html/2410.24210)

## 要解决什么问题

提升树强在“多个弱模型相加”。单个 MLP 只有一份预测，容易过拟合且方差大，而训练 32 个 MLP 又太贵。

## 图解

```mermaid
flowchart TB
    X["一行特征"] --> C["复制 k 份（默认 32）"]
    C --> R["第一层适配器 R<br/>随机 ±1，制造差异"]
    R --> W["共享 MLP 主干<br/>其余适配器初始为 1"]
    W --> H1["预测 1"]
    W --> H2["预测 2"]
    W --> Hk["预测 k"]
    H1 --> L1["损失 1"]
    H2 --> L2["损失 2"]
    Hk --> Lk["损失 k"]
    L1 & L2 & Lk --> TR["训练：损失取平均"]
    H1 & H2 & Hk --> INF["推理：预测取平均"]
```

## 看图讲解

1. 沿用 BatchEnsemble 的结构，每个成员只多出几根缩放向量。
2. 关键在初始化：只有第一个适配器随机，其余从 1 开始，差异从最前端产生。
3. 每个成员独立算损失再平均，成员才会各学各的。
4. 早停看的是平均后的整体验证分数，而不是单个成员。

## 关键公式

```math
L = \frac{1}{k}\sum_{i=1}^{k} \ell(\hat y_i, y) \quad\text{而不是}\quad \ell\Big(\frac{1}{k}\sum_i \hat y_i,\ y\Big)
```

## 注意

论文发现单独拿出任何一个成员都不比普通 MLP 强，强的是平均结果。k 太大反而可能下降，因为共享权重容纳不下那么多成员。

## 在谱系中的位置

直接来自 [BatchEnsemble](../00-foundations/batchensemble.md)，对手是 [GBDT](../00-foundations/gbdt.md)，常与 [PLE 与 PLR](numerical-embeddings.md) 搭配。

## 自测

如果改成“先平均预测再算损失”，成员之间的多样性会怎样？

<details>
<summary>参考答案</summary>

会降低。成员只需要合起来正确，梯度信号变成共享的，各自独立变强的压力消失。

</details>

---

上一篇：[RealMLP](realmlp.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[ModernNCA](modernnca.md)
