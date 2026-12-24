# Local Redundancy：不用标签测可塑性

> **一句话**：给模型一批合成数据，看它“一步之内能改变多少”，以此估计还剩多少学习能力。

- 家族：优化、漂移与迁移
- 时间：ICML 2026
- 原文：[arXiv:2607.13432](https://arxiv.org/html/2607.13432)

## 要解决什么问题

预训练损失降到平台期后，很难判断哪个检查点最适合拿去微调。用下游标签逐个试又太贵。

## 图解

```mermaid
flowchart TB
    CK["某个检查点 θ"] --> S["合成输入<br/>例：随机图形、高斯序列"]
    S --> P["用模型自己的输出分布<br/>采样标签"]
    P --> B["做一次反向传播<br/>不更新权重"]
    B --> G["梯度平方范数的期望"]
    G --> LR["可塑性下界估计"]
    LR --> C["比较各检查点<br/>挑分数最高的去微调"]
```

## 看图讲解

1. 标签从模型自己的预测里采样，不需要任何真实标签。
2. 只计算梯度，不真正训练。
3. 梯度越大，说明一步之内可到达的分布越多样，可塑性越强。

## 关键公式

```math
\text{LocalRed}(\theta) \gtrsim \epsilon \cdot \mathbb{E}\big[\lVert \nabla_\theta \ell(\theta; x, \tilde y) \rVert^2\big],\quad \tilde y \sim p_\theta(\cdot \mid x)
```

## 注意

证据是相关性而非因果。时序迁移实验中，按它选检查点的误差为 0.1937，按最低验证损失选为 0.1952，差距不大；需要标签的线性探针更好，为 0.1918。

## 在谱系中的位置

用来诊断 [可塑性丧失与 Shrink-and-Perturb](plasticity.md) 描述的现象。

## 自测

为什么标签要从模型自己的分布里采样，而不是随便给？

<details>
<summary>参考答案</summary>

这样测的是模型自身分布附近的可变程度。随便给标签会让梯度主要反映“标签有多离谱”，而不是网络的学习能力。

</details>

---

上一篇：[可塑性丧失与 Shrink-and-Perturb](plasticity.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[DeepHit](deephit.md)
