# 可塑性丧失与 Shrink-and-Perturb

> **一句话**：网络训练久了会“学不动”新东西，把权重缩小一点、掺一点新随机数，可以恢复活力。

- 家族：优化、漂移与迁移
- 时间：2019 – 2024
- 原文：[Nature 2024 论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11338828/) · [Lyle 等 arXiv:2402.18762](https://arxiv.org/html/2402.18762v1) · [Shrink-and-Perturb arXiv:1910.08475](https://arxiv.org/abs/1910.08475)

## 要解决什么问题

预训练后再微调，有时反而不如从零开始。原因之一是网络失去了继续学习的能力。

## 图解

```mermaid
flowchart TB
    T["长时间或分阶段训练"] --> S1["部分神经元不再激活"]
    T --> S2["权重范数越来越大"]
    T --> S3["表示的有效维度下降"]
    S1 & S2 & S3 --> L["可塑性丧失<br/>新任务学得慢、学不好"]
    L --> F["Shrink-and-Perturb"]
    F --> F1["收缩：旧权重 × λ"]
    F --> F2["扰动：加入少量新初始化"]
    F1 & F2 --> R["保留大部分知识<br/>恢复学习能力"]
```

## 看图讲解

1. 三种症状常同时出现，都会让梯度变小或变得无效。
2. 收缩让权重回到容易学习的范围，扰动唤醒沉睡的神经元。
3. 其他办法包括把权重拉向初始值的正则，以及定期重置很少使用的神经元。

## 关键公式

```math
\theta_0 = \lambda\,\theta_{\text{pre}} + (1-\lambda)\,\theta_{\text{init}}
```

## 注意

公式是源文档采用的插值写法，原论文写作收缩后加噪声。预训练无效也可能是目标错位造成的，不能一看到负迁移就断定是可塑性问题，应先设对照。

## 在谱系中的位置

诊断工具见 [Local Redundancy](local-redundancy.md)，相反的担忧见 [LP-FT](lp-ft.md)。

## 自测

λ=1 和 λ=0 分别对应什么做法？

<details>
<summary>参考答案</summary>

λ=1 是普通微调，完全保留预训练权重。λ=0 是从零训练，完全丢掉预训练。

</details>

---

上一篇：[LP-FT](lp-ft.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[Local Redundancy](local-redundancy.md)
