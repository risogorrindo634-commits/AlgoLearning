# DreamerV3：在想象中学习

> **一句话**：先学一个能预测世界如何变化的模型，再在模型的“梦境”里训练策略。

- 家族：世界模型与分布目标
- 时间：2023；Nature 2025
- 原文：[arXiv:2301.04104](https://arxiv.org/abs/2301.04104)

## 要解决什么问题

真实环境试错成本高。不同任务的奖励大小相差几个数量级，换任务就得重新调参。

## 图解

```mermaid
flowchart TB
    subgraph WM["世界模型"]
        O["观测 x"] --> E["编码器"]
        E --> Z["离散潜变量 z"]
        H["循环状态 h"] --> Z
        Z --> H2["下一状态 h'"]
        A["动作 a"] --> H2
        H2 --> R["预测奖励、是否结束<br/>重建观测"]
    end
    H2 --> IM["在潜空间里<br/>想象未来若干步"]
    IM --> C["评论家<br/>估计长期回报"]
    IM --> AC["演员<br/>选择动作"]
    C --> AC
    SY["Symlog + Two-hot<br/>统一数值尺度"] -.-> R
    SY -.-> C
```

## 看图讲解

1. 世界模型把观测压成潜状态，并学会给定动作后状态如何变化。
2. 演员和评论家完全在想象轨迹里训练，不需要额外的真实交互。
3. Symlog 压缩大数值且对正负对称；Two-hot 把一个数分摊到相邻两个区间，再用分类损失。

## 关键公式

```math
\mathrm{symlog}(x) = \mathrm{sign}(x)\,\ln(1+|x|)
```

## 注意

对用户行为预测没有“动作”可选，可借鉴的是潜状态动力学和 Symlog + Two-hot 这套尺度处理。

## 在谱系中的位置

Two-hot 与 [HL-Gauss](hl-gauss.md) 同类；去掉重建的路线见 [TD-MPC2](td-mpc2.md) 和 [LeWorldModel](leworldmodel.md)。

## 自测

symlog(0) 是多少？为什么它比普通对数更适合零值很多的计数？

<details>
<summary>参考答案</summary>

等于 0。普通对数在 0 处没有定义，symlog 在 0 附近接近线性，大数值才被压缩，零值与小计数都能保留。

</details>

---

上一篇：[HL-Gauss](hl-gauss.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TD-MPC2](td-mpc2.md)
