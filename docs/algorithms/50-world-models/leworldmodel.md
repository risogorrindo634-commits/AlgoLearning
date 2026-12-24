# LeWorldModel：JEPA 式世界模型

> **一句话**：两个损失就能从像素端到端学会世界模型：预测下一潜状态，加上 SIGReg 防坍塌。

- 家族：世界模型与分布目标
- 时间：2026-03
- 原文：[arXiv:2603.19312](https://arxiv.org/html/2603.19312v2)

## 要解决什么问题

已有端到端 JEPA 世界模型要平衡六七项损失，或者依赖预训练好的视觉编码器。

## 图解

```mermaid
flowchart TB
    O1["第 t 帧"] --> E1["编码器 ViT-Tiny"]
    E1 --> Z1["z(t)"]
    A["动作 a(t)"] -->|"AdaLN 注入"| P["因果预测器"]
    Z1 --> P
    P --> ZH["预测的 z(t+1)"]
    O2["第 t+1 帧"] --> E2["同一编码器"]
    E2 --> Z2["真实的 z(t+1)"]
    ZH --> L1["预测损失 MSE"]
    Z2 --> L1
    Z1 & Z2 --> L2["SIGReg<br/>保持高斯分布"]
```

## 看图讲解

1. 编码器和预测器一起训练，不需要停止梯度或 EMA。
2. 只剩一个主要的权衡系数，默认 0.1。
3. 规划时把目标画面也编码成潜向量，搜索能让预测终点靠近它的动作序列。

## 关键公式

```math
L = \lVert \hat z_{t+1} - z_{t+1} \rVert^2 + \lambda\, \mathrm{SIGReg}(Z)
```

## 注意

约 1500 万参数，单卡几小时可训练。实验都是机器人控制类任务，用于用户行为时要把“动作”换成时间间隔或外部事件，效果有待验证。

## 在谱系中的位置

由 [LeJEPA 与 SIGReg](../40-self-supervised/lejepa.md) 和世界模型两条线汇合而成，对照 [DreamerV3](dreamerv3.md)、[TD-MPC2](td-mpc2.md)。

## 自测

去掉 SIGReg 后，预测损失最容易以什么方式降到零？

<details>
<summary>参考答案</summary>

编码器把所有画面都映射成同一个向量，预测永远正确，但表示不含任何信息。

</details>

---

上一篇：[TD-MPC2](td-mpc2.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[RevIN 与 SAN](../60-optimization-transfer/revin-san.md)
