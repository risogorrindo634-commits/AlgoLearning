# HL-Gauss：把回归改成分类

> **一句话**：不直接预测一个数，而是预测它落在各个区间的概率，标签用小高斯抹开。

- 家族：世界模型与分布目标
- 时间：ICML 2024
- 原文：[arXiv:2403.03950](https://arxiv.org/abs/2403.03950)

## 要解决什么问题

均方误差对大误差极其敏感，网络越大训练越不稳定。分类损失的梯度更平稳。

## 图解

```mermaid
flowchart LR
    Y["标量目标 y"] --> G["以 y 为中心的窄高斯"]
    G --> B["在每个区间上积分<br/>得到软标签"]
    X["输入"] --> N["网络"]
    N --> S["Softmax 得到<br/>各区间概率"]
    B --> CE["交叉熵"]
    S --> CE
    S --> E["推理：概率 × 区间中心<br/>求和还原成数值"]
```

## 看图讲解

1. 事先把取值范围切成固定区间。
2. 真实值变成一小团概率，落在相邻几个区间上，保留了“离得近”这一信息。
3. 训练用交叉熵，预测时取期望。

## 关键公式

```math
p_i = \Phi\!\left(\frac{b_{i+1}-y}{\sigma}\right) - \Phi\!\left(\frac{b_i-y}{\sigma}\right)
```

## 注意

区间范围必须预先设定，超出范围的值无法表示。高斯宽度太小会退化成硬标签，太大会抹掉差异。

## 在谱系中的位置

相近的两点编码见 [DreamerV3](dreamerv3.md) 和 [TD-MPC2](td-mpc2.md)；另一种输出分布的方式是 [Chronos 系列](../10-time-series/chronos.md) 的分位数头。

## 自测

和普通 one-hot 分箱相比，高斯软标签多告诉了模型什么？

<details>
<summary>参考答案</summary>

告诉模型区间之间的远近关系。预测到相邻区间的惩罚比预测到很远的区间更小，也减轻了边界附近的量化误差。

</details>

---

上一篇：[LeJEPA 与 SIGReg](../40-self-supervised/lejepa.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[DreamerV3](dreamerv3.md)
