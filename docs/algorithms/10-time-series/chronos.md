# Chronos 系列：从“数值当词”到分组注意力

> **一句话**：第一代把数值离散成词表交给语言模型，第二代改成 Patch，并用分组注意力统一单变量、多变量和协变量。

- 家族：时间序列
- 时间：2024 – 2026
- 原文：[Chronos arXiv:2403.07815](https://arxiv.org/abs/2403.07815) · [Chronos-2 arXiv:2610.41956](https://arxiv.org/html/2610.41956v1) · [代码](https://github.com/amazon-science/chronos-forecasting)

## 要解决什么问题

实际预测既有单条序列，也有多条相关序列，还可能带节假日这类已知的未来信息。为每种情况单独做模型很麻烦。

## 图解

```mermaid
flowchart TB
    subgraph IN["同一组的多条序列"]
        T["目标序列"]
        C["协变量<br/>未来已知则填入，未知则遮住"]
    end
    IN --> N["标准化 + arcsinh"]
    N --> P["切 Patch（16 点）<br/>历史段 + REG + 未来段"]
    P --> TA["时间注意力<br/>同一序列内部"]
    TA --> GA["分组注意力<br/>同组序列、同一时间段"]
    GA --> TA
    GA --> Q["分位数头<br/>21 个分位数，一次输出多步"]
```

## 看图讲解

1. 组号决定模式：每条序列自成一组就是单变量，放进同组就能互相参考。
2. 时间注意力和分组注意力交替堆叠。
3. 未来段直接作为输入占位，一次前向就给出整段预测。
4. 用 Pinball 损失训练分位数，只在目标序列上计损失。

## 关键公式

```math
L_q(y,\hat y) = \max\big(q\,(y-\hat y),\ (q-1)(y-\hat y)\big)
```

## 注意

Chronos-3 于 2026 年 12 月发布，最大 15 亿参数，支持用文字描述事件来调整预测。撰写本文时没有找到它的论文，只有官方博客和模型卡，所以这里只图解 Chronos-2 的结构。

## 在谱系中的位置

对照 [Moirai](moirai.md) 的“全部展平”。分位数损失也用于 [Toto 2.0](toto.md) 2.0 和 [TiRex](tirex.md)。

## 自测

q=0.9 时，低估和高估哪个惩罚更重？

<details>
<summary>参考答案</summary>

低估更重。低估时惩罚是 0.9 倍误差，高估时只有 0.1 倍，因此模型会把预测推到偏高的位置。

</details>

---

上一篇：[TimesFM](timesfm.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[Toto 2.0](toto.md)
