# 用户模型的规模规律：LLaTTE、Densing Law 与 SUM

> **一句话**：用户模型也能靠规模变强，前提是输入信息够丰富，并且系统扛得住。

- 家族：用户行为
- 时间：2023 – 2026
- 原文：[LLaTTE arXiv:2601.20083](https://arxiv.org/abs/2601.20083) · [Densing Law arXiv:2608.23392](https://arxiv.org/html/2608.23392) · [SUM arXiv:2311.09544](https://arxiv.org/abs/2311.09544)

## 要解决什么问题

直接把层数加深常常没有收益。需要弄清楚是哪一环先到瓶颈。

## 图解

```mermaid
flowchart TB
    Q["想把模型做大"] --> I{"输入有语义特征吗"}
    I -->|"没有"| I0["先补信息<br/>LLaTTE：语义特征是扩展的前提"]
    I -->|"有"| D{"数据和 Token 容量匹配吗"}
    D -->|"不匹配"| D0["调整词表与编码长度<br/>Densing Law / ALGN"]
    D -->|"匹配"| S{"线上延迟够吗"}
    S -->|"不够"| S0["大模型异步算用户向量<br/>下游直接取用：SUM、LLaTTE"]
    S -->|"够"| G["再加深加宽"]
```

## 看图讲解

1. LLaTTE 发现序列模型遵循幂律增长，但语义特征是前提。
2. Densing Law 指出最小够用的 Token 容量随数据规模按幂律增长，ALGN 据此为每个用户选择不同的编码长度。
3. SUM 由少数上游大模型产出用户向量，供数百个下游模型复用。

## 关键公式

```math
\ln C^*(s) = \beta + \alpha \ln(s / s_0)
```

## 注意

Densing Law 实验里，约 3000 万用户、60 天、2 亿参数之后收益明显变小。这些数字只对该论文的数据成立。

## 在谱系中的位置

反例可看 [TTM](../10-time-series/ttm.md) 的小模型路线。

## 自测

训练损失还在下降，下游效果却不动了，说明什么？

<details>
<summary>参考答案</summary>

模型还在拟合预训练任务，但多学到的内容与下游无关。应检查目标、数据和信息量，而不是继续加参数。

</details>

---

上一篇：[CoLES 与 MLEM](coles-mlem.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TimeMAE](../40-self-supervised/timemae.md)
