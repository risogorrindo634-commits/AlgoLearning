# NuFormer：金融行为基础模型

> **一句话**：把交易流水当作语言来预训练，再和表格模型融合，提升信用风险判断。

- 家族：用户行为
- 时间：2025；2.0 于 2026-12
- 原文：[1.0 arXiv:2507.23267](https://arxiv.org/html/2507.23267v3) · [2.0 arXiv:2612.30145](https://arxiv.org/html/2612.30145v1)

## 要解决什么问题

原始流水信息丰富但很长，表格特征精炼但丢了顺序。需要一种办法把两边都用上。

## 图解

```mermaid
flowchart TB
    TX["交易流水"] --> TOK["Token 化<br/>金额、日期、商户文本、事件年龄"]
    TOK --> BB
    subgraph BB["2.0 骨干，重复堆叠"]
        G1["Gated DeltaNet × 3"] --> A1["全注意力 × 1"]
    end
    TP["任务提示 Token"] --> BB
    BB --> L["α·下一 Token 损失<br/>+ β·任务损失"]
    BB --> EMB["冻结后导出用户向量"]
    TAB["表格特征"] --> DCN
    EMB --> DCN["后期融合：小型 DCNv2"]
    DCN --> Y["风险分数"]
    BB -.->|"蒸馏"| ST["Mini 学生模型"]
```

## 看图讲解

1. 金额、日期用专用 Token，商户描述用文本 Token，避免序列过长。
2. 三层线性注意力负责低成本记忆，一层全注意力负责精确回看。
3. 微调时同时保留语言建模损失和任务损失。
4. 冻结解码器后，用小网络融合序列向量和表格特征。

## 注意

2.0 报告的 +0.65 到 +4.36 个 AUC 百分点，是把 NuFormer 特征加入表格模型后的增益，不是序列单网直接胜过提升树。1.0 的消融里，仅用 Transformer（−2.83%）反而不如仅用表格网络（−0.96%），两者都以 LightGBM 为基准。1.0 还发现加入低价值数据源会挤占上下文并拉低效果。

## 在谱系中的位置

骨干来自 [线性注意力与 Gated DeltaNet](../00-foundations/linear-attention-deltanet.md)；融合思路可对照 [Alibaba LUM](lum.md)；事件目标设计可对照 [TAPES](tapes.md)。

## 自测

既然流水包含全部信息，为什么仍要融合表格特征？

<details>
<summary>参考答案</summary>

表格特征包含上下文窗口装不下的长期统计和外部信息，而且已经过提炼，标签有限时更容易利用。

</details>

---

上一篇：[Huawei GTS-LUM](gts-lum.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TAPES](tapes.md)
