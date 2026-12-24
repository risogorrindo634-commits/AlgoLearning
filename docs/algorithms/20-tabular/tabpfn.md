# TabPFN：不训练就能预测的表格模型

> **一句话**：在海量合成表格上学会“看训练集猜测试集”，遇到新表直接前向一次。

- 家族：表格学习
- 时间：2022；v2 发表于 Nature 2025
- 原文：[v1 arXiv:2207.01848](https://arxiv.org/abs/2207.01848) · [2.5 报告](https://storage.googleapis.com/prior-labs-tabpfn-public/reports/TabPFN_2_5_tech_report.pdf)

## 要解决什么问题

小表格样本少，每次从头训练和调参既费时又容易过拟合。

## 图解

```mermaid
flowchart TB
    subgraph PRE["预训练（只做一次）"]
        SCM["随机生成因果结构"] --> SYN["采样出合成表格"]
        SYN --> TASK["切成训练行 / 测试行"]
        TASK --> LEARN["学习预测测试行标签"]
    end
    LEARN --> M["固定权重"]
    subgraph USE["使用"]
        TR["你的训练行 + 标签"] --> F
        TE["你的测试行"] --> F["一次前向"]
    end
    M --> F
    F --> AT["双轴注意力<br/>同行看各列，同列看各行"]
    AT --> Y["预测分布"]
```

## 看图讲解

1. 预训练从结构因果模型里随机生成大量小数据集，没有用到真实表格。
2. v2 中每个单元格是一个 Token，注意力在列方向和行方向交替。
3. 测试行只能看训练行，测试行之间互不可见。

## 注意

这里没有梯度更新，“学习”发生在前向过程中，所以叫上下文学习。计算量随行数和列数上升，大表受限。

## 在谱系中的位置

[TabICL](tabicl.md) 针对规模问题改了结构。

## 自测

合成数据的生成方式如果和真实业务差别很大，会发生什么？

<details>
<summary>参考答案</summary>

模型的先验与真实规律不符，零样本预测会变差，这时微调或换用在本数据上训练的模型更合适。

</details>

---

上一篇：[ModernNCA](modernnca.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TabICL](tabicl.md)
