# RevIN 与 SAN：先归一化，再还原

> **一句话**：把每条序列自己的均值和波动先拿走，让模型只学形状，最后再加回来。

- 家族：优化、漂移与迁移
- 时间：ICLR 2022；NeurIPS 2023
- 原文：[RevIN（OpenReview）](https://openreview.net/forum?id=cGDAkQo1C0p) · [SAN 论文](https://papers.neurips.cc/paper_files/paper/2023/file/2e19dab94882bc95ed094c4399cfda02-Paper-Conference.pdf)

## 要解决什么问题

训练时平均值是 100，上线后变成 200，模型就会失灵。这种分布漂移在时间序列里非常普遍。

## 图解

```mermaid
flowchart LR
    subgraph A["RevIN"]
        X["历史"] --> S["计算该序列的均值、标准差"]
        X --> N["归一化"]
        S --> N
        N --> M["预测模型"]
        M --> D["反归一化"]
        S -->|"原样使用"| D
        D --> Y["预测"]
    end
    subgraph B["SAN 的改动"]
        X2["历史切成多段"] --> S2["每段各自的统计量"]
        S2 --> SP["小网络预测<br/>未来各段的统计量"]
        SP --> D2["用预测的统计量还原"]
    end
```

## 看图讲解

1. RevIN 对每条样本单独归一化，输出时用同一组统计量还原。
2. 它假设未来的均值和过去一样，趋势明显时不成立。
3. SAN 改为分段统计，并专门预测未来的均值和波动。

## 注意

归一化会抹掉绝对水平。如果任务依赖“是否超过 20 次”这类阈值，要把绝对值另外保留一路输入。

## 在谱系中的位置

被许多时序模型采用，见 [PatchTST](../10-time-series/patchtst.md)、[TimesFM](../10-time-series/timesfm.md)；与 [PLE 与 PLR](../20-tabular/numerical-embeddings.md) 处理的是不同问题。

## 自测

两位用户的曲线形状相同，但一位的数值是另一位的 100 倍，RevIN 之后模型还能区分吗？

<details>
<summary>参考答案</summary>

不能，归一化后两条曲线完全相同。需要把均值和标准差或原始水平作为额外特征输入。

</details>

---

上一篇：[LeWorldModel](../50-world-models/leworldmodel.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[LP-FT](lp-ft.md)
