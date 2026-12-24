# OneRec 与 PinRec：生成式推荐

> **一句话**：不再一层层筛选，直接由模型生成推荐结果，还能指定想要的效果。

- 家族：用户行为
- 时间：2025
- 原文：[OneRec arXiv:2502.18965](https://arxiv.org/abs/2502.18965) · [PinRec arXiv:2504.10507](https://arxiv.org/abs/2504.10507)

## 要解决什么问题

召回、粗排、精排各自优化，目标不一致，前面漏掉的内容后面补不回来。

## 图解

```mermaid
flowchart LR
    subgraph A["OneRec"]
        H1["用户历史"] --> EN["编码器"]
        EN --> DE["解码器<br/>稀疏 MoE"]
        DE --> SS["一次生成整个会话列表"]
        SS --> RM["奖励模型打分"]
        RM --> DPO["挑出好坏样本做 DPO"]
        DPO --> DE
    end
    subgraph B["PinRec"]
        H2["跨场景历史"] --> TR["Transformer"]
        OC["期望结果<br/>例：更多保存"] --> TR
        TR --> G["生成用于检索的表示"]
    end
```

## 看图讲解

1. OneRec 以会话为单位生成一组内容，而不是逐个拼接。
2. 用户每次只看到一个列表，得不到天然的好坏对比，所以训练奖励模型来模拟。
3. PinRec 把“希望得到的结果”作为条件输入，不同场景可以调整侧重点。

## 注意

生成式方案工程改动大。对流失预测这类判别任务，更有参考价值的是条件控制的思想。

## 在谱系中的位置

前置见 [HSTU 与 ULTRA-HSTU](hstu.md)；条件提问的思路可对照 [Alibaba LUM](lum.md)。

## 自测

奖励模型如果有偏差，DPO 会放大还是纠正它？

<details>
<summary>参考答案</summary>

会放大。DPO 只会朝奖励模型偏好的方向优化，所以奖励模型需要不断用真实反馈校准。

</details>

---

上一篇：[时间间隔编码与目标解耦（TIN / TdPE）](time-interval.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[CoLES 与 MLEM](coles-mlem.md)
