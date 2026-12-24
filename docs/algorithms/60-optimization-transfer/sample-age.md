# Sample Age：把样本新旧当作输入

> **一句话**：训练时告诉模型这条样本有多旧，预测时统一填 0，表示“就按现在来”。

- 家族：优化、漂移与迁移
- 时间：RecSys 2016
- 原文：[Google Research 页面](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/)

## 要解决什么问题

训练集横跨很长时间，模型会学到整段时期的平均规律，而线上需要的是当下的规律。

## 图解

```mermaid
flowchart LR
    subgraph TR["训练"]
        S["样本特征"] --> M["模型"]
        AG["样本年龄<br/>= 训练截止 - 样本时间"] --> M
        M --> L["学到规律<br/>如何随时间变化"]
    end
    subgraph IN["推理"]
        X["新样本特征"] --> M2["同一模型"]
        Z["年龄固定为 0"] --> M2
        M2 --> Y["按最新规律预测"]
    end
    L --> M2
```

## 看图讲解

1. 旧样本带较大的年龄值，新样本接近 0。
2. 模型把随时间变化的部分归因到年龄上，而不是混进其他特征。
3. 推理时设为 0，相当于站在训练窗口的末尾。

## 注意

它只能外推到训练截止附近，对突发变化无能为力。源文档把它建议给多窗口训练，属于待验证的假设。

## 在谱系中的位置

与 [LAIN](../30-user-behavior/lain.md) 同为条件化方法；处理漂移的另一条路是 [RevIN 与 SAN](revin-san.md)。

## 自测

如果所有训练样本来自同一天，这个特征还有用吗？

<details>
<summary>参考答案</summary>

没有用。年龄是常数，模型无法从中学到任何随时间变化的规律。

</details>

---

上一篇：[DeepHit](deephit.md) ｜ [返回目录](../../../README.md)
