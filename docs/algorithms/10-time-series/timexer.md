# TimeXer：区分主变量与外部变量

> **一句话**：要预测的变量看得细，辅助变量看得粗，再用一个全局 Token 把两边接起来。

- 家族：时间序列
- 时间：NeurIPS 2024
- 原文：[arXiv:2402.19072](https://arxiv.org/abs/2402.19072)

## 要解决什么问题

现实里我们常常只关心一个目标，例如电价，其余变量只是线索，例如天气。一视同仁会浪费算力，也会引入噪声。

## 图解

```mermaid
flowchart TB
    EN["内生变量<br/>（要预测的）"] --> PT["切 Patch<br/>多个时间 Token"]
    G["可学习全局 Token"] --> SA
    PT --> SA["自注意力<br/>Patch 与全局 Token 互看"]
    EX["外生变量<br/>（辅助线索）"] --> VT["每个变量压成<br/>1 个 Token"]
    SA --> G2["更新后的全局 Token"]
    G2 -->|"作为查询"| CA["交叉注意力"]
    VT -->|"作为键和值"| CA
    CA --> F["FFN，进入下一层"]
    SA --> F
    F --> Y["内生变量的未来"]
```

## 看图讲解

1. 内生变量切成 Patch，保留时间细节。
2. 每个外生变量只占一个 Token，因此长度不齐或缺测也能接入。
3. 全局 Token 先从 Patch 里汇总主变量的信息，再代表它去查询外生变量。

## 注意

全局 Token 是信息瓶颈，外生变量对具体某个时刻的影响只能间接传递。

## 在谱系中的位置

Patch 侧来自 [PatchTST](patchtst.md)，变量 Token 侧来自 [iTransformer](itransformer.md)。

## 自测

为什么不让每个 Patch 直接去查询外生变量？

<details>
<summary>参考答案</summary>

可以，但会增加计算量，也容易让每个时刻都去拟合外生变量的噪声。全局 Token 起到了过滤作用。

</details>

---

上一篇：[TimeMixer](timemixer.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TTM](ttm.md)
