# iTransformer：把变量当成 Token

> **一句话**：把坐标轴倒过来，一个变量的整段历史是一个 Token，注意力用来看变量之间的关系。

- 家族：时间序列
- 时间：ICLR 2024
- 原文：[arXiv:2310.06625](https://arxiv.org/abs/2310.06625)

## 要解决什么问题

传统做法把同一时刻的所有变量揉成一个 Token，含义不同的量被混在一起，注意力图也难以解释。

## 图解

```mermaid
flowchart TB
    X["输入：T 个时刻 × F 个变量"] --> INV["转置"]
    INV --> V1["变量 1 的整段历史"] --> E1["Token 1"]
    INV --> V2["变量 2 的整段历史"] --> E2["Token 2"]
    INV --> VF["变量 F 的整段历史"] --> EF["Token F"]
    E1 & E2 & EF --> A["变量间自注意力<br/>谁和谁相关"]
    A --> F["FFN<br/>逐变量提炼时间模式"]
    F --> Y["每个变量各自输出未来"]
```

## 看图讲解

1. 每个变量的整条轨迹经一次线性映射变成一个向量。
2. 注意力矩阵是 F×F，直接反映变量之间的相关性。
3. 时间模式由 FFN 在每个 Token 内部处理。

## 注意

时间顺序被压进一次线性映射，细粒度的时间动态较弱。变量数很大时，F×F 注意力同样昂贵。

## 在谱系中的位置

与 [PatchTST](patchtst.md) 正好互补；[TimeXer](timexer.md) 尝试把两种 Token 放在同一个模型里。

## 自测

如果打乱变量的排列顺序，iTransformer 的预测会变吗？

<details>
<summary>参考答案</summary>

不会改变每个变量自己的预测，只是输出顺序跟着变。它没有给变量加位置编码，注意力对顺序不敏感。

</details>

---

上一篇：[PatchTST](patchtst.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[TimeMixer](timemixer.md)
