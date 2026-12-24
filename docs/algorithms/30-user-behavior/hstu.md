# HSTU 与 ULTRA-HSTU：生成式序列转导

> **一句话**：去掉注意力里的 Softmax，保留“匹配了多少次”的强度，再用门控做特征交叉。

- 家族：用户行为
- 时间：ICML 2024；2026-02
- 原文：[arXiv:2402.17152](https://arxiv.org/abs/2402.17152) · [ULTRA-HSTU arXiv:2602.16986](https://arxiv.org/html/2602.16986)

## 要解决什么问题

Softmax 让权重和恒为 1，于是“看过 1 次同类内容”和“看过 100 次”得到的结果差不多，但这个次数恰恰代表偏好强度。

## 图解

```mermaid
flowchart TB
    X["行为序列"] --> N["归一化"]
    N --> P["一次线性投影 + SiLU<br/>拆成 U、V、Q、K"]
    P --> S["QKᵀ + 相对时间/位置偏置"]
    S --> A["SiLU<br/>（不做 Softmax）"]
    A --> AV["与 V 相乘后归一化"]
    P --> G["门控 U"]
    AV --> M["U ⊙ 结果"]
    G --> M
    M --> O["线性 + 残差"]
```

## 看图讲解

1. 用 SiLU 替代 Softmax，权重不再强制归一，匹配越多总和越大。
2. U 与注意力结果逐元素相乘，相当于显式做特征交叉，因此可以省掉独立的 FFN。
3. 相对偏置融入时间间隔信息。
4. ULTRA-HSTU 把动作嵌入直接加到物品嵌入上，序列减半；再用局部窗口加全局窗口的稀疏注意力，并让深层只处理较近的历史。

## 关键公式

```math
\mathrm{out} = U \odot \mathrm{Norm}\big(\mathrm{SiLU}(QK^\top + B)\,V\big)
```

## 注意

去掉 Softmax 后数值范围不受控，归一化的位置很重要。

## 在谱系中的位置

是 [Transformer 与自注意力](../00-foundations/transformer.md) 的变体；工业对照见 [Alibaba LUM](lum.md)、[OneTrans](onetrans.md)。

## 自测

把同一段行为历史重复一遍，Softmax 注意力和 HSTU 的输出分别会怎么变？

<details>
<summary>参考答案</summary>

Softmax 的权重会重新归一，忽略位置偏置时输出基本不变。HSTU 的求和会随匹配次数增大，但后面的归一化会抵消一部分幅度。

</details>

---

上一篇：[PinnerFormer](pinnerformer.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[Alibaba LUM](lum.md)
