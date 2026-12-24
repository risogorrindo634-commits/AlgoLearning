# MTS-JEPA 与按间隔条件化的 T-JEPA

> **一句话**：在潜空间里预测“下一段时间”，一个同时看粗细两种粒度，一个可以指定跳过多长时间。

- 家族：自监督
- 时间：2026
- 原文：[MTS-JEPA arXiv:2602.04643](https://arxiv.org/html/2602.04643v1) · [遥感 T-JEPA arXiv:2610.05731](https://arxiv.org/html/2610.05731v1)

## 要解决什么问题

异常来临前，细节变化和整体趋势都可能是信号。观测间隔还常常不均匀。

## 图解

```mermaid
flowchart LR
    subgraph A["MTS-JEPA"]
        W1["当前窗口（细）"] --> OE["在线编码器"]
        W2["下一窗口<br/>（细 + 粗）"] --> TE["目标编码器 EMA"]
        OE --> CB["软码本<br/>128 个原型"]
        CB --> PF["细粒度预测"]
        CB --> PC["粗粒度预测"]
        TE --> KL["比较码字分布<br/>KL 散度"]
        PF & PC --> KL
    end
    subgraph B["遥感 T-JEPA"]
        SI["时刻 i 的影像"] --> E2["编码器"]
        DT["间隔 Δt"] --> AD["AdaLN 调制预测器"]
        E2 --> AD
        AD --> ZJ["时刻 j 的潜表示"]
    end
```

## 看图讲解

1. MTS-JEPA 把每段表示成对原型的软分配，再预测下一窗口的分配。
2. 粗粒度分支给出整个窗口的概括，细粒度分支逐段预测。
3. 遥感 T-JEPA 把间隔天数编码后调制预测器，同一个模型可以预测不同时间跨度。

## 注意

MTS-JEPA 靠码本、熵约束、重建损失和 EMA 防坍塌，并没有使用 SIGReg，任务是异常预测。第二篇的数据是卫星影像，迁移到用户行为只是思路借鉴。

## 在谱系中的位置

与 [LeJEPA 与 SIGReg](lejepa.md) 的防坍塌方式对照；条件预测的完整形态是 [LeWorldModel](../50-world-models/leworldmodel.md)。

## 自测

打乱 Δt 后预测准确率大跌，说明模型学到了什么？

<details>
<summary>参考答案</summary>

模型确实在用间隔信息决定“往前推多远”，学到了随时间变化的转移，而不只是静态相似度。

</details>

---

上一篇：[T-JEPA](t-jepa.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[LeJEPA 与 SIGReg](lejepa.md)
