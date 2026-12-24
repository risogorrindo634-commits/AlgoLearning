# 基础构件：后面所有算法的共同语言

这一族的 9 篇不是一条单线，而是四个问题各自的答案。后面各篇几乎都在组合或修改它们。

| 问题 | 答案 | 核心机制 | 后面在哪里用到 |
| --- | --- | --- | --- |
| 表格数据怎样学得又准又稳 | [GBDT](gbdt.md)、[XGBoost](xgboost.md)、[LightGBM](lightgbm.md)、[CatBoost](catboost.md) | 逐棵树拟合负梯度 | 所有表格网络的对手 |
| 序列中的信息怎样远距离流动 | [Transformer](transformer.md) | 按相关度加权取回 | 时间序列、用户行为、世界模型 |
| 历史很长时怎样省下来 | [线性注意力与 Gated DeltaNet](linear-attention-deltanet.md)、[Mamba 与 xLSTM](mamba-xlstm.md) | 固定大小、可改写的状态 | NuFormer、TiRex |
| 一个网络怎样当多个用 | [BatchEnsemble](batchensemble.md) | 共享权重加秩 1 扰动 | TabM |
| 没有标签时学什么 | [自监督三大范式](ssl-paradigms.md) | 对比、重建、潜空间预测 | 自监督与世界模型两族 |

## 建议的阅读顺序

1. **提升树线**：GBDT → XGBoost → LightGBM → CatBoost。先懂“为什么拟合负梯度”，再懂“怎样更准”，最后懂“怎样更快、怎样防泄漏”。
2. **序列线**：Transformer → 线性注意力与 Gated DeltaNet → Mamba 与 xLSTM。第二篇从第一篇去掉 Softmax 开始推导，第三篇从循环网络一侧走到相近的地方。
3. **训练线**：BatchEnsemble → 自监督三大范式。前者讲降低方差，后者讲怎样利用无标签数据。

## 四条反复出现的原则

- **偏差与方差**。提升降低偏差，集成降低方差。看到任何“多个模型相加”，先问它在降低哪一个。
- **自己的答案不能进入自己的输入**。CatBoost 的有序编码、Transformer 的因果掩码、JEPA 的停止梯度，防的是同一类问题。
- **固定容量必有取舍**。线性注意力的状态、直方图的箱、有限的叶子数，都在决定“忘掉什么”。
- **先设对照再谈提升**。没有调过参的提升树和随机编码器这两个对照，多数“新方法更好”的结论都不可靠。

## 动手方式

每篇都有可交互动图和可以直接运行的代码。依赖为 `numpy`、`torch`、`scikit-learn`、`pandas`，对照官方库时还需要 `xgboost`、`lightgbm`、`catboost`。所有代码在普通 CPU 上几十秒内可以跑完。

[返回目录](../../../README.md)
