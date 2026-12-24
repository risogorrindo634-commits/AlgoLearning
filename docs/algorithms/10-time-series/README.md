# 时间序列：从“一个模型一份数据”到“一个模型预测一切”

这一族的 10 篇分成两段。前 5 篇回答“一份数据上怎样预测得更准”，后 5 篇回答“怎样训练一个模型，直接用到没见过的数据上”。

## 五个必答题

读每一篇时，都可以拿这五个问题去问它。答案的组合几乎就是模型本身。

| 问题 | 可选的答案 | 在哪里讲透 |
| --- | --- | --- |
| 什么是一个 Token | 时间段、整个变量、离散的数值 | [PatchTST](patchtst.md)、[iTransformer](itransformer.md)、[Chronos](chronos.md) |
| 变量之间怎样交流 | 不交流、全部展平、分轴交替、按组、经全局 Token 中转 | [PatchTST](patchtst.md)、[Moirai](moirai.md)、[Toto 2.0](toto.md)、[Chronos](chronos.md)、[TimeXer](timexer.md) |
| 不同量级和频率怎样统一 | 实例归一化、arcsinh、多种 Patch、分辨率前缀 | [Toto 2.0](toto.md)、[Moirai](moirai.md)、[TTM](ttm.md) |
| 未来怎样生成 | 逐段续写，或把未来当成缺失一次补全 | [TimesFM](timesfm.md)、[Toto 2.0](toto.md)、[TiRex](tirex.md) |
| 输出一个数还是一个分布 | 点预测、混合分布、分位数 | [Moirai](moirai.md)、[Chronos](chronos.md) |

## 各篇一览

| 模型 | 骨干 | Token | 跨变量 | 输出 | 能否零样本 |
| --- | --- | --- | --- | --- | --- |
| [PatchTST](patchtst.md) | Transformer | 时间段 | 无 | 点 | 否 |
| [iTransformer](itransformer.md) | Transformer | 变量 | 注意力 | 点 | 否 |
| [TimeMixer](timemixer.md) | MLP | 多尺度序列 | 可选 | 点 | 否 |
| [TimeXer](timexer.md) | Transformer | 时间段加变量 | 全局 Token | 点 | 否 |
| [TTM](ttm.md) | MLP | 时间段 | 微调时打开 | 点 | 是 |
| [Moirai](moirai.md) | Transformer | 时间段 | 全部展平 | 混合分布 | 是 |
| [TimesFM](timesfm.md) | 因果 Transformer | 时间段 | 1.0 无，3.0 有 | 点，3.0 为分位数 | 是 |
| [Chronos 系列](chronos.md) | T5，后改为 Patch 编码器 | 数值词，后改为时间段 | 分组注意力 | 采样，后改为分位数 | 是 |
| [Toto 2.0](toto.md) | 因果 Transformer | 时间段 | 分轴交替 | 分位数 | 是 |
| [TiRex](tirex.md) | sLSTM | 时间段 | 无 | 分位数 | 是 |

## 建议的阅读顺序

1. **先懂表示**：PatchTST → iTransformer。这两篇切 Token 的方向正好相反，之后所有模型都在两者之间选择或组合。
2. **再看先验**：TimeMixer、TimeXer。前者利用“趋势加季节”，后者利用“主变量与外部线索地位不同”。
3. **最后看通用模型**：TimesFM → Chronos → Toto 2.0 → TiRex 可以连着读，主线是怎样摆脱逐步续写。Moirai 与 TTM 分别代表“更灵活”和“更轻”。

## 三条反复出现的原则

- **训练的题目要像考试**。下游要补全一整段未来，就遮一整段来训练。TimesFM 的随机历史长度、Toto 的连续块掩码、TiRex 的缺失标记都在做这件事。
- **灵活性要用数据来换**。跨变量注意力、逐点展开外生变量，在数据少时常常输给更简单的做法。[PatchTST](patchtst.md) 和 [TimeXer](timexer.md) 的动图可以自己改变数据量来验证。
- **尺度问题先于结构问题**。一个尖峰就能让归一化失效，此时换任何骨干都没有用。

## 看榜单时要小心什么

1. **历史窗口是否相同**。有的论文给自己更长的历史，差距里有一部分来自窗口。
2. **是否存在训练数据重叠**。零样本模型的预训练语料可能包含评测集，或包含同源的数据。
3. **有没有简单基线**。至少应与“重复上一个周期”和线性模型比较。
4. **谁来报告**。本族后几篇的不少数字是作者自报，文中已经注明。

## 用在用户行为上

用户周面板的特点是：时间短（十几步）、列很多（几百列）、大量为零。因此直接照搬长序列模型往往不合适。可以借鉴的是局部做法：分位数损失、arcsinh、连续块掩码、分轴注意力。具体的用户行为模型见用户行为一族，例如 [PinnerFormer](../30-user-behavior/pinnerformer.md) 和 [TAPES](../30-user-behavior/tapes.md)。

[返回目录](../../../README.md)
