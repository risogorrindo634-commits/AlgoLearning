# 时间序列：从“一个模型一份数据”到“一个模型预测一切”

这一族共 19 篇。主体的 11 篇分成两段，前 5 篇回答“一份数据上怎样预测得更准”，后 6 篇回答“怎样训练一个模型，直接用到没见过的数据上”。

另外几篇各有用处：[N-BEATS](nbeats.md) 用全连接层逐层减去已解释的部分；[DeepAR 与 TFT](deepar-tft.md) 给出范围，并用上已知的未来；[DLinear](dlinear.md) 用一层线性检验复杂模型是否真的有用；[MiniRocket 与 Hydra](minirocket.md) 处理另一类任务，给整段序列判类别；[时序分类的预训练模型](ts-classification.md)接着回答，分类任务能不能也用上预训练；[事件点过程](point-process.md)直接预测下一次事件何时发生；[不规则时间](irregular-time.md)处理记录时有时无的数据；[智能体做时序预测](agentic-forecasting.md)不提出新网络，而是调度前面这些模型。

## 五个必答题

读每一篇时，都可以拿这五个问题去问它。答案的组合几乎就是模型本身。

| 问题 | 可选的答案 | 在哪里讲透 |
| --- | --- | --- |
| 什么是一个 Token | 时间段、整个变量、离散的数值 | [PatchTST](patchtst.md)、[iTransformer](itransformer.md)、[Chronos](chronos.md) |
| 变量之间怎样交流 | 不交流、全部展平、分轴交替、按组、经全局 Token 中转 | [PatchTST](patchtst.md)、[Moirai](moirai.md)、[Toto 2.0](toto.md)、[Chronos](chronos.md)、[TimeXer](timexer.md) |
| 不同量级和频率怎样统一 | 实例归一化、arcsinh、多种 Patch、分辨率前缀 | [Toto 2.0](toto.md)、[Moirai](moirai.md)、[TTM](ttm.md) |
| 未来怎样生成 | 逐步抽样、逐段续写、把未来当成缺失一次补全，或从噪声生成整段 | [TimesFM](timesfm.md)、[Toto 2.0](toto.md)、[TiRex](tirex.md)、[Sundial](time-moe-sundial.md) |
| 输出一个数还是一个分布 | 点预测、参数分布、混合分布、分位数、生成样本 | [DeepAR 与 TFT](deepar-tft.md)、[Moirai](moirai.md)、[Chronos](chronos.md)、[Sundial](time-moe-sundial.md) |

## 各篇一览

| 模型 | 骨干 | Token | 跨变量 | 输出 | 能否零样本 |
| --- | --- | --- | --- | --- | --- |
| [MiniRocket 与 Hydra](minirocket.md) | 固定卷积 + 线性分类 | 无 | 随机组合通道 | 类别 | 否 |
| [MOMENT、MantisV2、TS2TabPFN](ts-classification.md) | Transformer，或固定卷积加 TabPFN | 时间段 | 无 | 类别 | 冻结骨干，只训练分类头 |
| [N-BEATS](nbeats.md) | 全连接 + 双重残差 | 无 | 无 | 点 | 否 |
| [DeepAR](deepar-tft.md) | LSTM | 每个时刻 | 无 | 参数分布，逐步采样 | 否 |
| [TFT](deepar-tft.md) | LSTM + 注意力 | 每个时刻 | 变量选择 | 分位数 | 否 |
| [DLinear](dlinear.md) | 线性层 | 无 | 无 | 点 | 否 |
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
| [Time-MoE](time-moe-sundial.md) | 因果 Transformer + 混合专家 | 每个时刻 | 无 | 点 | 是 |
| [Sundial](time-moe-sundial.md) | 因果 Transformer + 流匹配 | 时间段 | 无 | 生成样本 | 是 |

## 建议的阅读顺序

1. **先懂表示**：PatchTST → iTransformer。这两篇切 Token 的方向正好相反，之后所有模型都在两者之间选择或组合。
2. **再看先验**：TimeMixer、TimeXer。前者利用“趋势加季节”，后者利用“主变量与外部线索地位不同”。
3. **最后看通用模型**：TimesFM → Chronos → Toto 2.0 → TiRex 可以连着读，主线是怎样摆脱逐步续写。Moirai 与 TTM 分别代表“更灵活”和“更轻”。

## 三条反复出现的原则

- **训练的题目要像考试**。下游要补全一整段未来，就遮一整段来训练。TimesFM 的随机历史长度、Toto 的连续块掩码、TiRex 的缺失标记都在做这件事。
- **灵活性要用数据来换**。跨变量注意力、逐点展开外生变量，在数据少时常常输给更简单的做法。[PatchTST](patchtst.md) 和 [TimeXer](timexer.md) 的动图可以自己改变数据量来验证。
- **尺度问题先于结构问题**。一个尖峰就能让归一化失效，此时换任何骨干都没有用。

## 后一代模型正在变得相似

2024 年的几个通用模型各走各的路，到 2025、2026 年的版本，核心设计却明显收拢。下表对照了论文与官方源码：

| | 输入 | 归一化 | 未来怎样生成 | 输出 | 跨变量 |
| --- | --- | --- | --- | --- | --- |
| [Chronos](chronos.md) 1 → 3 | 数值词 → 16 点 Patch | 均值缩放 → 标准化加 arcsinh | 逐词采样 → 一次前向 | 采样 → 分位数，3 代保证不交叉 | 无 → 分组注意力，3 代加相位 |
| [TimesFM](timesfm.md) 1 → 3 | 32 点 Patch | 首段统计量 → 滚动统计量 | 逐段续写 → 一次前向加拼接 | 点 → 9 个分位数 | 无 → 变量注意力 |
| [Moirai](moirai.md) 1 → 2 | 5 种 Patch → 1 种 | 标准化 | 占位补全 → 因果 | 混合分布 → 9 个分位数 | Any-variate，保留 |
| [Toto](toto.md) 1 → 2 | 64 点 → 32 点 Patch | 因果标准化 → 加 arcsinh | 逐段续写 → 一次前向 | 学生 t 混合 → 9 个分位数 | 分轴注意力，保留 |

共同的方向是：**单一长度的 Patch、分位数损失、把未来当成缺失一次补全、支持多变量**。似然损失和逐步续写是被放弃得最彻底的两样，原因分别见 [Toto 2.0](toto.md) 的梯度分析和 [TimesFM](timesfm.md) 的误差累积。自己从零搭建时，可以直接从这个交集出发。

## 自己做实验时的几个数量级

每篇都附有可运行的消融实验。放在一起看，各种改动的影响相差悬殊：

| 改动 | 误差变化 | 出处 |
| --- | --- | --- |
| 有用的外生变量，用与不用 | 约 6 倍 | [TimeXer](timexer.md) |
| 预训练覆盖目标分辨率，有与没有 | 约 5 倍 | [TTM](ttm.md) |
| 历史够不够覆盖一个周期 | 约 3 倍 | [PatchTST](patchtst.md) |
| 学习率随宽度调整，做与不做 | 约 4 倍 | [Toto 2.0](toto.md) |
| 变量无关时仍然混合通道 | 约 30% | [PatchTST](patchtst.md) |
| 换一种外生变量的接法 | 2%–8% | [TimeXer](timexer.md) |
| 门控、自适应 Patch、sLSTM 换 LSTM | 0–3% | [TTM](ttm.md)、[TiRex](tirex.md) |

这些数字来自小规模合成数据，具体数值不能外推，但排序值得记住：**先保证信息在输入里，再保证训练稳定，最后才轮到结构细节**。

## 看榜单时要小心什么

1. **历史窗口是否相同**。有的论文给自己更长的历史，差距里有一部分来自窗口。
2. **是否存在训练数据重叠**。零样本模型的预训练语料可能包含评测集，或包含同源的数据。
3. **有没有简单基线**。至少应与“重复上一个周期”和线性模型比较。
4. **谁来报告**。本族后几篇的不少数字是作者自报，文中已经注明。

## 用在用户行为上

用户周面板的特点是：时间短（十几步）、列很多（几百列）、大量为零。因此直接照搬长序列模型往往不合适。可以借鉴的是局部做法：分位数损失、arcsinh、连续块掩码、分轴注意力。具体的用户行为模型见用户行为一族，例如 [PinnerFormer](../30-user-behavior/pinnerformer.md) 和 [TAPES](../30-user-behavior/tapes.md)。

[返回目录](../../../README.md)
