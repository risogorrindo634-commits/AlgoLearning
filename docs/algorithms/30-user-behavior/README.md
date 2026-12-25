# 用户行为：从一串点击到一个可用的用户表示

这一族的 24 篇大多来自工业系统，论文里结构、工程和业务目标混在一起。拆开来看，它们都在回答八个问题中的一两个。

两条主线是理解其余各篇的起点：[SASRec 主线](sasrec.md)问“下一个会是什么”，[DIN → SIM → TWIN](din-sim.md) 问“这一个会不会点”。

## 八个问题

| 问题 | 关键矛盾 | 在哪里讲透 |
| --- | --- | --- |
| 预训练时预测什么 | 预测下一步容易，但学到的东西过期快 | [PinnerFormer](pinnerformer.md)、[TAPES](tapes.md)、[CoLES 与 MLEM](coles-mlem.md) |
| 历史怎样读 | 次数、时间远近、历史长短都是信息，标准注意力会丢掉一部分 | [HSTU](hstu.md)、[时间间隔编码](time-interval.md)、[LAIN](lain.md) |
| 历史很长怎样算得起 | 上万条行为逐条计算来不及，截断又会丢信息 | [DIN → SIM → TWIN](din-sim.md)、[LONGER 与 HyFormer](longer-hyformer.md) |
| 异质特征怎样混 | 年龄与视频标签没有共同的语义空间 | [DCN V2](dcn-v2.md)、[RankMixer](rankmixer.md)、[FAT](fat.md)、[OneTrans](onetrans.md) |
| 大模型怎样用起来 | 效果随规模增长，线上延迟却不能增长 | [LUM](lum.md)、[NuFormer](nuformer.md)、[PRAGMA](pragma.md)、[规模规律](scaling-laws.md) |
| 内容和行为怎样编号 | 上亿个随机编号学不过来 | [TIGER](tiger.md)、[GTS-LUM](gts-lum.md)、[OneRec 与 PinRec](generative-rec.md) |
| 大语言模型与扩散模型怎样做推荐 | 懂文字却不懂用户，能生成却未必真实存在 | [HLLM](hllm.md)、[语言模型直接推荐](llm-rec.md)、[扩散模型做推荐](diffusion-rec.md) |
| 用户值多少钱 | 大多数人是 0，少数人极高 | [ZILN](ziln.md) |

## 一条数据的旅程

```mermaid
flowchart LR
    E["原始事件"] --> T["变成 Token<br/>GTS-LUM、NuFormer"]
    T --> S["序列骨干<br/>HSTU、OneTrans"]
    TI["时间间隔、历史长度<br/>TIN、LAIN"] -.-> S
    G["训练目标<br/>PinnerFormer、TAPES、CoLES"] -.-> S
    S --> U["用户向量"]
    U --> M["与表格特征混合<br/>RankMixer、FAT"]
    U --> C["缓存后供下游使用<br/>LUM、SUM"]
    M --> Y["预测或排序"]
    C --> Y
    S --> R["直接生成推荐<br/>OneRec、PinRec"]
```

## 容易混淆的几对

| 对比 | 差别 |
| --- | --- |
| [PinnerFormer](pinnerformer.md) 与 [CoLES](coles-mlem.md) | 前者预测未来，保留动态；后者识别同一个人，抹掉动态 |
| [RankMixer](rankmixer.md) 与 [FAT](fat.md) | 都给不同特征不同参数，前者去掉注意力，后者改造注意力 |
| [OneTrans](onetrans.md) 与 [GTS-LUM](gts-lum.md) | 前者把候选放在历史之后以便缓存，后者放在最前以便带着问题读历史 |
| [LUM](lum.md) 与 [OneRec](generative-rec.md) | 前者的大模型只产出特征，后者直接产出推荐列表 |
| [HLLM](hllm.md) 与 [语言模型直接推荐](llm-rec.md) | 前者把语言模型当编码器，输出向量；后者让它直接写出商品编号 |
| [TIGER](tiger.md) 与 [扩散模型做推荐](diffusion-rec.md) | 前者从左到右逐位写编号，后者可以先写最有把握的一位 |
| [HSTU](hstu.md) 与 [LAIN](lain.md) | 前者保留“匹配了多少次”，后者按历史长度调整注意力的尖锐程度 |

## 把各篇的小实验放在一起看

每篇的“关键参数实验”都用几十到几百行代码在合成数据上跑出。结论只在各自的设定里成立，但放在一起能看出几条共同规律：

| 问题 | 小实验的结果 | 出处 |
| --- | --- | --- |
| 目标选错会怎样 | 换类别频率任务上，预训练后的 AUC 0.516，低于随机编码器的 0.686 | [TAPES](tapes.md) |
| 对比学习丢掉什么 | 顺序习惯一项，默认设置（0.597）不如不训练（0.624） | [CoLES](coles-mlem.md) |
| 时间要不要单独编码 | 只用位置 0.638，只用时间间隔 0.888 | [TIN](time-interval.md) |
| Softmax 会不会数数 | 长度放大到 4 倍，次数误差 18.6 对 1.0 | [HSTU](hstu.md) |
| 多条序列怎样合并 | 按时间交错 0.783，按类型排列 0.767 | [OneTrans](onetrans.md) |
| 特征混合用什么办法 | 必须有混合（0.925 对 0.739），用转置还是注意力差别不到 0.001 | [RankMixer](rankmixer.md) |
| 负样本要不要校正 | 召回 0.053 到 0.204，但推荐变得更集中 | [PinnerFormer](pinnerformer.md) |
| 序列与表格怎样融合 | 任何融合都胜过单路，联合只比后期融合高 0.007 | [NuFormer](nuformer.md) |

**与论文不一致的地方**也写在各篇里，例如目标放在序列最前（GTS-LUM）、间隔取 0.5（CoLES）、超网络在数据少时更好（FAT），在小实验里都没有复现。原因多半是任务太简单、模型太小，但也提醒我们：换数据时，这些选择都要重新验证。

## 建议的阅读顺序

0. **先读起点**：SASRec 主线 → DIN → SIM → TWIN。
1. **先懂目标**：PinnerFormer → CoLES 与 MLEM → TAPES。目标决定表示里留下什么，比结构更根本。
2. **再看怎样读历史**：时间间隔编码 → HSTU → LAIN。
3. **然后看怎样融合**：DCN V2 → RankMixer → FAT → OneTrans。
4. **最后看怎样落地**：NuFormer → PRAGMA → LUM → 规模规律。语义编号按 TIGER → GTS-LUM → 生成式推荐的顺序读。需要预测消费金额时读 ZILN。

## 用于流失或衰减预测时

- **沉默也是信号**。以“下一个事件”为单位的目标看不见没有发生的事，要按固定时间窗设计目标。
- **看增益要问清楚基准**。NuFormer 的提升来自与表格模型融合，单独的序列模型并没有胜过提升树。
- **按人群分组评测**。历史长短、活跃程度不同的人，最优的设置可能相反。
- **先防泄漏**。预测时点之后才知道的统计量、正样本窗口、批内负样本，都可能带入未来信息。

[返回目录](../../../README.md)
