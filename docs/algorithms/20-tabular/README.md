# 表格学习：怎样在提升树的主场上赢一次

表格数据的列含义各异、量纲不同、规律常带台阶，样本也往往不多。[GBDT](../00-foundations/gbdt.md) 天生适应这些特点，神经网络则需要一项一项补课。这一族的 8 篇就是补课清单。

## 每一篇补的是哪一课

| 提升树的长处 | 神经网络的短板 | 补救办法 | 在哪里讲透 |
| --- | --- | --- | --- |
| 切分点天然表达台阶 | 偏爱平滑函数 | 数值嵌入 | [PLE 与 PLR](numerical-embeddings.md) |
| 只看大小顺序，不怕极端值 | 对尺度敏感 | 稳健缩放加平滑截断 | [RealMLP](realmlp.md) |
| 自动忽略无用列 | 无用列会带来噪声 | 可学习的缩放层 | [RealMLP](realmlp.md) |
| 几百棵树相加，方差小 | 单个模型方差大 | 共享权重的集成 | [TabM](tabm.md) |
| 叶子内取平均，等于局部投票 | 参数固定后不再参考样本 | 可学习的近邻 | [ModernNCA](modernnca.md) |
| 切分时自动考虑列与列的条件关系 | 第一层就把所有列混在一起 | 一列一个 Token，用注意力交互 | [FT-Transformer](ft-transformer.md) |
| 默认参数就很好用 | 需要调参 | 预训练，拿来即用 | [TabPFN](tabpfn.md)、[TabICL](tabicl.md) |

还有一课是树和网络都要补的：规律会随时间改变，见[时间漂移下的表格学习](temporal-shift.md)。

## 三条路线

```mermaid
flowchart LR
    G["目标：追上提升树"] --> A["把单个网络做好"]
    G --> B["参考其他样本"]
    G --> C["跨数据集预训练"]
    A --> A1["PLE 与 PLR<br/>改输入"]
    A --> A2["RealMLP<br/>改训练配方"]
    A --> A3["TabM<br/>改成集成"]
    B --> B1["ModernNCA<br/>距离学出来"]
    C --> C1["TabPFN<br/>单元格级注意力"]
    C1 --> C2["TabICL<br/>先压成行"]
    B1 -.->|"注意力就是软近邻"| C1
```

虚线值得留意：TabPFN 的跨行注意力与 ModernNCA 的加权投票形式相同，区别在于“怎样量距离”是在你的数据上学，还是在大量合成数据上预先学好。

## 怎么选

| 你的情况 | 先试 |
| --- | --- |
| 几千行，想马上得到强基线 | [TabPFN](tabpfn.md) 或 [TabICL](tabicl.md) |
| 几万到几百万行，独立训练 | [GBDT](../00-foundations/gbdt.md) 与 [TabM](tabm.md) 都跑，再做集成 |
| 要与序列、图像等一起端到端训练 | [PLE 与 PLR](numerical-embeddings.md) 加 [TabM](tabm.md) 的输出头 |
| 数据按时间切分，规律会变 | [GBDT](../00-foundations/gbdt.md) 与带数值嵌入的 MLP；谨慎使用近邻类方法 |
| 需要解释“为什么这样预测” | [ModernNCA](modernnca.md) 可以直接列出依据的邻居 |

## 看结论时要注意评测方式

- 多数论文在独立同分布的随机切分上比较。[TabReD](https://arxiv.org/html/2406.19380v4) 改用按时间切分的工业数据后，不少方法的优势消失，留下来的主要是提升树和带数值嵌入的 MLP。
- 单模型比较与集成后比较，名次会变。[TabArena](https://arxiv.org/pdf/2506.16791) 分别报告了两种。
- 预训练模型的成绩要确认适用规模和权重许可。

[返回目录](../../../README.md)
