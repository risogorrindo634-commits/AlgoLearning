# AlgoLearning

记录算法学习过程的仓库。主线是“如何从历史数据预测用户未来行为”，覆盖时间序列、表格学习、用户行为序列、自监督、世界模型、迁移优化、从预测到决策，以及通用的图神经网络和强化学习，共 113 篇图解。

**[打开学习网站](https://risogorrindo634-commits.github.io/AlgoLearning/)**：从算法地图进入每一篇讲解，可以搜索正文、放大图、记录学完的篇目。

## 谱系一览

```mermaid
flowchart LR
    ROOT["用历史数据<br/>预测未来行为"] --> F0["基础构件<br/>9 篇"]
    F0 --> F1["时间序列<br/>19 篇"]
    F0 --> F2["表格学习<br/>10 篇"]
    F0 --> F3["用户行为<br/>24 篇"]
    F0 --> F4["自监督<br/>7 篇"]
    F4 --> F5["世界模型与<br/>分布目标 6 篇"]
    F1 & F2 & F3 & F4 & F5 --> F6["优化、漂移<br/>与迁移 14 篇"]
    F6 --> F7["从预测到决策<br/>7 篇"]
    F0 --> F8["图神经网络<br/>9 篇"]
    F9["强化学习<br/>8 篇"] --> F7
    F9 --> F5
```

完整的传承关系、各家族分图和年表见 **[算法谱系](docs/genealogy.md)**。

## 怎么学

每篇都有一句话、要解决的问题、图解、讲解、注意事项、谱系位置和自测题。“基础构件”的 9 篇、“时间序列”的 19 篇、“表格学习”的 10 篇、“用户行为”的 24 篇、“自监督”的 7 篇、“世界模型”的 6 篇、“迁移优化”的 14 篇、“从预测到决策”的 7 篇、“图神经网络”的 9 篇和“强化学习”的 8 篇都是长文，包含完整推导、手算例子、可运行的实现、可交互动图和参考资料。每个动图都能拖动参数，观察数据怎样流动、算法怎样运行、关键参数带来什么变化。建议先看图和动图，自己讲一遍，再读推导，最后做自测。

时间有限时，从下面的路线里挑一条。想做流失预测，先走第 1 条：

1. [GBDT](docs/algorithms/00-foundations/gbdt.md) → [时间漂移](docs/algorithms/20-tabular/temporal-shift.md) → [SASRec](docs/algorithms/30-user-behavior/sasrec.md) → [生存分析](docs/algorithms/60-optimization-transfer/survival-analysis.md) → [DeepHit](docs/algorithms/60-optimization-transfer/deephit.md) → [延迟反馈](docs/algorithms/60-optimization-transfer/delayed-feedback.md) → [概率校准](docs/algorithms/70-decision/calibration.md) → [增量建模与元学习器](docs/algorithms/70-decision/uplift-metalearners.md)：弄懂怎样预测用户会不会流失、什么时候流失，以及该挽留谁。
2. [GBDT](docs/algorithms/00-foundations/gbdt.md) → [XGBoost](docs/algorithms/00-foundations/xgboost.md) → [LightGBM](docs/algorithms/00-foundations/lightgbm.md) → [PLE 与 PLR](docs/algorithms/20-tabular/numerical-embeddings.md) → [TabM](docs/algorithms/20-tabular/tabm.md)：弄懂表格任务为什么难胜过提升树。
3. [Transformer 与自注意力](docs/algorithms/00-foundations/transformer.md) → [PatchTST](docs/algorithms/10-time-series/patchtst.md) → [iTransformer](docs/algorithms/10-time-series/itransformer.md)：弄懂 Token 的选择如何决定模型能看到什么。
4. [自监督三大范式](docs/algorithms/00-foundations/ssl-paradigms.md) → [T-JEPA](docs/algorithms/40-self-supervised/t-jepa.md) → [LeJEPA 与 SIGReg](docs/algorithms/40-self-supervised/lejepa.md) → [LeWorldModel](docs/algorithms/50-world-models/leworldmodel.md)：弄懂潜空间预测和防坍塌。
5. [SASRec](docs/algorithms/30-user-behavior/sasrec.md) → [DIN → SIM → TWIN](docs/algorithms/30-user-behavior/din-sim.md) → [HSTU 与 ULTRA-HSTU](docs/algorithms/30-user-behavior/hstu.md) → [PinnerFormer](docs/algorithms/30-user-behavior/pinnerformer.md) → [TAPES](docs/algorithms/30-user-behavior/tapes.md) → [NuFormer](docs/algorithms/30-user-behavior/nuformer.md)：弄懂用户行为建模的结构和目标。
6. [LP-FT](docs/algorithms/60-optimization-transfer/lp-ft.md) → [可塑性丧失与 Shrink-and-Perturb](docs/algorithms/60-optimization-transfer/plasticity.md)：弄懂预训练为什么有时帮倒忙。
7. [概率校准](docs/algorithms/70-decision/calibration.md) → [保形预测](docs/algorithms/70-decision/conformal-prediction.md) → [增量建模与元学习器](docs/algorithms/70-decision/uplift-metalearners.md) → [因果森林与 DragonNet](docs/algorithms/70-decision/causal-forest-dragonnet.md)：弄懂有了预测之后，怎样决定对谁行动。
8. [离线策略评估](docs/algorithms/70-decision/off-policy-evaluation.md) → [CQL 与 IQL](docs/algorithms/70-decision/offline-rl.md) → [Decision Transformer](docs/algorithms/70-decision/decision-transformer.md)：弄懂只有旧日志时，怎样评估和学习一连串动作。
9. [TIGER](docs/algorithms/30-user-behavior/tiger.md) → [HLLM](docs/algorithms/30-user-behavior/hllm.md) → [语言模型直接推荐](docs/algorithms/30-user-behavior/llm-rec.md) → [扩散模型做推荐](docs/algorithms/30-user-behavior/diffusion-rec.md)：弄懂大语言模型和扩散模型怎样进入推荐系统。
10. [GCN](docs/algorithms/80-graph/gcn.md) → [GraphSAGE](docs/algorithms/80-graph/graphsage.md) → [GAT 与 GATv2](docs/algorithms/80-graph/gat.md) → [LightGCN](docs/algorithms/80-graph/lightgcn.md)：弄懂怎样把用户之间、用户与物品之间的关系用起来。
11. [贝尔曼方程](docs/algorithms/90-reinforcement/mdp.md) → [Q 学习](docs/algorithms/90-reinforcement/q-learning.md) → [DQN](docs/algorithms/90-reinforcement/dqn.md) → [策略梯度](docs/algorithms/90-reinforcement/policy-gradient.md) → [PPO](docs/algorithms/90-reinforcement/ppo.md)：弄懂怎样从试错中学会一连串决定。

第 11 条里，如果只关心投放，读完第一篇贝尔曼方程就可以直接看[多臂老虎机](docs/algorithms/90-reinforcement/bandits.md)。

## 目录与进度

学完一篇就把 ☐ 改成 ☑。

### 基础构件

| 学完 | 算法 | 一句话 |
| :---: | --- | --- |
| ☐ | [GBDT：梯度提升树](docs/algorithms/00-foundations/gbdt.md) | 一棵接一棵地种小树，每棵新树只负责修正前面所有树加起来还剩下的误差。 |
| ☐ | [XGBoost：二阶目标与系统优化](docs/algorithms/00-foundations/xgboost.md) | 把任意损失近似成二次函数，叶子值和分裂增益都有闭式解，再用系统设计让它跑得快。 |
| ☐ | [LightGBM：直方图、按叶生长、GOSS 与 EFB](docs/algorithms/00-foundations/lightgbm.md) | 分裂增益只依赖每个箱里的梯度之和，所以可以少看样本、少看特征，而几乎不损失精度。 |
| ☐ | [CatBoost：有序提升与对称树](docs/algorithms/00-foundations/catboost.md) | 给样本排一个随机的先后顺序，编码和残差都只用前面的样本计算，切断标签泄漏。 |
| ☐ | [Transformer 与自注意力](docs/algorithms/00-foundations/transformer.md) | 让序列里的每个位置都去“查询”其他位置，按相关程度把信息加权取回来。 |
| ☐ | [线性注意力与 Gated DeltaNet](docs/algorithms/00-foundations/linear-attention-deltanet.md) | 不保存全部历史，只维护一张固定大小的“记忆表”，每来一个 Token 就改写其中对应的一条。 |
| ☐ | [Mamba 与 xLSTM：不用注意力，怎样记住长历史](docs/algorithms/00-foundations/mamba-xlstm.md) | 注意力要保存全部历史，循环网络只留一个固定大小的状态。Mamba 让每个输入自己决定“写入还是跳过”，xLSTM 给老的 LSTM 换上指数门和矩阵记忆。 |
| ☐ | [BatchEnsemble：共享权重的集成](docs/algorithms/00-foundations/batchensemble.md) | 多个模型共用一个大权重矩阵，每个成员只多带两根小向量，就能得到近似集成的效果。 |
| ☐ | [自监督三大范式：对比、重建、潜空间预测](docs/algorithms/00-foundations/ssl-paradigms.md) | 没有标签时，用数据自己出题。三种范式的区别在于“题目的答案是什么”。 |

### 时间序列

| 学完 | 算法 | 一句话 |
| :---: | --- | --- |
| ☐ | [MiniRocket 与 Hydra：不训练的卷积特征](docs/algorithms/10-time-series/minirocket.md) | 用几千个固定卷积把序列变成一行特征，再训练一个线性分类器，几分钟就能得到接近最强水平的时间序列分类结果。 |
| ☐ | [时序分类的预训练模型：MOMENT、MantisV2 与 TS2TabPFN](docs/algorithms/10-time-series/ts-classification.md) | 先让模型在大量无标签序列上学会“看懂形状”，面对新任务时冻结它，只用少量标签训练一个简单分类头，甚至完全不训练。 |
| ☐ | [N-BEATS：一层层减掉已经解释的部分](docs/algorithms/10-time-series/nbeats.md) | 只用全连接层。每一块输出两样东西：对输入的还原，和对未来的预测。还原从输入里减掉，剩下的交给下一块；所有预测加起来就是答案。 |
| ☐ | [DeepAR 与 TFT：给出范围，用上已知的未来](docs/algorithms/10-time-series/deepar-tft.md) | DeepAR 用一个循环网络学所有序列，每一步输出一个分布，再抽样走出许多条未来。TFT 一次给出全部分位数，并把“未来已经知道的事”和“哪些列有用”放进结构里。 |
| ☐ | [DLinear：一层线性，检验你是否真的需要 Transformer](docs/algorithms/10-time-series/dlinear.md) | 把历史拆成趋势和季节，各用一个线性层直接写出未来，就胜过了当时的一批长期预测 Transformer。 |
| ☐ | [PatchTST：把时间序列切成“词”](docs/algorithms/10-time-series/patchtst.md) | 把相邻的若干时间点打包成一个 Token，并让每个变量各走各的。 |
| ☐ | [iTransformer：把变量当成 Token](docs/algorithms/10-time-series/itransformer.md) | 把坐标轴倒过来，一个变量的整段历史是一个 Token，注意力用来看变量之间的关系。 |
| ☐ | [TimeMixer：多尺度分解再混合](docs/algorithms/10-time-series/timemixer.md) | 把同一条序列看成粗细不同的几个版本，季节从细到粗传，趋势从粗到细传。 |
| ☐ | [TimeXer：区分主变量与外部变量](docs/algorithms/10-time-series/timexer.md) | 要预测的变量看得细，辅助变量看得粗，再用一个全局 Token 把两边接起来。 |
| ☐ | [TTM：轻量级预训练混合器](docs/algorithms/10-time-series/ttm.md) | 不用注意力，只用小型 MLP 混合器，百万级参数也能做零样本和少样本预测。 |
| ☐ | [Moirai：任意变量数的通用预测](docs/algorithms/10-time-series/moirai.md) | 把“多少个变量、什么频率”都变成可变输入，一个模型吃下所有数据集。 |
| ☐ | [TimesFM：时序版 GPT](docs/algorithms/10-time-series/timesfm.md) | 用只有解码器的 Transformer 逐段续写时间序列，一次写出比输入段更长的一段。 |
| ☐ | [Chronos 系列：从“数值当词”到分组注意力](docs/algorithms/10-time-series/chronos.md) | 第一代把数值离散成词表交给语言模型，第二代改成 Patch，并用分组注意力统一单变量、多变量和协变量。 |
| ☐ | [Toto 2.0：连续块掩码加分位数头](docs/algorithms/10-time-series/toto.md) | 训练时遮住连续的一整块，让模型学会一次性补全整段未来。 |
| ☐ | [TiRex：循环网络的回归](docs/algorithms/10-time-series/tirex.md) | 用 xLSTM 代替注意力，把未来当成“缺测值”，让记忆自己往前滚。 |
| ☐ | [Time-MoE 与 Sundial：更大的底座，会生成未来](docs/algorithms/10-time-series/time-moe-sundial.md) | Time-MoE 用混合专家把时间序列底座做到 24 亿参数，每次只动用其中一小部分。Sundial 用流匹配一次生成一整段未来，因此能给出“要么回来、要么离开”这种多种可能。 |
| ☐ | [智能体做时序预测：不是新网络，而是会调度的分析师](docs/algorithms/10-time-series/agentic-forecasting.md) | 智能体自己不算预测值，它看数据、挑方法、做回测、合并结果，再按文字信息调整。好处主要来自合并与上下文，而不是总能挑中最好的那个。 |
| ☐ | [事件点过程：从 Hawkes 到 Transformer Hawkes](docs/algorithms/10-time-series/point-process.md) | 不把时间切成格子，直接学“此刻每天平均会来几次”这条强度曲线，于是能同时回答下一次何时来、来的是什么。 |
| ☐ | [不规则时间：GRU-D、神经 CDE 与 ContiFormer](docs/algorithms/10-time-series/irregular-time.md) | 记录时有时无时，“隔了多久”和“有没有记录”都是信息；三种办法分别让记忆衰减、让数据路径驱动状态、让注意力随时间连续变化。 |

### 表格学习

| 学完 | 算法 | 一句话 |
| :---: | --- | --- |
| ☐ | [PLE 与 PLR：给数字做嵌入](docs/algorithms/20-tabular/numerical-embeddings.md) | 不要把一个数直接乘权重，先把它展开成一个向量，网络才容易学会阈值和突变。 |
| ☐ | [FT-Transformer：把每一列变成一个 Token](docs/algorithms/20-tabular/ft-transformer.md) | 给每个特征一个自己的方向向量，把一行表格变成一句话，再用标准 Transformer 学特征之间的关系。 |
| ☐ | [RealMLP：把细节做对的 MLP](docs/algorithms/20-tabular/realmlp.md) | 结构仍是普通 MLP，靠一整套预处理、初始化和训练细节追近提升树。 |
| ☐ | [TabM：一个网络里的 32 个 MLP](docs/algorithms/20-tabular/tabm.md) | 一次前向给出 k 份预测，各自算损失，推理时取平均。 |
| ☐ | [ModernNCA：可学习的近邻投票](docs/algorithms/20-tabular/modernnca.md) | 学一个空间，让标签相同的样本靠在一起，然后按距离加权投票。 |
| ☐ | [TabPFN：不训练就能预测的表格模型](docs/algorithms/20-tabular/tabpfn.md) | 在海量合成表格上学会“看训练集猜测试集”，遇到新表直接前向一次。 |
| ☐ | [TabICL：先压成行，再看上下文](docs/algorithms/20-tabular/tabicl.md) | 把每行先压成一个固定长度的向量，再在行与行之间做上下文学习，规模因此能上到 50 万行。 |
| ☐ | [TabR、TabDPT、LimiX：让表格模型学会查资料](docs/algorithms/20-tabular/tabr-tabdpt.md) | TabR 在预测时去训练集里翻出相似的样本，把它们的标签带进来。TabDPT 和 LimiX 走得更远：先在大量表格上预训练，遇到新表直接参考上下文作答，不再训练。 |
| ☐ | [关系型深度学习：直接在多张表上学习](docs/algorithms/20-tabular/relational-dl.md) | 业务数据库有很多张表。传统做法先手工汇总成一张宽表，再训练树模型。关系型深度学习把外键当作边，让网络自己沿着表与表的关系去取信息。 |
| ☐ | [时间漂移下的表格学习：切分、时间嵌入与特征调制](docs/algorithms/20-tabular/temporal-shift.md) | 数据的含义会随时间改变。先把训练和验证切对，再让模型知道“现在是什么时候”，并据此重新解释每个特征。 |

### 用户行为

| 学完 | 算法 | 一句话 |
| :---: | --- | --- |
| ☐ | [SASRec 主线：从 GRU4Rec 到 BERT4Rec](docs/algorithms/30-user-behavior/sasrec.md) | 把一个人的行为当成一句话，让模型不断回答“下一个会是什么”。 |
| ☐ | [DIN → SIM → TWIN：带着候选去读历史](docs/algorithms/30-user-behavior/din-sim.md) | 不要先把历史压成一个固定向量，而是拿着候选商品回头问：你过去的哪些行为和它有关？ |
| ☐ | [LONGER 与 HyFormer：端到端读完几千条历史](docs/algorithms/30-user-behavior/longer-hyformer.md) | 不再分两阶段检索，而是用“合并、少量查询、缓存”把长序列 Transformer 的成本压到能上线，再让序列与特征边读边混。 |
| ☐ | [DCN V2：把“相乘”直接写进网络](docs/algorithms/30-user-behavior/dcn-v2.md) | 普通网络擅长相加和分段，不擅长相乘；交叉层每次都与最初的输入逐位相乘，用几层就能显式得到高阶特征交叉。 |
| ☐ | [PinnerFormer：预测未来 28 天而非下一步](docs/algorithms/30-user-behavior/pinnerformer.md) | 训练目标从“下一次点什么”换成“未来一段时间里会喜欢什么”，表示因此不容易过期。 |
| ☐ | [HSTU 与 ULTRA-HSTU：生成式序列转导](docs/algorithms/30-user-behavior/hstu.md) | 去掉注意力里的 Softmax，保留“匹配了多少次”的强度，再用门控做特征交叉。 |
| ☐ | [Alibaba LUM：三步式大用户模型](docs/algorithms/30-user-behavior/lum.md) | 先生成式预训练，再用“条件提问”取出用户兴趣，最后作为特征喂给原有排序模型。 |
| ☐ | [Huawei GTS-LUM：电信大用户模型](docs/algorithms/30-user-behavior/gts-lum.md) | 把行为文本、关系图和资费表格先对齐融合，再交给小型语言模型建模用户序列。 |
| ☐ | [NuFormer：金融行为基础模型](docs/algorithms/30-user-behavior/nuformer.md) | 把交易流水当作语言来预训练，再和表格模型融合，提升信用风险判断。 |
| ☐ | [PRAGMA：把银行流水做成一个通用底座](docs/algorithms/30-user-behavior/pragma.md) | 每条流水是一组“字段名 + 字段值”，先在流水内部汇总，再在流水之间互看。遮住字段、整条流水或整类字段来预训练，然后用很少的参数适配各种金融任务。 |
| ☐ | [TAPES：先挑目标，再联合预测](docs/algorithms/30-user-behavior/tapes.md) | 不盲目预测所有原始字段，先试出对下游有用的预测目标，再让这些目标一起学。 |
| ☐ | [RankMixer：不用注意力的特征混合](docs/algorithms/30-user-behavior/rankmixer.md) | 用一次无参数的“换座位”代替注意力，再给每个 Token 配自己的 FFN。 |
| ☐ | [OneTrans：序列与特征交叉合一](docs/algorithms/30-user-behavior/onetrans.md) | 把行为序列和普通特征排成一条队，用同一个因果 Transformer 一起处理。 |
| ☐ | [FAT：字段感知 Transformer](docs/algorithms/30-user-behavior/fat.md) | 让注意力知道“这是谁和谁在交互”，每对字段有自己的强度系数。 |
| ☐ | [LAIN：照顾短历史用户](docs/algorithms/30-user-behavior/lain.md) | 把“历史有多长”作为条件告诉模型，让长短用户各得其所。 |
| ☐ | [时间间隔编码与目标解耦（TIN / TdPE）](docs/algorithms/30-user-behavior/time-interval.md) | 用“距今多久”而不只是“倒数第几个”来衡量旧行为的影响，并让每类目标有自己的衰减曲线。 |
| ☐ | [TIGER：给商品编一个有含义的号码，再逐位生成](docs/algorithms/30-user-behavior/tiger.md) | 把商品内容压成几位由粗到细的码，相似的商品共享前几位。推荐变成“逐位写出下一件商品的号码”，新商品也能靠共享的前缀得到推荐。 |
| ☐ | [OneRec 与 PinRec：生成式推荐](docs/algorithms/30-user-behavior/generative-rec.md) | 不再一层层筛选，直接由模型生成推荐结果，还能指定想要的效果。 |
| ☐ | [HLLM：让大语言模型读懂商品，再读懂人](docs/algorithms/30-user-behavior/hllm.md) | 先用一个大语言模型把商品的文字读成向量，再用另一个读这串向量、预测下一件。新品第一天就有意义。 |
| ☐ | [语言模型直接推荐：从提示词到会推理的推荐](docs/algorithms/30-user-behavior/llm-rec.md) | 直接问语言模型会受顺序干扰，还会编造商品。教会它商品编号、约束输出、再用奖励训练推理，才能真正上线。 |
| ☐ | [扩散模型做推荐：加一点噪声，再学会擦掉它](docs/algorithms/30-user-behavior/diffusion-rec.md) | 把用户的记录或商品的编号弄脏，训练网络还原。还原的过程就是在补上“这个人本来还会喜欢什么”。 |
| ☐ | [CoLES 与 MLEM：事件序列的对比学习](docs/algorithms/30-user-behavior/coles-mlem.md) | 从同一个用户身上截两段流水，让它们的表示相近，和别人的远离。 |
| ☐ | [用户模型的规模规律：LLaTTE、Densing Law 与 SUM](docs/algorithms/30-user-behavior/scaling-laws.md) | 用户模型也能靠规模变强，前提是输入信息够丰富，并且系统扛得住。 |
| ☐ | [ZILN：同时预测“会不会花钱”和“花多少”](docs/algorithms/30-user-behavior/ziln.md) | 多数用户未来消费是 0，少数人消费极高。ZILN 用三个输出描述这种分布：花钱的概率、金额对数的均值和标准差，再用似然一起训练。 |

### 自监督

| 学完 | 算法 | 一句话 |
| :---: | --- | --- |
| ☐ | [TS2Vec 与 SCARF：对比学习的两种“另一个版本”](docs/algorithms/40-self-supervised/ts2vec-scarf.md) | 对比学习要给同一个样本造出两个版本，让它们互相认得。TS2Vec 用不同的上下文，SCARF 用别人的列值。造得好不好，决定模型学到什么。 |
| ☐ | [TimeMAE：可见与遮蔽分开编码](docs/algorithms/40-self-supervised/timemae.md) | 主编码器永远只看真实数据，“填空”交给另一个模块。 |
| ☐ | [TimeDART：自回归加扩散](docs/algorithms/40-self-supervised/timedart.md) | 因果编码器记住过去，扩散解码器负责把加了噪声的下一段还原出来。 |
| ☐ | [T-JEPA：表格上的潜空间预测](docs/algorithms/40-self-supervised/t-jepa.md) | 遮住一行里的一些列，用其余列去猜这些列的“含义”，而不是数值。 |
| ☐ | [MTS-JEPA 与按间隔条件化的 T-JEPA](docs/algorithms/40-self-supervised/mts-jepa.md) | 在潜空间里预测“下一段时间”，一个同时看粗细两种粒度，一个可以指定跳过多长时间。 |
| ☐ | [LeJEPA 与 SIGReg：有理论保证的防坍塌](docs/algorithms/40-self-supervised/lejepa.md) | 直接要求表示服从标准高斯分布，坍塌自然不可能发生，也就不需要 EMA 和停止梯度。 |
| ☐ | [HEPA：预训练一个“往前看”的模型，再预测事件何时发生](docs/algorithms/40-self-supervised/hepa.md) | 先用无标签数据学会“过了 Δt 之后表示会变成什么”，再把这个预测器微调成一条不会倒退的事件概率曲线。 |

### 世界模型与分布目标

| 学完 | 算法 | 一句话 |
| :---: | --- | --- |
| ☐ | [HL-Gauss：把回归改成分类](docs/algorithms/50-world-models/hl-gauss.md) | 不直接预测一个数，而是预测它落在各个区间的概率，标签用小高斯抹开。 |
| ☐ | [DreamerV3：在想象中学习](docs/algorithms/50-world-models/dreamerv3.md) | 先学一个能预测世界如何变化的模型，再在模型的“梦境”里训练策略。 |
| ☐ | [TD-MPC2：不重建观测的世界模型](docs/algorithms/50-world-models/td-mpc2.md) | 只学对决策有用的潜状态，规划时在潜空间里试走几步再行动。 |
| ☐ | [MuZero：不知道规则，也能在脑子里推演](docs/algorithms/50-world-models/muzero.md) | 不要求模型还原环境的样子，只要求它把奖励、价值和策略猜对。在这样学到的隐状态里做树搜索，再用搜索的结果来教策略。 |
| ☐ | [LeWorldModel：JEPA 式世界模型](docs/algorithms/50-world-models/leworldmodel.md) | 两个损失就能从像素端到端学会世界模型：预测下一潜状态，加上 SIGReg 防坍塌。 |
| ☐ | [V-JEPA 2：先看一百万小时视频，再学会动手](docs/algorithms/50-world-models/v-jepa-2.md) | 先只看视频，靠“猜出被遮住部分的特征”学会理解画面。再用很少的带动作的数据，学会“做了这个动作，特征会变成什么”，就能直接规划动作去达到目标。 |

### 优化、漂移与迁移

| 学完 | 算法 | 一句话 |
| :---: | --- | --- |
| ☐ | [RevIN 与 SAN：先归一化，再还原](docs/algorithms/60-optimization-transfer/revin-san.md) | 把每条序列自己的均值和波动先拿走，让模型只学形状，最后再加回来。 |
| ☐ | [LP-FT：先训头，再微调全身](docs/algorithms/60-optimization-transfer/lp-ft.md) | 新加的分类头是随机的，先单独把它训好，再解冻主干，避免一开始就把好特征冲坏。 |
| ☐ | [LoRA：只训练两个瘦矩阵](docs/algorithms/60-optimization-transfer/lora.md) | 把预训练好的大矩阵冻住，旁边加一个“瘦矩阵 × 扁矩阵”的旁路，只训练这条旁路。参数不到原来的 1%，换业务时只换旁路。 |
| ☐ | [知识蒸馏：让小模型学大模型的犹豫](docs/algorithms/60-optimization-transfer/distillation.md) | 真实标签只说“是哪一类”，大模型的概率还说了“其他几类各有多像”。让小模型去拟合这些概率，比直接学标签学得更多。 |
| ☐ | [可塑性丧失与 Shrink-and-Perturb](docs/algorithms/60-optimization-transfer/plasticity.md) | 网络训练久了会“学不动”新东西，把权重缩小一点、掺一点新随机数，可以恢复活力。 |
| ☐ | [Local Redundancy：不用标签测可塑性](docs/algorithms/60-optimization-transfer/local-redundancy.md) | 给模型一批合成数据，看它“一步之内能改变多少”，以此估计还剩多少学习能力。 |
| ☐ | [DeepHit：预测“什么时候发生”](docs/algorithms/60-optimization-transfer/deephit.md) | 直接输出事件在每个时间格发生的概率，并正确利用“到观察结束还没发生”的样本。 |
| ☐ | [生存分析：从 Cox 到神经网络，预测什么时候流失](docs/algorithms/60-optimization-transfer/survival-analysis.md) | 很多用户到观察结束时还没流失，这不等于不会流失。生存分析把“还没看到”当作一条有用的信息，预测每个时间点仍然留存的概率。 |
| ☐ | [延迟反馈：标签还没到，模型怎么先学起来](docs/algorithms/60-optimization-transfer/delayed-feedback.md) | 转化可能在几天后才发生，今天的“没转化”不一定是真的没转化。延迟反馈方法先用不完整的标签训练，再用权重纠正由此产生的偏差。 |
| ☐ | [Sample Age：把样本新旧当作输入](docs/algorithms/60-optimization-transfer/sample-age.md) | 训练时告诉模型这条样本有多旧，预测时统一填 0，表示“就按现在来”。 |
| ☐ | [MMoE 与 PLE：多个任务怎样共用一个模型](docs/algorithms/60-optimization-transfer/multi-task-experts.md) | 让每个任务用自己的门去挑选专家，再给每个任务留一些别人碰不到的专家，既能互相帮助，又不互相拖累。 |
| ☐ | [ESMM 与 PCGrad：样本空间对不上、梯度打架怎么办](docs/algorithms/60-optimization-transfer/esmm-pcgrad.md) | ESMM 用“点击且转化 = 点击 × 转化”绕开看不到的标签；PCGrad 在两个任务的梯度方向相反时，削掉互相抵消的部分。 |
| ☐ | [Group DRO 与 Tent：平均分很高，某些人却很差](docs/algorithms/60-optimization-transfer/group-dro-tent.md) | Group DRO 在训练时盯住表现最差的那一组用户。Tent 在上线后没有标签的情况下，用新数据自己的统计量重新对齐，再让预测更确定。 |
| ☐ | [Muon：让权重矩阵的每个方向都动起来](docs/algorithms/60-optimization-transfer/muon.md) | Adam 逐个参数调整步长，Muon 把整个权重矩阵的更新“拉圆”，让强方向和弱方向走同样远。它在表格网络上的平均名次很好，但并非处处更优。 |

### 从预测到决策

| 学完 | 算法 | 一句话 |
| :---: | --- | --- |
| ☐ | [增量建模与元学习器：该挽留谁，而不是谁会走](docs/algorithms/70-decision/uplift-metalearners.md) | 流失模型告诉你谁会走，增量模型告诉你挽留谁有用。元学习器把后者拆成几次普通的回归，任何模型都能拿来用。 |
| ☐ | [因果森林与 DragonNet：把“估计增量”写进模型里](docs/algorithms/70-decision/causal-forest-dragonnet.md) | 因果森林按“增量差别最大”来切分，并用另一半样本估计，所以能给出区间；DragonNet 让网络同时预测结果和发券概率，只保留与混杂有关的信息。 |
| ☐ | [概率校准：让“80%”真的是 80%](docs/algorithms/70-decision/calibration.md) | 排序准确不等于概率准确。用一小份没见过的数据，学一个从分数到概率的单调映射，就能修正过度自信。 |
| ☐ | [保形预测：给任何模型配一个有保证的区间](docs/algorithms/70-decision/conformal-prediction.md) | 拿一批没见过的样本量一量模型平时错多少，取第 90% 大的误差当作半径，新样本落在区间内的概率就不低于 90%，不需要对模型和数据分布作任何假设。 |
| ☐ | [离线策略评估：不上线，怎样知道新策略好不好](docs/algorithms/70-decision/off-policy-evaluation.md) | 旧日志只记录了旧策略选过的动作。按“新策略会不会这样选”重新加权，就能在上线前估计新策略的效果。 |
| ☐ | [离线强化学习：CQL 与 IQL，只靠旧日志学会连续决策](docs/algorithms/70-decision/offline-rl.md) | 只靠旧日志学连续决策，最大的危险是相信从没试过的动作。CQL 主动压低它们，IQL 从不过问它们。 |
| ☐ | [Decision Transformer：把决策当成续写](docs/algorithms/70-decision/decision-transformer.md) | 把“还差多少分、现在什么情况、做了什么”排成一句话来续写。想要高分，就在开头写上高分。 |

### 图神经网络

| 学完 | 算法 | 一句话 |
| :---: | --- | --- |
| ☐ | [GCN：让每个节点参考自己的邻居](docs/algorithms/80-graph/gcn.md) | 每个节点把邻居和自己的特征按度数打折后加起来，再过一层普通的神经网络。叠几层，就能参考几步以内的人。 |
| ☐ | [GraphSAGE：抽几个邻居就够了](docs/algorithms/80-graph/graphsage.md) | 每个节点只随机抽几个邻居来汇总，并且学的是“怎样汇总”这个函数，所以图再大也能训练，新来的节点也能直接算。 |
| ☐ | [GAT 与 GATv2：让节点自己决定听谁的](docs/algorithms/80-graph/gat.md) | 不再按度数平均邻居，而是给每条边打分，重要的邻居多听一点。GATv2 指出原版打分公式有缺陷：所有人都会偏爱同一个邻居，调换一下运算顺序就能修好。 |
| ☐ | [GIN 与 WL 测试：图网络到底能分辨什么](docs/algorithms/80-graph/gin.md) | 消息传递网络分辨图的能力有一个上限，就是 1968 年的颜色细化算法。用求和加多层网络可以达到这个上限，用平均或最大值则达不到。 |
| ☐ | [过平滑与过压缩：为什么图网络很难做深](docs/algorithms/80-graph/oversmoothing.md) | 叠很多层，所有节点会变得一样，这是过平滑；远处的信息要挤过一条固定宽度的通道才能到达，这是过压缩。前者靠“每层留一点初始特征”解决，后者要改图的连接方式。 |
| ☐ | [异质图网络：R-GCN、HGT 与 Simple-HGN](docs/algorithms/80-graph/hetero-graph.md) | 真实业务图里有多种节点和多种关系，“买过”和“退过”不能一视同仁。给每种关系一套权重（R-GCN），或把关系放进注意力（HGT、Simple-HGN）。 |
| ☐ | [LightGCN：推荐里的图网络，减到只剩传播](docs/algorithms/80-graph/lightgcn.md) | 在“用户—物品”图上，把 GCN 的权重矩阵和激活函数全部删掉，只让向量沿边平均几次，再把各层取平均。更简单，反而更准。 |
| ☐ | [时间图网络：TGN 与它的评估陷阱](docs/algorithms/80-graph/temporal-graph.md) | 图上的边带着时间不断到来。TGN 给每个节点一份会更新的记忆，来一条边就改一次。难点有两个：不能让答案提前写进记忆，以及评估用的负样本不能太简单。 |
| ☐ | [图 Transformer：Graphormer 与 GPS](docs/algorithms/80-graph/graph-transformer.md) | 让所有节点两两做注意力，就不怕距离远；但这样会把图忘掉，所以要用位置编码把结构加回来。GPS 则让消息传递与全局注意力并排工作。 |

### 强化学习

| 学完 | 算法 | 一句话 |
| :---: | --- | --- |
| ☐ | [贝尔曼方程与动态规划：强化学习的地基](docs/algorithms/90-reinforcement/mdp.md) | 一个状态值多少，等于眼前的奖励加上下一个状态的价值打个折。知道规则时，把这个等式反复代入自己，就能算出最优策略。 |
| ☐ | [时序差分与 Q 学习：不知道规则，边走边学](docs/algorithms/90-reinforcement/q-learning.md) | 不等一局结束，每走一步，就用“这一步的奖励加上下一个状态的估计”去修正上一个状态的估计。对动作价值这样做并取最大，就是 Q 学习。 |
| ☐ | [DQN 与它的改进：用神经网络代替 Q 表](docs/algorithms/90-reinforcement/dqn.md) | 网络输入状态，输出每个动作的价值。直接套用 Q 学习会崩溃，DQN 靠回放池和目标网络稳住了训练；后来的改进逐一修补高估、传播慢等问题。 |
| ☐ | [策略梯度与演员—评论家：直接改进策略](docs/algorithms/90-reinforcement/policy-gradient.md) | 直接调整选动作的概率，结果比预期好的动作多选，比预期差的少选。“预期”由另一个网络估计，这就是演员—评论家；GAE 则规定“比预期好多少”该看几步。 |
| ☐ | [TRPO 与 PPO：每次只走一小步](docs/algorithms/90-reinforcement/ppo.md) | 同一批数据多用几遍很省，但策略会偏离收集数据时的样子。TRPO 用 KL 散度圈出可信的范围，PPO 把新旧概率之比截断，用一行代码达到相近的效果。 |
| ☐ | [TD3 与 SAC：连续动作，反复用旧数据](docs/algorithms/90-reinforcement/sac.md) | 动作是连续的数时，用一个网络去找“让 Q 最大的动作”。TD3 用三招压住高估；SAC 换了目标，除了拿高分，还要保持随机，并自动调节随机的程度。 |
| ☐ | [多臂老虎机：边投放边学，少走弯路](docs/algorithms/90-reinforcement/bandits.md) | 有几张券，不知道哪张好。每来一个人只能发一张、只看到这一张的结果。要在“多试试”和“用当前最好的”之间权衡，让总损失最小。 |
| ☐ | [MCTS 与 AlphaZero：先在脑中推演，再落子](docs/algorithms/90-reinforcement/alphazero.md) | 规则已知时，可以在脑中模拟。搜索树把次数集中到有希望的走法上；网络提供直觉，搜索纠正直觉，再用纠正后的结果训练网络，如此循环。 |

## 添加新算法

复制 [模板](docs/template.md) 到对应家族的目录，填好后在上面的目录里加一行，并在[算法谱系](docs/genealogy.md)中补上它的来源。最后运行 `python3 scripts/build_catalog.py`，让网站的目录和地图同步更新。

网站直接读取 `docs` 下的 Markdown，只改正文不需要重新生成任何文件；改动 `docs/site` 里的 app.js 或 style.css 后也要运行上面的命令，更新版本号。本地预览：`python3 -m http.server -d docs 8000`，然后打开 http://localhost:8000 。

## 资料来源

选题来自 [panel-lab 的算法调研地图](https://github.com/risogorrindo634-commits/panel-lab/blob/main/doc/algorithms/research-map.md)。哪些内容核对过原文、哪些还没有，见[谱系文档第六节](docs/genealogy.md#六核对原文时发现的出入)。
