# 算法谱系

这份谱系整理自 [panel-lab 的算法调研地图](https://github.com/risogorrindo634-commits/panel-lab/blob/main/doc/algorithms/research-map.md)（v1.1，2026-12-23）。原文按“知识源 × 研究维度”组织，服务于一个具体项目；这里改按**思想来源**组织，方便学习。

读图约定：**实线**表示后者直接采用、改造或延续了前者，**虚线**表示思路相近或互为对照，不代表论文之间有直接继承。

## 一、总图：十个家族从哪里来

```mermaid
flowchart LR
    ROOT["用历史数据<br/>预测未来行为"]
    ROOT --> F0["基础构件<br/>树、注意力、集成、自监督"]
    F0 --> F1["时间序列<br/>怎么读懂随时间的变化"]
    F0 --> F2["表格学习<br/>怎么读懂一行特征"]
    F0 --> F3["用户行为<br/>怎么读懂一个人的事件流"]
    F0 --> F4["自监督<br/>没有标签学什么"]
    F4 --> F5["世界模型与分布目标<br/>怎么推演、怎么表达数值"]
    F1 --> F6["优化、漂移与迁移<br/>怎么用到新任务上"]
    F2 --> F6
    F3 --> F6
    F4 --> F6
    F5 --> F6
    F6 --> F7["从预测到决策<br/>概率可信吗、该对谁行动<br/>怎样从旧日志学策略"]
    F0 --> F8["图神经网络<br/>怎么用上实体之间的关系"]
    F9["强化学习<br/>怎么从试错中学会行动"] --> F7
    F9 --> F5
    F8 -.->|"用户—物品图"| F3
```

## 二、主干图：关键算法的传承

```mermaid
flowchart LR
    subgraph B["基础"]
        GBDT["GBDT"]
        TR["Transformer"]
        BE["BatchEnsemble"]
        LA["线性注意力<br/>DeltaNet"]
        SSM["Mamba<br/>xLSTM"]
        SSL["自监督三范式"]
    end
    subgraph T["时间序列"]
        PT["PatchTST"]
        IT["iTransformer"]
        FM["TimesFM / Moirai<br/>Chronos / Toto"]
        TX["TiRex"]
        DL["DLinear"]
        NB["N-BEATS"]
        DA["DeepAR / TFT"]
        SU["Time-MoE<br/>Sundial"]
        TC["MOMENT / MantisV2<br/>TS2TabPFN"]
        TPP["神经 Hawkes<br/>Transformer Hawkes"]
        IRR["GRU-D → 神经 CDE<br/>ContiFormer"]
        AG["智能体做时序预测"]
    end
    subgraph TB["表格"]
        NE["PLE / PLR"]
        FT["FT-Transformer"]
        TM["TabM"]
        PF["TabPFN"]
        TI["TabICL"]
        TR2["TabR"]
        TD["TabDPT<br/>LimiX"]
        RD["关系型深度学习"]
    end
    subgraph U["用户行为"]
        SR["SASRec"]
        DI["DIN → SIM → TWIN"]
        DC["DCN V2"]
        LO["LONGER → HyFormer"]
        HS["HSTU"]
        NU["NuFormer"]
        PN["PinnerFormer"]
        TP["TAPES"]
        CO["CoLES / MLEM"]
        TG["TIGER"]
        PG["PRAGMA"]
        HL["HLLM"]
        LR["语言模型直接推荐"]
        DF["扩散模型做推荐"]
    end
    subgraph S["自监督与世界模型"]
        CT["TS2Vec<br/>SCARF"]
        TJ["T-JEPA"]
        LJ["LeJEPA / SIGReg"]
        HE["HEPA"]
        LW["LeWorldModel"]
        DR["DreamerV3 / TD-MPC2"]
        MZ["MuZero"]
        VJ["V-JEPA 2"]
    end
    subgraph E["多任务与决策"]
        MM["MMoE → PLE"]
        ES["ESMM"]
        UP["元学习器 → 因果森林<br/>DragonNet"]
        CA["概率校准 → 保形预测"]
        OP["离线策略评估"]
        OR["CQL / IQL"]
        DT["Decision Transformer"]
    end
    subgraph GR["图神经网络"]
        GC["GCN"]
        SG["GraphSAGE"]
        GA["GAT → GATv2"]
        LG["LightGCN"]
        TN["TGN"]
        GT["Graphormer / GPS"]
    end
    subgraph RL["强化学习"]
        BL["贝尔曼方程"]
        QL["Q 学习"]
        DQ["DQN"]
        PO["策略梯度 → PPO"]
        SA["TD3 / SAC"]
        BD["多臂老虎机"]
        AZ["AlphaZero"]
    end
    TR --> PT & IT & PF & HS & PN & SR & FT
    DL -.->|"质疑后的回应"| PT
    FT --> NE
    SR -.-> HS
    DI -.->|"端到端取代两阶段"| LO
    PT --> FM
    LA -.-> SSM
    SSM --> TX
    LA --> NU
    BE --> TM
    NE --> TM & NU
    GBDT -.->|"多模型相加"| TM
    GBDT -.->|"阈值切分"| NE
    PF --> TI
    PF --> TD
    TR2 -.->|"检索搬进上下文"| TD
    TI -.->|"从一张表到多张表"| RD
    TR --> RD
    NB -.->|"简化到一层线性"| DL
    GBDT -.->|"逐步拟合剩余"| NB
    FM --> SU
    DA -.->|"逐步抽样换成整段生成"| SU
    SSL --> CO & TJ & CT & PG
    SR -->|"编号换成语义码"| TG
    NU -.->|"填空代替续写"| PG
    PN -.->|"预测一段未来"| TP
    TJ -.->|"换一种防坍塌"| LJ
    LJ --> LW & HE
    SSL --> TC
    TR --> TPP & IRR
    SR -.->|"再加上何时"| TPP
    DC --> NU
    PF --> TC
    GBDT -.->|"切分标准换成增量"| UP
    MM -.->|"共享底座，多个头"| UP
    ES -.->|"都只看到一部分结果"| UP
    DR -.->|"潜空间推演"| LW
    MZ -.->|"只预测决策要用的量"| DR
    SSL --> VJ
    VJ -.->|"缩小，换一种防坍塌"| LW
    FM -->|"作为候选被调度"| AG
    BE -.->|"合并多个意见"| AG
    SR -->|"编号换成文字向量"| HL
    TG -->|"语义码接进语言模型"| LR
    TG -.->|"改变生成的顺序"| DF
    UP -.->|"同样的重新加权"| OP
    OP --> OR
    TR --> DT
    OR -.->|"不学价值，改为续写"| DT
    GC --> SG & GA & LG
    TR -.->|"注意力限制在邻居"| GA
    TR -->|"加上图的位置编码"| GT
    GA --> TN
    LG -.->|"推荐召回"| PN
    BL --> QL & PO & BD
    QL --> DQ --> SA
    BD -->|"上界公式用到树上"| AZ
    PO -.->|"策略与价值两个头"| AZ
    DQ -->|"只剩旧数据"| OR
    SA --> DR
    BD -.->|"留下的日志"| OP
    PO -.->|"奖励训练推理"| LR
```

## 三、十个家族的分图

### 1. 基础构件

```mermaid
flowchart LR
    G["GBDT 2001"] -.-> C1["表格任务的对手"]
    T["Transformer 2017"] --> C2["注意力家族"]
    T --> L["线性注意力 2020"] --> D["Gated DeltaNet 2024"]
    R["LSTM"] --> X["xLSTM 2024"]
    A["状态空间模型"] --> MB["Mamba 2023"]
    L -.->|"同一种记忆表"| X
    B["BatchEnsemble 2020"] --> C3["单网隐式集成"]
    S["自监督"] --> S1["对比"] & S2["掩码重建"] & S3["潜空间预测 JEPA"]
```

### 2. 时间序列：分歧在于“什么是一个 Token”和“怎么输出未来”

```mermaid
flowchart TB
    Q1{"Token 是什么"}
    Q1 -->|"时间段"| PT["PatchTST 2023"]
    Q1 -->|"整个变量"| IT["iTransformer 2024"]
    PT --> TX["TimeXer 2024<br/>两者兼用"]
    IT --> TX
    Q1 -->|"不用注意力"| ML["TimeMixer 2024<br/>TTM 2024"]
    Q1 -->|"一层线性"| DL["DLinear 2022"]
    DL -.->|"基线"| PT
    Q1 -->|"全连接 + 双重残差"| NB["N-BEATS 2019"] -.-> DL
    Q1 -->|"每个时刻，循环网络"| DA["DeepAR 2017 → TFT 2019<br/>分布、已知的未来"]
    PT --> Q2{"怎么输出未来"}
    Q2 -->|"逐段续写"| TF["TimesFM 2024"]
    Q2 -->|"混合分布"| MO["Moirai 2024"]
    Q2 -->|"流匹配，生成整段"| SU["Sundial 2025"]
    TF -.->|"换成混合专家"| ME["Time-MoE 2024"]
    Q2 -->|"占位 + 分位数"| CH["Chronos-2"]
    Q2 -->|"连续块掩码 + 分位数"| TO["TiRex 2025<br/>Toto 2.0 2026"]
    CL["任务是给整段序列分类"] --> RK["Rocket 2019 → MiniRocket 2020<br/>Hydra 2022"]
    CL --> PC["预训练编码器<br/>MOMENT 2024 → MantisV2 2026"]
    RK --> TP["TS2TabPFN 2026<br/>卷积特征 + TabPFN"]
    EV["输入是带时间戳的事件"] -->|"预测何时再来"| HK["Hawkes 1971 → 神经 Hawkes 2017<br/>Transformer Hawkes 2020"]
    TF & CH & TO --> AG["智能体调度 2024–2026<br/>挑选、回测、合并、读文字"]
    EV -->|"记录时有时无"| GD["GRU-D 2016 → 神经 CDE 2020<br/>ContiFormer 2023"]
```

### 3. 表格学习：三条追赶提升树的路

```mermaid
flowchart TB
    G["对手：GBDT"] --> A["补输入<br/>让网络看得见阈值"]
    G --> B["补集成<br/>让单网有多份意见"]
    G --> C["补参照<br/>让模型参考其他样本"]
    A --> A0["FT-Transformer 2021<br/>一列一个 Token"] --> A1["PLE / PLR 2022"] --> A2["RealMLP 2024"]
    B --> B1["BatchEnsemble 2020"] --> B2["TabM 2025"]
    A1 --> B2
    C --> C1["ModernNCA 2025<br/>每个数据集训练"]
    C --> C2["TabPFN 2022–2026<br/>合成先验，免训练"] --> C3["TabICL 2025<br/>先压行，再比较"]
    C --> C0["TabR 2023<br/>检索 + 差值修正"] -.-> C1
    C2 --> C4["TabDPT 2024 真实表格<br/>LimiX 2025 遮住任意格子"]
    G --> E["补关系<br/>让模型看到其他表"] --> E1["Relational Transformer 2025<br/>KumoRFM-2 2026"]
    G --> D["补时间<br/>让模型知道现在是何时"] --> D1["时间切分、时间嵌入 2025"] --> D2["特征调制 2025"]
```

### 4. 用户行为：改结构、改目标、改条件

```mermaid
flowchart LR
    U["用户事件流"] --> S["改结构"]
    U --> O["改目标"]
    U --> B0["起点"]
    B0 --> B1["GRU4Rec 2015 → SASRec 2018<br/>BERT4Rec 2019<br/>预测下一个"]
    B0 --> B2["DIN 2017 → SIM 2020 → TWIN 2023<br/>带着候选读历史"]
    U --> C["改条件"]
    U --> P["改范式与规模"]
    S --> S1["HSTU 2024 → ULTRA-HSTU 2026"]
    S --> S2["RankMixer 2025"]
    S --> S3["OneTrans 2025"]
    S --> S4["FAT 2025"]
    S --> S5["NuFormer 2.0 2026"]
    S --> S6["LONGER 2025 → HyFormer 2026"]
    B2 -.-> S6
    S --> S7["DCN 2017 → DCN V2 2020<br/>显式特征交叉"]
    S7 -.-> S2
    O --> O1["CoLES 2022 → MLEM 2024<br/>区分用户"]
    O --> O2["PinnerFormer 2022<br/>未来一段时间"]
    O --> O4["ZILN 2019<br/>会不会花钱、花多少"]
    O --> O3["TAPES 2026<br/>先挑目标再联合预测"]
    C --> C1["LAIN 2026<br/>历史长度"]
    C --> C2["TIN / TdPE 2025<br/>时间间隔"]
    C --> C3["GTS-LUM 2025<br/>时间片语义"]
    P --> P1["LUM 2025<br/>三步式"]
    P --> P0["TIGER 2023<br/>语义码"] --> P2["OneRec / PinRec 2025<br/>生成式"]
    P --> P5["HLLM 2024<br/>语言模型当编码器"]
    P0 --> P6["LC-Rec 2023 → PLUM 2025<br/>OneRec-Think 2025<br/>语言模型直接写编号"]
    P --> P7["DiffRec / DreamRec 2023<br/>对记录或向量加噪"]
    P0 --> P8["LLaDA-Rec / MaskGR 2025<br/>对编号做掩码扩散"]
    P7 -.-> P8
    P --> P4["PRAGMA 2026<br/>银行流水底座"]
    P --> P3["SUM → LLaTTE → Densing Law<br/>规模规律"]
```

### 5. 自监督：防坍塌方式的演变

```mermaid
flowchart LR
    CN["对比学习<br/>靠负例防坍塌"] --> TS["TS2Vec 2021<br/>换上下文"]
    CN --> SC["SCARF 2021<br/>换列值"]
    CN -.->|"不要负例"| M
    M["掩码重建<br/>不会坍塌<br/>但学噪声"] --> TM["TimeMAE 2023<br/>编码器解耦"]
    M --> TD["TimeDART 2025<br/>因果 + 扩散"]
    M -.->|"不再还原原值"| J["JEPA<br/>预测潜表示"]
    J --> T["T-JEPA 2025<br/>EMA + REG"]
    J --> MT["MTS-JEPA 2026<br/>EMA + 码本 + 重建"]
    J --> L["LeJEPA 2025<br/>SIGReg，不需要 EMA"]
    L --> HP["HEPA 2026<br/>预测未来表示<br/>输出事件概率曲线"]
```

### 6. 世界模型与分布目标

```mermaid
flowchart LR
    D["DreamerV3 2023<br/>重建观测"] -.->|"去掉重建"| T["TD-MPC2 2024<br/>靠奖励与价值塑形"]
    T -.->|"去掉奖励"| W["LeWorldModel 2026<br/>靠 SIGReg 塑形"]
    L["LeJEPA 2025"] --> W
    MZ["MuZero 2019<br/>奖励、价值、策略 + 树搜索"] -.->|"搜索换成采样规划"| T
    VJ["V-JEPA 2 2025<br/>先看视频，再学动作"] -.->|"同样给目标画面"| W
    TH["Two-hot 分类损失"] --> D & T
    TH -.-> H["HL-Gauss 2024<br/>高斯软标签"]
```

### 7. 优化、漂移与迁移：按症状找方法

```mermaid
flowchart TB
    Q{"出了什么问题"}
    Q -->|"数值水平漂移"| R["RevIN → SAN"]
    Q -->|"规律随时间变化"| A["Sample Age"]
    Q -->|"微调冲坏好特征"| L["LP-FT"]
    Q -->|"微调改不动"| P["Shrink-and-Perturb"]
    Q -->|"业务多，各存一份太贵"| LO["LoRA 2021"]
    L -.-> LO
    Q -->|"模型太大，上不了线"| KD["知识蒸馏 2015"]
    Q -->|"平均分高，某些人很差"| DG["Group DRO 2019"]
    Q -->|"上线后变了，又没有标签"| TE["Tent 2020"]
    R -.->|"都用新数据的统计量"| TE
    P -.->|"先诊断"| LR["Local Redundancy"]
    Q -->|"二分类丢了时间信息"| D["DeepHit"]
    Q -->|"观察中途断了"| SV["Cox → DeepSurv 2016<br/>Nnet-survival 2018"]
    SV -.-> D
    Q -->|"标签还没到"| DF["DFM 2014 → ES-DFM 2020"]
    Q -->|"换优化器试试"| MU["Muon 2024<br/>滑动平均"]
    Q -->|"多个任务互相拖累"| M["MMoE 2018 → PLE 2020"]
    Q -->|"只在一部分人身上看得到标签"| E["ESMM 2018"]
    M -.->|"从梯度上协调"| G["PCGrad 2020"]
```

### 8. 从预测到决策：概率之后的三个问题

```mermaid
flowchart LR
    P["模型给出分数"] --> A{"分数可信吗"}
    P --> B{"该对谁行动"}
    A -->|"修正概率"| C["Platt 1999 → 保序回归 2002<br/>温度缩放 2017"]
    A -->|"给出有保证的区间"| Q["CQR 2019"] --> W["加权保形 2019<br/>人群变了"]
    Q --> I["ACI 2021<br/>规律一直在变"]
    B -->|"拆成几次回归"| M["元学习器 S / T / X 2017<br/>R-Learner 2017"]
    B -->|"写进树的切分"| F["因果森林 2015<br/>广义随机森林 2016"]
    B -->|"写进网络的结构"| D["DragonNet 2019"]
    M -.->|"同一个残差分解"| F
    P --> E{"只有旧日志，怎样换策略"}
    E -->|"先评估"| O["双重稳健 2011<br/>Top-K 校正 2018"]
    E -->|"再学习，压低没见过的动作"| K["CQL 2020"]
    E -->|"再学习，不问没见过的动作"| V["IQL 2021"]
    E -->|"当成续写"| T["Decision Transformer 2021"]
    M -.->|"同样的重新加权"| O
```

### 9. 图神经网络：改动消息传递的哪一步

```mermaid
flowchart LR
    CH["谱图卷积<br/>ChebNet 2016"] --> GCN["GCN 2016"]
    GCN -->|"只抽几个邻居"| SAGE["GraphSAGE 2017<br/>PinSage 2018"]
    GCN -->|"权重由注意力决定"| GAT["GAT 2017 → GATv2 2021"]
    GCN -->|"每种关系一套权重"| RG["R-GCN 2017"]
    GCN -->|"聚合能分辨什么"| GIN["GIN 2018"]
    GCN -->|"叠深了会怎样"| DEEP["APPNP 2018<br/>GCNII 2020"]
    GCN -->|"删到只剩传播"| LG["LightGCN 2020"]
    GAT --> SH["HGT 2020<br/>Simple-HGN 2021"]
    RG -.-> SH
    GAT -->|"节点带记忆"| TGN["TGN 2020"]
    DEEP -.->|"远处传不过来"| GT["Graphormer 2021<br/>GPS 2022"]
    GIN -.->|"补上看不见的结构"| GT
    GAT -->|"不限于邻居"| GT
```

### 10. 强化学习：规则知不知道，动作连不连续，数据能否重用

```mermaid
flowchart LR
    B["贝尔曼方程 1957"] -->|"规则已知"| DP["策略迭代<br/>价值迭代"]
    B -->|"规则未知，学价值"| Q["TD 1988<br/>Q 学习 1989"]
    B -->|"规则未知，学策略"| PG["REINFORCE 1992<br/>演员—评论家"]
    B -->|"只有一步"| BA["汤普森采样 1933<br/>UCB1 2002 → LinUCB 2010"]
    Q -->|"换成神经网络"| DQN["DQN 2013<br/>Rainbow 2017 → PQN 2024"]
    PG -->|"GAE"| TR["TRPO 2015 → PPO 2017"]
    DQN -->|"动作连续"| D["DDPG 2015<br/>TD3 / SAC 2018"]
    PG -.-> D
    BA -->|"用在搜索树上"| M["UCT 2006"]
    M --> AZ["AlphaGo 2016<br/>AlphaZero 2017"]
    DP -.->|"评估与改进交替"| AZ
    DQN -.->|"数据固定不变"| OFF["CQL / IQL<br/>见第 8 图"]
```

## 四、年表

```mermaid
timeline
    title 从通用构件到用户行为基础模型
    2013 以前 : 贝尔曼方程 : 汤普森采样 : Q 学习 : REINFORCE : UCB1 : LinUCB : DQN
    2014 – 2017 : TRPO : AlphaGo : GCN : GraphSAGE : GAT : R-GCN : PPO : Rainbow : AlphaZero : DFM : DeepSurv : GRU4Rec : 因果森林 : GRU-D : 神经 Hawkes : Transformer : DIN : 温度缩放 : 元学习器 : DeepAR : 知识蒸馏
    2018 – 2020 : GIN : TD3 : SAC : APPNP : GCNII : LightGCN : HGT : TGN : SASRec : BERT4Rec : Nnet-survival : ZILN : DeepHit : MMoE : ESMM : CQR : DragonNet : BatchEnsemble : SIM : PLE（多任务） : PCGrad : Transformer Hawkes : 神经 CDE : DCN V2 : ES-DFM : MiniRocket : CQL : N-BEATS : TFT : MuZero : Group DRO : Tent
    2021 : GATv2 : Graphormer : FT-Transformer : ACI : TS2Vec : SCARF : IQL : Decision Transformer : LoRA
    2022 : GPS : PinnerFormer : CoLES : PLE 与 PLR : TabPFN v1 : LP-FT : RevIN : DLinear : Hydra
    2023 : PatchTST : TimeMAE : DreamerV3 : SAN : TWIN : gSASRec : ContiFormer : TIGER : Mamba : DiffRec : DreamRec : LC-Rec : TabR
    2024 : iTransformer : TimesFM : Moirai : HSTU : TD-MPC2 : HL-Gauss : RealMLP : MOMENT : xLSTM : Muon : HLLM : Time-MoE : TabDPT
    2025 : TabM : TabICL : T-JEPA : LUM : RankMixer : OneTrans : LeJEPA : LONGER : 时间漂移与特征调制 : PLUM : OneRec-Think : LLaDA-Rec : 时序智能体 : Sundial : LimiX : Relational Transformer : V-JEPA 2
    2026 : LeWorldModel : Toto 2.0 : LAIN : TAPES : NuFormer 2.0 : HyFormer : HEPA : MantisV2 : TS2TabPFN : PRAGMA : KumoRFM-2
```

## 五、与 panel-lab 八个假设的对应

原文提出了 8 个待验证的假设。它们是研究设想，不是已有算法，所以不单独图解，只列出学懂每个假设需要的前置知识。

| 假设 | 想解决的问题 | 先学这些 |
| --- | --- | --- |
| H-A1 可塑性恢复 | 预训练后微调反而更差 | [可塑性丧失与 Shrink-and-Perturb](algorithms/60-optimization-transfer/plasticity.md)、[LP-FT](algorithms/60-optimization-transfer/lp-ft.md)、[Local Redundancy](algorithms/60-optimization-transfer/local-redundancy.md) |
| H-A2 Panel-LeJEPA | 重建全部列让模型学噪声 | [自监督三大范式](algorithms/00-foundations/ssl-paradigms.md)、[TimeMAE](algorithms/40-self-supervised/timemae.md)、[T-JEPA](algorithms/40-self-supervised/t-jepa.md)、[LeJEPA 与 SIGReg](algorithms/40-self-supervised/lejepa.md)、[LeWorldModel](algorithms/50-world-models/leworldmodel.md) |
| H-B1 Panel-TabM | 单网方差大，不如提升树 | [GBDT](algorithms/00-foundations/gbdt.md)、[BatchEnsemble](algorithms/00-foundations/batchensemble.md)、[TabM](algorithms/20-tabular/tabm.md) |
| H-B2 General TAPES-CPM | 预训练目标与下游错位 | [TAPES](algorithms/30-user-behavior/tapes.md)、[Toto 2.0](algorithms/10-time-series/toto.md)、[PinnerFormer](algorithms/30-user-behavior/pinnerformer.md) |
| H-B3 ZI-PLE + PLR | 零值太多，分箱浪费 | [PLE 与 PLR](algorithms/20-tabular/numerical-embeddings.md)、[DreamerV3](algorithms/50-world-models/dreamerv3.md) |
| H-C1 混合骨干 | Softmax 丢失行为强度 | [HSTU 与 ULTRA-HSTU](algorithms/30-user-behavior/hstu.md)、[线性注意力与 Gated DeltaNet](algorithms/00-foundations/linear-attention-deltanet.md)、[NuFormer](algorithms/30-user-behavior/nuformer.md)、[RankMixer](algorithms/30-user-behavior/rankmixer.md) |
| H-C2 多窗与条件校准 | 跨期漂移、短历史用户受损 | [LAIN](algorithms/30-user-behavior/lain.md)、[Sample Age](algorithms/60-optimization-transfer/sample-age.md)、[RevIN 与 SAN](algorithms/60-optimization-transfer/revin-san.md) |
| H-D1 双流模型 | 周聚合丢掉事件细节 | [NuFormer](algorithms/30-user-behavior/nuformer.md)、[Alibaba LUM](algorithms/30-user-behavior/lum.md)、[Huawei GTS-LUM](algorithms/30-user-behavior/gts-lum.md)、[OneTrans](algorithms/30-user-behavior/onetrans.md) |

## 六、核对原文时发现的出入

整理时对照了部分论文，以下几处与调研地图的写法不同，本仓库以论文为准：

| 调研地图的写法 | 论文实际内容 |
| --- | --- |
| Chronos-3 引用 arXiv:2610.41956 | 该论文是 **Chronos-2**。Chronos-3 已于 2026 年 12 月发布，但未找到对应论文 |
| NuFormer 2.0 “相对强表格基线 +0.65 至 +4.36” | 这是把 NuFormer 特征**加入表格模型后**的增益，不能当作序列单网胜过提升树的证据 |
| 腾讯时间衰减“线上 pCVR +0.79%” | 是转化率模型带来的 **GMV** 提升 0.79% |
| Temporal T-JEPA（arXiv:2610.05731）归入表格/行为时序 | 实际是**遥感影像**论文，与表格 T-JEPA 同名但无关 |
| TabArena 证实了按时间切分的结论 | 按时间切分的结论来自 **TabReD**（arXiv:2406.19380）。TabArena（arXiv:2506.16791）明确排除了带时间依赖的数据 |
| CoLES / EBES 的 R² 引用 arXiv:2603.15713 | 该论文研究的是事件序列的嵌入感知特征发现，其中测得 CoLES 时间动态 R² 约 0.33；读到的部分未提及 EBES |

**核对范围**：基础构件一族的 XGBoost、LightGBM、CatBoost、Transformer、Gated DeltaNet、BatchEnsemble、MAE、I-JEPA 均对照过论文，其中 XGBoost、LightGBM 与 scikit-learn 提升树的手写实现和官方库逐点比对过。时间序列一族的 PatchTST、iTransformer、TimeMixer、TimeXer、TTM、Moirai、TimesFM 1.0、Chronos、Chronos-2、TiRex 逐节查阅过正文、消融和附录，但只画成曲线、没有给出数字的结果无法核对；Toto 2.0 的长跨度稳定性一节之后（含讨论部分）没有读到。同族还对照过 7 个 Python 包的源码：neuralforecast、granite-tsfm、uni2ts、timesfm、chronos-forecasting、tirex-ts、toto-ts（只含 1.0 的结构）和它们的默认参数；TimesFM 3.0、Chronos-3 和 Moirai 2.0 没有找到论文，结构描述只依据源码与模型页。PinnerFormer、ULTRA-HSTU、LUM、GTS-LUM、NuFormer、TAPES、RankMixer、OneTrans、FAT、LAIN、TIN/TdPE、Densing Law、TimeMAE、TimeDART、T-JEPA、MTS-JEPA、LeWorldModel、Local Redundancy、SAN、LP-FT、Shrink-and-Perturb 对照过论文正文（少数长文只读到前面大部分）。表格学习一族的 PLE 与 PLR、RealMLP、TabM、ModernNCA、TabPFN（v2、2.5、3）、TabICL（v1、v2）对照过论文正文与表格，并查阅了 rtdl_num_embeddings、tabm、pytabkit、tabpfn、tabicl 五个包的源码；其中 TabM 与 TabICLv2 的部分消融只有图或位于未能读到的章节，RealMLP 的累加消融只有图，文中均未引用具体数值；预训练权重无法下载，因此没有实际运行过 TabPFN 与 TabICL，相关实验都是自行训练的小模型。用户行为一族的 20 篇论文均读过正文与表格，其中 LLaTTE、SUM、OneRec、PinRec 是这一轮补读的全文；RankMixer 的末尾、NuFormer 1.0 的附录 B 与 C、2.0 的附录没有读到；这些论文大多没有公开代码，文中结构以论文描述为准，没有核对源码；TAPES 论文内部有几处数字前后不一致，文中以表格为准。自监督一族的 TimeMAE、TimeDART、T-JEPA、MTS-JEPA、LeJEPA 都读过正文与消融：TimeMAE 没有给出数字消融，LeJEPA 附录的末尾和星系图像实验的数字没有读到，MTS-JEPA 一篇里的遥感 T-JEPA 末尾部分没有读到。世界模型一族的 HL-Gauss、DreamerV3、TD-MPC2、LeWorldModel 都读过正文与消融，其中 DreamerV3 的消融只有曲线，TD-MPC2 的策略与规划消融图无法可靠读出数字，LeWorldModel 附录里的消融没有读到，文中均未引用具体数值。优化与迁移一族的 RevIN、SAN、LP-FT、Shrink-and-Perturb、Nature 2024 可塑性论文、Lyle 等、Local Redundancy、YouTube 2016、DeepHit 与 Cox-Time 都读过正文与主要表格，其中 LP-FT、Lyle 等和 Nature 三篇的附录末尾没有读到，LP-FT 附录里的正则化对照因此没有引用。2026 年 12 月补充的 8 篇（MiniRocket 与 Hydra、DLinear、FT-Transformer、时间漂移、SASRec 主线、DIN → SIM → TWIN、LONGER 与 HyFormer、HEPA）均对照过论文正文，其中 TWIN 和 HyFormer 的线上实验数字没有读到，文中未引用。随后补充的 7 篇对照过 MOMENT、MantisV2、TS2TabPFN、MMoE、PLE、ESMM、PCGrad、元学习器、R-Learner、因果森林、广义随机森林、DragonNet、温度缩放、CQR、加权保形、ACI 的论文正文；其中 MantisV2 的测试时集成一节、加权保形的实验一节，以及 R-Learner、因果森林、广义随机森林的附录没有读到；2604.06123 只读了摘要；多任务 PLE 论文的公开数据表符号前后不一致，未引用。没有下载或运行 MOMENT、Mantis 和 TabPFN 的预训练权重，相关实验都是自行训练的小模型。第三批的事件点过程、不规则时间和 DCN V2 三篇对照过神经 Hawkes、Transformer Hawkes、GRU-D、神经 CDE、ContiFormer 和 DCN V2 的论文正文，其中 ContiFormer 和 2611.06348 的附录后半部分没有读到，ContiFormer 只讲解、没有实现。随后补的 8 篇对照过 TS2Vec、SCARF、TIGER、ZILN、PRAGMA、Mamba、xLSTM、DeepSurv、Nnet-survival、表格基础模型做生存分析、ES-DFM 和表格优化器评测的论文正文；没有读到的有 PRAGMA 的反洗钱、局限与结论部分，Mamba 的附录，xLSTM 和表格基础模型做生存分析的末尾部分，以及 Muon 作者的原始说明。TIGER 的实现用残差 K 均值代替 RQ-VAE，PRAGMA 的实现是大幅缩小的示意，都没有运行过官方权重。再随后补的 7 篇（离线策略评估、CQL 与 IQL、Decision Transformer、HLLM、语言模型直接推荐、扩散模型做推荐、智能体做时序预测）对照过各篇“参考资料”列出的论文，没有读到或只读了摘要的部分在各篇里注明；实现都是合成数据上的小模型，没有调用过大语言模型，也没有运行过官方权重；GIFT-Eval 榜单的名次取自 2026 年 12 月 23 日的页面，“智能体”标签由提交者自己填写。图神经网络 9 篇和强化学习 8 篇对照过 GCN、GraphSAGE、PinSage、GAT、GATv2、GIN、GCNII、APPNP、过压缩、曲率改边、R-GCN、HGT、Simple-HGN、LightGCN、TGN、EdgeBank、Graphormer、GPS、长程图基准复查、经典图网络基线、DQN、Double DQN、Rainbow、PQN、GAE、TRPO、PPO、Implementation Matters、TD3、SAC、LinUCB、汤普森采样评测、AlphaZero 的论文正文与主要表格，附录大多没有逐页读完；过平滑的早期论文 1801.07606、A3C、DDPG、双 Q 学习原文和 Sutton 与 Barto 的教材没有在这一轮重新核对，相关内容依据通行认识撰写。图网络的各层与 PyTorch Geometric 逐项比对过；强化学习的环境按 Gym 的公式重写，没有与官方环境逐步比对。所有实验都是小规模的合成任务，没有复现论文里的大型实验。之后补的 N-BEATS、DeepAR、TFT、Time-MoE、Sundial、TabR、TabDPT、LimiX、Relational Transformer、KumoRFM-2，以及 LoRA、知识蒸馏、Group DRO、Tent、MuZero、V-JEPA 2 对照过论文正文；没有读到的有 TabR 附录的末尾部分和 LimiX 的训练算力细节，KumoRFM-2 没有公开参数规模和预训练数据量。这几篇的实现都是缩小的示意，没有运行过官方权重。其余算法依据通行认识和调研地图撰写，附有原文链接，尚未逐条核对。

**未单独成篇**：TabReD、TabArena、EBES 是评测基准而不是算法。

[返回目录](../README.md)
