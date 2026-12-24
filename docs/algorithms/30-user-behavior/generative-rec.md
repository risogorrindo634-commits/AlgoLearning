# OneRec 与 PinRec：生成式推荐

> **一句话**：不再一层层筛选，直接由模型生成推荐结果，还能指定想要的效果。

- 家族：用户行为
- 时间：2025
- 原文：[OneRec arXiv:2502.18965](https://arxiv.org/abs/2502.18965) · [PinRec arXiv:2504.10507](https://arxiv.org/abs/2504.10507)

## 要解决什么问题

召回、粗排、精排各自优化，目标不一致，前面漏掉的内容后面补不回来。

## 图解

```mermaid
flowchart LR
    subgraph A["OneRec"]
        H1["用户历史"] --> EN["编码器"]
        EN --> DE["解码器<br/>稀疏 MoE"]
        DE --> SS["一次生成整个会话列表"]
        SS --> RM["奖励模型打分"]
        RM --> DPO["挑出好坏样本做 DPO"]
        DPO --> DE
    end
    subgraph B["PinRec"]
        H2["跨场景历史"] --> TR["Transformer"]
        OC["期望结果<br/>例：更多保存"] --> TR
        TR --> G["生成用于检索的表示"]
    end
```

## 从编号、生成到对齐

### 1. 语义 ID：把上亿内容变成几个词

直接让解码器从上亿内容里选一个，输出层就装不下。OneRec 用残差 K-means：

1. 多模态向量做第一次聚类，得到第一个码。
2. 用残差（原向量减聚类中心）做第二次聚类，得到第二个码。
3. 再做一次，共 3 层，每层 8192 个类。

一条视频就是 3 个 Token，组合数约 $5.5\times10^{11}$。OneRec 用**均衡** K-means，每类样本数严格相等，避免大部分内容挤进少数几个码（论文称为沙漏现象）。

**残差为什么越来越小**。第 $l$ 层对残差 $r_{l-1}$ 聚类，新残差是 $r_l=r_{l-1}-c_{a}$， $c_a$ 为所在类的均值。每个类内，减去均值后平方和不会增加，因此 $\sum\lVert r_l\rVert^2\le\sum\lVert r_{l-1}\rVert^2$ 逐层成立。码的个数是 $LK$，可表示的组合却有 $K^L$ 种。

[▶ 动图：残差量化生成语义 ID](../../demos/ub-rq.html)

1. 每层 4 个码、共 3 层：残差占比依次为 12.2%、3.8%、1.5%，12 个码字用出了 55 种编号。
2. 每层加到 8 个码，残差降到 0.2%。
3. 普通聚类中最热门的码占约 32% 的内容；勾选“均衡聚类”后每个码都是 25%，残差从 1.5% 升到 6.8%。均衡是用重建精度换训练稳定。

### 2. OneRec 的训练流程

- **编码器**：最多 256 个历史行为。
- **解码器**：自回归生成一个会话，训练时取 5 条视频，每条 3 个 Token。FFN 换成 24 个专家、每次激活 2 个的稀疏结构，推理时只有约 13% 的参数在工作。
- **训练样本**：只选高质量会话，即看完至少 5 条、总时长超过阈值，并有点赞或收藏等互动。

### 3. 迭代偏好对齐

DPO 需要“好的”和“差的”一对样本，而推荐场景一次只展示一个列表：

1. 当前模型用束搜索为用户生成 128 个候选会话。
2. 奖励模型给每个会话打分（观看时长、点赞等多个塔）。
3. 最高分为正例，最低分为负例，计算 DPO 损失：

```math
L_{DPO}=-\log\sigma\Big(\beta\big[\log\tfrac{p_\theta(S^+)}{p_{old}(S^+)}-\log\tfrac{p_\theta(S^-)}{p_{old}(S^-)}\big]\Big)
```

4. 更新后的模型成为下一轮的起点。

只对 1% 的样本做 DPO，就拿到约 95% 的最大收益，计算量是 5% 比例时的五分之一。

[▶ 动图：迭代偏好对齐](../../demos/ub-dpo.html)

1. 起点期望价值 0.42，一轮后 0.65，四轮后 0.95。
2. 奖励模型看错一个，第 8 轮的真实价值掉到 0.05，比不对齐还差得多。
3. $\beta$ 调到 0.1，每轮走得更小，八轮后为 0.92。

动图里最终概率集中到一个列表上。真实系统需要保留多样性，因此对齐的轮数和强度都要节制。

### 4. PinRec 的结果条件

训练时把目标行为的真实类型（保存、点击、长点击）和发生场景作为条件嵌入输入输出头；推理时改填**希望得到**的类型。首页想多要保存，就把更多检索名额分给“保存”条件。

它生成的不是离散 ID，而是稠密向量，再去做近邻检索。训练时目标从未来最多 25 步内随机抽取，与 [PinnerFormer](pinnerformer.md) 的长窗口思想一脉相承。

## 手算例子：残差量化

一维向量 7.3，每层码本如下：

| 层 | 码本 | 选中 | 残差 |
| --- | --- | --- | --- |
| 1 | {0, 4, 8} | 8 | −0.7 |
| 2 | {−1, 0, 1} | −1 | 0.3 |
| 3 | {−0.3, 0, 0.3} | 0.3 | 0 |

编号为 (2, 0, 2)，重建值 $8-1+0.3=7.3$。9 个码字就能表示 27 种取值，越靠前的码含义越粗。

## 从零实现

```python
import torch, torch.nn.functional as F

# 一、残差量化
x, codes = 7.3, []
for book in ([0., 4., 8.], [-1., 0., 1.], [-.3, 0., .3]):
    b = torch.tensor(book); i = (b - x).abs().argmin().item(); codes.append(i); x = round(x - book[i], 4)
print("编号", codes, "剩余残差", x)

def kmeans(X, K, it=15):
    C = X[torch.randperm(len(X))[:K]].clone()
    for _ in range(it):
        a = torch.cdist(X, C).argmin(1)
        for k in range(K):
            if (a == k).any(): C[k] = X[a == k].mean(0)
    return C, torch.cdist(X, C).argmin(1)
torch.manual_seed(0); X = torch.randn(3000, 8) @ torch.randn(8, 16); r = X.clone(); ids = []
for l in range(3):
    C, a = kmeans(r, 16); r = r - C[a]; ids.append(a); print(f"第 {l+1} 层后残差占比 {r.pow(2).sum()/X.pow(2).sum():.3f}")
print("不同编号数", len(torch.stack(ids, 1).unique(dim=0)), "/ 3000")

# 二、用 DPO 迭代对齐：10 个候选列表，奖励模型给出偏好
reward = torch.linspace(0, 1, 10)[torch.randperm(10)]; logits = torch.zeros(10)
for rnd in range(4):
    old = logits.log_softmax(0).detach(); th = logits.clone().requires_grad_(True); opt = torch.optim.SGD([th], 2.)
    for _ in range(60):
        c = torch.multinomial(old.exp(), 4)                 # 束搜索的替代：采样 4 个候选
        w, l = c[reward[c].argmax()], c[reward[c].argmin()]; lp = th.log_softmax(0)
        loss = -F.logsigmoid((lp[w] - old[w]) - (lp[l] - old[l])); opt.zero_grad(); loss.backward(); opt.step()
    logits = th.detach(); print(f"第 {rnd+1} 轮 期望奖励 {(logits.softmax(0)*reward).sum():.3f}")

# 三、奖励模型有偏差时，对齐会放大偏差
bad = reward.clone(); bad[reward.argmin()] = 2.             # 奖励模型误把最差的当成最好
logits = torch.zeros(10)
for rnd in range(4):
    old = logits.log_softmax(0).detach(); th = logits.clone().requires_grad_(True); opt = torch.optim.SGD([th], 2.)
    for _ in range(60):
        c = torch.multinomial(old.exp(), 4); w, l = c[bad[c].argmax()], c[bad[c].argmin()]; lp = th.log_softmax(0)
        loss = -F.logsigmoid((lp[w] - old[w]) - (lp[l] - old[l])); opt.zero_grad(); loss.backward(); opt.step()
    logits = th.detach()
print("奖励模型有误时，真实奖励", round((logits.softmax(0)*reward).sum().item(), 3))
```

## 实验结论

**OneRec（快手，1% 流量）**

| 版本 | 总观看时长 | 平均观看时长 |
| --- | --- | --- |
| 1 亿参数 | +0.57% | +4.26% |
| 10 亿参数 | +1.21% | +5.01% |
| 10 亿 + 偏好对齐 | **+1.68%** | **+6.56%** |

**PinRec（Pinterest）**：搜索保存 +3.88%。去掉结果条件，召回下降 7.5%–12.6%。自回归 16 步相对 1 步，相关推荐场景的召回提高 71.4%。

## 与用户预测任务的关系

流失预测不需要生成列表，但有两点可以借鉴：

- **语义 ID** 可以把海量内容压缩成有层级的行为 Token，用作事件流的输入。
- **结果条件** 让一份骨干按需输出不同目标的预测，与 [LUM](lum.md) 的条件查询思路相同。

不建议为了“生成式”而生成。若最终只要一个概率，判别式读出更直接，也更容易校准。

## 注意

生成式方案工程改动大。对流失预测这类判别任务，更有参考价值的是条件控制的思想。

## 在谱系中的位置

前置见 [HSTU 与 ULTRA-HSTU](hstu.md)；条件提问的思路可对照 [Alibaba LUM](lum.md)。

## 自测

1. 奖励模型如果有偏差，DPO 会放大还是纠正它？
2. 语义 ID 的第一位预测错了，后面还能救回来吗？
3. 内容库每天新增大量视频，它们没有交互记录，能生成吗？

<details>
<summary>参考答案</summary>

1. 会放大。DPO 只会朝奖励模型偏好的方向优化，所以奖励模型需要不断用真实反馈校准。
2. 很难。后续编号都以第一位为条件，错误会一路传下去。束搜索保留多个第一位候选，正是为了降低这种风险。
3. 能，前提是可以由内容向量直接量化出编号。模型见过相同前缀，就能把已有偏好迁移过来。这是语义 ID 相对随机编号的主要好处。

</details>

## 参考资料

- OneRec：[arXiv:2502.18965](https://arxiv.org/pdf/2502.18965)
- PinRec：[arXiv:2504.10507](https://arxiv.org/pdf/2504.10507)
- 语义 ID 的起点 TIGER：[arXiv:2305.05065](https://arxiv.org/abs/2305.05065)
- DPO：[arXiv:2305.18290](https://arxiv.org/abs/2305.18290)

---

上一篇：[时间间隔编码与目标解耦（TIN / TdPE）](time-interval.md) ｜ [返回目录](../../../README.md) ｜ 下一篇：[CoLES 与 MLEM](coles-mlem.md)
