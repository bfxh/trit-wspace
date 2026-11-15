# 认知环：七个子系统与它们的依据

这篇文档给 `affect` / `memory` / `taxonomy` / `self_model` / `predict` / `motive` / `reader`
这七件东西找学术依据，并逐条标注：哪些是**标准做法**、哪些是**我们的设计选择**、哪些
**没有可靠文献支持**。

**不涉及权重空间编辑。** 那是这个仓库的主体（权重可编辑、可回滚、可验证的那一套），
另有文档；本文只谈「认知环」这一圈。

---

## 0. 三条硬边界，先说在前

1. **不主张意识、主观体验或「自我」的本体存在。** 本文用到的「感受」「自知」「惊讶」
   都是**功能意义上的读数**：能算、能测、能反驳。
2. **有些术语是借来的。** `self_model` 借用的是 Metzinger 的现象自我模型这个词，但实现上
   对标的是 Bongard/Lipson 那一支**工程自建模**（预测自身状态），两者**不是同一主张**。
   把哲学主张和工程实现并置是范畴错误，本文不这么写。
3. **引用分三级**，正文严格按级标注：
   - ✅ **已在线核对**（本次写过 URL 抓取，标题/作者/结论与原文一致）
   - ⚠️ **待核对**（来自记忆，venue 与年份大体可靠，页码/DOI 落笔前请复核）
   - ❌ **无可靠依据**（明确说没有，不硬凑）

---

## 1. 数据流

```text
                 ┌─────────────────────────────────────────────┐
   观测 x ────────┤ reader   反推感受 + 置信度                    │
                 └───────────────┬─────────────────────────────┘
                                 │ sense
                 ┌───────────────▼─────────────────────────────┐
   标签 label ────┤ affect   感受的三值编码（PAD）                │
                 └───────────────┬─────────────────────────────┘
                                 │
   观测 x ────────┬──────────────┼──────────────────────────────┐
                  │              │                              │
          ┌───────▼──────┐ ┌─────▼──────┐                ┌──────▼──────┐
          │ memory       │ │ taxonomy   │                │ self_model  │
          │ 突触权重当记忆│ │ 标签自检    │                │ 自我描述     │
          └───────┬──────┘ └─────┬──────┘                └──────┬──────┘
                  │              │                              │
                  └──────┬───────┘                              │
                         │ 实测断言 truth = [愉悦,唤醒,支配,记得住,标签站得住]
                         │                                      │
                 ┌───────▼────────┐                    ┌────────▼────────┐
                 │ predict        │                    │ mismatch/coverage│
                 │ 一阶三值预测    │                    │ 说错了几位        │
                 └───────┬────────┘                    └────────┬────────┘
                         │ surprise{error,blind}                │
                         └──────────────┬───────────────────────┘
                                        │ 不确定性（以「位」为单位）
                                 ┌──────▼──────┐
                                 │ motive      │ → Observe / Speak(i) / Reflect
                                 └─────────────┘
```

一次运行的形状：**先看、再说、然后歇着**。盲区大就去看（`Observe`），自我描述有空就补
（`Speak`），两样都没有就 `Reflect`。

---

## 2. 七个子系统

### 2.1 感受：PAD 三值化

**机制。** 愉悦（P）、唤醒（A）、支配（D）各取 `{-1, 0, +1}`，共 27 态；编码成单层
`Net` 后可以用与权重同一套机制编辑和回滚。

**依据。** PAD 框架出自 Mehrabian & Russell (1974) *An Approach to Environmental
Psychology*（MIT Press）⚠️；三因子证据常引 Mehrabian (1996), *Current Psychology*
14(4):261–292 ⚠️。

**支持什么。** 情感状态可用若干近正交维度连续描述；dominance 在多个数据集上确实负载出
独立因子。

**不支持什么 / 争议。** ①**「三维是否必要」长期有争议**——多数 affective computing
工作用二维（valence × arousal）就够，dominance 的增量解释力在不同任务间不稳定；
②离散基本情绪（Ekman 一系）认为维度模型丢掉了类别信息。

**❌ 三值化没有先例。** 常见做法是 Russell circumplex 的八分区，或把单维 valence 二值化
（正/负）。把 `(P, A, D)` 联合量化成 `{-1,0,+1}³` **没有找到可靠出处**。
**这一条是本文的设计选择，不是文献结论。**

**边界。** 我们的「感受」是**可编辑的状态标签**，不是主观体验。它能回答「现在是什么
状态、改成什么、改回来」，不能回答「它感受到了什么」。

---

### 2.2 记忆：Hopfield 与 `0.138N` 的正确出处

**机制。** `w_ij += x_i · x_j`（Hebbian），`recall` 从线索异步迭代到稳定态。

**⚠️ 一处必须更正的引用。** 代码与提交信息里写的是「Hopfield 容量约 `0.138·n`」。
`0.138` **不是 Hopfield (1982)** 给出的——Hopfield 1982, *PNAS* 79(8):2554–2558 只给了
`~0.15N` 的经验估计。`0.138 ≈ 1/(2 ln N)` 出自 **Amit, Gutfreund & Sompolinsky (1985),
"Storing infinite numbers of patterns in a spin-glass model of neural networks",
*PRL* 55(14):1530–1533** ⚠️。**代码注释里的出处应改成 AGS 1985。**

**这个数字只在四个前提同时成立时有效**，缺一条就无意义：

1. 随机、无偏的 `±1` 模式；
2. **对称 Hebbian** 学习规则；
3. 异步更新；
4. `N → ∞` 极限，且要求检索错误率可忽略。

换成最优（非 Hebbian）权重，容量上限是 `α_c = 2`（Gardner 1988, *J. Phys. A* 21:257）⚠️
——这条常被漏引，恰好说明 **`0.138` 是「规则」的限制，不是「架构」的限制**。

**现代修正。** Ramsauer et al. (2021), "Hopfield Networks is All You Need", ICLR 2021 /
arXiv:2008.02217 ✅（已核对：连续状态 + softmax 更新，容量随关联空间维度**指数**增长，
更新规则等价于 transformer 的 attention）。

**我们落在哪。** 我们是经典二值 Hebbian Hopfield 的直接实现，所以 `0.138·n` 适用；
测试 `capacity_limit_is_documented` 把它写成了断言。**但它是我们的实现约束，不是
Hopfield 网络的一般性质。**

---

### 2.3 标签自检：聚类内部指标

**机制。** 给定「对象 → 标签」，算组内平均距离 `intra`、组间平均距离 `inter`、粒度
（标签数/对象数）、反例数、互斥标签冲突数。

**依据。** 这是聚类内部有效性指标的最粗版本：

| 指标 | 出处 | 前提 |
|---|---|---|
| Silhouette `(b−a)/max(a,b)` | Rousseeuw (1987), *J. Comput. Appl. Math.* 20:53–65 ⚠️ | 距离有意义、簇近似球形、密度相近、`O(n²)` |
| Davies–Bouldin | Davies & Bouldin (1979), *IEEE TPAMI* 1(2):224–227 ⚠️ | 簇心能代表簇（凸、单峰）、各簇尺度可比 |
| Caliński–Harabasz | Caliński & Harabasz (1974), *Comm. Stat.* 3(1):1–27 ⚠️ | 欧氏空间、各向同性方差、凸簇；随 `k` 单调偏置 |

**我们的 `intra < inter` 判据本质上是 silhouette 去掉归一化的雏形。**

**已知失效（写具体的，不写「可能不准」）：**

- **非凸/任意形状**：两个同心圆环 → silhouette 对正确划分给低分甚至负分（簇内 `a` 大于
  簇间 `b`）；DB 与 CH 同样失效，因为它们都基于**质心/方差**。三者都无法评价密度型聚类。
- **不同密度/尺度**：一个大而稀 + 一个小而密的簇，DB 的比值会被稀簇的散布主导，
  CH 的全局方差池化会让大簇吞掉小簇。
- **系统性实证**：Arbelaitz et al. (2013), *Pattern Recognition* 46(1):243–256 ⚠️
  ——30 个指标，**没有一个全面占优**，非球形数据上普遍退化。
- **理论层**：Kleinberg (2002), "An impossibility theorem for clustering", NeurIPS ⚠️
  ——不存在同时满足 scale-invariance / richness / consistency 的聚类函数。**没有普适的
  质量指标。**

**边界。** 这些是**内部一致性**代理，不是语义正确性。我们说「标签体系可用」的意思是
「在这批对象上，标签与距离不矛盾」，不是「这些标签是对的」。

---

### 2.4 自我模型：哲学借词，工程对标

**机制。** `size × 1` 的 `Net`：恒定输入 `Pos`（自我指示）→ `size` 位断言输出。每位取值
`Pos`/`Neg`/`Zero`，含义是「我声称是 / 我声称不是 / 我不知道」。可 `claim`、可 `correct`、
可 `Journal` 撤销。

**术语来源。** Metzinger (2003), *Being No One: The Self-Model of Subjectivity*
（MIT Press）⚠️：自我是一个透明、不可见的表征性自我模型；本体论上主张「没有自我这种东西」。

**⚠️ 但这是现象学/哲学主张，不提供可计算的形式化，也不产生工程可测的预测。** 把它写成
「我们的实现基于 Metzinger」是错的。

**工程对标（这一支证据链扎实）：**

- Bongard, Zykov & Lipson (2006), "Resilient machines through continuous self-modeling",
  *Science* 314(5802):1118–1121 ⚠️ —— 四足机器人损伤后靠连续自建模恢复步态；
- Kwiatkowski & Lipson (2019), "Task-agnostic self-modeling machines",
  *Science Robotics* 4(26) ⚠️；
- Chen et al. (2022), "Fully body visual self-modeling of robot morphologies",
  *Science Robotics* 7(68) ⚠️。

**这一支明确不主张意识或现象自我**，只在「预测自身状态/形态」的功能意义上用 self-model。
我们的实现属于这一支。

**我们加的判据（这一条是我们自己的）。** 把「说错」（`mismatch`）与「不知道」
（`ignorance`/`coverage`）拆成两个读数，并指出：**全 `Zero` 的自我模型永远不会说错，
因为它什么都没说**。所以只报「一致」不报覆盖率，等于奖励沉默。

---

### 2.5 预测与惊讶：predictive coding 的简化版

**机制。** 三值状态的一阶马尔可夫查表预测器，`3^width` 项（`width ≤ 8` → 6561），可穷举。
`surprise.error` = 有把握却落空；`surprise.blind` = 没把握。

**依据。** Rao & Ballard (1999), "Predictive coding in the visual cortex…",
*Nature Neuroscience* 2(1):79–87 ⚠️：自顶向下预测 + 只回传残差误差。综述定位见
Clark (2013), *BBS* 36(3):181–204 ⚠️。Friston (2010), *Nat Rev Neurosci* 11:127–138 ⚠️
（自由能原理）。

**⚠️ 必须一起引的批评：**

- **「不可证伪/同义反复」**：Colombo & Wright (2021), *Synthese* ⚠️ —— 自由能原理更像一条
  物理/数学原理（如最小作用量），**经验内容稀薄，难产生可反驳预测**。
- **「靠不断调整术语实现统一」**：Litwin & Miłkowski (2020), *Cognitive Science* 44(7) ⚠️。
- **暗室问题（dark room problem）**：Sun & Firestone (2020), *TiCS* 24(5):346–348 ⚠️
  ——若唯一目标是最小化预测误差，agent 应把自己关进暗室；用先验/期望自由能补救常被批评
  为事后打补丁。

**我们落在哪（要写清楚）。** 我们**不是**层级生成模型，没有精度加权，没有自由能。我们是
**离散状态上的一阶转移查表**。所以：

- 借用的是「预测误差即信号」这一条**最弱的**主张；
- `error`/`blind` 的区分对应「有预期落空」vs「没有预期」，这是我们自己的划分；
- 上面三条批评**对我们同样成立**：我们的预测器也会「把世界当成稳定的」，然后不再看
  —— 见 §6「好奇饱和」。

---

### 2.6 动机：内在动机与信息增益

**机制。** 三个动作（`Observe` / `Speak(i)` / `Reflect`），按「能消掉多少位不确定性」
打分，收益最高者胜出。四个先验参数（`OBSERVE_DISCOUNT` / `SEEN_DISCOUNT` /
`OBSERVE_COST` / `SPEAK_COST`）是人给的。

**依据一：内在动机。**

- Schmidhuber (1991), "A possibility for implementing curiosity and boredom in
  model-building neural controllers", SAB'91 ⚠️ —— 奖励 = **预测/压缩能力的进步量**，
  不是误差本身。
- Oudeyer & Kaplan (2007), "What is intrinsic motivation? A typology of computational
  approaches", *Front. Neurorobot.* 1:6 ⚠️ —— 最该引的综述（知识型/能力型/预测进步型）。
- Pathak et al. (2017), "Curiosity-driven Exploration by Self-supervised Prediction",
  ICML ⚠️（arXiv:1705.05363，未核对）—— ICM：奖励 = 学到的特征空间里的预测误差。

**依据二：为什么「信息增益」比「预测误差」更对。**

- Lindley (1956), "On a measure of the information provided by an experiment",
  *Ann. Math. Statist.* 27(4):986–1005 ⚠️ —— 期望信息增益（EIG）= 先验与后验的互信息。
  这是「好奇心 = 想看能改变我多少」的形式化源头，比 RL 里的各种 bonus 早 40 年。
- Itti & Baldi (2009), "Bayesian surprise attracts human attention",
  *Vision Research* 49(10):1295–1306 ⚠️ —— surprise = `KL(后验‖先验)`。

**关键区别（这一段是本文最想说的技术判断）：**

预测误差会被**不可预测但无信息**的东西吸住——这就是 noisy-TV 问题（agent 盯着雪花屏，
因为永远预测不准）。而 **EIG 对 noisy-TV 天然免疫**：看随机雪花屏的后验几乎不动，
信息增益 ≈ 0，而预测误差极大。

**✅ 实证支持（已核对原文摘要）：** Burda et al. (2019), "Large-Scale Study of
Curiosity-Driven Learning", arXiv:1808.04355 —— 原文明确写 *"We demonstrate limitations
of the prediction-based rewards in stochastic setups"*（我们演示了预测类奖励在随机环境中的
局限）。补救工作（RND、Episodic Curiosity、Agent57）是**缓解策略族**，不等于解决了
定义性问题。

**⚠️ 我们的做法不是 EIG。** 我们没有后验、没有互信息、没有贝叶斯更新。我们是一个**手写的
线性打分 + 四个先验常数**。它借用了 EIG 的**问题结构**（价值 = 不确定性下降），但**不是
EIG 的实现**。这一点必须写明，否则就是借用术语抬高自己。

**❌ 没有文献把「预测误差」与「信息增益」在同一条形式化下等价起来。** Schmidhuber 的
压缩进步与 EIG 的亲缘关系是常见的口头类比，**不是已发表的等价定理**。本文若暗示「三者
统一」，那是设计主张，不是既有结论。

---

### 2.7 读懂：逆推理与不确定性采样

**机制。** 27 个感受各有一个观测模板；`teach` 按多数票累积，`read` 找最近模板，返回
`affect` / `distance` / `margin`（第一二名距离差）/ `candidates`。

**依据一：不确定性采样。**

- least confidence：Lewis & Gale (1994), SIGIR'94 ⚠️
- **margin sampling**：Scheffer et al. (2001), IDA'01 ⚠️ —— `P(ŷ1|x) − P(ŷ2|x)` 最小者。
- 统一视角：Houlsby et al. (2011), arXiv:1112.5745（BALD）⚠️（未核对）
- 综述：Settles (2009), *Active Learning Literature Survey*, UW–Madison CS TR 1648 ⚠️

我们的 `margin` 就是 margin sampling 在「距离」上的版本：**第一二名的距离差越小越不可信**。

**⚠️ 必须一起引的反 hype 证据。** Munjal et al. (2022), "Towards Robust and
Reproducible Active Learning Using Neural Networks", CVPR 2022 / arXiv:2002.09564 ✅
（已核对原文摘要，原话：*"under strong regularization, AL methods show marginal or no
advantage over the random sampling baseline"*，即强正则下不确定性采样相对随机采样的
优势是边际的甚至没有）。所以：**不确定性采样不是万灵药，它常常打不过随机。**

我们的 `margin` 只用来做**一件事**：判断「我读得准不准」，而不是用来选训练样本。范围
小得多，但同样的告诫适用——`margin` 大不等于读对了。

**依据二：从行为反推内部状态。**

- 逆强化学习：Ng & Russell (2000), ICML ⚠️ —— **关键结论是「不适定」**：解不唯一
  （缩放、加常数、potential-based shaping 都不改变最优策略）。
- 心智理论建模：Baker, Saxe & Tenenbaum (2011), CogSci ⚠️（逆向规划）；
  Rabinowitz et al. (2018), ICML ⚠️（ToMnet）。
- ⚠️ **测量争议**：Kosinski (2023/2024) 称 LLM 已具备类 ToM 能力；Ullman (2023) 指出
  把场景稍作无关改动即崩溃——说明测的是表面模式，不是稳定的心理状态模型。

**⚠️ 我们的做法既不是 IRL 也不是 ToM。** 我们做的是**有监督的模板检索**：得先被教过
「这种样子是什么感受」。所以：

- 它不能凭空读懂（文档第一段就写了）；
- 「不适定」这个根本障碍依然存在——没见过的新样子，`read` 只能给最近的旧模板，
  而那个「最近」未必对。`margin` 就是用来暴露这件事的。

---

## 3. 「0」的三重语义：本设计最大的技术债

这是写这份文档时最想说的一条，因为它在我们代码里反复出现。

**三值里的 `0` 在本设计中同时承担三种含义：**

| 出现位置 | `0` 的含义 |
|---|---|
| `Affect` 的每一位 | 中性强度（既不偏正也不偏负） |
| `SelfModel` 的每一位 | **我不知道** |
| `Predictor` 的预测位 | **打平/没学过**（不确定） |
| `Reader` 的模板位 | **没见过**（无票） |

**这不是我们发明的，是文献里长期被批评的设计。**

- **Kleene 三值逻辑**（Kleene 1938/1952 ⚠️）的第三值是 `U = undefined/unknown`，
  最贴近我们「0 = 不知道」的用法。
- **Łukasiewicz 三值的 `1/2` 不是「未知」**，而是「可能/未定真值」——两者常被混为一谈。
- **SQL 的 `NULL`** 也是 unknown，但**这正是被长期批评的设计**：C.J. Date 在多处论证
  `NULL` 与三值逻辑把「值」和「标记」混为一谈，主张放弃。
- 「0 = 弃权」的规范出处其实在决策论：Chow (1970), "On optimum recognition error and
  reject tradeoff", *IEEE Trans. Inf. Theory* 16(1):41–46 ⚠️。

**我们的补救（是补丁，不是解法）。** 在 `predict` 与 `reader` 里，我们**不**用单一 `0`
表示三种事，而是：

- 每位存**三条票**（`neg` / `zero` / `pos`），用「是否有唯一众数」当置信度；
- 「唯一众数是 `zero`」= **明确预期为中性**；「打平 / 无票」= **不知道**。

这就是为什么 `predict` 与 `reader` 的票桶都是三倍大小（`states × width × 3`）。
`Memory` 仍然用单一 `0` 表示「这一位不知道」（部分线索），那一处没有拆——**这是已知的
不一致**，改它会动 `Memory` 的公开语义。

**结论：`0` 的 overloading 是我们最大的技术债，不是设计优点。**

---

## 4. 判据哲学：怎么证明「它真的做到了」

这一圈东西的测试不靠「看着像对」，靠三类判据：

1. **性质测试**：断言的是关系，不是数值。例如
   - `intra < inter`（标签与距离不矛盾）；
   - `correct` 幂等（再修正一次得到空补丁）；
   - `Journal` 撤销后逐位还原。
2. **穷举**：状态空间小到可以全跑。
   - `predict`：`3^5 = 243` 个状态必须落在 243 个**不同**表项上（撞表不会报错，只会让
     学的东西互相污染，很难从读数上发现）；
   - `reader`：27 个模板两两距离可算，`margin` 可枚举验证。
3. **如实记录约束**——不假装能力没有边界：
   - `capacity_limit_is_documented`：`n=4` 装三个相关模式必然串扰；
   - `correlated_patterns_exceed_hopfield_capacity`：同上，在 `cycle` 里再钉一次；
   - `SEEN_DISCOUNT` 的回归测试：见过起点不等于知道它的去向（见下）。

**一个具体的教训。** `motive` 第一版把「起点已见过」的观察收益**一刀砍成零**。后果很深：
它在盲区还满着的时候就转去说话，于是**永远攒不出「有把握的预测」——也就永远不会有
「惊讶」**。这个缺陷是靠**演示输出**发现的（第二段本该有 `error`，结果只有 `blind`），
不是靠测试发现的。修正过程见提交 `f238d5b`。

**教训：判据要覆盖「能力的反例」，不只是「能力的正例」。**

---

## 5. 对照表：依据分级

| 子系统 | 有文献依据 | 是类比 | 我们的设计选择 | 无可靠依据 |
|---|---|---|---|---|
| `affect` 感受 | PAD 三维框架 ⚠️ | — | **三值联合量化** | 三值化先例 |
| `memory` 记忆 | Hopfield / AGS 1985 ⚠️、Ramsauer 2021 ✅ | — | — | — |
| `taxonomy` 标签 | silhouette / DB / CH ⚠️ | 「标签体系可用」≈ 内部一致性 | 四类判据的组合 | 无普适指标（Kleinberg ⚠️） |
| `self_model` 自我 | 工程自建模 Bongard 2006 ⚠️ | Metzinger 术语 | mismatch/coverage 拆分 | 意识、现象自我 |
| `predict` 预测 | 预测编码 Rao & Ballard 1999 ⚠️ | 一阶查表 ≈ 极简预测器 | `error`/`blind` 区分 | 自由能的工程等价 |
| `motive` 动机 | EIG Lindley 1956 ⚠️、ICM Pathak 2017 ⚠️ | 「好奇心」 | 三项线性打分 + 四个先验常数 | 预测误差≡信息增益 |
| `reader` 读懂 | margin sampling Scheffer 2001 ⚠️ | 「读懂」 | 27 模板检索 | 无监督读懂 |

**一句话：每个子系统的「问题结构」都有文献来源，但「具体做法」几乎都是我们的选择。**

---

## 6. 做不到的（写在这里，免得以后自己忘）

1. **自己产生目标。** 它是「目标由人设定，在目标下自主选择动作」。四个先验常数就是目标
   的形状，改一个数它就换一个性格——但改的是我们，不是它。
2. **无监督读懂。** 没教过就读不出来。这不是实现偷懒，是问题本身的性质：从行为反推内部
   状态**不适定**（Ng & Russell 2000 ⚠️），没有额外信息就不可能唯一恢复。
3. **好奇会饱和（noisy-TV 的本地版本）。** 它进入「歇着」后盲区读数是 0，就没有理由怀疑
   世界；世界若在这之后变脸，它不会主动发现。要让它定期抽查，得另加「多久没看就该看一眼」
   的机制——那又是人给的参数。
4. **`0` 的三重语义没有解决**，只是用置信度打了补丁（§3）。
5. **`Memory` 的容量是规则的限制**，不是架构的限制（§2.2）；要更大容量得换规则或换结构。

---

## 7. 参考文献

### ✅ 已在线核对（本次抓取原文摘要）

| 文献 | 地址 | 用于 |
|---|---|---|
| Li et al., *Ternary Weight Networks*, 2016 | arXiv:1605.04711 | 三值权重可行（**注意：讲的是权重，不是状态**） |
| Ramsauer et al., *Hopfield Networks is All You Need*, 2021 | arXiv:2008.02217 | 现代 Hopfield 的容量修正 |
| Burda et al., *Large-Scale Study of Curiosity-Driven Learning*, 2019 | arXiv:1808.04355 | 预测类奖励在随机环境中的局限 |
| Munjal et al., *Towards Robust and Reproducible Active Learning*, CVPR 2022 | arXiv:2002.09564 | 强正则下不确定性采样 ≈ 随机基线 |

### ⚠️ 待核对（来自记忆，落笔前请复核页码/DOI）

- Amit, Gutfreund & Sompolinsky (1985), *PRL* 55(14):1530–1533 —— **`0.138N` 的真正出处**
- Gardner (1988), *J. Phys. A* 21:257 —— 最优权重容量 `α_c = 2`
- Hopfield (1982), *PNAS* 79(8):2554–2558 —— 只给 `~0.15N` 经验估计
- Mehrabian & Russell (1974), *An Approach to Environmental Psychology*, MIT Press
- Mehrabian (1996), *Current Psychology* 14(4):261–292
- Metzinger (2003), *Being No One*, MIT Press
- Bongard, Zykov & Lipson (2006), *Science* 314(5802):1118–1121
- Kleene (1952), *Introduction to Metamathematics*
- Rao & Ballard (1999), *Nature Neuroscience* 2(1):79–87
- Friston (2010), *Nat Rev Neurosci* 11:127–138
- Colombo & Wright (2021), *Synthese* —— 自由能原理的不可证伪批评
- Litwin & Miłkowski (2020), *Cognitive Science* 44(7)
- Sun & Firestone (2020), *TiCS* 24(5):346–348 —— 暗室问题
- Schmidhuber (1991), SAB'91, 222–227
- Oudeyer & Kaplan (2007), *Front. Neurorobot.* 1:6
- Pathak et al. (2017), ICML —— arXiv:1705.05363
- Lindley (1956), *Ann. Math. Statist.* 27(4):986–1005
- Itti & Baldi (2009), *Vision Research* 49(10):1295–1306
- Lewis & Gale (1994), SIGIR'94
- Scheffer et al. (2001), IDA'01 —— margin sampling
- Houlsby et al. (2011) —— arXiv:1112.5745 (BALD)
- Settles (2009), *Active Learning Literature Survey*, UW–Madison CS TR 1648
- Rousseeuw (1987), *J. Comput. Appl. Math.* 20:53–65
- Davies & Bouldin (1979), *IEEE TPAMI* 1(2):224–227
- Caliński & Harabasz (1974), *Comm. Stat.* 3(1):1–27
- Arbelaitz et al. (2013), *Pattern Recognition* 46(1):243–256
- Kleinberg (2002), "An impossibility theorem for clustering", NeurIPS
- Ng & Russell (2000), ICML, 663–670 —— IRL 的不适定性
- Baker, Saxe & Tenenbaum (2011), CogSci
- Rabinowitz et al. (2018), ICML —— ToMnet
- Chow (1970), *IEEE Trans. Inf. Theory* 16(1):41–46 —— reject option
- Kosinski (2023/2024) vs Ullman (2023) —— LLM 的 ToM 测量争议

### ❌ 明确的否定结论

- **「PAD 离散化成三值」没有找到可靠先例。** 所有能回忆起的 PAD 量化工作都是分区映射
  或连续回归，不是三值联合编码。
- **「预测误差」与「信息增益」没有已发表的等价定理。** 二者的亲缘是口头类比。
- **没有普适的聚类质量指标**（Kleinberg 不可能定理）。
