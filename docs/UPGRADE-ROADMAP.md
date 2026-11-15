# 权重空间编程：升级路线（对标 2026-11 的最新工作）

> 2026-11-15。检索 arXiv 后写成。参照两篇同日（2026-11-10）的工作，对照
> `trit-wspace` 的现状给出可落地升级方向。**只据摘要，未读全文。**

## 0. 外部现状（搜到的）

| 工作 | 做了什么 | 成本 / 特点 |
|---|---|---|
| MIT Takehi et al.（GPT-6 Astra） | 读 Qwen3.5-0.8B 权重、**无梯度**修 reasoning loops | **158 agent turns / 89.7M tokens / 50 forward passes** |
| arXiv:2611.14210 Tree-Ising | 位级 Ising 编辑修语言模型 | 位级粒度 |
| arXiv:2611.13758 Mixed Signals（BioWSP） | 把权重空间编程迁到 EEG / ECG | 领域适配（信号） |

**一句话**：外部工作已经证明「读权重 → 写修复」可行，代价是一次修复要几十轮
agent 调用与上亿 token。

## 1. 差距：trit-wspace 弱在哪

| 维度 | 外部工作 | trit-wspace | 差在哪 |
|---|---|---|---|
| 模型规模 | 0.8B | 小网络（M0 边界） | Oracle 穷举不可扩展 |
| 编辑粒度 | 位级 / 实数 | trit 级 | 没有 bit 级 patch 原语 |
| 提议来源 | frontier LLM | BFS + 束搜索 + STE 打分 | 没有「LLM 提议 → 库验证」通道 |
| 成本 | 158 turns / 89.7M tokens | 1 个候选评估 | 更省，但只在小网络上成立 |
| 行为判据 | 前向 pass 抽样 | 穷举（仅小网络） | 大模型缺「指纹代替穷举」 |

**结论**：弱在**规模**与**提议质量**，强在**可判性**与**成本**。升级应当放大强项，
而不是去追 0.8B 的规模。

## 2. 六条升级方向（按可落地性排序）

### 2.1 LLM 提议 → 库验证（最该做）

外部工作的核心是「LLM 读权重、提修复」，但一次要 158 turns。trit-wspace 已有
`learned`（16 特征打分器）与 `propose_gradient`，缺的是**把外部 LLM 的候选接进来**。

**做法**：加 `wsp_propose_external`——接收外部给出的 `Edit` 列表，走
`ops::apply_patch` 做前置/后置验证，失败原样回滚。

**判据**：外部提议的接受率（与穷举 `repair` 最优补丁的一致率）；不可行提议的拒绝率。

### 2.2 行为指纹代替穷举（规模前提）

0.8B 模型不可能穷举。需要「指纹」：
- 小网络：`Behavior::signature` 穷举；
- 大模型：**留出集签名**（固定输入集 + 输出指纹），复用 `probe` / `readout`。

**判据**：指纹对「已知等价」补丁不变、对「已知不等价」补丁必变（召回 / 精确率）。

### 2.3 位级 patch 原语（对标 Tree-Ising）

trit-wspace 的最小编辑单位是 trit；Tree-Ising 做 bit-level。`wsp2` / `wsp3` 已有紧凑
容器，但 `Edit` 只有 `SetTrit` / `SetBias`。

**做法**：加 `Edit::SetBits { layer, row, col, mask, value }`（在 trit 内部改位）。

**判据**：位级编辑后 `signature` 可预测（改符号位 vs 改 scale 位）；回滚逐位还原。

### 2.4 序列级后置条件（对标 reasoning loops）

外部工作修的是「推理循环」（序列级行为）。`program` 现在的前置 / 后置是**单样本**。

**做法**：后置条件支持序列——如「输出里不得出现连续重复超过 k 次」。

**判据**：对已知循环样本，修复后循环消失且其他样本不变。

### 2.5 领域适配层（对标 BioWSP）

BioWSP 把权重空间编程用到 EEG / ECG。`trit-wspace` 的 `Oracle` 是「输入 → 输出表」，
领域适配需要「从原始信号构造 Trit 输入」。

**做法**：加一层 `domain`（如 `domain::signal`：波形 → Trit 序列 + 标签）。

**判据**：同一份 `repair` 代码在布尔与信号两个域都能跑通。

### 2.6 复合工具降 agent 成本

外部工作 158 turns；trit-wspace 的 35 个工具可以压到 **1 次调用**：
`wsp_fix` = read + localize + repair + verify + journal 一次返回。

**判据**：同一修复任务，MCP 调用次数从 N 降到 1，结果逐位一致。

## 3. 不建议做的

- **追 0.8B 级规模**：要 GPU + 分块 + 指纹三件套全做完，且三值表达力在大模型上未验证；
- **照搬 Tree-Ising 的位级实现**：它编辑 f32 的位，与三值语义不同；先做 2.3 的最小位原语。

## 4. 建议的下一步

**2.1（LLM 提议 → 库验证）+ 2.6（复合工具）**：两者都不动模型结构，能直接借用外部
LLM 的提议能力，同时用 trit-wspace 的穷举与回滚兜底——这正是「比 158 turns 便宜」的路径。
