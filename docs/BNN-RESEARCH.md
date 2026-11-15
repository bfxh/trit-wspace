# BNN / 三值网络研究笔记：对 trit-wspace 的可落地映射

> 2026-11-15。据公开论文的已知结论整理（**未逐篇复现实验**），每条都给出对
> `trit-wspace` 的具体映射与可判验收。

## 1. 关键论文

| 论文 | 核心 | 与三值 / 权重空间的关系 |
|---|---|---|
| BinaryConnect (arXiv:1511.00363) | 训练时权重二值化、推理用符号 | 三值权重训练侧（STE）的源头 |
| XNOR-Net (arXiv:1603.05279) | XNOR + popcount + per-channel scale | **逐位等价**的算力来源 |
| DoReFa-Net (arXiv:1606.06160) | 低位宽权重 / 激活 / 梯度 | 量化误差的预算框架 |
| TWN (arXiv:1605.04711) | 三值 + 阈值 + scale | 三值化的解析判据 |
| TTQ (arXiv:1612.01064) | 三值 + 可训练 scale | scale 是「行为不变」的自由度 |
| Bi-Real Net (arXiv:1808.04730) | 残差 + 实数激活 | 表达力补偿 |
| ReActNet (arXiv:2003.12563) | 激活重分布 | 三值网络的精度上限 |

## 2. 对 trit-wspace 的四条可落地映射

### 2.1 表达力判据（来自 BNN 的线性可分分析）

BNN 文献反复指出：二值 / 三值网络的表达能力受「加权和 + 阈值」限制。
`self_repair` 实测已撞到这条边界：3 输入 AND 需要阈值 2.5，而三值 `w·x + b`
最大只给到 2（`w=[1,1,1]`、`b=-1`），训练会卡在 `w=[1,1,0]`。

**映射**：给 `repair` 加前置检查——目标函数若落在「三值线性可分」之外，
直接返回「不可表达 + 理由」，而不是把搜索预算耗到底。

**判据**：不可表达目标在 `max_edits` 内返回 `None` 且带理由；可表达目标返回补丁。

### 2.2 逐位等价（来自 XNOR-Net）

XNOR-Net 的算力来自「二值权重 × 二值激活 = XNOR + popcount」，结果逐位确定。

**映射**：`trit-wspace` 的 `Behavior::signature()`（穷举输出指纹）就是这条路径的
离散版——不比较权重，只比较行为。`driftnet` 的 CPU↔GPU `max abs diff = 2.38e-6`
是数值层的实证。

**判据**：同一工件的 `signature` 在两次独立编译 / 运行下相同。

### 2.3 scale 是「行为不变」的自由度（来自 TWN / TTQ）

TWN / TTQ 都用「三值 + 每通道 scale」表达权重；`trit-wspace` 的 README 已钉死
「正 scale 不改行为」——这条不变量与文献一致。

**映射**：`Patch` 允许改 scale 但不把它算进行为（已有）。可以拿 scale 当
「精度旋钮」而不触发行为验证。

**判据**：只改 scale 的补丁，`signature` 不变。

### 2.4 训练侧 STE 与推理侧离散（来自 BinaryConnect）

BinaryConnect 的核心是「前向二值、反向 STE」。

**映射**：`trit-wspace` 的 `learned` / `propose_gradient` 已用 STE 打分器；
`img23d` 的几何梯度实测（留出 +0.28 / +0.46 dB）说明 STE 在三值渲染里信号很弱。

**判据**：`propose_gradient` 的候选排序与穷举 `repair` 的最优补丁一致率。

## 3. 明确没做的部分

- 本笔记只据公开摘要整理，**未逐篇跑实验**；
- BNN 的 SOTA 精度（ReActNet 等）依赖训练技巧（激活重分布、残差），
  与 `trit-wspace` 的「无梯度编辑」是不同路径，不直接可比。

## 4. 下一步（按成本排序）

1. **表达力判据**（最便宜）：`repair` 前加「三值线性可分」预检（约 50 行 + 判据）
2. **signature 稳定性测试**（中等）：跨进程 / 跨编译的指纹一致性
3. **scale 旋钮**（最便宜）：只改 scale 的补丁不触发行为验证
