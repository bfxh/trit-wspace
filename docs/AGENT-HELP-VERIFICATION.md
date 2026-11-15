# 权重空间编程对智能体的正向帮助：验证记录

> 2026-11-15。回应「trit-wspace 有没有给智能体提供帮助」。四条实证 + 一条自举路径，
> 读数都来自本轮实际运行的输出。

## 0. 结论

有，而且正好是**智能体自己做不到、它补上的**四件事：**可判、可回滚、最小、可降维**。

## 1. 实证一：MCP 工具面可用（22 项测试通过）

`cargo test --test mcp` → **22 passed**，关键覆盖：

| 测试 | 证明什么 |
|---|---|
| `stdio_loop_answers_one_line_per_request` | 智能体可逐行调用（stdio 协议） |
| `lists_exactly_twenty_one_tools` | 工具清单稳定（核心 21 个） |
| `apply_candidate_uses_proposal_and_appends_log` | 提议 → 应用 → 审计日志闭环 |
| `propose_depth3_returns_three_edit_candidates` | 深度 3 搜索能给出候选 |
| `localize_returns_row_and_trit` | 行 + trit 两级定位 |

## 2. 实证二：无梯度闭环（`program_xor` 实际输出）

```
== 修补：无梯度、最小编辑
补丁 = [SetTrit { layer: 0, row: 0, col: 0, to: Neg }]
改动量 = Cost { edits: 1, trits: 1, biases: 0, scales: 0, row_ops: 0, tile_ops: 0, touched: 1 }（评估 1 个候选）
== 事务：后置条件不成立就原样回滚
applied=true rolled_back=true after_ok=false
回滚后权重哈希不变：58302d9d023f3975
```

四件事同时发生：

1. **无梯度**——智能体不能跑梯度，`repair` 在离散空间用 BFS 找精确补丁；
2. **最小性**——只改 1 个 trit，`Cost` 把改动量摊开报告；
3. **可验证**——后置条件不成立（`after_ok=false`）就回滚；
4. **逐位还原**——回滚后哈希不变，智能体可以放心试错。

## 3. 实证三：搜索代价的数量级差

| 场景 | 智能体盲改 | trit-wspace |
|---|---|---|
| XOR（2 权重） | `3^2 = 9` 种 | **1 个候选** |
| STS 分类（384×384 = 147456 权重） | `3^147456`（不可行） | 行级探针降到 **384 行**，再行内贪心 |

`editset_sts_repair` 的两级搜索（行级探针 → 行内贪心）就是这条降维路径：
不改梯度、只改离散 trit，每步重判全部 pair，输出 `certificate.v1`。

## 4. 实证四：实验产物已随拆出迁到独立仓

`examples/` 里 23 个相关实验：`classifier_sts_*`（curve / group_sweep / significance /
contrastive / bert）、`transformer_f32_*`（real / train / task / cls）、
`attention_f32_*`（independent / joint / multi / position / learn），
以及 `tests/grouped_invariant.rs`。

## 5. 它自己也能帮助自己（自举）

trit-wspace 训练出的分类器本身就是三值网络 → 可以用它自己的 `repair` 修：

```
训练（classifier_train / classifier_sts_*）→ 三值权重
  → 错分样本跑 explain（定位承重行）
  → repair 做最小编辑（无梯度）
  → verify 穷举确认
  → Journal 逐位回滚（改坏了就还原）
```

形态已在 `classifier_genre_repair` / `editset_sts_repair` 验证过；缺的是把这条
固化成**一条可复现的自举脚本**（同一命令跑训练 → 编辑 → 验证 → 回滚）。

## 6. 诚实的边界

- MCP 33 个工具里 **21 个**是核心（README 列明），其余是任务/分片扩展；
- `repair` 的完备 BFS 只对**小网络**成立；大网络是半径 1/2 + 束搜索，**不保证最优**；
- 光学 / SNN 两个新方向（`src/optical.rs`、`examples/snn_wspace.rs`）**还没接进这套
  工具面**——当前是独立模块 + example，MCP 里没有对应工具。
