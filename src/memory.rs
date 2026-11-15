//! 用突触权重当记忆：Hopfield 式三值联想记忆。
//!
//! 记忆不是「存在某个数组里」，而是**分布在权重中**：
//! `w_ij += x_i · x_j`（Hebbian），召回时让网络自己迭代到稳定态。
//!
//! 三值版本的两个特点：
//! 1. 输入/输出都是 `{-1, 0, +1}`，`0` 天然表示「这一位不知道」——正是部分线索；
//! 2. 权重是整数累加（不是 trit），所以不丢信息，但**容量受模式正交性限制**。
//!
//! 判据：完整线索必召回原模式；部分线索（半数置 0）在正交模式下也能召回；
//! 未写入时网络保持线索不变（稳定态 = 无外力）。

use crate::error::{Error, Result};
use crate::trit::Trit;

/// 一个联想记忆网络。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Memory {
    n: usize,
    /// `n × n` 整数权重（行主序，无自反馈）。
    weights: Vec<i32>,
    stored: usize,
}

impl Memory {
    /// 新建 `n` 个神经元的空记忆。
    #[must_use]
    pub fn new(n: usize) -> Self {
        Self {
            n,
            weights: vec![0; n * n],
            stored: 0,
        }
    }

    /// 神经元数。
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// 已写入的模式数。
    #[must_use]
    pub const fn stored(&self) -> usize {
        self.stored
    }

    /// Hebbian 写入一个模式：`w_ij += x_i · x_j`（跳过自反馈）。
    pub fn store(&mut self, pattern: &[Trit]) -> Result<()> {
        if pattern.len() != self.n {
            return Err(Error::Shape {
                what: "pattern",
                expected: self.n,
                got: pattern.len(),
            });
        }
        let values: Vec<i32> = pattern.iter().map(|trit| i32::from(trit.to_i8())).collect();
        for i in 0..self.n {
            for j in 0..self.n {
                if i == j {
                    continue;
                }
                self.weights[i * self.n + j] += values[i] * values[j];
            }
        }
        self.stored += 1;
        Ok(())
    }

    /// 召回：从线索出发异步迭代，直到稳定或步数用尽。
    ///
    /// 线索里的 `Zero` 表示「这一位不知道」——它不参与加权和，因此相当于部分线索。
    pub fn recall(&self, cue: &[Trit], steps: usize) -> Result<Vec<Trit>> {
        if cue.len() != self.n {
            return Err(Error::Shape {
                what: "cue",
                expected: self.n,
                got: cue.len(),
            });
        }
        let mut state: Vec<i32> = cue.iter().map(|trit| i32::from(trit.to_i8())).collect();
        for _ in 0..steps {
            let mut changed = false;
            for i in 0..self.n {
                let base = i * self.n;
                let mut sum = 0i32;
                for (j, &value) in state.iter().enumerate() {
                    sum += self.weights[base + j] * value;
                }
                // 符号更新；和为 0 时保持不动（能量平台上不强行翻转）
                let next = if sum > 0 {
                    1
                } else if sum < 0 {
                    -1
                } else {
                    state[i]
                };
                if next != state[i] {
                    state[i] = next;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        Ok(state
            .iter()
            .map(|&value| Trit::from_i8(value as i8).expect("±1/0"))
            .collect())
    }

    /// 两个模式之间的 Hamming 距离。
    #[must_use]
    pub fn distance(left: &[Trit], right: &[Trit]) -> usize {
        left.iter()
            .zip(right)
            .filter(|(left, right)| left != right)
            .count()
    }
}
