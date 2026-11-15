//! 预测器与惊讶：让「问题」第一次有可计算的定义。
//!
//! 在这之前 [`crate::cycle::Cycle`] 从不预期任何东西，只记录。没有预期就没有
//! 「落空」，于是「它哪里有问题」只能靠外面告诉它。这个模块补上前半句。
//!
//! ## 预测什么
//!
//! 一阶马尔可夫：给定这一拍的三值状态，预测下一拍的状态。状态空间 `3^width`
//! （`width ≤ 8` → 最多 6561 项），小到可以**穷举验证**每个状态都落在自己的表项上。
//!
//! ## 每位存三条票，不是「加一减一」
//!
//! 一开始我用 `count += next[bit].to_i8()`，结果学不到「预期是 `Zero`」——`Zero`
//! 贡献 0 票，与「没学过」在下标上完全一样，`covered` 也会把学过的状态当成没见过。
//! 所以每位存 `[neg, zero, pos]` 三条计数，预测取**唯一众数**：
//!
//! | 情形 | 预测 | 是否「有把握」 |
//! |---|---|---|
//! | 三条全 0（没学过） | `Zero` | 否 |
//! | 并列最大（打平） | `Zero` | 否 |
//! | 唯一众数是 `zero` 票 | `Zero` | **是**（它明确预期中性） |
//! | 唯一众数是 `pos` / `neg` | `Pos` / `Neg` | 是 |
//!
//! 「有把握」与预测值是两个维度——这正是三值在这里的麻烦之处，`Zero` 同时承担
//! 「预期为中性」和「我不知道」，只能用置信度把它们拆开。
//!
//! ## 惊讶有两种，别混成一个数
//!
//! | 读数 | 含义 |
//! |---|---|
//! | `error` | 有把握、却错了——**惊讶** |
//! | `blind` | 没把握（没学过，或打平）——**没预料**，不算错，但也没有信息 |
//!
//! 这与 [`crate::self_model::SelfModel`] 的「说错 / 不知道」是同一条区分：只报
//! `error` 会奖励沉默（什么都不预测就永远不会错），只报 `blind` 会惩罚谨慎。
//!
//! 边界：这是「对下一拍状态的统计预期」，不是「对世界的理解」。它能说
//! 「我没想到会这样」，不能说「我知道为什么会这样」。

use crate::error::{Error, Result};
use crate::trit::Trit;

/// 状态位数上限（`3^8 = 6561` 项，穷举与内存都可控）。
pub const MAX_WIDTH: usize = 8;

/// 一次预期与实际之间的差。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Surprise {
    /// 有把握、却与实测相反的位数。
    pub error: usize,
    /// 没把握（没学过或打平）的位数。
    pub blind: usize,
    /// 第一处「有把握却落空」的位——`None` 表示没说错。
    pub first_error: Option<usize>,
}

impl Surprise {
    /// 是否真的被惊到：有把握却落空。
    #[must_use]
    pub const fn is_surprised(&self) -> bool {
        self.error > 0
    }

    /// 是否完全没预料到（没有说错，但也没说什么）。
    #[must_use]
    pub const fn is_blind(&self) -> bool {
        self.error == 0 && self.blind > 0
    }
}

/// 三值状态的一阶预测器。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Predictor {
    width: usize,
    states: usize,
    /// `states × width × 3` 的票数：每位 `[neg, zero, pos]`。
    votes: Vec<i32>,
}

impl Predictor {
    /// 新建一个什么都没学过的预测器。
    pub fn new(width: usize) -> Result<Self> {
        if width == 0 {
            return Err(Error::Shape {
                what: "predictor width",
                expected: 1,
                got: 0,
            });
        }
        if width > MAX_WIDTH {
            return Err(Error::DomainTooLarge {
                vars: width,
                limit: MAX_WIDTH,
            });
        }
        let states = 3usize.pow(width as u32);
        Ok(Self {
            width,
            states,
            votes: vec![0; states * width * 3],
        })
    }

    /// 状态位数。
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// 状态空间大小（`3^width`）。
    #[must_use]
    pub const fn states(&self) -> usize {
        self.states
    }

    /// 状态落在哪个表项（第 0 位是最低位）。
    pub fn index_of(&self, state: &[Trit]) -> Result<usize> {
        self.check(state, "state")?;
        Ok(self.encode(state))
    }

    /// 预测下一拍。没学过或打平给 `Zero`。
    pub fn predict(&self, state: &[Trit]) -> Result<Vec<Trit>> {
        self.check(state, "state")?;
        let index = self.encode(state);
        Ok((0..self.width)
            .map(|bit| self.predict_bit(index, bit).0)
            .collect())
    }

    /// 学一次状态转移：`state → next`。
    pub fn learn(&mut self, state: &[Trit], next: &[Trit]) -> Result<()> {
        self.check(state, "state")?;
        self.check(next, "next")?;
        let index = self.encode(state);
        for (bit, trit) in next.iter().enumerate() {
            let slot = self.slot(index, bit) + bucket(*trit);
            self.votes[slot] = self.votes[slot].saturating_add(1);
        }
        Ok(())
    }

    /// 这个状态有没有任何投票记录。
    pub fn seen(&self, state: &[Trit]) -> Result<bool> {
        self.check(state, "state")?;
        let index = self.encode(state);
        Ok((0..self.width).any(|bit| {
            let base = self.slot(index, bit);
            self.votes[base..base + 3].iter().any(|count| *count != 0)
        }))
    }

    /// 评估一次预测：`state` 给出的预期 vs 实际 `actual`。
    pub fn assess(&self, state: &[Trit], actual: &[Trit]) -> Result<Surprise> {
        self.check(state, "state")?;
        self.check(actual, "actual")?;
        let index = self.encode(state);
        let mut surprise = Surprise::default();
        for (bit, fact) in actual.iter().enumerate() {
            let (guess, confident) = self.predict_bit(index, bit);
            if !confident {
                surprise.blind += 1;
            } else if guess != *fact {
                surprise.error += 1;
                if surprise.first_error.is_none() {
                    surprise.first_error = Some(bit);
                }
            }
        }
        Ok(surprise)
    }

    /// 学过的状态数。
    #[must_use]
    pub fn covered(&self) -> usize {
        (0..self.states)
            .filter(|index| {
                (0..self.width).any(|bit| {
                    let base = self.slot(*index, bit);
                    self.votes[base..base + 3].iter().any(|count| *count != 0)
                })
            })
            .count()
    }

    /// 某状态的某一位：(预测值, 是否有把握)。
    ///
    /// 「有把握」= 三条票里有**唯一**众数（且至少一票）。打平与空表都没有把握，
    /// 但只有「唯一众数是 `zero`」才算「明确预期为中性」。
    fn predict_bit(&self, index: usize, bit: usize) -> (Trit, bool) {
        let base = self.slot(index, bit);
        let counts = [self.votes[base], self.votes[base + 1], self.votes[base + 2]];
        let best = counts.iter().copied().max().unwrap_or(0);
        if best == 0 {
            return (Trit::Zero, false);
        }
        if counts.iter().filter(|count| **count == best).count() > 1 {
            return (Trit::Zero, false);
        }
        let winner = counts
            .iter()
            .position(|count| *count == best)
            .expect("有唯一众数");
        (bucket_trit(winner), true)
    }

    /// `(状态下标, 位) → 票桶起点`。
    fn slot(&self, index: usize, bit: usize) -> usize {
        (index * self.width + bit) * 3
    }

    /// 状态 → 表项下标，按 `(digit + 1) * 3^位` 累加。
    fn encode(&self, state: &[Trit]) -> usize {
        let mut index = 0;
        let mut power = 1;
        for trit in state {
            index += (trit.to_i8() + 1) as usize * power;
            power *= 3;
        }
        index
    }

    /// 长度校验。
    fn check(&self, bits: &[Trit], what: &'static str) -> Result<()> {
        if bits.len() != self.width {
            return Err(Error::Shape {
                what,
                expected: self.width,
                got: bits.len(),
            });
        }
        Ok(())
    }
}

/// 三值 → 票桶下标（`neg` / `zero` / `pos`）。
const fn bucket(trit: Trit) -> usize {
    match trit {
        Trit::Neg => 0,
        Trit::Zero => 1,
        Trit::Pos => 2,
    }
}

/// 票桶下标 → 三值。
const fn bucket_trit(bucket: usize) -> Trit {
    match bucket {
        0 => Trit::Neg,
        1 => Trit::Zero,
        _ => Trit::Pos,
    }
}
