//! 读懂感受：从行为观测反推 PAD，并给出**我有多确定**。
//!
//! 之前 `Cycle::step` 的 `sense: Affect` 是外面传进来的——那不是「读懂」，那是
//! 「被告知」。这个模块补上反推这一半，并且带回一个置信度，好让「读不准」这件事
//! 能接上 `crate::motive` 的「多看一眼」。
//!
//! ## 读法是学来的，不是天生的
//!
//! 27 种感受各有一个**观测模板**（每种感受的典型样子）。`teach` 把一次观测记到某个
//! 感受名下，模板按多数票累积；`read` 在学过的模板里找最近的，返回：
//!
//! | 字段 | 含义 |
//! |---|---|
//! | `affect` | 最可能的那个感受 |
//! | `distance` | 与它的距离（差几位） |
//! | `margin` | 第一名与第二名的距离差——**越大越确定** |
//! | `candidates` | 参与比较的模板数 |
//! | `known` | 有没有学过任何模板 |
//!
//! 边界：**它不能凭空读懂。** 得先有人告诉它几次「这种样子是什么感受」（`teach`），
//! 之后才能反推。文档不假装这是无师自通；婴儿读表情也是先被示范过的。
//!
//! ## 置信度是保守的
//!
//! 只学过一种感受时 `margin` 记 1，不记满分——没有比较对象，就不算确定。
//! 两种感受的模板距离相同时 `margin` 为 0，它承认分不开。
//!
//! ## 折算成「几位没把握」
//!
//! [`Reading::uncertainty`] 把置信度折成 0 / 1 / 3 位，正好对上三感受维度：
//!
//! | 情形 | 不确定位数 |
//! |---|---|
//! | 确定（学过、有比较、`margin ≥ 2`） | 0 |
//! | 略犹豫（`margin == 1`） | 1 |
//! | 读不出来 / 分不开 | 3 |
//!
//! 于是「读不准」可以直接加进决策器的盲区，不需要另造一套机制。

use crate::affect::Affect;
use crate::error::{Error, Result};
use crate::trit::Trit;

/// 27 种感受（`P × A × D`）。
pub const TEMPLATES: usize = 27;

/// 读出来的结果。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reading {
    /// 最可能的感受。
    pub affect: Affect,
    /// 与它的距离（差几位）。
    pub distance: usize,
    /// 第一名与第二名的距离差；越大越确定。
    pub margin: usize,
    /// 参与比较的模板数。
    pub candidates: usize,
    /// 是否学过任何模板。
    pub known: bool,
}

impl Reading {
    /// 读不出来时的占位（什么都没学过）。
    #[must_use]
    fn empty(width: usize) -> Self {
        Self {
            affect: Affect::neutral(),
            distance: width,
            margin: 0,
            candidates: 0,
            known: false,
        }
    }

    /// 是否有把握：学过、有比较、且第一二名拉开了距离。
    #[must_use]
    pub const fn is_confident(&self) -> bool {
        self.known && self.margin >= 2
    }

    /// 折算成「几位感受没把握」（0 / 1 / 3）。
    #[must_use]
    pub const fn uncertainty(&self) -> usize {
        if self.is_confident() {
            0
        } else if self.known && self.margin == 1 {
            1
        } else {
            3
        }
    }

    /// 一句话诊断。
    #[must_use]
    pub fn verdict(&self) -> &'static str {
        if !self.known {
            "读不出来（还没被教过）"
        } else if self.margin == 0 {
            "分不开（两种感受看起来一样）"
        } else if self.margin == 1 {
            "勉强读（只差一位，像是在猜）"
        } else {
            "读得准"
        }
    }
}

/// 学会「什么样子对应什么感受」的读法。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reader {
    width: usize,
    /// 27 个模板，顺序与 [`Affect::all`] 一致。
    templates: Vec<Affect>,
    /// `TEMPLATES × width × 3` 的票数：每个模板每位 `[neg, zero, pos]`。
    votes: Vec<i32>,
}

impl Reader {
    /// 新建一个什么都读不出来的读法。
    pub fn new(width: usize) -> Result<Self> {
        if width == 0 {
            return Err(Error::Shape {
                what: "reader width",
                expected: 1,
                got: 0,
            });
        }
        Ok(Self {
            width,
            templates: Affect::all(),
            votes: vec![0; TEMPLATES * width * 3],
        })
    }

    /// 观测宽度。
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// 教它一次：「这种样子，是这种感受」。
    pub fn teach(&mut self, observation: &[Trit], affect: &Affect) -> Result<()> {
        self.check(observation)?;
        let index = index_of(affect);
        for (bit, trit) in observation.iter().enumerate() {
            let slot = self.slot(index, bit) + bucket(*trit);
            self.votes[slot] = self.votes[slot].saturating_add(1);
        }
        Ok(())
    }

    /// 读一次：在学过的模板里找最近的。
    pub fn read(&self, observation: &[Trit]) -> Result<Reading> {
        self.check(observation)?;
        let mut candidates = 0usize;
        let mut best = usize::MAX;
        let mut second = usize::MAX;
        let mut best_index = 0usize;

        for index in 0..TEMPLATES {
            if !self.taught(index) {
                continue;
            }
            candidates += 1;
            let distance = self.distance(index, observation);
            if distance < best {
                second = best;
                best = distance;
                best_index = index;
            } else if distance < second {
                second = distance;
            }
        }

        if candidates == 0 {
            return Ok(Reading::empty(self.width));
        }

        // 只有一种模板时不记满分：没有比较对象，就不算确定。
        let margin = if candidates < 2 {
            1
        } else {
            second.saturating_sub(best)
        };

        Ok(Reading {
            affect: self.templates[best_index],
            distance: best,
            margin,
            candidates,
            known: true,
        })
    }

    /// 这个感受有没有被教过。
    #[must_use]
    pub fn knows(&self, affect: &Affect) -> bool {
        self.taught(index_of(affect))
    }

    /// 学过多少种感受。
    #[must_use]
    pub fn taught_count(&self) -> usize {
        (0..TEMPLATES).filter(|index| self.taught(*index)).count()
    }

    /// 某模板的某一位：唯一众数，否则 `Zero`。
    fn template_bit(&self, index: usize, bit: usize) -> Trit {
        let base = self.slot(index, bit);
        let counts = [self.votes[base], self.votes[base + 1], self.votes[base + 2]];
        let best = counts.iter().copied().max().unwrap_or(0);
        if best == 0 {
            return Trit::Zero;
        }
        if counts.iter().filter(|count| **count == best).count() > 1 {
            return Trit::Zero;
        }
        let winner = counts
            .iter()
            .position(|count| *count == best)
            .expect("有唯一众数");
        bucket_trit(winner)
    }

    /// 与某模板的距离（差几位）。
    fn distance(&self, index: usize, observation: &[Trit]) -> usize {
        (0..self.width)
            .filter(|bit| self.template_bit(index, *bit) != observation[*bit])
            .count()
    }

    /// 这个模板有没有任何票。
    fn taught(&self, index: usize) -> bool {
        (0..self.width).any(|bit| {
            let base = self.slot(index, bit);
            self.votes[base..base + 3].iter().any(|count| *count != 0)
        })
    }

    /// `(模板下标, 位) → 票桶起点`。
    fn slot(&self, index: usize, bit: usize) -> usize {
        (index * self.width + bit) * 3
    }

    /// 观测长度校验。
    fn check(&self, observation: &[Trit]) -> Result<()> {
        if observation.len() != self.width {
            return Err(Error::Shape {
                what: "observation",
                expected: self.width,
                got: observation.len(),
            });
        }
        Ok(())
    }
}

/// 感受在 27 个模板里的下标（与 [`Affect::all`] 的顺序一致）。
fn index_of(affect: &Affect) -> usize {
    let pleasure = (affect.pleasure.to_i8() + 1) as usize;
    let arousal = (affect.arousal.to_i8() + 1) as usize;
    let dominance = (affect.dominance.to_i8() + 1) as usize;
    pleasure * 9 + arousal * 3 + dominance
}

/// 三值 → 票桶下标。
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
