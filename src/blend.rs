//! 复合感受：当不止一种感受同时在场。
//!
//! [`crate::affect::Affect`] 是「27 态选一个」——它表达不了「苦乐参半」：`pleasure`
//! 只能取 `Pos` / `Zero` / `Neg` 之一，两种对立感受一混合就被压成中性，信息没了。
//!
//! 这个模块把感受从「一个」变成「一组」，并给出三个可算的读数：
//!
//! | 读数 | 含义 |
//! |---|---|
//! | `mixedness` | 在场感受占 27 态的比例 |
//! | `ambivalence` | 同一维度上同时出现 `Pos` 与 `Neg` 的维度数 / 3 |
//! | `clarity` | 第一名与第二名的强度差 |
//!
//! ## 关键：折平现象
//!
//! [`Blend::to_affect`] 会把一组感受折成单一感受（每维加权多数）。**它会丢掉混合信息**：
//! 苦与乐等强时 `pleasure` 折成 `Zero`——「既不苦也不乐」，可实际上两者都在。
//!
//! 所以判断「复杂」不能看折出来的那个 `Affect`，要看 [`Blend::ambivalence`]。
//! 测试 `blend_flattens_to_neutral_when_opposed` 把这个坑钉住了。
//!
//! ## 边界
//!
//! 这是「复合感受的编码与读数」，不是「它真的有矛盾心理」。它能算「哪几维在拉扯、
//! 拉扯得多厉害」，不能算「这种拉扯是什么滋味」。

use crate::affect::{Affect, DIMS};
use crate::trit::Trit;

/// 基本感受的种数（`P × A × D`）。
pub const STATES: usize = 27;

/// 单种感受的强度上限。
pub const MAX_STRENGTH: u8 = 2;

/// 一组同时存在的感受。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blend {
    /// 27 态各自的强度：`0` 不在场，`1` 弱，`2` 强。
    strengths: [u8; STATES],
    /// 已「解释」的维度（第 `dim` 位为 1 即该维矛盾已被理解，但仍未被消除）。
    explained: u8,
}

impl Default for Blend {
    fn default() -> Self {
        Self::new()
    }
}

impl Blend {
    /// 空：没有任何感受。
    #[must_use]
    pub const fn new() -> Self {
        Self {
            strengths: [0; STATES],
            explained: 0,
        }
    }

    /// 加一种感受（builder 风格）。
    #[must_use]
    pub fn with(mut self, affect: Affect, strength: u8) -> Self {
        self.add(affect, strength);
        self
    }

    /// 加一种感受；同一态取较大强度，不会无限叠加。
    pub fn add(&mut self, affect: Affect, strength: u8) {
        let slot = &mut self.strengths[index(&affect)];
        *slot = (*slot).max(strength.min(MAX_STRENGTH));
    }

    /// 在场的基本感受，按强度降序（同强度按下标）。
    #[must_use]
    pub fn active(&self) -> Vec<(Affect, u8)> {
        let all = Affect::all();
        let mut out: Vec<(Affect, u8)> = (0..STATES)
            .filter(|state| self.strengths[*state] > 0)
            .map(|state| (all[state], self.strengths[state]))
            .collect();
        out.sort_by(|left, right| {
            right
                .1
                .cmp(&left.1)
                .then_with(|| index(&left.0).cmp(&index(&right.0)))
        });
        out
    }

    /// 在场的感受种数。
    #[must_use]
    pub fn count(&self) -> usize {
        self.strengths
            .iter()
            .filter(|strength| **strength > 0)
            .count()
    }

    /// 混合度：在场种数 / 27（0..=1）。
    #[must_use]
    pub fn mixedness(&self) -> f64 {
        self.count() as f64 / STATES as f64
    }

    /// 矛盾度：同一维度上同时出现 `Pos` 与 `Neg` 的维度数 / 3。
    ///
    /// 这是「苦乐参半」的可计算版本：`pleasure` 上既有一个 `Pos` 感受、又有一个
    /// `Neg` 感受，就算这一维在拉扯。
    #[must_use]
    pub fn ambivalence(&self) -> f64 {
        self.conflict_dims() as f64 / DIMS as f64
    }

    /// 有几维在互相拉扯。
    fn conflict_dims(&self) -> usize {
        let active = self.active();
        (0..DIMS)
            .filter(|dim| {
                let mut positive = false;
                let mut negative = false;
                for (affect, _) in &active {
                    match affect.encode()[*dim] {
                        Trit::Pos => positive = true,
                        Trit::Neg => negative = true,
                        Trit::Zero => {}
                    }
                }
                positive && negative
            })
            .count()
    }

    /// 最强的那一种感受。
    #[must_use]
    pub fn dominant(&self) -> Option<(Affect, u8)> {
        self.active().into_iter().next()
    }

    /// 主导清晰度：第一名与第二名的强度差 / 2（0..=1）。
    ///
    /// 只有一种感受时记 `1.0`——没有竞争者，主导是清楚的。
    #[must_use]
    pub fn clarity(&self) -> f64 {
        let active = self.active();
        let first = active.first().map_or(0, |(_, strength)| *strength);
        let second = active.get(1).map_or(0, |(_, strength)| *strength);
        match active.len() {
            0 => 0.0,
            1 => 1.0,
            _ => f64::from(first.saturating_sub(second)) / f64::from(MAX_STRENGTH),
        }
    }

    /// 折成单一感受：每维按强度加权多数。
    ///
    /// **会丢掉混合信息**——苦乐等强时 `pleasure` 折成 `Zero`。要保留「苦乐参半」，
    /// 读 [`Self::ambivalence`]，不要只看这个出口。
    #[must_use]
    pub fn to_affect(&self) -> Affect {
        let active = self.active();
        let pick = |dim: usize| {
            let mut positive = 0u32;
            let mut negative = 0u32;
            for (affect, strength) in &active {
                match affect.encode()[dim] {
                    Trit::Pos => positive += u32::from(*strength),
                    Trit::Neg => negative += u32::from(*strength),
                    Trit::Zero => {}
                }
            }
            if positive > negative {
                Trit::Pos
            } else if negative > positive {
                Trit::Neg
            } else {
                Trit::Zero
            }
        };
        Affect::new(pick(0), pick(1), pick(2))
    }

    /// 衰减：所有强度减去 `amount`。
    pub fn decay(&mut self, amount: u8) {
        for strength in &mut self.strengths {
            *strength = strength.saturating_sub(amount);
        }
    }

    /// 合并：逐态取较大强度，解释标记取并集。
    pub fn merge(&mut self, other: &Self) {
        for (slot, value) in self.strengths.iter_mut().zip(other.strengths) {
            *slot = (*slot).max(value);
        }
        self.explained |= other.explained;
    }

    /// 清空。
    pub fn clear(&mut self) {
        self.strengths = [0; STATES];
        self.explained = 0;
    }

    /// 某一种感受的强度。
    #[must_use]
    pub fn strength_of(&self, affect: &Affect) -> u8 {
        self.strengths[index(affect)]
    }

    /// 这一维上是否同时有 `Pos` 与 `Neg`。
    fn dim_conflicted(&self, dim: usize) -> bool {
        let active = self.active();
        let mut positive = false;
        let mut negative = false;
        for (affect, _) in &active {
            match affect.encode()[dim] {
                Trit::Pos => positive = true,
                Trit::Neg => negative = true,
                Trit::Zero => {}
            }
        }
        positive && negative
    }

    /// 给一维矛盾挂一个「解释」：**矛盾还在，但被理解了**。
    ///
    /// 这是与 [`Self::resolve`] 相反的一条路——`resolve` 丢掉一侧（取舍），
    /// `explain` 保留两侧、只标记「我知道它为什么矛盾」。返回是否是新的解释。
    pub fn explain(&mut self, dim: usize) -> bool {
        if dim >= DIMS || (self.explained & (1u8 << dim)) != 0 {
            return false;
        }
        if !self.dim_conflicted(dim) {
            return false;
        }
        self.explained |= 1u8 << dim;
        true
    }

    /// 每维都试着解释，返回新解释了几个维度。
    pub fn explain_all(&mut self) -> usize {
        (0..DIMS).filter(|dim| self.explain(*dim)).count()
    }

    /// 已解释且仍然矛盾的维度数。
    #[must_use]
    pub fn explained_count(&self) -> usize {
        (0..DIMS)
            .filter(|dim| (self.explained & (1u8 << *dim)) != 0 && self.dim_conflicted(*dim))
            .count()
    }

    /// **未解释**的矛盾度——`resolve` 该不该急，看这个而不是 [`Self::ambivalence`]。
    ///
    /// 已解释的矛盾不再算「需要动手」：理解不等于消除，但足以让人不再急着取舍。
    #[must_use]
    pub fn unexplained(&self) -> f64 {
        let dims = self.conflict_dims();
        if dims == 0 {
            return 0.0;
        }
        (dims - self.explained_count()) as f64 / DIMS as f64
    }

    /// 在一维上「承认一边」：保留强度更大的一侧，把另一侧的感受清掉。
    ///
    /// 等强时保留 `Pos` 一侧（`>=`），这是我们的取舍——保守的选择。
    /// 返回是否真的发生了取舍（那一维本来没有对立就不动）。
    pub fn resolve(&mut self, dim: usize) -> bool {
        if dim >= DIMS {
            return false;
        }
        let all = Affect::all();
        let mut positive: Vec<usize> = Vec::new();
        let mut negative: Vec<usize> = Vec::new();
        for (state, affect) in all.iter().enumerate() {
            if self.strengths[state] == 0 {
                continue;
            }
            match affect.encode()[dim] {
                Trit::Pos => positive.push(state),
                Trit::Neg => negative.push(state),
                Trit::Zero => {}
            }
        }
        if positive.is_empty() || negative.is_empty() {
            return false;
        }
        let pos_weight: u32 = positive
            .iter()
            .map(|state| u32::from(self.strengths[*state]))
            .sum();
        let neg_weight: u32 = negative
            .iter()
            .map(|state| u32::from(self.strengths[*state]))
            .sum();
        let losers = if pos_weight >= neg_weight {
            negative
        } else {
            positive
        };
        for state in losers {
            self.strengths[state] = 0;
        }
        // 那一维不再矛盾了，解释标记也随之失效
        self.explained &= !(1u8 << dim);
        true
    }

    /// 每维都试着承认一边，返回**矛盾维度减少了几维**。
    ///
    /// 注意：清掉某一维的少数派时，如果那个感受在其他维上也是少数派，它会**整体**
    /// 被清掉，于是那些维度的对立一并消失。所以返回值看的是「矛盾维度减少了多少」，
    /// 不是「`resolve` 成功调用了几次」。
    pub fn resolve_all(&mut self) -> usize {
        let before = self.conflict_dims();
        for dim in 0..DIMS {
            self.resolve(dim);
        }
        before - self.conflict_dims()
    }
}

/// 感受在 27 态里的下标（与 [`Affect::all`] 的顺序一致）。
fn index(affect: &Affect) -> usize {
    let pleasure = (affect.pleasure.to_i8() + 1) as usize;
    let arousal = (affect.arousal.to_i8() + 1) as usize;
    let dominance = (affect.dominance.to_i8() + 1) as usize;
    pleasure * 9 + arousal * 3 + dominance
}
