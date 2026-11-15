//! 三档语义的 2-trit 编码与判据。
//!
//! 三档（低/中/高）用两个 trit 编码：
//!
//! | 档位 | 编码 |
//! |---|---|
//! | 低 | `(Neg, Neg)` |
//! | 中 | `(Neg, Pos)` |
//! | 高 | `(Pos, Pos)` |
//!
//! 两个 trit 共 9 种组合，其中 6 种非法。`decode` 只认合法组合；
//! `legalize` 把任意组合按「`Pos` 的个数」映射到档位（0/1/2），
//! 这样模型输出 `(Pos, Neg)` 这类矛盾组合时也有确定解释，而不是直接算错。
//!
//! 判据三档：严格 / 邻档容忍 / 中档容忍。跨两档在任何判据下都不算对。

use crate::trit::Trit;

/// 档位数。
pub const TIERS: usize = 3;

/// 档位 → 两位 trit 编码。
#[must_use]
pub fn encode(tier: usize) -> [Trit; 2] {
    match tier {
        0 => [Trit::Neg, Trit::Neg],
        1 => [Trit::Neg, Trit::Pos],
        _ => [Trit::Pos, Trit::Pos],
    }
}

/// 两位 trit → 档位；非法组合返回 `None`。
#[must_use]
pub fn decode(bits: [Trit; 2]) -> Option<usize> {
    match bits {
        [Trit::Neg, Trit::Neg] => Some(0),
        [Trit::Neg, Trit::Pos] => Some(1),
        [Trit::Pos, Trit::Pos] => Some(2),
        _ => None,
    }
}

/// 任意组合 → 档位（按 `Pos` 的个数）。
///
/// 对合法组合等价于 `decode` 的返回值；对非法组合给出确定解释
/// （`Pos` 越多档越高），因此是**幂等**的，也不会跳档。
#[must_use]
pub fn legalize(bits: [Trit; 2]) -> usize {
    bits.iter().filter(|trit| **trit == Trit::Pos).count()
}

/// 判定判据。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Criterion {
    /// 严格：预测档位必须与期望完全一致。
    Strict,
    /// 邻档容忍：差一档也算对。
    Adjacent,
    /// 中档容忍：只要期望或预测涉及中档就算对。
    Mid,
}

/// 该判据下这次预测是否算对；非法编码（`None`）一律算错。
#[must_use]
pub fn matches(criterion: Criterion, expected: usize, predicted: Option<usize>) -> bool {
    let Some(predicted) = predicted else {
        return false;
    };
    match criterion {
        Criterion::Strict => predicted == expected,
        Criterion::Adjacent => predicted.abs_diff(expected) <= 1,
        Criterion::Mid => predicted == expected || expected == 1 || predicted == 1,
    }
}
/// 3 位编码的档位数。
pub const TIERS3: usize = 3;

/// 档位 → 3 位 trit 编码（低/中/高 = 全 `Neg` / 全 `Zero` / 全 `Pos`）。
#[must_use]
pub fn encode3(tier: usize) -> [Trit; 3] {
    match tier {
        0 => [Trit::Neg, Trit::Neg, Trit::Neg],
        1 => [Trit::Zero, Trit::Zero, Trit::Zero],
        _ => [Trit::Pos, Trit::Pos, Trit::Pos],
    }
}

/// 3 位 → 档位：**多数投票**，平票取较小档。
///
/// 与 2 位编码的关键差别：
/// - 27 种组合**全部有定义**（0 个非法），模型永远不会输出「无法解释」的结果；
/// - **单比特噪声不改变档位**（另两位仍构成多数）；
/// - 代价是多一个 trit（行数 2 → 3，训练与搜索成本 +50%）。
#[must_use]
pub fn decode3(bits: [Trit; 3]) -> usize {
    let mut counts = [0usize; TIERS3];
    for trit in bits {
        match trit {
            Trit::Neg => counts[0] += 1,
            Trit::Zero => counts[1] += 1,
            Trit::Pos => counts[2] += 1,
        }
    }
    let mut best = 0usize;
    for index in 1..TIERS3 {
        if counts[index] > counts[best] {
            best = index;
        }
    }
    best
}
