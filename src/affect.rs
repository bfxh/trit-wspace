//! 情感状态的三值编码（PAD 模型）——「感受可以编辑」的载体。
//!
//! 三个维度各三值，共 27 种状态：
//!
//! | 维度 | `Neg` | `Zero` | `Pos` |
//! |---|---|---|---|
//! | 愉悦 P | 不悦 | 中性 | 愉悦 |
//! | 唤醒 A | 低落 | 平静 | 兴奋 |
//! | 支配 D | 顺从 | 中性 | 掌控 |
//!
//! 编码成单层 `Net`（`1 × 3`）之后，感受就是**可编辑的工件**：
//! `Edit::SetTrit` 改任一维，`Journal` 逐位回滚——与权重编辑同一套机制。
//!
//! 边界：这是「情感状态的离散表示与编辑」，不是主观体验。它能回答
//! 「现在是什么状态、改成什么状态、改回来」；不能回答「它感受到了什么」。

use crate::error::{Error, Result};
use crate::net::{Layer, Net};
use crate::trit::Trit;

/// PAD 三维的维度数。
pub const DIMS: usize = 3;

/// 一个情感状态（PAD 三值）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Affect {
    /// 愉悦度：`Neg` 不悦 / `Zero` 中性 / `Pos` 愉悦。
    pub pleasure: Trit,
    /// 唤醒度：`Neg` 低落 / `Zero` 平静 / `Pos` 兴奋。
    pub arousal: Trit,
    /// 支配感：`Neg` 顺从 / `Zero` 中性 / `Pos` 掌控。
    pub dominance: Trit,
}

impl Affect {
    /// 按三维构造。
    #[must_use]
    pub const fn new(pleasure: Trit, arousal: Trit, dominance: Trit) -> Self {
        Self {
            pleasure,
            arousal,
            dominance,
        }
    }

    /// 中性状态（三维全 `Zero`）。
    #[must_use]
    pub const fn neutral() -> Self {
        Self::new(Trit::Zero, Trit::Zero, Trit::Zero)
    }

    /// 全部 27 种状态（`P × A × D` 的笛卡尔积）。
    #[must_use]
    pub fn all() -> Vec<Self> {
        let mut out = Vec::with_capacity(27);
        for pleasure in Trit::ALL {
            for arousal in Trit::ALL {
                for dominance in Trit::ALL {
                    out.push(Self::new(pleasure, arousal, dominance));
                }
            }
        }
        out
    }

    /// 编码成 3 维 trit。
    #[must_use]
    pub fn encode(&self) -> [Trit; DIMS] {
        [self.pleasure, self.arousal, self.dominance]
    }

    /// 从 3 维 trit 解码。
    #[must_use]
    pub fn decode(bits: [Trit; DIMS]) -> Self {
        Self::new(bits[0], bits[1], bits[2])
    }

    /// 编码成单层 [`Net`]（`1 × 3`）——这样就能用 `Patch` / `Journal` 编辑。
    pub fn to_net(&self) -> Result<Net> {
        let trits: Vec<i8> = self.encode().iter().map(|trit| trit.to_i8()).collect();
        Net::new(vec![Layer::new(1, DIMS, &trits, &[0i8])?])
    }

    /// 从单层 [`Net`] 解码。
    pub fn from_net(net: &Net) -> Result<Self> {
        if net.depth() != 1 {
            return Err(Error::Shape {
                what: "affect depth",
                expected: 1,
                got: net.depth(),
            });
        }
        let layer = net.layer(0).expect("depth 已检查");
        if layer.rows() != 1 || layer.cols() != DIMS {
            return Err(Error::Shape {
                what: "affect shape",
                expected: DIMS,
                got: layer.cols(),
            });
        }
        let mut bits = [Trit::Zero; DIMS];
        for (col, slot) in bits.iter_mut().enumerate() {
            *slot = layer.trit(0, col).ok_or(Error::OutOfBounds {
                layer: 0,
                row: 0,
                col,
            })?;
        }
        Ok(Self::decode(bits))
    }

    /// Hamming 距离（0..=3）——「感受相近」的度量。
    #[must_use]
    pub fn distance(&self, other: &Self) -> usize {
        self.encode()
            .iter()
            .zip(other.encode().iter())
            .filter(|(left, right)| left != right)
            .count()
    }

    /// 是否相近（距离 ≤ 1）。
    #[must_use]
    pub fn is_near(&self, other: &Self) -> bool {
        self.distance(other) <= 1
    }
}
