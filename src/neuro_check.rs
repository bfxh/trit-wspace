//! 类脑硬件的合法性检查：三值 SNN 能否部署到 Loihi 2 / TrueNorth。
//!
//! 约束来自公开规格：
//! - **Loihi 2**：权重位宽 `1/2/4/8-bit`（三值 = 2-bit，合法）、延迟 `4-bit`（`0..=15`）、
//!   每神经元最多 32 个 compartment、每芯片约 1M 神经元；
//! - **TrueNorth**：`1-bit` 权重——**三值（2-bit）非法**，这是它对三值模型最硬的限制。
//!
//! 判据：合法模型返回空违规表；每个约束各有一条「能被检出」的测试。
//!
//! 这是最小版：完整版（research 估 2 天）还要做 bit-width 编码方案、延迟表分配、
//! 每核神经元数与 fan-in 上限——那些需要更细的芯片规格，本机没有网络取不到。

use crate::snn::Lif;

/// 芯片约束（公开规格）。
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// 允许的权重位宽集合。
    pub weight_bits: &'static [usize],
    /// 延迟位宽（`4` → 延迟取值 `0..=15`）。
    pub delay_bits: u32,
    /// 每神经元最大 compartment 数。
    pub max_compartments: usize,
    /// 每芯片最大神经元数。
    pub max_neurons: usize,
}

/// Loihi 2 的公开约束。
pub const LOIHI2: Limits = Limits {
    weight_bits: &[1, 2, 4, 8],
    delay_bits: 4,
    max_compartments: 32,
    max_neurons: 1_048_576,
};

/// TrueNorth 的公开约束（`1-bit` 权重）。
pub const TRUENORTH: Limits = Limits {
    weight_bits: &[1],
    delay_bits: 4,
    max_compartments: 1,
    max_neurons: 1_048_576,
};

/// 三值权重占用的位数。
pub const TERNARY_BITS: usize = 2;

/// 一条违规。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Violation {
    /// 权重不是三值（必须落在 `{-1, 0, +1}`）。
    WeightNotTernary {
        /// 权重下标（行主序）。
        index: usize,
        /// 实际值。
        value: i8,
    },
    /// 三值所需的 2-bit 不在该芯片允许的位宽里。
    WeightBitsUnsupported {
        /// 三值所需位数。
        bits: usize,
    },
    /// 延迟超出 `delay_bits` 能表示的范围。
    DelayOutOfRange {
        /// 突触下标。
        index: usize,
        /// 实际延迟。
        delay: usize,
        /// 该芯片的上限。
        limit: usize,
    },
    /// 神经元数超出单芯片上限。
    TooManyNeurons {
        /// 实际神经元数。
        neurons: usize,
        /// 芯片上限。
        limit: usize,
    },
    /// compartment 数超出上限。
    TooManyCompartments {
        /// 实际 compartment 数。
        compartments: usize,
        /// 芯片上限。
        limit: usize,
    },
}

/// 检查一个 [`Lif`] 能否部署到给定芯片。
///
/// `delays` 是每个突触的延迟（与 `lif.w` 同序）；`compartments` 是每神经元的树突分段数。
#[must_use]
pub fn check(lif: &Lif, delays: &[usize], compartments: usize, limits: &Limits) -> Vec<Violation> {
    let mut out = Vec::new();

    // 1. 权重必须落在三值域
    for (index, &value) in lif.w.iter().enumerate() {
        if !(-1..=1).contains(&value) {
            out.push(Violation::WeightNotTernary { index, value });
        }
    }

    // 2. 芯片必须支持三值所需的位宽
    if !limits.weight_bits.contains(&TERNARY_BITS) {
        out.push(Violation::WeightBitsUnsupported { bits: TERNARY_BITS });
    }

    // 3. 延迟必须能塞进 delay_bits
    let delay_limit = (1usize << limits.delay_bits) - 1;
    for (index, &delay) in delays.iter().enumerate() {
        if delay > delay_limit {
            out.push(Violation::DelayOutOfRange {
                index,
                delay,
                limit: delay_limit,
            });
        }
    }

    // 4. 神经元数
    if lif.n > limits.max_neurons {
        out.push(Violation::TooManyNeurons {
            neurons: lif.n,
            limit: limits.max_neurons,
        });
    }

    // 5. compartment 数
    if compartments > limits.max_compartments {
        out.push(Violation::TooManyCompartments {
            compartments,
            limit: limits.max_compartments,
        });
    }

    out
}
