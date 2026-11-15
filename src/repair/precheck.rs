//! repair 前的可达性预检：只做「能证明不可达」的便宜判定。
//!
//! 束搜索在大网络上会白跑很多候选。若能先证明「整个参数空间都没有解」，
//! 就可以直接返回 `None`。但预检必须**保守**：只在能证明时下结论，其余
//! 一律 `Unknown`，绝不误杀本来可达的目标。
//!
//! 能证明的只有两类：
//! 1. **矛盾样本**：同一输入出现两种期望输出——任何确定性网络都不可能全对；
//! 2. **单层网络**：输出是 `sign(w · x + b)`，`(w, b) ∈ {-1,0,+1}^(cols+1)`，
//!    参数空间有限可穷举，因而能给出「全空间无解」的确定结论。

use std::collections::BTreeMap;

use crate::net::Net;
use crate::oracle::Oracle;
use crate::trit::Trit;

/// 预检结论。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reachability {
    /// 存在能全对的参数（仍可能超出编辑预算）。
    Reachable,
    /// 已证明全参数空间无解：`repair` 可以直接返回 `None`。
    Unreachable,
    /// 判不了（架构太大或不是单层）：照常搜索。
    Unknown,
}

/// 穷举护栏：候选数 × 样本数 × 输入维超过它就放弃精确判定。
///
/// 2 亿次整数运算在 release 下约 0.2~0.5 秒；超过这个规模，预检本身
/// 的成本就高于它省下的搜索了。
const MAX_OPS: u64 = 200_000_000;

/// 预检入口。`budget` 是单层参数空间 `3^(cols+1)` 的上限。
pub fn reachable(net: &Net, oracle: &Oracle, budget: u64) -> Reachability {
    if contradictory(oracle) {
        return Reachability::Unreachable;
    }
    if net.depth() == 1 {
        let cols = net.input_dim();
        let space = 3u64
            .checked_pow(u32::try_from(cols + 1).unwrap_or(u32::MAX))
            .filter(|&space| space <= budget);
        if let Some(space) = space {
            let ops = space
                .saturating_mul(oracle.len() as u64)
                .saturating_mul(cols.max(1) as u64);
            if ops <= MAX_OPS {
                return if single_layer_coverable(net, oracle, space) {
                    Reachability::Reachable
                } else {
                    Reachability::Unreachable
                };
            }
        }
    }
    Reachability::Unknown
}

/// 同一输入出现两种期望输出 → 任何确定性网络都不可能全对。
fn contradictory(oracle: &Oracle) -> bool {
    let mut seen: BTreeMap<&[Trit], &[Trit]> = BTreeMap::new();
    for (input, output) in oracle.inputs().iter().zip(oracle.outputs()) {
        let previous = seen.insert(input.as_slice(), output.as_slice());
        if previous.is_some_and(|previous| previous != output.as_slice()) {
            return true;
        }
    }
    false
}

/// 单层是否可覆盖：每行独立（同层各行的权重/偏置互不影响）。
fn single_layer_coverable(net: &Net, oracle: &Oracle, space: u64) -> bool {
    let layer = net.layer(0).expect("depth 1 已检查");
    let cols = layer.cols();
    (0..layer.rows()).all(|row| row_coverable(oracle, row, cols, space))
}

/// 穷举 `(w, b)` 看该输出位能否全部判对。
///
/// `digits[0]` 是偏置，`digits[1..]` 是权重，取值顺序见 [`Trit::ALL`]。
fn row_coverable(oracle: &Oracle, row: usize, cols: usize, space: u64) -> bool {
    let mut digits = vec![0usize; cols + 1];
    'codes: for code in 0..space {
        let mut rest = code;
        for slot in digits.iter_mut() {
            *slot = (rest % 3) as usize;
            rest /= 3;
        }
        for (input, output) in oracle.inputs().iter().zip(oracle.outputs()) {
            let mut sum = i32::from(Trit::ALL[digits[0]].to_i8());
            for (col, &value) in input.iter().enumerate() {
                sum += i32::from(Trit::ALL[digits[col + 1]].to_i8()) * i32::from(value.to_i8());
            }
            if Trit::sign_of(sum) != output[row] {
                continue 'codes;
            }
        }
        return true;
    }
    false
}
