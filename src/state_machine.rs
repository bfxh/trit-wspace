//! 有限状态机的权重空间编码：转移表 ↔ 三值矩阵。
//!
//! 状态机是 WSP 四条件里最匹配的一类对象——本来就是离散的：
//!
//! | WSP 要求 | 状态机对应物 |
//! |---|---|
//! | 离散可枚举 | `状态 × 输入` 的有限转移表 |
//! | 有界验证集 | 单步 `(状态, 输入) → 次态`，或多步 trace |
//! | 补丁可回滚 | 改一条转换 = 一个 `Edit` |
//! | 后置条件可判定 | 多步 trace 由 [`crate::oracle::Behavior`] 承载 |
//!
//! 编码一律用 `±1`（不用 `Zero`）——`Zero` 在逐维符号匹配下要求「恰好为 0」，
//! 这是三档语义实验里踩过的坑（`docs/SEMANTIC-TIERS.md` §2.11）。

use crate::error::{Error, Result};
use crate::grouped::GroupedLayer;
use crate::net::{Layer, Net};
use crate::oracle::{Behavior, Oracle};
use crate::trit::Trit;

/// 状态数。
pub const STATES: usize = 5;
/// 输入字母表大小。
pub const INPUTS: usize = 3;
/// 单步输入的 one-hot 长度（`状态 × 输入`）。
pub const ALPHABET: usize = STATES * INPUTS;

/// 一个 5 状态 × 3 输入的确定性状态机。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Machine {
    /// `next[state][input]` = 次态。
    pub next: [[usize; INPUTS]; STATES],
}

impl Machine {
    /// 玩具售货机：空闲 / 已投币 / 已选 / 出货 / 退币。
    ///
    /// | 状态 | 投币 | 选择 | 退币 |
    /// |---|---|---|---|
    /// | 0 空闲 | 1 | 0 | 0 |
    /// | 1 已投币 | 1 | 2 | 4 |
    /// | 2 已选 | 2 | 3 | 4 |
    /// | 3 出货 | 3 | 3 | 3 |
    /// | 4 退币 | 4 | 4 | 0 |
    #[must_use]
    pub fn vending() -> Self {
        Self {
            next: [[1, 0, 0], [1, 2, 4], [2, 3, 4], [3, 3, 3], [4, 4, 0]],
        }
    }

    /// 单步转移。
    #[must_use]
    pub fn step(&self, state: usize, input: usize) -> usize {
        self.next[state][input]
    }

    /// 跑一条输入序列，返回状态轨迹（含初始状态，长度 = `inputs.len() + 1`）。
    #[must_use]
    pub fn trace(&self, start: usize, inputs: &[usize]) -> Vec<usize> {
        let mut states = Vec::with_capacity(inputs.len() + 1);
        let mut current = start;
        states.push(current);
        for &input in inputs {
            current = self.step(current, input);
            states.push(current);
        }
        states
    }

    /// 多步 trace 编码成 [`Behavior`]：每条输入序列 → 状态序列（每个状态 `one_hot`）。
    ///
    /// 这是「整段对话行为」的载体：`Program::require_after` 那种后置条件可以直接
    /// 用它表达「改了参数但所有 trace 不变」。
    #[must_use]
    pub fn trace_behavior(&self, start: usize, sequences: &[Vec<usize>]) -> Behavior {
        let outputs = sequences
            .iter()
            .map(|sequence| {
                self.trace(start, sequence)
                    .iter()
                    .flat_map(|state| one_hot(*state))
                    .collect::<Vec<Trit>>()
            })
            .collect();
        Behavior::from_outputs(outputs)
    }

    /// 编码成三值矩阵：`trits[next * ALPHABET + (state * INPUTS + input)]`。
    ///
    /// 每行（`state*INPUTS+input`）**恰好一个** `Pos`，其余 `Neg`。
    #[must_use]
    pub fn encode(&self) -> Vec<Trit> {
        let mut trits = vec![Trit::Neg; STATES * ALPHABET];
        for state in 0..STATES {
            for input in 0..INPUTS {
                let next = self.step(state, input);
                trits[next * ALPHABET + state * INPUTS + input] = Trit::Pos;
            }
        }
        trits
    }

    /// 从三值矩阵解码；每行必须**恰好一个** `Pos`。
    pub fn decode(trits: &[Trit]) -> Result<Self> {
        if trits.len() != STATES * ALPHABET {
            return Err(Error::Shape {
                what: "state machine trits",
                expected: STATES * ALPHABET,
                got: trits.len(),
            });
        }
        let mut next = [[0usize; INPUTS]; STATES];
        for column in 0..ALPHABET {
            let mut found = None;
            for candidate in 0..STATES {
                if trits[candidate * ALPHABET + column] == Trit::Pos {
                    if found.is_some() {
                        return Err(Error::Wire(format!(
                            "列 {column} 有多个 Pos，无法解码为确定性转移"
                        )));
                    }
                    found = Some(candidate);
                }
            }
            let Some(target) = found else {
                return Err(Error::Wire(format!("列 {column} 没有 Pos，无法解码")));
            };
            next[column / INPUTS][column % INPUTS] = target;
        }
        Ok(Self { next })
    }

    /// 单步验证集：15 个 `(状态, 输入)` 样本，期望输出是次态的 one-hot ±1。
    pub fn single_step_oracle(&self) -> Result<Oracle> {
        let mut inputs = Vec::with_capacity(ALPHABET);
        let mut outputs = Vec::with_capacity(ALPHABET);
        for state in 0..STATES {
            for input in 0..INPUTS {
                // 输入用 **0/1**（Zero/Pos）：非激活位必须贡献 0。
                // 若用 ±1，每个非激活列的 `-1 × -1 = +1` 会把输出全推成正，
                // 符号判定直接失效（这是 `self_net_has_zero_loss` 抓到的）。
                let mut row = vec![Trit::Zero; ALPHABET];
                row[state * INPUTS + input] = Trit::Pos;
                inputs.push(row);
                outputs.push(one_hot(self.step(state, input)));
            }
        }
        Oracle::new(inputs, outputs)
    }

    /// 编码成单层 `Net`（`STATES × ALPHABET`，bias 全零）。
    pub fn to_net(&self) -> Result<Net> {
        let trits: Vec<i8> = self.encode().iter().map(|trit| trit.to_i8()).collect();
        Net::new(vec![Layer::new(STATES, ALPHABET, &trits, &[0i8; STATES])?])
    }

    /// 编码成 `GroupedLayer`（每行一组，共享 scale）。
    pub fn to_grouped(&self) -> Result<GroupedLayer> {
        let trits: Vec<i8> = self.encode().iter().map(|trit| trit.to_i8()).collect();
        let groups: Vec<u32> = (0..STATES)
            .flat_map(|row| vec![u32::try_from(row).unwrap_or(0); ALPHABET])
            .collect();
        let scales = vec![1.0f32; STATES];
        let bias = vec![0.0f32; STATES];
        GroupedLayer::from_trits(STATES, ALPHABET, &trits, &groups, &scales, &bias)
    }
}

/// 次态的 one-hot ±1（目标 `Pos`，其余 `Neg`）。
#[must_use]
pub fn one_hot(state: usize) -> Vec<Trit> {
    let mut row = vec![Trit::Neg; STATES];
    row[state.min(STATES - 1)] = Trit::Pos;
    row
}

/// 所有长度 `len` 的输入序列（`INPUTS^len` 条，按混合进制递增）。
#[must_use]
pub fn all_sequences(len: usize) -> Vec<Vec<usize>> {
    let total = INPUTS.checked_pow(u32::try_from(len).unwrap_or(u32::MAX));
    let Some(total) = total.filter(|&value| value <= 100_000) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(total);
    for code in 0..total {
        let mut rest = code;
        let mut seq = vec![0usize; len];
        for slot in seq.iter_mut().rev() {
            *slot = rest % INPUTS;
            rest /= INPUTS;
        }
        out.push(seq);
    }
    out
}
/// 承重图谱：逐条转换判定「改它是否改变 trace 行为」。
///
/// 返回 `((state, input), 是否承重)`；「承重」= 改这一条会让验证集上至少一条
/// trace 变化。注意**承重性是相对于验证集而言的**（`docs/STATE-MACHINE.md` §3.1）。
#[must_use]
pub fn load_bearing_map(
    machine: &Machine,
    start: usize,
    sequences: &[Vec<usize>],
) -> Vec<((usize, usize), bool)> {
    let baseline = machine.trace_behavior(start, sequences);
    let mut out = Vec::with_capacity(STATES * INPUTS);
    for state in 0..STATES {
        for input in 0..INPUTS {
            let mut tampered = machine.clone();
            tampered.next[state][input] = (machine.step(state, input) + 1) % STATES;
            let loaded = tampered.trace_behavior(start, sequences) != baseline;
            out.push(((state, input), loaded));
        }
    }
    out
}

/// 验证集变更导致的承重变化。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VerifyShift {
    /// 变严：原本非承重 → 现在承重。
    pub tightened: Vec<(usize, usize)>,
    /// 变松：原本承重 → 现在非承重（危险：真问题变得无关紧要）。
    pub loosened: Vec<(usize, usize)>,
}

impl VerifyShift {
    /// 是否只有变严、没有变松（可安全采纳）。
    #[must_use]
    pub fn is_safe(&self) -> bool {
        self.loosened.is_empty()
    }
}

/// 比较两个验证集下的承重图谱。
#[must_use]
pub fn verify_shift(
    machine: &Machine,
    start: usize,
    old: &[Vec<usize>],
    new: &[Vec<usize>],
) -> VerifyShift {
    let before = load_bearing_map(machine, start, old);
    let after = load_bearing_map(machine, start, new);
    let mut shift = VerifyShift::default();
    for ((object, was), (_, now)) in before.iter().zip(&after) {
        match (was, now) {
            (false, true) => shift.tightened.push(*object),
            (true, false) => shift.loosened.push(*object),
            _ => {}
        }
    }
    shift
}

/// 新验证集是否是旧验证集的**真超集**（「只能变严」的可执行判据）。
///
/// 相同集合返回 `false`——既没变严也没变松，不需要审。
#[must_use]
pub fn is_stricter(old: &[Vec<usize>], new: &[Vec<usize>]) -> bool {
    // 「变严」= 新集包含旧集的全部元素（old 是 new 的子集），且严格更大。
    let widened: std::collections::HashSet<&Vec<usize>> = new.iter().collect();
    new.len() > old.len() && old.iter().all(|sequence| widened.contains(sequence))
}
/// 所有长度 `1..=len` 的输入序列（**累积**，用于「变严」的验证集）。
///
/// 注意与 [`all_sequences`] 的区别：后者只给「恰好长度 `len`」的那一批，
/// 两批**互不相交**，所以「长度 3 → 4」不是超集关系——那是两套不同的验证集，
/// 不是「变严」。真正的变严必须是累积的。
#[must_use]
pub fn all_sequences_up_to(len: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    for current in 1..=len {
        out.extend(all_sequences(current));
    }
    out
}
