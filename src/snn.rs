//! 三值脉冲网络（SNN）：离散 tick、整数膜电位、`{-1,0,+1}` 突触。
//!
//! 补 `docs/DIRECTIONS-OPTICAL-SNN.md` §2.4 的两个缺口：
//! - **tick 维度穷举**：[`exhaustive_traces`] 枚举输入组合的完整脉冲轨迹；
//! - **脉冲 readout**：[`SpikeTrace`] 给出净脉冲数与首次发放时刻。

use crate::edit::{Edit, Patch};
use crate::error::{Error, Result};
use crate::net::{Layer, Net};
use crate::oracle::Oracle;
use crate::trit::Trit;

/// 三值突触网络（离散 LIF）。
#[derive(Clone, Debug, PartialEq)]
pub struct Lif {
    /// 突触矩阵（行主序，`n × n`）。
    pub w: Vec<i8>,
    /// 神经元数。
    pub n: usize,
    /// 发放阈值（绝对值，至少为 1）。
    pub th: i32,
}

/// 一次模拟的脉冲读数（行为指纹）。
#[derive(Clone, Debug, PartialEq)]
pub struct SpikeTrace {
    /// 每个神经元的净脉冲数（`+1` 兴奋、`-1` 抑制互相抵消）。
    pub spikes: Vec<i32>,
    /// 每个神经元首次发放的 tick（`None` = 从未发放）。
    pub first_spike: Vec<Option<usize>>,
}

impl Lif {
    /// 新建；`w` 必须是方阵。
    pub fn new(w: Vec<i8>, th: i32) -> Result<Self> {
        let n = (w.len() as f64).sqrt() as usize;
        if n * n != w.len() {
            return Err(Error::Shape {
                what: "trits",
                expected: n * n,
                got: w.len(),
            });
        }
        Ok(Self {
            w,
            n,
            th: th.abs().max(1),
        })
    }

    /// 跑 `ticks` 个 tick，返回脉冲读数。
    ///
    /// 每个 tick：膜电位先泄漏 1/4、叠加输入与该神经元的突触和；
    /// 越过 `±th` 就发一个 `±1` 脉冲、膜电位清零、进入 2 tick 不应期。
    #[must_use]
    pub fn run(&self, input: &[i32], ticks: usize) -> SpikeTrace {
        self.run_from(&[], input, ticks)
    }

    /// 指定初始膜电位的版本——状态空间穷举的入口。
    ///
    /// `initial` 不足 `n` 位时按 0 补齐、多余部分忽略（与 `input` 的宽松策略一致）。
    /// 动力学本身不变：给定 `(initial, input, ticks)` 轨迹唯一。
    #[must_use]
    pub fn run_from(&self, initial: &[i32], input: &[i32], ticks: usize) -> SpikeTrace {
        let mut v: Vec<i32> = (0..self.n)
            .map(|i| initial.get(i).copied().unwrap_or(0))
            .collect();
        let mut refr = vec![0usize; self.n];
        let mut spikes = vec![0i32; self.n];
        let mut first: Vec<Option<usize>> = vec![None; self.n];
        for t in 0..ticks {
            for i in 0..self.n {
                if refr[i] > 0 {
                    refr[i] -= 1;
                    continue;
                }
                let mut s = v[i] - v[i] / 4 + input.get(i).copied().unwrap_or(0);
                let base = i * self.n;
                for (j, &vj) in v.iter().enumerate() {
                    s += i32::from(self.w[base + j]) * vj.signum();
                }
                v[i] = s;
                if s >= self.th {
                    spikes[i] += 1;
                    if first[i].is_none() {
                        first[i] = Some(t);
                    }
                    v[i] = 0;
                    refr[i] = 2;
                } else if s <= -self.th {
                    spikes[i] -= 1;
                    if first[i].is_none() {
                        first[i] = Some(t);
                    }
                    v[i] = 0;
                    refr[i] = 2;
                }
            }
        }
        SpikeTrace {
            spikes,
            first_spike: first,
        }
    }
}

/// tick 维度穷举：对每个输入跑一次，收集完整轨迹（可作行为指纹）。
#[must_use]
pub fn exhaustive_traces(lif: &Lif, inputs: &[Vec<i32>], ticks: usize) -> Vec<SpikeTrace> {
    inputs.iter().map(|x| lif.run(x, ticks)).collect()
}

/// 有界状态空间下的行为等价判定：返回第一个反例 `(初始膜电位, 输入)`。
///
/// 这是 `Oracle` 的 SNN 对应物：`Oracle` 穷举**输入域**，这里额外穷举
/// **膜电位初值**（状态空间 = 膜电位 × tick）。只在 `0` 初值上比对会漏掉
/// 「静默时等价、被激励时不同」的突触改动。
///
/// 状态数（`(2·max_potential+1)^n × inputs.len()`）超过 1M 时返回错误，
/// 不静默给出「等价」的假结论。
pub fn first_divergence(
    left: &Lif,
    right: &Lif,
    inputs: &[Vec<i32>],
    ticks: usize,
    max_potential: i32,
) -> Result<Option<(Vec<i32>, Vec<i32>)>> {
    if left.n != right.n {
        return Err(Error::Shape {
            what: "n",
            expected: left.n,
            got: right.n,
        });
    }
    let max_potential = max_potential.max(0);
    let width = (2 * max_potential + 1) as u64;
    let states = width
        .checked_pow(u32::try_from(left.n).unwrap_or(u32::MAX))
        .filter(|&states| states.saturating_mul(inputs.len() as u64) <= 1_000_000);
    let Some(states) = states else {
        return Err(Error::Wire(
            "状态空间超过 1M（膜电位初值 × 输入），拒绝穷举".into(),
        ));
    };
    for input in inputs {
        if input.len() != left.n {
            return Err(Error::Shape {
                what: "input",
                expected: left.n,
                got: input.len(),
            });
        }
        let mut initial = vec![-max_potential; left.n];
        for _ in 0..states {
            if left.run_from(&initial, input, ticks) != right.run_from(&initial, input, ticks) {
                return Ok(Some((initial, input.clone())));
            }
            // 混合进制递增：最后一位最快
            for slot in &mut initial {
                *slot += 1;
                if *slot > max_potential {
                    *slot = -max_potential;
                } else {
                    break;
                }
            }
        }
    }
    Ok(None)
}

/// 轨迹键：(净脉冲, 首次发放)。
type TraceKey = (Vec<i32>, Vec<Option<usize>>);

/// 输入空间自动枚举 + 轨迹去重。
///
/// `inputs_per_neuron` 是每个神经元允许的输入集合，枚举 `k^n` 种组合（混合进制）；
/// 同一条脉冲轨迹只保留**字典序最小**的代表输入。返回值按代表输入排序，
/// 可直接当作「行为指纹 → 最小刺激」的索引。
#[must_use]
pub fn enumerate_dedup(
    lif: &Lif,
    inputs_per_neuron: &[i32],
    ticks: usize,
) -> Vec<(Vec<i32>, SpikeTrace)> {
    let k = inputs_per_neuron.len();
    if k == 0 || lif.n == 0 {
        return Vec::new();
    }
    // 防爆内存：k^n 超过 1M 就拒绝（与 domain 穷举的上限同量级）
    let total = k.checked_pow(u32::try_from(lif.n).unwrap_or(u32::MAX));
    let Some(total) = total.filter(|v| *v <= 1_000_000) else {
        return Vec::new();
    };

    // key = (净脉冲, 首次发放)；value = (代表输入, 轨迹)
    let mut seen: std::collections::BTreeMap<TraceKey, (Vec<i32>, SpikeTrace)> =
        std::collections::BTreeMap::new();
    for code in 0..total {
        let mut input = vec![0i32; lif.n];
        let mut rest = code;
        for slot in &mut input {
            *slot = inputs_per_neuron[rest % k];
            rest /= k;
        }
        let trace = lif.run(&input, ticks);
        let key = (trace.spikes.clone(), trace.first_spike.clone());
        // 同轨迹：保留字典序更小的输入（BTreeMap 的 key 顺序 + or_insert 保持首次写入）
        match seen.get_mut(&key) {
            Some((rep, _)) => {
                if input < *rep {
                    *rep = input;
                }
            }
            None => {
                seen.insert(key, (input, trace));
            }
        }
    }
    let mut out: Vec<(Vec<i32>, SpikeTrace)> = seen.into_values().collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}
impl SpikeTrace {
    /// 每神经元的脉冲率（净脉冲数 / tick 数）。
    ///
    /// `ticks == 0` 时返回全零（避免除零，也避免把「没跑」当成「没发放」）。
    #[must_use]
    pub fn rate(&self, ticks: usize) -> Vec<f64> {
        if ticks == 0 {
            return vec![0.0; self.spikes.len()];
        }
        let ticks = ticks as f64;
        self.spikes.iter().map(|&s| f64::from(s) / ticks).collect()
    }

    /// 符号化 readout：净脉冲为正 → `Pos`、为负 → `Neg`、为零 → `Zero`。
    ///
    /// 这是把 SNN 轨迹接到 [`Oracle`] 上的桥：`Oracle` 的期望输出是三值，
    /// 而轨迹是整数计数。
    #[must_use]
    pub fn readout(&self) -> Vec<Trit> {
        self.spikes.iter().map(|&s| Trit::sign_of(s)).collect()
    }
}

impl Lif {
    /// 突触矩阵 → 单层 [`Net`]（偏置全零），供 `patch` / `repair` / `program` 使用。
    pub fn to_net(&self) -> Result<Net> {
        let bias = vec![0i8; self.n];
        let layer = Layer::new(self.n, self.n, &self.w, &bias)?;
        Net::new(vec![layer])
    }

    /// 从单层 [`Net`] 取回突触矩阵；要求方阵。
    pub fn from_net(net: &Net, threshold: i32) -> Result<Self> {
        if net.depth() != 1 {
            return Err(Error::Shape {
                what: "depth",
                expected: 1,
                got: net.depth(),
            });
        }
        let layer = net.layer(0).expect("depth 已检查");
        if layer.rows() != layer.cols() {
            return Err(Error::Shape {
                what: "square",
                expected: layer.rows(),
                got: layer.cols(),
            });
        }
        let w: Vec<i8> = layer.trits().iter().map(|t| t.to_i8()).collect();
        Self::new(w, threshold)
    }

    /// 把 SNN 在给定输入上的行为变成 [`Oracle`]。
    ///
    /// `inputs` 的每一维必须落在 `{-1,0,+1}`（`Oracle` 的输入域是三值），
    /// `ticks` 全部样本统一。期望输出就是当前网络自身的 [`SpikeTrace::readout`]，
    /// 所以可以直接拿它做 `program` 的前置/后置条件，或用 `repair` 修突触。
    pub fn oracle(&self, inputs: &[Vec<i32>], ticks: usize) -> Result<Oracle> {
        let mut trit_inputs = Vec::with_capacity(inputs.len());
        let mut outputs = Vec::with_capacity(inputs.len());
        for input in inputs {
            if input.len() != self.n {
                return Err(Error::Shape {
                    what: "input",
                    expected: self.n,
                    got: input.len(),
                });
            }
            let mut row = Vec::with_capacity(input.len());
            for &value in input {
                row.push(match value {
                    -1 => Trit::Neg,
                    0 => Trit::Zero,
                    1 => Trit::Pos,
                    other => {
                        return Err(Error::Wire(format!("SNN 输入必须是 -1/0/+1，得到 {other}")));
                    }
                });
            }
            outputs.push(self.run(input, ticks).readout());
            trit_inputs.push(row);
        }
        Oracle::new(trit_inputs, outputs)
    }
}

/// 行级剪枝计划：把这些「后级神经元」的整行突触清零。
///
/// 只生成**计划**，不自动应用——调用方用 [`Patch::apply`] 执行，反悔时用
/// [`crate::edit::Journal::undo`] 逐位还原。行级是一等粒度：一次编辑覆盖
/// 一个神经元的所有前级突触，编辑数不会随 `n` 爆炸。
pub fn prune_rows(net: &Net, rows: &[usize]) -> Result<Patch> {
    let layer = net.layer(0).ok_or(Error::OutOfBounds {
        layer: 0,
        row: 0,
        col: 0,
    })?;
    let cols = layer.cols();
    let edits = rows
        .iter()
        .map(|&row| Edit::FillTile {
            layer: 0,
            row_start: row,
            rows: 1,
            col_start: 0,
            cols,
            to: Trit::Zero,
        })
        .collect();
    Ok(Patch::new(edits))
}

/// 逐点精修计划：清零指定的单个突触（`(row, col)`）。
///
/// 用于行级剪枝之后的小幅回补——行级太粗、逐点太碎时取中间粒度。
pub fn prune_trits(net: &Net, cells: &[(usize, usize)]) -> Result<Patch> {
    if net.layer(0).is_none() {
        return Err(Error::OutOfBounds {
            layer: 0,
            row: 0,
            col: 0,
        });
    }
    let edits = cells
        .iter()
        .map(|&(row, col)| Edit::SetTrit {
            layer: 0,
            row,
            col,
            to: Trit::Zero,
        })
        .collect();
    Ok(Patch::new(edits))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 4 神经元环 0→1→2→3→0，单点激励应逐跳传播。
    fn ring() -> Lif {
        let n = 4;
        let mut w = vec![0i8; n * n];
        for i in 0..n {
            w[i * n + (i + 1) % n] = 1;
        }
        Lif::new(w, 1).expect("lif")
    }

    /// 方阵校验。
    #[test]
    fn rejects_non_square() {
        assert!(Lif::new(vec![1, 0, 1], 1).is_err());
        assert!(Lif::new(vec![1, 0, 0, 1], 1).is_ok());
    }

    /// 脉冲 readout：单点刺激会让 0 号先发放，其后邻居被带动。
    #[test]
    fn readout_records_first_spike() {
        let lif = ring();
        let trace = lif.run(&[2, 0, 0, 0], 20);
        assert!(
            trace.first_spike[0].is_some(),
            "0 号应被输入直接点燃: {trace:?}"
        );
        // 1 号是否被带动取决于阈值与泄漏，只在两者都有值时比较先后
        if let (Some(a), Some(b)) = (trace.first_spike[0], trace.first_spike[1]) {
            assert!(a <= b, "0 号不应晚于 1 号: {trace:?}");
        }
        assert!(trace.spikes[0] > 0, "0 号应有净兴奋脉冲");
    }

    /// tick 维度穷举：不同输入的轨迹必须可区分（否则穷举无意义）。
    #[test]
    fn exhaustive_traces_distinguish_inputs() {
        let lif = ring();
        let inputs = vec![vec![2, 0, 0, 0], vec![0, 2, 0, 0], vec![0, 0, 0, 0]];
        let traces = exhaustive_traces(&lif, &inputs, 20);
        assert_eq!(traces.len(), 3);
        assert_ne!(traces[0], traces[1], "不同起点应给出不同轨迹");
        assert_ne!(traces[0], traces[2], "有激励与无激励应不同");
        // 无激励时全部静默；filter 之后应剩空 slice
        assert!(
            traces[2]
                .first_spike
                .iter()
                .all(std::option::Option::is_none),
            "无激励不该有发放: {:?}",
            traces[2]
        );
    }

    /// 穷举可复算：同一输入跑两次，轨迹逐字段相同。
    #[test]
    fn traces_are_deterministic() {
        let lif = ring();
        let a = lif.run(&[2, 0, 0, 0], 20);
        let b = lif.run(&[2, 0, 0, 0], 20);
        assert_eq!(a, b);
    }

    /// 输入空间枚举 + 轨迹去重：总数 ≤ k^n，轨迹两两不同，代表输入有序。
    #[test]
    fn enumerate_dedup_covers_input_space() {
        let lif = ring();
        let per = [-1, 0, 1];
        let out = enumerate_dedup(&lif, &per, 5);
        assert!(out.len() <= 81, "去重后不应超过 3^4 = 81: {}", out.len());
        for i in 0..out.len() {
            for j in i + 1..out.len() {
                assert_ne!(out[i].1, out[j].1, "轨迹应已去重");
            }
        }
        assert!(
            out.windows(2).all(|w| w[0].0 <= w[1].0),
            "代表输入应按字典序"
        );
    }

    /// 去重确实生效：退化输入集合（k = 1）只剩一个代表。
    #[test]
    fn enumerate_dedup_merges_k1() {
        let lif = Lif::new(vec![0, 0, 0, 0], 1).expect("lif");
        let out = enumerate_dedup(&lif, &[0], 10);
        assert_eq!(out.len(), 1, "k=1 时只有一种输入");
        assert_eq!(out[0].0, vec![0, 0]);
    }
}
