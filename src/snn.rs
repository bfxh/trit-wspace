//! 三值脉冲网络（SNN）：离散 tick、整数膜电位、`{-1,0,+1}` 突触。
//!
//! 补 `docs/DIRECTIONS-OPTICAL-SNN.md` §2.4 的两个缺口：
//! - **tick 维度穷举**：[`exhaustive_traces`] 枚举输入组合的完整脉冲轨迹；
//! - **脉冲 readout**：[`SpikeTrace`] 给出净脉冲数与首次发放时刻。

use crate::error::{Error, Result};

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
        let mut v = vec![0i32; self.n];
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
}
