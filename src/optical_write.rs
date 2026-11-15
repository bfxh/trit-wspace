//! 光学写入协议：三值目标 → 控制电压 → 带串扰/噪声的读回。
//!
//! 判据（`docs/DIRECTIONS-OPTICAL-SNN.md` §1.2 的 1 与 4）：
//! - **写入协议**：电压 = 相位 / gain，校准误差在阈值内时写入可逐位还原；
//! - **串扰预算**：相邻通道耦合 `c` 必须 < 0.5（相位桶间距 π 的一半），
//!   再留噪声余量后取 **< 0.25** 为工程档。

use crate::error::Result;
use crate::net::{Layer, Net};
use crate::optical::{OpticalDevice, noise};

/// 写入协议：电压 ↔ 相位，外加相邻通道串扰。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WriteProtocol {
    /// 相位 / 电压斜率（rad/V），由器件标定给出。
    pub gain: f64,
    /// 相邻通道串扰系数（0 表示无耦合）。
    pub crosstalk: f64,
}

impl WriteProtocol {
    /// 按标定斜率与串扰新建。
    #[must_use]
    pub const fn new(gain: f64, crosstalk: f64) -> Self {
        Self { gain, crosstalk }
    }

    /// 串扰的硬上限：相位桶间距 π 的一半。
    pub const MAX_CROSSTALK: f64 = 0.5;

    /// 三值目标 → 理想相位。
    #[must_use]
    pub fn target_phase(q: i8) -> f64 {
        OpticalDevice::encode(q).0
    }

    /// 理想相位 → 控制电压。
    #[must_use]
    pub fn voltage(&self, q: i8) -> f64 {
        Self::target_phase(q) / self.gain
    }

    /// 写入后读回：目标相位受邻通道串扰与相位噪声影响。
    ///
    /// `neighbor` 是相邻通道的目标三值；`phase_noise` 是相位域噪声（弧度）。
    #[must_use]
    pub fn write_readback(&self, q: i8, neighbor: i8, phase_noise: f64) -> i8 {
        let target = Self::target_phase(q);
        let nb = Self::target_phase(neighbor);
        let coupled = target + self.crosstalk * (nb - target) + phase_noise;
        OpticalDevice::decode(coupled, if q == 0 { 0.0 } else { 1.0 })
    }

    /// 串扰是否在工程档内（< 0.25）。
    #[must_use]
    pub fn crosstalk_ok(&self) -> bool {
        self.crosstalk.abs() < 0.25
    }
}

/// 串扰容差曲线：`c` 从 0 到 `max_c` 等距取 `steps` 档，返回每档的误判率。
///
/// 这是**模拟实测**——真实器件的 `c` 值需要硬件标定；本曲线给出「串扰到多少开始
/// 失效」的容差范围，供器件选型对照。噪声按 `sigma` 逐样本叠加（LCG 确定性）。
#[must_use]
pub fn crosstalk_sweep(
    gain: f64,
    max_c: f64,
    steps: usize,
    sigma: f64,
    trials: usize,
    seed: u64,
) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(steps);
    let denom = steps.max(2) - 1;
    for step in 0..steps {
        let c = max_c * step as f64 / denom as f64;
        let p = WriteProtocol::new(gain, c);
        let mut seed = seed.wrapping_add(step as u64);
        let mut wrong = 0usize;
        for _ in 0..trials {
            for q in [1i8, -1] {
                for nb in [1i8, -1] {
                    let n = sigma * noise(&mut seed);
                    if p.write_readback(q, nb, n) != q {
                        wrong += 1;
                    }
                }
            }
        }
        let total = (trials * 4).max(1);
        out.push((c, wrong as f64 / total as f64));
    }
    out
}

/// 光学写入闭环：把整个工件逐 trit 写入并读回。
///
/// 写入侧用 `nominal` 的标定斜率给出控制电压；读回侧的实际相位被器件真实斜率
/// `actual_gain` 缩放（这就是**校准误差**），再叠加相邻通道串扰与相位噪声。
/// 返回 `(读回工件, 误判数)`——误判数含权重与偏置。
///
/// 这样「校准误差在阈值内时可逐位还原」就不再是一句注释，而是可断言的闭环：
/// 误判数为 0 ⇔ 读回工件的 `checksum` 与原件相等。
pub fn write_artifact(
    net: &Net,
    nominal: WriteProtocol,
    actual_gain: f64,
    sigma: f64,
    seed: u64,
) -> Result<(Net, usize)> {
    let mut seed = seed;
    let mut wrong = 0usize;
    let mut layers = Vec::with_capacity(net.depth());
    for layer in net.layers() {
        let rows = layer.rows();
        let cols = layer.cols();
        let mut trits = Vec::with_capacity(rows * cols);
        for row in 0..rows {
            for col in 0..cols {
                let want = layer.trit(row, col).expect("row/col 在范围内").to_i8();
                // 邻通道取同行下一个；末尾回退到前一个，都没有就是关断。
                let neighbor = if col + 1 < cols {
                    layer.trit(row, col + 1).expect("范围内").to_i8()
                } else if col > 0 {
                    layer.trit(row, col - 1).expect("范围内").to_i8()
                } else {
                    0
                };
                let got = readback(nominal, actual_gain, sigma, &mut seed, want, neighbor);
                if got != want {
                    wrong += 1;
                }
                trits.push(got);
            }
        }
        let mut bias = Vec::with_capacity(rows);
        for row in 0..rows {
            let want = layer.bias_trit(row).expect("行在范围内").to_i8();
            let got = readback(nominal, actual_gain, sigma, &mut seed, want, 0);
            if got != want {
                wrong += 1;
            }
            bias.push(got);
        }
        layers.push(Layer::with_scales(
            rows,
            cols,
            &trits,
            &bias,
            layer.scales().to_vec(),
        )?);
    }
    Ok((Net::new(layers)?, wrong))
}

/// 单个 trit 的写入 + 读回（含校准误差、串扰、噪声）。
fn readback(
    nominal: WriteProtocol,
    actual_gain: f64,
    sigma: f64,
    seed: &mut u64,
    want: i8,
    neighbor: i8,
) -> i8 {
    // 电压按标定给出；实际相位被真实斜率缩放，这就是校准误差的物理位置。
    let phase = nominal.voltage(want) * actual_gain;
    let neighbor_phase = nominal.voltage(neighbor) * actual_gain;
    let coupled = phase + nominal.crosstalk * (neighbor_phase - phase) + sigma * noise(seed);
    OpticalDevice::decode(coupled, if want == 0 { 0.0 } else { 1.0 })
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::optical::{CUTOFF, PHASE_NEG};

    /// 判据：无串扰、无噪声时，电压写回逐位还原。
    #[test]
    fn write_protocol_roundtrips_without_impairment() {
        let p = WriteProtocol::new(2.0, 0.0);
        for q in [1i8, -1] {
            let v = p.voltage(q);
            let phase = v * p.gain;
            assert_eq!(OpticalDevice::decode(phase, 1.0), q, "q={q}");
        }
    }

    /// 判据：校准斜率有 5% 误差时，三值仍可判等（判决只依赖相位桶）。
    #[test]
    fn write_protocol_tolerates_gain_error() {
        let nominal = WriteProtocol::new(2.0, 0.0);
        let actual_gain = 2.0 * 1.05;
        for q in [1i8, -1] {
            let v = nominal.voltage(q);
            let phase = v * actual_gain; // 实际斜率偏 5%
            assert_eq!(OpticalDevice::decode(phase, 1.0), q, "q={q}");
        }
    }

    /// 判据：串扰 < 0.25 时，所有「目标/邻」组合读回都正确。
    #[test]
    fn crosstalk_below_budget_keeps_ternary() {
        let p = WriteProtocol::new(2.0, 0.2);
        assert!(p.crosstalk_ok());
        for q in [1i8, -1] {
            for nb in [1i8, -1] {
                assert_eq!(p.write_readback(q, nb, 0.0), q, "q={q} nb={nb}");
            }
        }
    }

    /// 判据的反面：串扰超过硬上限（0.5）时必然出现误判。
    #[test]
    fn crosstalk_above_limit_breaks_ternary() {
        let p = WriteProtocol::new(2.0, 0.6);
        assert!(!p.crosstalk_ok());
        let mut wrong = 0;
        for q in [1i8, -1] {
            for nb in [1i8, -1] {
                if p.write_readback(q, nb, 0.0) != q {
                    wrong += 1;
                }
            }
        }
        assert!(wrong > 0, "c=0.6 时应出现误判");
    }

    /// 判据：工程档（c < 0.25）叠加相位噪声 σ = 0.3 时仍零误判。
    #[test]
    fn crosstalk_and_noise_within_budget() {
        let p = WriteProtocol::new(2.0, 0.2);
        let mut seed = 11u64;
        let sigma = 0.3;
        let mut err = 0usize;
        for _ in 0..5_000 {
            for q in [1i8, -1] {
                for nb in [1i8, -1] {
                    let n = sigma * noise(&mut seed);
                    if p.write_readback(q, nb, n) != q {
                        err += 1;
                    }
                }
            }
        }
        assert_eq!(err, 0, "工程档内不该有误判");
    }

    /// `CUTOFF` 与 `PHASE_NEG` 在模块间一致（避免两处常量漂移）。
    #[test]
    fn constants_are_consistent() {
        // 编译期断言：CUTOFF 必须为正（clippy::assertions_on_constants 要求 const block）。
        const { assert!(CUTOFF > 0.0) };
        assert!((PHASE_NEG - std::f64::consts::PI).abs() < 1e-12);
    }

    /// 串扰容差曲线：c=0 零误判、c=0.5 有误判、误判率单调不减、工程档内零误判。
    #[test]
    fn crosstalk_sweep_shows_tolerance_curve() {
        let curve = crosstalk_sweep(2.0, 0.5, 6, 0.0, 200, 7);
        assert_eq!(curve.len(), 6);
        assert_eq!(curve[0].1, 0.0, "c=0 应零误判");
        let last = curve.last().expect("curve");
        assert!(last.1 > 0.0, "c=0.5 应有误判: {last:?}");
        for w in curve.windows(2) {
            assert!(w[1].1 >= w[0].1 - 1e-9, "误判率应单调不减: {curve:?}");
        }
        for (c, rate) in &curve {
            if *c < 0.25 {
                assert_eq!(*rate, 0.0, "c={c} 在工程档内不该误判");
            }
        }
    }
}
