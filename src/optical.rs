//! 光学器件模型：三值权重 ↔ 相位 / 透过率 + 噪声。
//!
//! 两条判据（见 `docs/DIRECTIONS-OPTICAL-SNN.md`）：
//! 1. **可写性**：相位噪声 `σ` 小于桶间距的一半（`π/2`）时，三值仍可逐位判等；
//! 2. **行为等价**：同一权重在理想器件与含噪器件下，小网络穷举输出一致。

/// 干涉臂「相长」相位（对应 `+1`）。
pub const PHASE_POS: f64 = 0.0;

/// 干涉臂「相消」相位（对应 `-1`）。
pub const PHASE_NEG: f64 = std::f64::consts::PI;

/// 关断透过率阈值：低于它判为 `0`。
pub const CUTOFF: f64 = 0.05;

/// 光学器件：读写三值权重时的器件模型。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpticalDevice {
    /// 相位噪声标准差（弧度）。
    pub sigma: f64,
}

impl OpticalDevice {
    /// 理想器件（零噪声）。
    #[must_use]
    pub const fn ideal() -> Self {
        Self { sigma: 0.0 }
    }

    /// 带给定相位噪声标准差的器件。
    #[must_use]
    pub const fn with_noise(sigma: f64) -> Self {
        Self { sigma }
    }

    /// 三值权重 → `(相位, 透过率)`：`+1` 相长、`-1` 相消、`0` 关断。
    #[must_use]
    pub fn encode(q: i8) -> (f64, f64) {
        match q {
            1 => (PHASE_POS, 1.0),
            -1 => (PHASE_NEG, 1.0),
            _ => (0.0, 0.0),
        }
    }

    /// 读回：透过率低于阈值判 `0`，否则按相位环上最近的桶判 `±1`。
    #[must_use]
    pub fn decode(phase: f64, trans: f64) -> i8 {
        if trans <= CUTOFF {
            return 0;
        }
        let p = phase.rem_euclid(std::f64::consts::TAU);
        let d_pos = p.min(std::f64::consts::TAU - p);
        let d_neg = (p - PHASE_NEG).abs();
        if d_pos <= d_neg { 1 } else { -1 }
    }

    /// 写入后带相位噪声读回。
    #[must_use]
    pub fn roundtrip(q: i8, noise: f64) -> i8 {
        let (phase, trans) = Self::encode(q);
        Self::decode(phase + noise, trans)
    }
}

/// 确定性噪声源：返回 `[-1, 1)` 的均匀样本（LCG，可复算）。
pub fn noise(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*seed >> 33) as f64 / (1u64 << 31) as f64) - 1.0
}

/// 三值点积的符号（`-1 / 0 / +1`）。
#[must_use]
pub fn sign_dot(q: &[i8], x: &[i8]) -> i8 {
    let s: i32 = q
        .iter()
        .zip(x)
        .map(|(&a, &b)| i32::from(a) * i32::from(b))
        .sum();
    s.signum() as i8
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 判据 1：`σ < π/2`（桶间距的一半）时，三值写入-读回零错误。
    #[test]
    fn writability_zero_error_below_half_spacing() {
        let sigma = std::f64::consts::PI / 2.0 - 0.1;
        let mut seed = 42u64;
        let mut err = 0usize;
        for _ in 0..10_000 {
            for q in [1i8, -1] {
                let n = sigma * noise(&mut seed);
                if OpticalDevice::roundtrip(q, n) != q {
                    err += 1;
                }
            }
        }
        assert_eq!(err, 0, "σ = {sigma} 时不该有误判");
    }

    /// 判据 1 的反面：`σ > π/2` 时误判必然出现（证明判据不是空话）。
    #[test]
    fn writability_fails_above_half_spacing() {
        let sigma = std::f64::consts::PI;
        let mut seed = 7u64;
        let mut err = 0usize;
        for _ in 0..1_000 {
            for q in [1i8, -1] {
                let n = sigma * noise(&mut seed);
                if OpticalDevice::roundtrip(q, n) != q {
                    err += 1;
                }
            }
        }
        assert!(err > 0, "σ = π 时应该出现误判");
    }

    /// 判据 2：含噪器件下小网络穷举输出与理想一致。
    #[test]
    fn behavioral_equivalence_under_noise() {
        let w = [1i8, -1, 0];
        let mut inputs: Vec<[i8; 3]> = Vec::new();
        for a in -1i8..=1 {
            for b in -1i8..=1 {
                for c in -1i8..=1 {
                    inputs.push([a, b, c]);
                }
            }
        }
        let ideal: Vec<i8> = inputs.iter().map(|x| sign_dot(&w, x)).collect();
        let sigma = std::f64::consts::PI / 2.0 - 0.1;
        for s in 0..64u64 {
            let mut seed = s;
            let q: Vec<i8> = w
                .iter()
                .map(|&wi| OpticalDevice::roundtrip(wi, sigma * noise(&mut seed)))
                .collect();
            let got: Vec<i8> = inputs.iter().map(|x| sign_dot(&q, x)).collect();
            assert_eq!(got, ideal, "seed = {s} 下行为不一致");
        }
    }
}
