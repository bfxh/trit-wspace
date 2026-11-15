//! 渲染参数的三档量化 + 确定性玩具渲染器。
//!
//! 判据（把 `docs/DIRECTIONS-OPTICAL-SNN.md` 的光学四条平移到渲染）：
//! 1. **可写性**：连续参数 → 三档，量化单调且落在端点上；
//! 2. **行为等价**：档位化前后渲染像素差 ≤ 阈值；
//! 3. **回滚**：参数编码成单层 `Net`，`Patch` + `Journal` 逐位还原；
//! 4. **耦合预算**：单参数改动的影响可以单独度量（曝光 ≫ 采样数）。
//!
//! 这里**不自带 Blender**：与 `optical` 自带器件模型一致，先给一个确定性玩具
//! 渲染器（8×8、一个球、一个方向光），让四条判据可断言。接真实渲染器时只需
//! 替换 [`render`]，判据与测试结构不变。

use crate::error::{Error, Result};
use crate::net::{Layer, Net};
use crate::optical::noise;
use crate::trit::Trit;

/// 曝光档位。
pub const EXPOSURE_STEPS: [f64; 3] = [0.5, 1.0, 2.0];
/// 粗糙度档位。
pub const ROUGHNESS_STEPS: [f64; 3] = [0.1, 0.5, 0.9];
/// 采样数档位。
pub const SAMPLE_STEPS: [usize; 3] = [1, 4, 16];
/// 渲染分辨率（`RESOLUTION × RESOLUTION`）。
pub const RESOLUTION: usize = 8;
/// 签名的下/上阈值：低于 `low` → `Neg`，高于 `high` → `Pos`，其余 `Zero`。
pub const SIGN_LOW: f64 = 0.33;
/// 签名的上阈值。
pub const SIGN_HIGH: f64 = 0.66;

/// 一组渲染参数。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderParams {
    /// 曝光（线性乘子）。
    pub exposure: f64,
    /// 粗糙度（0 光滑、1 全漫反射）。
    pub roughness: f64,
    /// 每像素采样数（越大噪声越小）。
    pub samples: usize,
}

impl RenderParams {
    /// 按实际值新建。
    #[must_use]
    pub const fn new(exposure: f64, roughness: f64, samples: usize) -> Self {
        Self {
            exposure,
            roughness,
            samples,
        }
    }

    /// 量化到最近的档位组合。
    #[must_use]
    pub fn quantized(self) -> Self {
        Self {
            exposure: nearest(self.exposure, &EXPOSURE_STEPS),
            roughness: nearest(self.roughness, &ROUGHNESS_STEPS),
            samples: nearest_samples(self.samples),
        }
    }

    /// 三个档位索引（`0/1/2`）。
    #[must_use]
    pub fn steps(self) -> (usize, usize, usize) {
        let quantized = self.quantized();
        (
            index_of(quantized.exposure, &EXPOSURE_STEPS),
            index_of(quantized.roughness, &ROUGHNESS_STEPS),
            index_of_samples(quantized.samples),
        )
    }
}

/// 全部 27 组档位（曝光 × 粗糙度 × 采样数）。
#[must_use]
pub fn all_params() -> Vec<RenderParams> {
    let mut out = Vec::with_capacity(27);
    for &exposure in &EXPOSURE_STEPS {
        for &roughness in &ROUGHNESS_STEPS {
            for &samples in &SAMPLE_STEPS {
                out.push(RenderParams::new(exposure, roughness, samples));
            }
        }
    }
    out
}

/// 确定性渲染：返回 `RESOLUTION²` 个灰度值（`0.0..=1.0`）。
///
/// 场景固定为「原点处一个半径 1 的球 + 一盏方向光 + 相机在 (0,0,-3)」。
/// 噪声来自 [`noise`] 的 LCG，同一参数必然给出同一张图。
#[must_use]
pub fn render(params: RenderParams) -> Vec<f64> {
    let mut seed = 0x5eed_0000_0000_0001_u64;
    let mut image = Vec::with_capacity(RESOLUTION * RESOLUTION);
    let samples = params.samples.max(1);
    for y in 0..RESOLUTION {
        for x in 0..RESOLUTION {
            let mut sum = 0.0;
            for _ in 0..samples {
                // 抖动：采样越多，平均后噪声越小
                let jitter = 0.5 * noise(&mut seed);
                let px = (x as f64 + 0.5 + jitter) / RESOLUTION as f64 * 2.4 - 1.2;
                let py = 1.2 - (y as f64 + 0.5 + jitter) / RESOLUTION as f64 * 2.4;
                sum += shade(px, py, params);
            }
            image.push(sum / samples as f64);
        }
    }
    image
}

/// 图像 → 三值签名（行为指纹）。
#[must_use]
pub fn signature(image: &[f64]) -> Vec<Trit> {
    image
        .iter()
        .map(|&value| {
            if value < SIGN_LOW {
                Trit::Neg
            } else if value > SIGN_HIGH {
                Trit::Pos
            } else {
                Trit::Zero
            }
        })
        .collect()
}

/// 两张图的最大逐像素差（与项目里 `max abs diff` 的口径一致）。
#[must_use]
pub fn pixel_diff(left: &[f64], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

/// 参数 → 单层 `Net`（`1 × 3`，每列一个档位），供 `Patch` / `Journal` 使用。
pub fn params_net(params: RenderParams) -> Result<Net> {
    let (exposure, roughness, samples) = params.steps();
    let trits: Vec<i8> = [exposure, roughness, samples]
        .iter()
        .map(|&index| Trit::ALL[index].to_i8())
        .collect();
    Net::new(vec![Layer::new(1, 3, &trits, &[0])?])
}

/// 从单层 `Net` 取回参数。
pub fn params_of(net: &Net) -> Result<RenderParams> {
    if net.depth() != 1 {
        return Err(Error::Shape {
            what: "depth",
            expected: 1,
            got: net.depth(),
        });
    }
    let layer = net.layer(0).expect("depth 已检查");
    if layer.rows() != 1 || layer.cols() != 3 {
        return Err(Error::Shape {
            what: "params",
            expected: 3,
            got: layer.cols(),
        });
    }
    let mut index = [0usize; 3];
    for (slot, col) in [0usize, 1, 2].iter().enumerate() {
        let trit = layer.trit(0, *col).ok_or(Error::OutOfBounds {
            layer: 0,
            row: 0,
            col: *col,
        })?;
        index[slot] = match trit {
            Trit::Neg => 0,
            Trit::Zero => 1,
            Trit::Pos => 2,
        };
    }
    Ok(RenderParams::new(
        EXPOSURE_STEPS[index[0]],
        ROUGHNESS_STEPS[index[1]],
        SAMPLE_STEPS[index[2]],
    ))
}

/// 射线与球求交 + Lambert + 高光；未命中返回背景色。
fn shade(px: f64, py: f64, params: RenderParams) -> f64 {
    let norm = (px * px + py * py + 1.0).sqrt();
    let dir = [px / norm, py / norm, 1.0 / norm];
    let origin = [0.0, 0.0, -3.0];
    let b: f64 = origin.iter().zip(dir).map(|(o, d)| o * d).sum();
    let c: f64 = origin.iter().map(|o| o * o).sum::<f64>() - 1.0;
    let disc = b * b - c;
    if disc < 0.0 {
        return 0.05;
    }
    let t = -b - disc.sqrt();
    if t < 0.0 {
        return 0.05;
    }
    let hit = [
        origin[0] + t * dir[0],
        origin[1] + t * dir[1],
        origin[2] + t * dir[2],
    ];
    let normal = normalize(hit);
    let light = normalize([0.5, 0.8, -0.6]);
    let diffuse = (normal[0] * light[0] + normal[1] * light[1] + normal[2] * light[2]).max(0.0);
    let half = normalize([light[0], light[1], light[2] + 1.0]);
    let nh = (normal[0] * half[0] + normal[1] * half[1] + normal[2] * half[2]).max(0.0);
    let power = 2.0 / params.roughness.max(0.05);
    let specular = nh.powf(power);
    let value = 0.05
        + params.exposure
            * (diffuse * (1.0 - params.roughness * 0.5) + specular * params.roughness);
    value.clamp(0.0, 1.0)
}

fn normalize(v: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len == 0.0 {
        [0.0, 0.0, 0.0]
    } else {
        [v[0] / len, v[1] / len, v[2] / len]
    }
}

fn nearest(value: f64, steps: &[f64]) -> f64 {
    steps.iter().copied().fold(steps[0], |best, step| {
        if (step - value).abs() < (best - value).abs() {
            step
        } else {
            best
        }
    })
}

fn nearest_samples(value: usize) -> usize {
    SAMPLE_STEPS
        .iter()
        .copied()
        .fold(SAMPLE_STEPS[0], |best, step| {
            if step.abs_diff(value) < best.abs_diff(value) {
                step
            } else {
                best
            }
        })
}

fn index_of(value: f64, steps: &[f64]) -> usize {
    steps
        .iter()
        .position(|step| *step == value)
        .expect("量化后必然落在档位上")
}

fn index_of_samples(value: usize) -> usize {
    SAMPLE_STEPS
        .iter()
        .position(|step| *step == value)
        .expect("量化后必然落在档位上")
}
