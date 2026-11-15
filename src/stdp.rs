//! 脉冲时序依赖可塑性（STDP）：三值本地学习规则。
//!
//! 结构对齐类脑芯片的片上学习（Loihi 1 的 STDP、Loihi 2 的 3-factor）：
//! `Δw = reward × f(Δt)`，`f` 是双指数窗口，`reward` 取三值 `{-1, 0, +1}`。
//!
//! **累加器与权重分离**（这是与硬件一致的关键）：权重是三值，但更新必须在
//! 浮点累加器上进行——单步 `Δw = 0.08` 直接量化到 trit 会永远落在 `Zero`。
//!
//! 判据（可逐条断言）：
//! 1. `Δt = 0` 或 `reward = 0` 时权重不变；
//! 2. `update_pure` 等价于 `reward = +1`；
//! 3. `reward = -1` 时更新方向反转；
//! 4. 输出永远是三值；
//! 5. 累加足够多步后必达 `±1`，不会越界。

use crate::trit::Trit;

/// STDP 窗口参数。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stdp {
    /// LTP 幅度（`Δt > 0`，前神经元先发放）。
    pub a_plus: f32,
    /// LTD 幅度（`Δt < 0`）。
    pub a_minus: f32,
    /// 时间常数（tick）。
    pub tau: f32,
}

impl Stdp {
    /// 常用默认：`a⁺ = a⁻ = 0.1`、`τ = 5 tick`。
    #[must_use]
    pub const fn default_params() -> Self {
        Self {
            a_plus: 0.1,
            a_minus: 0.1,
            tau: 5.0,
        }
    }

    /// 双指数窗口：`Δt = t_post − t_pre`。
    ///
    /// `Δt > 0`（后神经元晚发放）→ 正（LTP）；`Δt < 0` → 负（LTD）；`Δt = 0` → 0。
    #[must_use]
    pub fn window(&self, dt: i32) -> f32 {
        let dt_f = dt as f32;
        if dt_f > 0.0 {
            self.a_plus * (-dt_f / self.tau).exp()
        } else if dt_f < 0.0 {
            -self.a_minus * (dt_f / self.tau).exp()
        } else {
            0.0
        }
    }

    /// 单步更新（**浮点累加器**）：`w += reward × window(Δt)`，夹在 `[-1, 1]`。
    ///
    /// 这一步是三值权重「能学」的前提——直接对 trit 加 `Δw` 会被量化吃掉。
    #[must_use]
    pub fn update_f32(&self, weight: f32, reward: Trit, dt: i32) -> f32 {
        (weight + f32::from(reward.to_i8()) * self.window(dt)).clamp(-1.0, 1.0)
    }

    /// 单步更新并三值化（一步到位）。
    #[must_use]
    pub fn update(&self, weight: Trit, reward: Trit, dt: i32) -> Trit {
        quantize(self.update_f32(f32::from(weight.to_i8()), reward, dt))
    }

    /// 纯 STDP（`reward = +1`）。
    #[must_use]
    pub fn update_pure(&self, weight: Trit, dt: i32) -> Trit {
        self.update(weight, Trit::Pos, dt)
    }

    /// 重复 `steps` 次后三值化——这是「训练」的最小形态。
    #[must_use]
    pub fn train(&self, weight: Trit, reward: Trit, dt: i32, steps: usize) -> Trit {
        let mut accumulator = f32::from(weight.to_i8());
        for _ in 0..steps {
            accumulator = self.update_f32(accumulator, reward, dt);
        }
        quantize(accumulator)
    }
}

/// 三值化：`> 0.5 → Pos`、`< -0.5 → Neg`，其余 `Zero`。
#[must_use]
pub fn quantize(value: f32) -> Trit {
    if value > 0.5 {
        Trit::Pos
    } else if value < -0.5 {
        Trit::Neg
    } else {
        Trit::Zero
    }
}
