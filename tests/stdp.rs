//! 三值 STDP 的性质测试。

use trit_wspace::Trit;
use trit_wspace::stdp::{Stdp, quantize};

fn stdp() -> Stdp {
    Stdp::default_params()
}

/// 1. `Δt > 0` → LTP（正窗口）。
#[test]
fn window_is_positive_after_pre() {
    assert!(stdp().window(1) > 0.0);
    assert!(stdp().window(10) > 0.0);
}

/// 2. `Δt < 0` → LTD（负窗口）。
#[test]
fn window_is_negative_before_pre() {
    assert!(stdp().window(-1) < 0.0);
    assert!(stdp().window(-10) < 0.0);
}

/// 3. `Δt = 0` → 窗口为 0（同时发放不更新）。
#[test]
fn window_is_zero_at_same_tick() {
    assert_eq!(stdp().window(0), 0.0);
}

/// 4. 窗口随 `|Δt|` 单调衰减。
#[test]
fn window_decays_with_distance() {
    let params = stdp();
    assert!(params.window(1) > params.window(5));
    assert!(params.window(5) > params.window(20));
    assert!(params.window(-1).abs() > params.window(-5).abs());
}

/// 5. 累加器保留小数：单步 `Δw` 不会被量化吃掉。
#[test]
fn update_f32_accumulates() {
    let once = stdp().update_f32(0.0, Trit::Pos, 1);
    assert!(once > 0.0 && once < 0.5, "单步应在 (0, 0.5)：{once}");
    let twice = stdp().update_f32(once, Trit::Pos, 1);
    assert!(twice > once, "累加器必须真的累加：{once} → {twice}");
}

/// 6. 从 `Zero` 出发，7 步后跨过 0.5 阈值 → `Pos`。
#[test]
fn train_reaches_pos_after_enough_steps() {
    let params = stdp();
    assert_eq!(
        params.train(Trit::Zero, Trit::Pos, 1, 1),
        Trit::Zero,
        "1 步还不够"
    );
    assert_eq!(
        params.train(Trit::Zero, Trit::Pos, 1, 7),
        Trit::Pos,
        "7 步应跨过阈值"
    );
}

/// 7. `reward = 0` 时训练是无操作。
#[test]
fn train_with_zero_reward_is_noop() {
    assert_eq!(stdp().train(Trit::Zero, Trit::Zero, 1, 100), Trit::Zero);
    assert_eq!(stdp().train(Trit::Pos, Trit::Zero, 1, 100), Trit::Pos);
}

/// 8. `Δt = 0` 时训练也是无操作。
#[test]
fn train_with_same_tick_is_noop() {
    assert_eq!(stdp().train(Trit::Zero, Trit::Pos, 0, 100), Trit::Zero);
}

/// 9. 反向奖励（`reward = -1`）把 `Zero` 推向 `Neg`。
#[test]
fn train_with_negative_reward_reaches_neg() {
    assert_eq!(stdp().train(Trit::Zero, Trit::Neg, 1, 7), Trit::Neg);
}

/// 10. `train` 饱和在 `±1`，不会越界。
#[test]
fn train_saturates_at_extreme() {
    let params = stdp();
    assert_eq!(params.train(Trit::Zero, Trit::Pos, 1, 1000), Trit::Pos);
    assert_eq!(params.train(Trit::Zero, Trit::Neg, 1, 1000), Trit::Neg);
    // `update` 的任何输入组合都必须给出三值
    for weight in Trit::ALL {
        for reward in Trit::ALL {
            for dt in [-10, -1, 0, 1, 10] {
                let out = params.update(weight, reward, dt);
                assert!(Trit::ALL.contains(&out), "输出必须是三值：{out:?}");
            }
        }
    }
}

/// 11. `quantize` 的阈值是 0.5。
#[test]
fn quantize_thresholds() {
    assert_eq!(quantize(0.51), Trit::Pos);
    assert_eq!(quantize(0.5), Trit::Zero, "恰好 0.5 仍归 Zero");
    assert_eq!(quantize(-0.5), Trit::Zero);
    assert_eq!(quantize(-0.51), Trit::Neg);
}

/// 12. `update_pure` 等价于 `reward = +1`。
#[test]
fn update_pure_equals_reward_pos() {
    let params = stdp();
    for weight in Trit::ALL {
        for dt in [-5, -1, 0, 1, 5] {
            assert_eq!(
                params.update_pure(weight, dt),
                params.update(weight, Trit::Pos, dt)
            );
        }
    }
}
