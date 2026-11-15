//! 类脑硬件合法性检查的测试：合法通过 + 每条约束都能被检出。

use trit_wspace::neuro_check::{LOIHI2, Limits, TERNARY_BITS, TRUENORTH, Violation, check};
use trit_wspace::snn::Lif;

fn ternary_lif() -> Lif {
    // 4 神经元环，权重全在 {-1,0,+1}
    let n = 4;
    let mut w = vec![0i8; n * n];
    for i in 0..n {
        w[i * n + (i + 1) % n] = 1;
    }
    Lif::new(w, 1).expect("lif")
}

/// 1. 三值模型在 Loihi 2 上合法。
#[test]
fn legal_lif_passes_loihi2() {
    let lif = ternary_lif();
    assert_eq!(check(&lif, &[], 1, &LOIHI2), Vec::new());
}

/// 2. TrueNorth 只有 1-bit 权重 → 三值（2-bit）非法。
#[test]
fn true_north_rejects_ternary() {
    let lif = ternary_lif();
    assert_eq!(
        check(&lif, &[], 1, &TRUENORTH),
        vec![Violation::WeightBitsUnsupported { bits: TERNARY_BITS }],
        "TrueNorth 的 1-bit 权重装不下三值"
    );
}

/// 3. 非三值权重被检出。
#[test]
fn non_ternary_weight_detected() {
    let mut lif = ternary_lif();
    lif.w[3] = 2;
    let violations = check(&lif, &[], 1, &LOIHI2);
    assert!(
        violations.contains(&Violation::WeightNotTernary { index: 3, value: 2 }),
        "值 2 不在三值域：{violations:?}"
    );
}

/// 4. 延迟超出 4-bit（上限 15）被检出。
#[test]
fn delay_out_of_range_detected() {
    let lif = ternary_lif();
    assert_eq!(
        check(&lif, &[15, 16], 1, &LOIHI2),
        vec![Violation::DelayOutOfRange {
            index: 1,
            delay: 16,
            limit: 15
        }]
    );
}

/// 5. 延迟恰好在边界（15）合法。
#[test]
fn delay_at_limit_is_legal() {
    let lif = ternary_lif();
    assert_eq!(check(&lif, &[15], 1, &LOIHI2), Vec::new());
}

/// 6. 神经元数超限被检出（用收紧的 limit 构造，不必真造 1M 神经元）。
#[test]
fn too_many_neurons_detected() {
    let lif = ternary_lif();
    let tight = Limits {
        max_neurons: 2,
        ..LOIHI2
    };
    assert_eq!(
        check(&lif, &[], 1, &tight),
        vec![Violation::TooManyNeurons {
            neurons: 4,
            limit: 2
        }]
    );
}

/// 7. compartment 超限被检出。
#[test]
fn too_many_compartments_detected() {
    let lif = ternary_lif();
    assert_eq!(
        check(&lif, &[], 33, &LOIHI2),
        vec![Violation::TooManyCompartments {
            compartments: 33,
            limit: 32
        }]
    );
}

/// 8. 多个违规同时存在时必须全部列出（不能只报第一条）。
#[test]
fn all_violations_reported() {
    let mut lif = ternary_lif();
    lif.w[0] = 3;
    let violations = check(&lif, &[99], 40, &LOIHI2);
    assert!(
        violations.len() >= 3,
        "应同时报出权重、延迟、compartment：{violations:?}"
    );
    assert!(
        violations
            .iter()
            .any(|v| matches!(v, Violation::WeightNotTernary { .. }))
    );
    assert!(
        violations
            .iter()
            .any(|v| matches!(v, Violation::DelayOutOfRange { .. }))
    );
    assert!(
        violations
            .iter()
            .any(|v| matches!(v, Violation::TooManyCompartments { .. }))
    );
}
