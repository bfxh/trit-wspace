//! 完整运行的测试：五个子系统在同一次 `step` 里互相喂数据，读数必须自洽。
//!
//! 两条容易被写松的判据在这里被钉住：
//! 1. `step` **只报告**修正、不擅自改写自我描述；
//! 2. 记忆的召回精度受 Hopfield 容量限制——相关模式装多了必然串扰，这要如实
//!    测出来，而不是假装每次召回都精确。

use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::cycle::{ASSERTIONS, Cycle, Step, TICKS};

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;
const Z: Trit = Trit::Zero;

const A1: &[Trit] = &[P, P, P, P];
const A2: &[Trit] = &[P, P, P, Z];
const A3: &[Trit] = &[P, P, Z, Z];
const B1: &[Trit] = &[N, N, N, N];
const B2: &[Trit] = &[N, N, N, Z];
const B3: &[Trit] = &[N, N, Z, Z];

/// 六拍：标签 0 挂三个「偏 P」的对象，标签 1 挂三个「偏 N」的对象。
fn six_ticks(cycle: &mut Cycle) -> Vec<Step> {
    let plan: [(&[Trit], usize, Affect); 6] = [
        (A1, 0, Affect::new(P, Z, N)),
        (A2, 0, Affect::new(P, Z, N)),
        (A3, 0, Affect::new(P, Z, N)),
        (B1, 1, Affect::new(N, P, P)),
        (B2, 1, Affect::new(N, P, P)),
        (B3, 1, Affect::new(N, P, P)),
    ];
    plan.into_iter()
        .map(|(observation, label, sense)| cycle.step(sense, observation, label).expect("step"))
        .collect()
}

/// 1. 新建的运行为空：没有拍、没有记忆、自我描述全 `Zero`、感受中性。
#[test]
fn new_cycle_is_empty_and_neutral() {
    let cycle = Cycle::new(4).expect("new");
    assert_eq!(cycle.ticks(), 0);
    assert_eq!(cycle.affect(), Affect::neutral());
    assert_eq!(cycle.memory().stored(), 0);
    assert!(cycle.observed().is_empty());
    assert_eq!(cycle.self_model().bits(), vec![Z; ASSERTIONS]);
}

/// 2. 宽度为 0 的运行动不了，必须报错。
#[test]
fn zero_width_is_rejected() {
    assert!(Cycle::new(0).is_err());
}

/// 3. 常量就是设计里的那五个断言与四拍。
#[test]
fn constants_match_the_design() {
    assert_eq!(ASSERTIONS, 5);
    assert_eq!(TICKS, 4);
}

/// 4. 第一拍：实测断言完全由前面的器官算出来（感受 + 记忆 + 标签）。
#[test]
fn first_step_builds_truth_from_the_organs() {
    let mut cycle = Cycle::new(4).expect("new");
    let step = cycle.step(Affect::new(P, P, N), A1, 0).expect("step");

    assert_eq!(step.tick, 1);
    assert_eq!(step.objects, 1);
    assert_eq!(step.labels, 1);
    assert_eq!(step.truth[..3], [P, P, N], "前三位就是这一拍测到的感受");
    assert_eq!(step.truth[3], P, "记得住：已写入一个模式");
    assert_eq!(step.truth[4], N, "样本不足，标签站不住");
    assert!(step.recall_exact, "只有一个模式时召回精确");
    assert_eq!(cycle.affect(), Affect::new(P, P, N));
}

/// 5. 标签自检会随对象累积改变结论：先「样本不足」，攒够后「可用」。
#[test]
fn label_quality_evolves_with_evidence() {
    let mut cycle = Cycle::new(4).expect("new");
    let steps = six_ticks(&mut cycle);
    assert_eq!(steps[0].truth[4], N, "第 1 拍样本不足");
    assert_eq!(steps[steps.len() - 1].truth[4], P, "第 6 拍标签站得住");
    assert!(steps[steps.len() - 1].label_quality.is_sound());
    assert_eq!(steps[steps.len() - 1].labels, 2);
}

/// 6. **运行不擅自改写自我描述**：跑完六拍，它仍然一个字都没说。
#[test]
fn step_never_rewrites_the_self_model() {
    let mut cycle = Cycle::new(4).expect("new");
    let steps = six_ticks(&mut cycle);
    assert_eq!(cycle.self_model().bits(), vec![Z; ASSERTIONS]);
    for step in &steps {
        assert_eq!(step.mismatch, 0, "没声称，自然没说错");
        assert_eq!(step.coverage, 0.0, "但覆盖率是零——沉默不是自知");
        assert!(!step.correction.is_empty(), "它确实有话该说，只是没说");
    }
}

/// 7. 修正补丁被**报告**但不被施加；`commit` 才施加。
#[test]
fn correction_is_reported_then_committed() {
    let mut cycle = Cycle::new(4).expect("new");
    let step = cycle.step(Affect::new(P, P, N), A1, 0).expect("step");
    assert_eq!(step.correction.len(), ASSERTIONS, "五位都要补");
    assert_eq!(
        cycle.self_model().bits(),
        vec![Z; ASSERTIONS],
        "报告完不许自己动手"
    );

    let journal = cycle.commit(&step.correction).expect("commit");
    assert_eq!(cycle.self_model().bits(), step.truth);
    assert_eq!(cycle.self_model().coverage(), 1.0);

    // 下一拍实测不变，于是不再需要修正（幂等）
    let next = cycle.step(Affect::new(P, P, N), A2, 0).expect("step");
    assert_eq!(next.truth, step.truth);
    assert!(next.correction.is_empty(), "已改对，不该再有编辑");
    assert_eq!(next.mismatch, 0);

    cycle.revert(journal);
    assert_eq!(
        cycle.self_model().bits(),
        vec![Z; ASSERTIONS],
        "撤销后回到沉默"
    );
}

/// 8. 失败的 `step` 不留半更新：感受、记忆、拍数都不许变。
#[test]
fn failed_step_leaves_state_untouched() {
    let mut cycle = Cycle::new(4).expect("new");
    assert!(
        cycle.step(Affect::new(P, P, P), &[P, P], 0).is_err(),
        "宽度不符"
    );
    assert_eq!(cycle.ticks(), 0);
    assert_eq!(cycle.affect(), Affect::neutral());
    assert_eq!(cycle.memory().stored(), 0);
    assert!(cycle.observed().is_empty());
}

/// 9. 脉冲读数结构正确，且同号断言够多时会放电。
#[test]
fn spikes_fire_and_are_deterministic() {
    let mut cycle = Cycle::new(4).expect("new");
    let step = cycle.step(Affect::new(P, P, P), A1, 0).expect("step");
    assert_eq!(step.trace.spikes.len(), ASSERTIONS);
    assert_eq!(step.trace.first_spike.len(), ASSERTIONS);
    assert!(step.spike_total() > 0, "四条同号断言应引发放电");

    let mut again = Cycle::new(4).expect("new");
    let repeat = again.step(Affect::new(P, P, P), A1, 0).expect("step");
    assert_eq!(repeat.trace, step.trace, "同输入必须同放电");
}

/// 10. 相同输入序列在两次独立运行里给出完全相同的读数。
#[test]
fn whole_run_is_deterministic() {
    let mut left = Cycle::new(4).expect("new");
    let mut right = Cycle::new(4).expect("new");
    let a = six_ticks(&mut left);
    let b = six_ticks(&mut right);
    assert_eq!(a, b, "整条通路必须是确定性的");
}

/// 11. **容量约束如实记录**：n=4 装三个高度相关的模式，召回不可能次次精确。
#[test]
fn correlated_patterns_exceed_hopfield_capacity() {
    let mut cycle = Cycle::new(4).expect("new");
    let steps = six_ticks(&mut cycle);
    let exact = steps.iter().filter(|step| step.recall_exact).count();
    assert!(steps[0].recall_exact, "单模式必精确");
    assert!(
        exact < steps.len(),
        "容量 ≈ 0.138·n，n=4 装不下三个相关模式：{exact}/{}",
        steps.len()
    );
}

/// 12. 拍数与对象数单调增长，且记忆把每个观测都写进去了。
#[test]
fn ticks_and_objects_accumulate() {
    let mut cycle = Cycle::new(4).expect("new");
    let steps = six_ticks(&mut cycle);
    for (index, step) in steps.iter().enumerate() {
        assert_eq!(step.tick, index + 1);
        assert_eq!(step.objects, index + 1);
    }
    assert_eq!(cycle.ticks(), 6);
    assert_eq!(cycle.memory().stored(), 6);
    assert_eq!(cycle.observed().len(), 6);
}
