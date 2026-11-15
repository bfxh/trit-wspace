//! 一次完整运行的演示：感受 → 记忆 → 标签自检 → 自我描述 → 脉冲。
//!
//! 六拍喂进两个标签各三个对象。前几拍标签样本不够，自检会一路驳回；攒够之后
//! 标签体系才站住，实测断言的第 5 位从 `Neg` 翻成 `Pos`——这条翻转完全由前面
//! 的器官算出来，不是外部写死的。

use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::cycle::{ASSERTIONS, Cycle, Step};
use trit_wspace::predict::Surprise;

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;
const Z: Trit = Trit::Zero;

const A1: &[Trit] = &[P, P, P, P];
const A2: &[Trit] = &[P, P, P, Z];
const A3: &[Trit] = &[P, P, Z, Z];
const B1: &[Trit] = &[N, N, N, N];
const B2: &[Trit] = &[N, N, N, Z];
const B3: &[Trit] = &[N, N, Z, Z];

fn show(step: &Step) {
    println!(
        "  第 {} 拍｜对象 {} 标签 {}｜{}",
        step.tick,
        step.objects,
        step.labels,
        step.label_quality.verdict()
    );
    println!("    实测 {:?}｜预测 {:?}", step.truth, step.predicted);
    println!(
        "    惊讶 error {} / 盲 {}｜它说 {:?}｜说错 {} 覆盖 {:.0}%｜召回{}｜放电 {}",
        step.surprise.error,
        step.surprise.blind,
        step.claims,
        step.mismatch,
        step.coverage * 100.0,
        if step.recall_exact { "准" } else { "偏" },
        step.spike_total()
    );
}

fn main() {
    let mut cycle = Cycle::new(4).expect("new");
    println!("=== 1. 六拍：标签体系从「样本不足」走到「站得住」 ===");
    let plan: [(&[Trit], usize, Affect); 6] = [
        (A1, 0, Affect::new(P, Z, N)),
        (A2, 0, Affect::new(P, Z, N)),
        (A3, 0, Affect::new(P, Z, N)),
        (B1, 1, Affect::new(N, P, P)),
        (B2, 1, Affect::new(N, P, P)),
        (B3, 1, Affect::new(N, P, P)),
    ];
    let mut steps = Vec::new();
    for (observation, label, sense) in plan {
        let step = cycle.step(sense, observation, label).expect("step");
        show(&step);
        steps.push(step);
    }

    let first = &steps[0];
    let last = &steps[steps.len() - 1];
    println!(
        "\n  第 1 拍第 5 位 = {:?}（{}），第 6 拍 = {:?}（{}）",
        first.truth[4],
        first.label_quality.verdict(),
        last.truth[4],
        last.label_quality.verdict()
    );
    let exact = steps.iter().filter(|step| step.recall_exact).count();
    println!(
        "  召回精确 {exact}/6 —— n=4 装 3 个高度相关的模式会串扰（Hopfield 容量 ≈ 0.138·n），\n  这是记忆的固有性质，不是这次的 bug"
    );
    let surprises: Vec<(usize, usize)> = steps
        .iter()
        .map(|step| (step.surprise.error, step.surprise.blind))
        .collect();
    println!("  惊讶的演化（error/盲，按拍）：{surprises:?}");

    println!("\n=== 2. 运行不擅自改写自我描述 ===");
    println!(
        "  六拍下来它一直沉默：说错 {}、覆盖 {:.0}%——「没说错」只是因为「什么都没说」",
        last.mismatch,
        last.coverage * 100.0
    );

    println!("\n=== 3. 让它声称四条（其中一条是错的）===");
    let claims = vec![
        cycle.claim(0, P).expect("claim 0"), // 实测 Neg：说错
        cycle.claim(1, P).expect("claim 1"),
        cycle.claim(2, P).expect("claim 2"),
        cycle.claim(3, P).expect("claim 3"),
    ];
    let step = cycle.step(Affect::new(N, P, P), A1, 0).expect("step");
    show(&step);
    println!(
        "  （有四条没声称，所以覆盖 {:.0}% 而不是 100%）",
        step.coverage * 100.0
    );

    println!("\n=== 4. 照实测改正，然后反悔 ===");
    println!(
        "  修正补丁 {} 条编辑（未施加，等我们决定）",
        step.correction.len()
    );
    let correction = cycle.commit(&step.correction).expect("commit");
    let after = cycle.step(Affect::new(N, P, P), A1, 0).expect("step");
    show(&after);

    cycle.revert(correction);
    let reverted = cycle.step(Affect::new(N, P, P), A1, 0).expect("step");
    show(&reverted);
    println!(
        "  撤销修正后回到「说错 {}、覆盖 {:.0}%」",
        reverted.mismatch,
        reverted.coverage * 100.0
    );

    println!("\n=== 5. 撤销全部声称 ===");
    for journal in claims.into_iter().rev() {
        cycle.revert(journal);
    }
    let silent = cycle.step(Affect::new(N, P, P), A1, 0).expect("step");
    show(&silent);

    // 可复跑断言
    assert!(first.truth[4] == Trit::Neg, "样本不足时标签站不住");
    assert!(last.truth[4] == Trit::Pos, "攒够后标签站得住");
    assert!(last.label_quality.is_sound());
    assert!(steps[0].recall_exact, "只有一个模式时召回必精确");
    assert!(
        exact < steps.len(),
        "n=4 装 3 个相关模式必然串扰（容量 ≈ 0.138·n）：{exact}/6"
    );
    assert_eq!(steps[0].surprise.blind, ASSERTIONS, "第 1 拍没有任何预期");
    assert_eq!(
        steps[2].surprise,
        Surprise {
            error: 0,
            blind: 0,
            first_error: None
        },
        "学会稳定态后不再惊讶"
    );
    assert_eq!(steps[3].surprise.error, 4, "truth 翻面带来 4 位惊讶");
    assert_eq!(cycle.predictor().covered(), 2, "只学过两个起点状态");
    assert_eq!(last.mismatch, 0);
    assert_eq!(last.coverage, 0.0, "沉默不是自知");
    assert!(step.mismatch == 1, "声称里有一条与实测相反");
    assert!(after.mismatch == 0 && after.coverage == 1.0, "改正后全覆盖");
    assert!(after.correction.is_empty(), "改正后不该再需要编辑");
    // 撤销修正 = 回到 commit 之前那一拍：覆盖率该与它一致。
    assert!(
        reverted.mismatch == 1 && (reverted.coverage - step.coverage).abs() < 1e-9,
        "撤销修正后覆盖率该回到 {:.0}%",
        step.coverage * 100.0
    );
    assert_eq!(silent.claims, vec![Trit::Zero; ASSERTIONS]);
    assert!(steps.iter().any(|step| step.spike_total() > 0), "应有放电");
    println!("\n→ 十二条断言成立");
}
