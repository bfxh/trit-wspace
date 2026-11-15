//! 自我监视的演示：它怎么知道「我这个行为不对」，以及怎么实验自己。
//!
//! 三段：跑十拍什么都不说 → 自检点出「一直没开口」；做一次干预（补上实测）→ 报警消失；
//! 撤销并等窗口滑过去 → 报警重新出现。这不是「它有了良心」，是**同一套判据对同一批
//! 读数持续成立**。

use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::cycle::{Cycle, Finding};
use trit_wspace::motive::Action;

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;
const Z: Trit = Trit::Zero;

fn report(label: &str, cycle: &Cycle, findings: &[Finding]) {
    println!("--- {label} ---");
    println!(
        "  拍数 {}｜自我描述空白 {} 条",
        cycle.ticks(),
        cycle.self_model().ignorance()
    );
    if findings.is_empty() {
        println!("  自检：没发现问题");
    } else {
        for finding in findings {
            println!(
                "  自检：{}（最新 {:.2}，均值 {:.2}，趋势 {:+.2}）",
                finding.verdict, finding.latest, finding.mean, finding.trend
            );
        }
    }
}

fn main() {
    println!("=== 1. 跑十拍，什么都不说 ===");
    let mut cycle = Cycle::new(4).expect("new");
    for _ in 0..10 {
        cycle
            .step(Affect::new(P, Z, N), &[P, P, P, P], 0)
            .expect("step");
    }
    let stuck = cycle.self_check();
    report("十拍之后", &cycle, &stuck);
    println!("  （它一直在跑，但从没说过自己是什么状态——这就是「行为不对」）");

    println!("\n=== 2. 实验自己：把实测补上，再看 ===");
    let step = cycle
        .step(Affect::new(P, Z, N), &[P, P, P, P], 0)
        .expect("step");
    println!("  干预：提交 {} 条修正", step.correction.len());
    let journal = cycle.commit(&step.correction).expect("commit");
    let _ = cycle
        .step(Affect::new(P, Z, N), &[P, P, P, P], 0)
        .expect("step");
    let fixed = cycle.self_check();
    report("干预之后", &cycle, &fixed);
    println!("  （同一套判据，报警消失——这就是「实验自己」的最小闭环）");

    println!("\n=== 3. 反悔：撤销修正，等窗口滑过去 ===");
    cycle.revert(journal);
    for _ in 0..9 {
        cycle
            .step(Affect::new(P, Z, N), &[P, P, P, P], 0)
            .expect("step");
    }
    let again = cycle.self_check();
    report("撤销并滑过窗口后", &cycle, &again);

    println!("\n=== 4. 报警让「什么都不做」变贵 ===");
    let view = cycle.view();
    let rest = cycle
        .propose()
        .into_iter()
        .find(|proposal| proposal.action == Action::Reflect)
        .expect("Reflect 总在候选里");
    println!(
        "  报警 {} 条｜「什么都不做」的收益：{:+.2}",
        view.alarm_mask.count_ones(),
        rest.gain
    );
    println!("  （没有报警时它是 0.00——有问题还歇着，是要付代价的）");

    // 可复跑断言
    assert!(
        stuck.iter().any(|finding| finding.channel == "coverage"),
        "十拍不说话应被点出来：{stuck:?}"
    );
    assert!(
        !fixed.iter().any(|finding| finding.channel == "coverage"),
        "补上之后不该再报：{fixed:?}"
    );
    assert!(
        again.iter().any(|finding| finding.channel == "coverage"),
        "撤销并滑过窗口后应重新报：{again:?}"
    );
    assert!(rest.gain < 0.0, "报警时歇着是负收益：{rest:?}");

    println!("\n=== 5. 改自己的先验 ===");
    let before = cycle.priors();
    let adjusted = cycle.retune();
    let after = cycle.priors();
    println!(
        "  调整了 {} 项：speak_cost {:.2} → {:.2}，observe_cost {:.2} → {:.2}",
        adjusted, before.speak_cost, after.speak_cost, before.observe_cost, after.observe_cost
    );
    println!("  （coverage 报警 → 它把「说话」的代价调低了——这是改自己的性格）");

    assert!(adjusted >= 1, "有报警就该调整");
    assert!(
        after.speak_cost < before.speak_cost,
        "coverage 报警降低说话代价"
    );
    println!("\n→ 六条断言成立");
}
