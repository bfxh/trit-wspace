//! 报警携带具体位置：它知道该看哪一位。
//!
//! 三段：稳定时没有焦点；说错过第 1 位后 `focus = Some(1)`；于是它选择「去看那一位」，
//! 并把 `Some(1)` 传给世界。

use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::cycle::Cycle;
use trit_wspace::motive::World;

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;

/// 记录「被要求看哪一位」的世界。
struct FocusWorld {
    focus: Option<usize>,
    asked: usize,
}

impl World for FocusWorld {
    fn observe(&mut self) -> (Affect, Vec<Trit>, usize) {
        self.asked += 1;
        (Affect::new(P, P, N), vec![P, P, P, P], 0)
    }

    fn observe_focus(&mut self, focus: Option<usize>) -> (Affect, Vec<Trit>, usize) {
        self.focus = focus;
        self.observe()
    }
}

fn main() {
    let mut cycle = Cycle::new(4).expect("new");

    // 稳定七拍，让预测器学会；顺手补完自我描述，排除「说话」这个选项
    for _ in 0..6 {
        cycle
            .step(Affect::new(P, P, N), &[P, P, P, P], 0)
            .expect("step");
    }
    let settled = cycle
        .step(Affect::new(P, P, N), &[P, P, P, P], 0)
        .expect("step");
    cycle.commit(&settled.correction).expect("commit");
    assert_eq!(cycle.self_model().ignorance(), 0, "先把「说话」排除");

    println!("=== 1. 一切稳定 ===");
    println!("  focus = {:?}", cycle.view().focus);

    println!("\n=== 2. 它「说错」了第 1 位 ===");
    // 唤醒维翻面：truth[1] 从 P 变 N，而预测器还以为它是 P
    let wrong = cycle
        .step(Affect::new(P, N, N), &[P, P, P, P], 0)
        .expect("step");
    println!(
        "  surprise.error = {}｜first_error = {:?}",
        wrong.surprise.error, wrong.surprise.first_error
    );
    let focus_before = cycle.view().focus;
    println!("  view().focus = {focus_before:?}");

    println!("\n=== 3. 于是它去看那一位 ===");
    let mut world = FocusWorld {
        focus: None,
        asked: 0,
    };
    let run = cycle.autonomous_step(&mut world).expect("step");
    println!(
        "  选了「{}」，世界被要求聚焦：{:?}",
        run.action.label(),
        world.focus
    );

    // 可复跑断言
    assert!(wrong.surprise.error > 0, "确实说错了");
    assert_eq!(wrong.surprise.first_error, Some(1), "错的是第 1 位");
    assert_eq!(focus_before, Some(1), "焦点跟到视图上");
    assert_eq!(world.focus, Some(1), "Observe 把焦点传给了世界");
    println!("\n→ 四条断言成立");
}
