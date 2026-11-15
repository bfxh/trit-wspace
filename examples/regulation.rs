//! 情绪调节：矛盾不只是「不舒服」，它会改变行为。
//!
//! 三段：轻度矛盾忍着去补自己；重度矛盾先「给个解释」；解释之后不再动手。
//! 这是 `Blend::ambivalence` 与 `unexplained` 真正接进 `motive` 的证据——
//! 不是它「觉得」该改，是收益排序变了。

use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::blend::Blend;
use trit_wspace::cycle::Cycle;
use trit_wspace::motive::{Action, World};

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;
const Z: Trit = Trit::Zero;

/// 一个永远给同一幕的世界。
struct Same;

impl World for Same {
    fn observe(&mut self) -> (Affect, Vec<Trit>, usize) {
        (Affect::new(P, P, N), vec![P, P, P, P], 0)
    }
}

fn main() {
    let mut cycle = Cycle::new(4).expect("new");
    // 先建立实测值、把盲区降下来——否则「看世界」永远比「解矛盾」值
    for _ in 0..6 {
        cycle
            .step(Affect::new(P, P, N), &[P, P, P, P], 0)
            .expect("step");
    }

    println!("=== 1. 苦乐参半：矛盾度 1/3 ===");
    let mild = Blend::new()
        .with(Affect::new(P, Z, Z), 2)
        .with(Affect::new(N, Z, Z), 2);
    cycle.feel(mild);
    println!(
        "  矛盾度 {:.2}｜它选：{}",
        cycle.view().ambivalence,
        cycle.choose().action.label()
    );
    println!("  （轻度矛盾可以忍，先去补自我描述）");

    println!("\n=== 2. 三维全对立：矛盾度 1.0 ===");
    let torn = Blend::new()
        .with(Affect::new(P, P, P), 2)
        .with(Affect::new(N, N, N), 2);
    cycle.feel(torn);
    println!(
        "  矛盾度 {:.2}｜它选：{}",
        cycle.view().ambivalence,
        cycle.choose().action.label()
    );
    println!("  （重度矛盾压过了「补自己」——但也不必急着丢了另一侧）");

    println!("\n=== 3. 真的动手：先给解释，不急着取舍 ===");
    let before = cycle.blend().ambivalence();
    let mut world = Same;
    let run = cycle.autonomous_step(&mut world).expect("step");
    println!(
        "  选了「{}」：解释 {} 维，解掉 {} 维",
        run.action.label(),
        run.explained,
        run.resolved
    );
    println!(
        "  矛盾度 {:.2}（还在）→ 未解释 {:.2}（已经没了）",
        before,
        cycle.blend().unexplained()
    );

    println!("\n=== 4. 再问一次 ===");
    let again = cycle.autonomous_step(&mut world).expect("step");
    println!("  它选：{}", again.action.label());
    println!("  （已解释的矛盾不再需要动手——理解不等于消除）");

    // 可复跑断言
    assert_eq!(cycle.blend().ambivalence(), 1.0, "矛盾还在，没被压平");
    assert_eq!(cycle.blend().unexplained(), 0.0, "但已被理解");
    assert_eq!(run.action, Action::Explain);
    assert_eq!(run.explained, 3, "三维都解释了");
    assert_eq!(run.resolved, 0, "一个都没丢");
    assert_ne!(again.action, Action::Explain, "已经解释过了");
    assert_ne!(again.action, Action::Resolve, "也不用取舍了");
    println!("\n→ 七条断言成立");
}
