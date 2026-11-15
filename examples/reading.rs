//! 读懂感受的演示：教它几次 → 它自己读 → 读不准就再去看一眼。
//!
//! 四段：没教过读不出来；教两次读得准；样子模糊时承认分不开；最后一段把
//! 「读不准」接到决策上——盲区变大，于是它选择再看一眼。

use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::cycle::{ASSERTIONS, Cycle};
use trit_wspace::motive::Action;

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;
const Z: Trit = Trit::Zero;

/// 「愉悦」的样子。
const HAPPY: &[Trit] = &[P, P, P, P];
/// 「不悦」的样子。
const GRIM: &[Trit] = &[N, N, N, N];
/// 一半像前者、一半像后者。
const MIXED: &[Trit] = &[P, N, P, N];

fn show(reading: &trit_wspace::reader::Reading) {
    println!(
        "  {}｜读成 {:?}｜距离 {}｜margin {}｜候选 {}",
        reading.verdict(),
        reading.affect.encode(),
        reading.distance,
        reading.margin,
        reading.candidates
    );
}

fn main() {
    println!("=== 1. 没教过：读不出来 ===");
    let mut cycle = Cycle::new(4).expect("new");
    let (_, reading) = cycle.step_reading(HAPPY, 0).expect("step_reading");
    show(&reading);
    println!(
        "  不确定 {} 位｜它在实测里写下 {:?}（自己也是空的）",
        reading.uncertainty(),
        reading.affect.encode()
    );

    println!("\n=== 2. 教它两次：这种样子是愉悦，那种是不悦 ===");
    let mut cycle = Cycle::new(4).expect("new");
    cycle.teach(Affect::new(P, P, N), HAPPY).expect("teach A");
    cycle.teach(Affect::new(N, N, P), GRIM).expect("teach B");
    let (step, reading) = cycle.step_reading(HAPPY, 0).expect("step_reading");
    show(&reading);
    println!("  它读出的感受进入实测前三位：{:?}", &step.truth[..3]);

    println!("\n=== 3. 样子模糊：承认分不开 ===");
    let mixed = cycle.reader().read(MIXED).expect("read");
    show(&mixed);
    println!("  （与两种样子各差两位，它不硬猜一个）");

    println!("\n=== 4. 读不准 → 盲区变大 → 再看一眼 ===");
    // 没教过：读不出，三位不确定进入盲区
    let mut blind = Cycle::new(4).expect("new");
    for _ in 0..4 {
        blind.step_reading(HAPPY, 0).expect("step_reading");
    }
    // 压掉「补自己」这个选项，好看出盲区对选择的影响
    for index in 0..ASSERTIONS {
        if blind.self_model().bit(index) == Some(Z) {
            blind.claim(index, P).expect("claim");
        }
    }
    let choice = blind.choose();
    println!(
        "  没教过：盲区 {} 位，收益 {:+.2}，它选「{}」",
        blind.view().blind,
        choice.gain,
        choice.action.label()
    );

    // 教过之后读得准，盲区归零，于是它歇着
    let mut taught = Cycle::new(4).expect("new");
    taught.teach(Affect::new(P, P, N), HAPPY).expect("teach A");
    taught.teach(Affect::new(N, N, P), GRIM).expect("teach B");
    for _ in 0..4 {
        taught.step_reading(HAPPY, 0).expect("step_reading");
    }
    let (step, _) = taught.step_reading(HAPPY, 0).expect("step_reading");
    taught.commit(&step.correction).expect("commit");
    let choice = taught.choose();
    println!(
        "  教过了：盲区 {} 位，收益 {:+.2}，它选「{}」",
        taught.view().blind,
        choice.gain,
        choice.action.label()
    );

    // 可复跑断言
    let mut fresh = Cycle::new(4).expect("new");
    let (_, nothing) = fresh.step_reading(HAPPY, 0).expect("step_reading");
    assert!(!nothing.known);
    assert_eq!(nothing.uncertainty(), 3);

    assert_eq!(reading.affect, Affect::new(P, P, N));
    assert_eq!(reading.margin, 4, "两种样子每位都不同");
    assert!(reading.is_confident());
    assert_eq!(reading.uncertainty(), 0);

    assert_eq!(mixed.margin, 0, "各差两位，分不开");
    assert_eq!(mixed.uncertainty(), 3);

    assert_eq!(blind.view().blind, 3, "读不准留下三位盲区");
    assert_eq!(blind.choose().action, Action::Observe, "于是它想再看一眼");
    assert_eq!(taught.view().blind, 0, "读得准就没有盲区");
    assert_eq!(taught.choose().action, Action::Reflect, "于是它歇着");
    println!("\n→ 九条断言成立");
}
