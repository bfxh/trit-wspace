//! 自主运行的演示：外面不再喂 `(sense, observation, label)`，它自己决定下一步。
//!
//! 两段对照：世界稳定时它会「看两拍、补完自己、然后歇着」；世界在它还看着的时候
//! 变脸，它会惊讶。第二段末尾也说清这套东西的一个真实局限——好奇会饱和。

use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::cycle::Cycle;
use trit_wspace::motive::{Action, World};

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;
const Z: Trit = Trit::Zero;

/// 一个始终重复同一幕的世界。
#[derive(Default)]
struct RepeatingWorld {
    asked: usize,
}

impl World for RepeatingWorld {
    fn observe(&mut self) -> (Affect, Vec<Trit>, usize) {
        self.asked += 1;
        (Affect::new(P, P, N), vec![P, P, P, P], 0)
    }
}

fn action_text(action: Action) -> String {
    match action {
        Action::Observe => "看一眼世界".to_string(),
        Action::Speak(index) => format!("补第 {index} 条自我描述"),
        Action::Explain => "给个解释".to_string(),
        Action::Resolve => "承认一边".to_string(),
        Action::Reflect => "什么都不做".to_string(),
    }
}

fn main() {
    println!("=== 1. 它自己决定下一步（世界始终是同一幕）===");
    let mut cycle = Cycle::new(4).expect("new");
    let mut world = RepeatingWorld::default();
    let mut actions = Vec::new();
    for turn in 1..=9 {
        let run = cycle.autonomous_step(&mut world).expect("step");
        actions.push(run.action);
        println!(
            "  {turn}｜选了「{}」｜预期收益 {:+.2}｜{}",
            action_text(run.action),
            run.expected_gain,
            run.rationale
        );
        if let Some(step) = &run.step {
            println!(
                "      实测 {:?}｜惊讶 error {} / 盲 {}｜它说 {:?}｜覆盖 {:.0}%",
                step.truth,
                step.surprise.error,
                step.surprise.blind,
                step.claims,
                step.coverage * 100.0
            );
        }
    }
    let first_asked = world.asked;
    let first_ignorance = cycle.self_model().ignorance();
    println!("  一共问过世界 {first_asked} 次；自我描述还剩 {first_ignorance} 条空白");

    println!("\n=== 2. 世界在它还在看的时候变脸 ===");
    /// 第一次给「愉悦」的一幕，之后一直给「不悦」。
    struct Shifted {
        asked: usize,
    }
    impl World for Shifted {
        fn observe(&mut self) -> (Affect, Vec<Trit>, usize) {
            self.asked += 1;
            match self.asked {
                1 => (Affect::new(P, P, N), vec![P, P, P, P], 0),
                2 => (Affect::new(N, N, P), vec![N, N, N, N], 1),
                3 => (Affect::new(P, P, N), vec![P, P, P, P], 0),
                _ => (Affect::new(N, N, N), vec![N, N, Z, N], 1),
            }
        }
    }

    let mut cycle = Cycle::new(4).expect("new");
    let mut world = Shifted { asked: 0 };
    let mut shifted = Vec::new();
    for turn in 1..=5 {
        let run = cycle.autonomous_step(&mut world).expect("step");
        let surprise = run
            .step
            .as_ref()
            .map(|step| (step.surprise.error, step.surprise.blind))
            .unwrap_or((0, 0));
        shifted.push(surprise);
        println!(
            "  {turn}｜选了「{}」｜惊讶 error {} / 盲 {}｜{}",
            action_text(run.action),
            surprise.0,
            surprise.1,
            run.rationale
        );
    }

    println!("\n=== 3. 一个必须说清的局限 ===");
    println!("  上面第二次跑完它已经进入「歇着」——盲区读数是 0，它没有理由怀疑世界。");
    println!("  所以世界若在它歇着之后再变脸，它不会主动发现：好奇会饱和。");
    println!("  要让它定期抽查，得另加一条「多久没看就该看一眼」的机制，那是人给的参数。");

    // 可复跑断言
    assert_eq!(actions[0], Action::Observe, "第一拍必看");
    assert_eq!(actions[1], Action::Observe, "对下一拍还全盲，再看");
    assert_eq!(
        actions[2],
        Action::Observe,
        "见过起点、但去向还没把握透，继续看"
    );
    for index in 0..5 {
        assert_eq!(actions[3 + index], Action::Speak(index), "逐条补自己");
    }
    assert_eq!(actions[8], Action::Reflect, "无事可做就歇着");
    assert_eq!(first_asked, 3, "稳定世界上只问三次");
    assert_eq!(first_ignorance, 0, "无知被自己补完");
    assert_eq!(
        shifted[3],
        (2, 0),
        "世界在它还看着的时候变脸：预判落空 2 位，这才是真的惊讶"
    );
    println!("\n→ 七条断言成立");
}
