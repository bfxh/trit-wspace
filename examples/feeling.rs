//! 它怎么说出自己的感受——以及什么时候选择不说。
//!
//! 感受层只做一件事：把四路读数（感受、混合、说错几位、报警）压成一份
//! [`trit_wspace::feeling::Feeling`]，回答「现在算什么、要不要开口」。
//! **想和说是两件事**：同一份感受，可以沉默，也可以说，还可以说的时候留余地。
//!
//! 说出来的那几句是「内在草稿」——语法是模板给的，还不好听。
//! 让它说得像人，是语言层的事（见 `docs/LLM-BRIDGE.md`）；这里只保证
//! **它说的每一句都对应一个真实读数**，不编。

use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::blend::Blend;
use trit_wspace::cycle::Cycle;
use trit_wspace::feeling::{Facts, Feeling};

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;
const Z: Trit = Trit::Zero;

fn happy() -> Affect {
    Affect::new(P, Z, Z)
}

fn sad() -> Affect {
    Affect::new(N, Z, Z)
}

fn show(feeling: &Feeling) {
    println!(
        "    显著度 {:.2}｜确信 {:.2}｜矛盾 {:.2}｜来源 {}",
        feeling.salience,
        feeling.confidence,
        feeling.ambivalence,
        if feeling.why.is_empty() {
            "无".to_owned()
        } else {
            feeling
                .why
                .iter()
                .map(|why| why.label())
                .collect::<Vec<_>>()
                .join(" / ")
        }
    );
    match feeling.say() {
        Some(said) => println!("    它说：{said}"),
        None => println!("    它说：—（{}）", feeling.expression().label()),
    }
}

fn main() {
    println!("=== 一、连着走四拍，看它怎么读自己 ===");

    let mut cycle = Cycle::new(4).expect("cycle");
    let observation = [P, N, Z, P];
    let beats: [(&str, Affect, Blend); 4] = [
        ("平平常常的一拍", Affect::neutral(), Blend::new()),
        ("只有一点点不痛快", Affect::new(N, Z, Z), Blend::new()),
        (
            "高兴、提得起劲，可有点不由自己",
            Affect::new(P, P, N),
            Blend::new(),
        ),
        (
            "苦乐参半",
            Affect::neutral(),
            Blend::new().with(happy(), 2).with(sad(), 2),
        ),
    ];

    for (index, (note, affect, blend)) in beats.iter().enumerate() {
        cycle.feel(*blend);
        let step = cycle.step(*affect, &observation, index).expect("step");
        println!("\n  第 {} 拍｜{note}", step.tick);
        show(&cycle.feeling());
    }

    println!("\n=== 二、同一份感受，三种说法 ===");
    println!("  感受相同（愉悦、提得起劲、有点不由自己），差别只在「我有多确定」。\n");

    let cases: [(&str, Facts); 3] = [
        (
            "什么都没验证过",
            Facts {
                affect: Affect::new(P, P, N),
                blend: Blend::new(),
                mismatch: 0,
                coverage: 0.0,
                assertions: 6,
                alarms: 0,
            },
        ),
        (
            "验证过一多半",
            Facts {
                affect: Affect::new(P, P, N),
                blend: Blend::new(),
                mismatch: 0,
                coverage: 0.7,
                assertions: 6,
                alarms: 0,
            },
        ),
        (
            "全验证过、也没说错",
            Facts {
                affect: Affect::new(P, P, N),
                blend: Blend::new(),
                mismatch: 0,
                coverage: 1.0,
                assertions: 6,
                alarms: 0,
            },
        ),
    ];

    for (note, facts) in cases {
        println!("  {note}：");
        show(&Feeling::read(&facts));
        println!();
    }

    println!("=== 三、它也可以不说 ===");
    println!("  一维的弱感受、没有矛盾、没有报警——有感受，但不必开口。");
    let faint = Feeling::read(&Facts::of(Affect::new(N, Z, Z)));
    println!("    感受本身：{:.0}% 显著", faint.salience * 100.0);
    show(&faint);

    // 可复跑断言
    assert!(
        !Feeling::read(&Facts::of(Affect::neutral()))
            .expression()
            .speaks()
    );
    assert!(
        Feeling::read(&Facts::of(Affect::new(P, P, N)))
            .expression()
            .speaks()
    );
    assert!(!faint.expression().speaks(), "弱感受默认不开口");
    println!("\n→ 三条断言成立：沉默是选择，不是一个 bug");
}
