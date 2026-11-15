//! 自我模型的演示：它对自己的描述从「什么都不知道」开始，可以被实测驳回，
//! 也可以在被改正之后反悔。
//!
//! 断言表四条：
//! 0. 我感到愉悦　　　（来自 `Affect::pleasure`）
//! 1. 我处于唤醒　　　（来自 `Affect::arousal`）
//! 2. 我掌控局面　　　（来自 `Affect::dominance`）
//! 3. 我记得住东西　　（来自 `Memory::stored()`）

use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::memory::Memory;
use trit_wspace::self_model::SelfModel;

fn show(model: &SelfModel, truth: &[Trit]) {
    println!(
        "  断言 {:?}，说错 {}，覆盖 {:.0}%",
        model.bits(),
        model.mismatch(truth).expect("mismatch"),
        model.coverage() * 100.0
    );
}

fn main() {
    // 真实状态：感受 + 记忆。这是「实测」，不是它自己的说法。
    let affect = Affect::new(Trit::Neg, Trit::Pos, Trit::Pos);
    let memory = Memory::new(4); // 空记忆：还什么都没记住

    let remember = if memory.stored() > 0 {
        Trit::Pos
    } else {
        Trit::Neg
    };
    let truth: [Trit; 4] = [affect.pleasure, affect.arousal, affect.dominance, remember];

    println!("=== 1. 实测状态 ===");
    println!(
        "  感受：愉悦={:?} 唤醒={:?} 支配={:?}；记忆：{} 个模式",
        affect.pleasure,
        affect.arousal,
        affect.dominance,
        memory.stored()
    );
    println!("  实测断言：{truth:?}");

    println!("\n=== 2. 一开始它什么都不知道 ===");
    let mut model = SelfModel::new(4).expect("new");
    show(&model, &truth);
    println!("  （说错 0 只是「沉默」——它什么都没说，见覆盖率）");

    println!("\n=== 3. 它开始声称，其中一条是错的 ===");
    let journals = vec![
        model.claim(0, Trit::Pos).expect("claim 0"), // 实测 Neg：说错
        model.claim(1, Trit::Pos).expect("claim 1"), // 实测 Pos：说对
        model.claim(2, Trit::Pos).expect("claim 2"), // 实测 Pos：说对
    ];
    show(&model, &truth);
    println!("  （位 3 仍是「不知道」，所以覆盖 75% 而不是 100%）");

    println!("\n=== 4. 被实测驳回，然后照实测改正 ===");
    let patch = model.correct(&truth).expect("correct");
    println!("  修正补丁 {} 条编辑", patch.len());
    let correction = model.apply(&patch).expect("apply");
    show(&model, &truth);
    let again = model.correct(&truth).expect("correct");
    println!("  再修正一次得到 {} 条编辑（幂等）", again.len());

    println!("\n=== 5. 反悔：撤销这次修正 ===");
    model.undo(correction);
    show(&model, &truth);
    println!("  修正被撤销，回到「说错 1、覆盖 75%」——知错本身也可以反悔");

    println!("\n=== 6. 撤销全部自我声称 ===");
    for journal in journals.into_iter().rev() {
        model.undo(journal);
    }
    show(&model, &truth);
    println!("  逐位还原到最初的无知状态");

    // 可复跑断言
    let fresh = SelfModel::new(4).expect("new");
    assert_eq!(fresh.mismatch(&truth).expect("mismatch"), 0);
    assert_eq!(fresh.coverage(), 0.0, "沉默不是自知");

    let mut claimed = SelfModel::new(4).expect("new");
    claimed.claim(0, Trit::Pos).expect("claim");
    assert_eq!(claimed.mismatch(&truth).expect("mismatch"), 1, "位 0 说错");

    let correction = claimed
        .apply(&claimed.correct(&truth).expect("correct"))
        .expect("apply");
    assert_eq!(claimed.mismatch(&truth).expect("mismatch"), 0);
    assert_eq!(claimed.coverage(), 1.0, "改正后覆盖率拉满");

    claimed.undo(correction);
    assert_eq!(
        claimed.mismatch(&truth).expect("mismatch"),
        1,
        "撤销修正应回到原状"
    );

    assert_eq!(model.bits(), vec![Trit::Zero; 4]);
    println!("\n→ 五条断言成立");
}
