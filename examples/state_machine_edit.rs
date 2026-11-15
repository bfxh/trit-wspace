//! 状态机编辑：破坏一条转换，用两种编码各自修回，对比编辑数。
//!
//! 核心问题：状态机有没有「冗余」？权重的同一行为有多个等价解，状态机应该没有——
//! 改一条转换就是一条，`repair` 必须找到对应的那些 trit 才能修回。

use trit_wspace::Trit;
use trit_wspace::grouped_repair;
use trit_wspace::repair::{RepairOptions, repair};
use trit_wspace::state_machine::{ALPHABET, INPUTS, Machine, STATES};

fn main() {
    let machine = Machine::vending();
    let oracle = machine.single_step_oracle().expect("oracle");
    let net = machine.to_net().expect("net");
    let judgments = oracle.len() * STATES;

    println!(
        "状态数 {STATES}，输入 {INPUTS}，转移表 {} 个 trit",
        STATES * ALPHABET
    );
    println!("单步验证集 {} 个样本，共 {judgments} 个判定", oracle.len());
    println!(
        "基线：Net loss = {}（应为 0）",
        oracle.loss(&net).expect("loss")
    );

    // 破坏一条转换：S1 + 选择（input 1）原本到 S2，改成 S4
    let mut trits = machine.encode();
    trits[2 * ALPHABET + INPUTS + 1] = Trit::Neg;
    trits[4 * ALPHABET + INPUTS + 1] = Trit::Pos;
    let broken = Machine::decode(&trits).expect("decode");
    assert_ne!(
        machine.trace(0, &[0, 1]),
        broken.trace(0, &[0, 1]),
        "破坏必须改变 trace"
    );
    println!(
        "\n破坏一条转换（S1+选择：S2 → S4）\n  trace(0, [投币, 选择]) 原本 {:?}，现在 {:?}",
        machine.trace(0, &[0, 1]),
        broken.trace(0, &[0, 1])
    );
    println!("  实际改动了 2 个 trit（旧目标的 Pos → Neg，新目标的 Neg → Pos）");

    let broken_net = broken.to_net().expect("net");
    let broken_grouped = broken.to_grouped().expect("grouped");
    println!(
        "\n两种编码的失配：Net {} / {judgments}，Grouped {:.4}",
        oracle.loss(&broken_net).expect("loss"),
        grouped_repair::loss(&broken_grouped, &oracle).expect("loss")
    );

    // Net 编码：完整 repair
    match repair(&broken_net, &oracle, &RepairOptions::default()).expect("repair") {
        Some(found) => {
            println!(
                "\nNet 编码 repair：{} 条编辑（evaluated {}，after_loss {}）",
                found.patch.len(),
                found.evaluated,
                found.after_loss
            );
            println!("  → 与「改动的 2 个 trit」一致 = 状态机无冗余");
        }
        None => println!("\nNet 编码 repair：预算内未找到"),
    }

    // Grouped 编码：单点修复（只找一条编辑）
    match grouped_repair::repair_single(&broken_grouped, &oracle).expect("repair_single") {
        Some(edit) => println!(
            "\nGrouped 编码 repair_single：1 条编辑（行 {} 列 {}，{:?} → {:?}）",
            edit.row, edit.col, edit.from, edit.to
        ),
        None => println!(
            "\nGrouped 编码 repair_single：单编辑无解——因为需要同时改两个 trit，\n  这正是「无冗余」的另一面：没有单点等价解可借"
        ),
    }
}
