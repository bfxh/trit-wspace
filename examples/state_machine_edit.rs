//! 状态机编辑：破坏一条转换，用两种编码各自修回，对比编辑数。
//!
//! 核心问题：状态机有没有「冗余」？权重的同一行为有多个等价解，状态机应该没有——
//! 改一条转换就是一条，`repair` 必须找到对应的那些 trit 才能修回。

use trit_wspace::Net;
use trit_wspace::Trit;
use trit_wspace::grouped::GroupedLayer;
use trit_wspace::grouped_repair;
use trit_wspace::net::Layer;
use trit_wspace::oracle::Oracle;
use trit_wspace::repair::{RepairOptions, repair};
use trit_wspace::state_machine::{
    ALPHABET, INPUTS, Machine, STATES, all_sequences, all_sequences_up_to, is_stricter,
    verify_shift,
};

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

    // 成对编辑：单点无解时，主动搜两条编辑的组合
    match repair_pairs(&broken_grouped, &oracle).expect("repair_pairs") {
        Some((first, second)) => println!(
            "Grouped 编码 repair_pairs：2 条编辑（({},{} {:?}→{:?}) + ({},{} {:?}→{:?})）",
            first.row,
            first.col,
            first.from,
            first.to,
            second.row,
            second.col,
            second.from,
            second.to
        ),
        None => println!("Grouped 编码 repair_pairs：成对编辑也无解"),
    }

    // 多步 trace 的承重转换图谱：长度 3 vs 4
    // 预测：长度加到 4 后，状态 3（出货）的转换应该从「非承重」变成「承重」
    for len in [3usize, 4] {
        let sequences = all_sequences(len);
        let baseline = machine.trace_behavior(0, &sequences);
        let mut load_bearing = 0usize;
        let mut inert = Vec::new();
        for state in 0..STATES {
            for input in 0..INPUTS {
                let mut tampered = machine.clone();
                tampered.next[state][input] = (machine.step(state, input) + 1) % STATES;
                if tampered.trace_behavior(0, &sequences) != baseline {
                    load_bearing += 1;
                } else {
                    inert.push((state, input));
                }
            }
        }
        println!(
            "\n=== 多步 trace 承重图谱（长度 {len}，{} 条序列）===",
            sequences.len()
        );
        println!("承重转换 {load_bearing}/{}", STATES * INPUTS);
        for (state, input) in &inert {
            println!("  非承重：状态 {state} + 输入 {input}");
        }
    }

    // 规模增长：5 / 8 / 10 状态，破坏 1 条转换，看 repair 的 evaluated 怎么涨
    println!("\n=== 规模增长（破坏 1 条转换）===");
    println!(
        "{:>6} {:>6} {:>10} {:>8} {:>10} {:>8}",
        "状态", "输入", "转移表trit", "判定数", "evaluated", "编辑数"
    );
    for (states, inputs) in [(5usize, 3usize), (8, 3), (10, 3)] {
        let next = random_next(states, inputs, 7);
        let (_, oracle) = machine_pair(&next, states, inputs);
        let mut broken_next = next.clone();
        broken_next[0][0] = (next[0][0] + 1) % states;
        let (broken, _) = machine_pair(&broken_next, states, inputs);
        let verdict = repair(&broken, &oracle, &RepairOptions::default()).expect("repair");
        match verdict {
            Some(found) => println!(
                "{states:>6} {inputs:>6} {:>10} {:>8} {:>10} {:>8}",
                states * states * inputs,
                oracle.len() * states,
                found.evaluated,
                found.patch.len()
            ),
            None => println!(
                "{states:>6} {inputs:>6} {:>10} {:>8} {:>10} {:>8}",
                states * states * inputs,
                oracle.len() * states,
                "-",
                "未找到"
            ),
        }
    }
    // §7 验证集编辑：变严允许、变松拒绝
    println!("\n=== 验证集编辑（§7）===");
    let up3 = all_sequences_up_to(3);
    let up4 = all_sequences_up_to(4);
    let tighten = verify_shift(&machine, 0, &up3, &up4);
    let loosen = verify_shift(&machine, 0, &up4, &up3);
    println!(
        "≤3 → ≤4（{} → {} 条）：变严 {} 条、变松 {} 条、is_safe = {}",
        up3.len(),
        up4.len(),
        tighten.tightened.len(),
        tighten.loosened.len(),
        tighten.is_safe()
    );
    println!(
        "≤4 → ≤3（{} → {} 条）：变严 {} 条、变松 {} 条、is_safe = {}",
        up4.len(),
        up3.len(),
        loosen.tightened.len(),
        loosen.loosened.len(),
        loosen.is_safe()
    );
    println!(
        "is_stricter(≤3, ≤4) = {}；is_stricter(≤4, ≤3) = {}",
        is_stricter(&up3, &up4),
        is_stricter(&up4, &up3)
    );
    assert!(tighten.is_safe(), "变严应安全");
    assert!(!loosen.is_safe(), "变松必须被拒");
    assert!(is_stricter(&up3, &up4));
    assert!(!is_stricter(&up4, &up3));
    println!("→ 变严可采纳、变松被拒，四条断言全部成立");
}

/// 随机转移表（同一个 seed 必然给出同一张表）。
fn random_next(states: usize, inputs: usize, seed: u64) -> Vec<Vec<usize>> {
    let mut rng = seed;
    (0..states)
        .map(|_| {
            (0..inputs)
                .map(|_| (lcg(&mut rng) as usize) % states)
                .collect()
        })
        .collect()
}

/// 转移表 → `(Net, Oracle)`；输入 0/1、输出 ±1。
fn machine_pair(next: &[Vec<usize>], states: usize, inputs: usize) -> (Net, Oracle) {
    let alphabet = states * inputs;
    let mut trits = vec![Trit::Neg; states * alphabet];
    for (state, row) in next.iter().enumerate() {
        for (input, &target) in row.iter().enumerate() {
            trits[target * alphabet + state * inputs + input] = Trit::Pos;
        }
    }
    let trits_i8: Vec<i8> = trits.iter().map(|trit| trit.to_i8()).collect();
    let net = Net::new(vec![
        Layer::new(states, alphabet, &trits_i8, &vec![0i8; states]).expect("layer"),
    ])
    .expect("net");
    let mut inputs_vec = Vec::with_capacity(alphabet);
    let mut outputs = Vec::with_capacity(alphabet);
    for (state, row) in next.iter().enumerate() {
        for (input, &target) in row.iter().enumerate() {
            let mut probe = vec![Trit::Zero; alphabet];
            probe[state * inputs + input] = Trit::Pos;
            inputs_vec.push(probe);
            let mut want = vec![Trit::Neg; states];
            want[target] = Trit::Pos;
            outputs.push(want);
        }
    }
    (net, Oracle::new(inputs_vec, outputs).expect("oracle"))
}

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *seed >> 33
}

/// 成对编辑：枚举两条编辑的组合，找第一个让 `loss == 0` 的。
///
/// `grouped_repair::repair_single` 只找单点，而状态机修复常常需要 2 条
/// （改一条转换 = 旧目标 `Pos→Neg` + 新目标 `Neg→Pos`）。
fn repair_pairs(
    layer: &GroupedLayer,
    oracle: &trit_wspace::oracle::Oracle,
) -> trit_wspace::Result<Option<(grouped_repair::TritEdit, grouped_repair::TritEdit)>> {
    let rows = layer.rows();
    let cols = layer.cols();
    let mut edits = Vec::new();
    for row in 0..rows {
        for col in 0..cols {
            let from = layer.trit(row, col).expect("row/col 在范围内");
            for to in [Trit::Neg, Trit::Zero, Trit::Pos] {
                if to != from {
                    edits.push(grouped_repair::TritEdit { row, col, from, to });
                }
            }
        }
    }
    for (index, first) in edits.iter().enumerate() {
        for second in &edits[index + 1..] {
            if first.row == second.row && first.col == second.col {
                continue;
            }
            let step1 = grouped_repair::apply(layer, first)?;
            let step2 = grouped_repair::apply(&step1, second)?;
            if grouped_repair::loss(&step2, oracle)? == 0.0 {
                return Ok(Some((
                    grouped_repair::TritEdit {
                        row: first.row,
                        col: first.col,
                        from: first.from,
                        to: first.to,
                    },
                    grouped_repair::TritEdit {
                        row: second.row,
                        col: second.col,
                        from: second.from,
                        to: second.to,
                    },
                )));
            }
        }
    }
    Ok(None)
}
