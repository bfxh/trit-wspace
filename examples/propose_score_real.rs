//! 真实工件上的外部提议读数：MiniLM 三值张量 + STE 梯度提议 + `repair` 裁判。
//!
//! 用法：`propose_score_real [工件.wsp]`
//!
//! 与 `propose_score_demo`（合成 AND 网络）的区别：
//! - 网络来自**真实的 MiniLM 三值工件**（`_scratch/minilm-wsp-20261112`）；
//! - 输入是确定性的三值激励，输出取工件自身的前向行为；
//! - 提议来自 `learned::gradient_scores`（STE 反向传播），是**外部启发式**，
//!   不是穷举 `repair` 本身——这才叫「外部提议 → 库验证」。

use std::env;

use trit_wspace::Net;
use trit_wspace::codec::from_wsp;
use trit_wspace::edit::{Edit, Patch};
use trit_wspace::learned;
use trit_wspace::oracle::Oracle;
use trit_wspace::repair::{RepairOptions, repair};
use trit_wspace::trit::Trit;

const DEFAULT_ARTIFACT: &str =
    "D:/KF/_scratch/minilm-wsp-20261112/model/0000-embeddings.LayerNorm.bias.wsp";
const SAMPLES: usize = 8;
const LIMIT: usize = 16;
const SEED: u64 = 7;

fn main() {
    let path = env::args()
        .nth(1)
        .unwrap_or_else(|| DEFAULT_ARTIFACT.to_string());
    let text = std::fs::read_to_string(&path).expect("读工件（走 WSP1 文本）");
    let net = from_wsp(&text).expect("解析 WSP1");
    println!("工件  = {path}");
    println!("arch  = {:?}，trit 数 = {}", net.arch(), net.trit_count());

    let oracle = behavior_oracle(&net, SAMPLES, SEED);
    println!("验证集 = {} 个样本（确定性三值激励）", oracle.len());

    // 模拟一次写入漂移：翻转第一个权重
    let mut broken = net.clone();
    let first = broken.layers()[0].trit(0, 0).expect("权重存在");
    let to = if first == Trit::Pos {
        Trit::Neg
    } else {
        Trit::Pos
    };
    Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 0,
        to,
    }])
    .apply(&mut broken)
    .expect("注入漂移");
    let before_loss = oracle.loss(&broken).expect("loss");
    println!("注入一处翻转后 before_loss = {before_loss}");

    let scored = learned::gradient_scores(&broken, &oracle).expect("梯度提议");
    let evaluated = scored.len();
    let best = repair(&broken, &oracle, &RepairOptions::default()).expect("repair");
    let best_patch = best.as_ref().map(|found| found.patch.clone());
    println!(
        "梯度提议候选 = {evaluated} 条（取前 {LIMIT}）；repair 裁判 = {}",
        match &best {
            Some(found) => format!(
                "找到补丁（{} 条编辑，after_loss={}）",
                found.patch.len(),
                found.after_loss
            ),
            None => "预算内未找到".to_string(),
        }
    );

    let mut accepted = 0usize;
    let mut agreed = 0usize;
    let mut accepted_cells = std::collections::BTreeSet::new();
    let shown = scored.iter().take(LIMIT).count();
    for (i, item) in scored.iter().take(LIMIT).enumerate() {
        let patch = Patch::new(vec![item.edit.clone()]);
        let mut trial = broken.clone();
        let ok = match patch.apply(&mut trial) {
            Ok(_) => oracle.loss(&trial).expect("loss") == 0,
            Err(_) => false,
        };
        let agree = best_patch
            .as_ref()
            .is_some_and(|best| best.edits() == patch.edits());
        if ok {
            accepted += 1;
            if let Edit::SetTrit { row, col, .. } = &item.edit {
                accepted_cells.insert((*row, *col));
            }
        }
        if agree {
            agreed += 1;
        }
        println!(
            "  提议 {i:>2}: score={:+.5} accepted={ok} agreed={agree}",
            item.score
        );
    }
    let total = shown.max(1);
    println!(
        "\n接受 {accepted}/{total}，其中不同坐标 {} 个；与 repair 逐字一致 {agreed}/{total}",
        accepted_cells.len()
    );
    if accepted > 0 && agreed == 0 {
        println!(
            "结论：梯度 top-{total} 给出了 {accepted} 条有效解，但没有一条与穷举最优补丁逐字相同\n\
             ——一致率必须按「是否等价」读，不能按逐字相同读。"
        );
    }
}

/// 真实工件的确定性验证集：三值激励 + 工件自身前向行为。
fn behavior_oracle(net: &Net, samples: usize, seed: u64) -> Oracle {
    let vars = net.input_dim();
    let mut seed = seed;
    let mut inputs = Vec::with_capacity(samples);
    let mut outputs = Vec::with_capacity(samples);
    for _ in 0..samples {
        let row: Vec<Trit> = (0..vars)
            .map(|_| match next(&mut seed) {
                0 => Trit::Neg,
                1 => Trit::Zero,
                _ => Trit::Pos,
            })
            .collect();
        outputs.push(net.forward(&row).expect("forward"));
        inputs.push(row);
    }
    Oracle::new(inputs, outputs).expect("oracle")
}

/// 确定性三值序列（LCG），与 `optical::noise` 同族。
fn next(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*seed >> 33) % 3
}
