//! 真实 STS 任务上的外部提议读数。
//!
//! 数据：`sts-pairs-200.json`（200 对真实 STS Benchmark 句向量，384 维，含 label）。
//! 任务：把 `a - b` 三值化后作为输入，输出「相似 = Pos / 不相似 = Neg」。
//! 提议：`learned::gradient_scores`（STE 反向传播，外部启发式）。
//! 裁判：`repair`（穷举/束搜索）。
//!
//! 与 `propose_score_real` 的区别：这里的输入与标签是**真实 STS 语义任务**，
//! 不是随机三值激励；分两组规模跑，用来观察「任务越难，单点编辑越修不到全对」。

use std::env;

use serde_json::Value;
use trit_wspace::Net;
use trit_wspace::edit::Patch;
use trit_wspace::learned;
use trit_wspace::net::Layer;
use trit_wspace::oracle::Oracle;
use trit_wspace::repair::{RepairOptions, repair};
use trit_wspace::safetensors::Weights;
use trit_wspace::trit::Trit;

const DEFAULT_PAIRS: &str = "C:/Users/lbx13/AppData/Local/Temp/sts-pairs-200.json";
const LIMIT: usize = 16;

fn main() {
    let path = env::args()
        .nth(1)
        .unwrap_or_else(|| DEFAULT_PAIRS.to_string());
    let payload: Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("读 pairs")).expect("json");
    let items = payload["pairs"].as_array().expect("pairs 数组");
    println!("数据 = {path}（{} 对）", items.len());

    for limit in [items.len(), 32] {
        run(&items[..limit], limit);
    }
}

fn run(items: &[Value], label: usize) {
    let mut inputs = Vec::with_capacity(items.len());
    let mut outputs = Vec::with_capacity(items.len());
    for item in items {
        let a = floats(item, "a");
        let b = floats(item, "b");
        let diff: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x - y).collect();
        inputs.push(trit_row(&diff));
        let positive = item["label"].as_str() == Some("positive");
        outputs.push(vec![if positive { Trit::Pos } else { Trit::Neg }]);
    }
    let oracle = Oracle::new(inputs.clone(), outputs.clone()).expect("oracle");
    let dim = inputs[0].len();

    // 初始头：对全部样本做一步海布式累加（不是梯度训练，故意留错分）
    let mut sums = vec![0i32; dim];
    for (input, output) in inputs.iter().zip(&outputs) {
        let target = i32::from(output[0].to_i8());
        for (sum, x) in sums.iter_mut().zip(input) {
            *sum += target * i32::from(x.to_i8());
        }
    }
    let trits: Vec<i8> = sums.iter().map(|&sum| sum.signum() as i8).collect();
    let net = Net::new(vec![Layer::new(1, dim, &trits, &[0]).expect("layer")]).expect("net");
    let before_loss = oracle.loss(&net).expect("loss");

    let scored = learned::gradient_scores(&net, &oracle).expect("梯度提议");
    let best = repair(&net, &oracle, &RepairOptions::default()).expect("repair");
    let best_patch = best.as_ref().map(|found| found.patch.clone());

    println!("\n--- {label} 对 / {dim} 维 ---");
    println!("初始头 before_loss = {before_loss}");
    println!(
        "repair 裁判 = {}",
        match &best {
            Some(found) => format!(
                "找到补丁（{} 条编辑，after_loss={}）",
                found.patch.len(),
                found.after_loss
            ),
            None => "预算内未找到零失配补丁".to_string(),
        }
    );

    let mut accepted = 0usize;
    let mut improved = 0usize;
    let mut agreed = 0usize;
    let shown = scored.iter().take(LIMIT).count();
    for item in scored.iter().take(LIMIT) {
        let patch = Patch::new(vec![item.edit.clone()]);
        let mut trial = net.clone();
        let loss = match patch.apply(&mut trial) {
            Ok(_) => oracle.loss(&trial).expect("loss"),
            Err(_) => before_loss,
        };
        if loss == 0 {
            accepted += 1;
        }
        if loss < before_loss {
            improved += 1;
        }
        if best_patch
            .as_ref()
            .is_some_and(|found| found.edits() == patch.edits())
        {
            agreed += 1;
        }
    }
    let total = shown.max(1);
    println!(
        "梯度提议 {}/{}：归零 {accepted}、下降 {improved}、与 repair 逐字一致 {agreed}",
        scored.len(),
        total
    );
}

fn floats(item: &Value, key: &str) -> Vec<f32> {
    item[key]
        .as_array()
        .expect("向量数组")
        .iter()
        .map(|value| value.as_f64().expect("f64") as f32)
        .collect()
}

/// 与 `editset_sts_repair` 一致的三值化：走 `Weights::to_layer` 的死区规则。
fn trit_row(values: &[f32]) -> Vec<Trit> {
    let weights = Weights {
        rows: 1,
        cols: values.len(),
        values: values.to_vec(),
    };
    let layer = weights.to_layer().expect("ternarize row");
    (0..values.len())
        .map(|col| layer.trit(0, col).expect("trit"))
        .collect()
}
