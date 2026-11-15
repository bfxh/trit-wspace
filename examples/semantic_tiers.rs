//! 三档语义编辑的**表示对照**：3 行 one-hot vs 2 行二进制编码。
//!
//! 同一份数据（`sts-bench-pairs.json`，400 对 STS-B 句向量，384 维，score 0..5）、
//! 同一套输入（`a - b` 三值化）、同一个逐点贪心器，只换输出编码：
//!
//! - **one-hot**：3 行，目标档 = `Pos`，其余 = `Neg`；候选 3×384×2 = 2304/步。
//! - **binary**：2 行，`低=(-,-)`、`中=(-,+)`、`高=(+,+)`；候选 2×384×2 = 1536/步。
//!
//! 要回答的问题：把三档压成两个 bit，能不能在**更少的候选**下拿到**更大的下降**？
//! 顺带验证：二进制表示下「行级清零」是否终于有语义（去掉一个 bit）。

use std::env;

use serde_json::Value;
use trit_wspace::grouped::GroupedLayer;
use trit_wspace::oracle::Oracle;
use trit_wspace::safetensors::Weights;
use trit_wspace::trit::Trit;

const DEFAULT_PAIRS: &str = "C:/Users/lbx13/AppData/Local/Temp/sts-bench-pairs.json";
const PER_TIER: usize = 40;
const MAX_EDITS: usize = 5;
const TIERS: usize = 3;

fn main() {
    let path = env::args()
        .nth(1)
        .unwrap_or_else(|| DEFAULT_PAIRS.to_string());
    let payload: Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("读 pairs")).expect("json");
    let items = payload["pairs"].as_array().expect("pairs 数组");

    let mut tiers: [Vec<&Value>; TIERS] = [Vec::new(), Vec::new(), Vec::new()];
    for item in items {
        let score = item["score"].as_f64().expect("score");
        let tier = if score < 1.5 {
            0
        } else if score <= 3.5 {
            1
        } else {
            2
        };
        tiers[tier].push(item);
    }
    let selected: Vec<(usize, &Value)> = tiers
        .iter()
        .enumerate()
        .flat_map(|(tier, list)| list.iter().take(PER_TIER).map(move |item| (tier, *item)))
        .collect();
    let cols = floats(selected[0].1, "a").len();
    println!("数据 = {path}（{} 对）", items.len());
    println!(
        "三档：低 {} / 中 {} / 高 {}；取每档 {PER_TIER} 对共 {} 对，维度 {cols}",
        tiers[0].len(),
        tiers[1].len(),
        tiers[2].len(),
        selected.len()
    );

    let features: Vec<Vec<f32>> = selected
        .iter()
        .map(|(_, item)| {
            let a = floats(item, "a");
            let b = floats(item, "b");
            trit_row(&a.iter().zip(&b).map(|(x, y)| x - y).collect::<Vec<f32>>())
                .iter()
                .map(|trit| f32::from(trit.to_i8()))
                .collect()
        })
        .collect();
    let centroids = centroids(&selected, cols);

    let one_hot = run_one_hot(&features, &selected, &centroids, cols);
    let binary = run_binary(&features, &selected, &centroids, cols);

    println!("\n=== 表示对照（同一数据、同一贪心器、{MAX_EDITS} 步封顶）===");
    println!(
        "{:<10} {:>4} {:>8} {:>8} {:>8} {:>8} {:>7}",
        "表示", "行数", "候选/步", "初始失配", "编辑后", "下降", "库 loss"
    );
    for run in [&one_hot, &binary] {
        println!(
            "{:<10} {:>4} {:>8} {:>8} {:>8} {:>8} {:>7.4}",
            run.name,
            run.rows,
            run.candidates,
            run.initial,
            run.final_,
            run.initial - run.final_,
            run.library_loss
        );
    }
    println!(
        "\n判定总数：one-hot {}、binary {}",
        features.len() * one_hot.rows,
        features.len() * binary.rows
    );
}

struct Run {
    name: &'static str,
    rows: usize,
    candidates: usize,
    initial: usize,
    final_: usize,
    library_loss: f32,
}

/// 3 行 one-hot：每行是一个档位的类质心。
fn run_one_hot(
    features: &[Vec<f32>],
    selected: &[(usize, &Value)],
    centroids: &[Vec<f64>],
    cols: usize,
) -> Run {
    let rows = TIERS;
    let mut weights = vec![0.0f32; rows * cols];
    for tier in 0..TIERS {
        for col in 0..cols {
            weights[tier * cols + col] = f32::from(sign(centroids[tier][col]).to_i8());
        }
    }
    let expected: Vec<Vec<Trit>> = selected
        .iter()
        .map(|(tier, _)| {
            let mut one_hot = vec![Trit::Neg; TIERS];
            one_hot[*tier] = Trit::Pos;
            one_hot
        })
        .collect();
    let bias = vec![0.0f32; rows];
    let (initial, final_) = greedy(&mut weights, &bias, rows, cols, features, &expected);
    let trits: Vec<i8> = weights.iter().map(|&value| value as i8).collect();
    let library = library_loss(&trits, &bias, rows, cols, features, &expected);
    Run {
        name: "one-hot",
        rows,
        candidates: rows * cols * 2,
        initial,
        final_,
        library_loss: library,
    }
}

/// 2 行二进制：`低=(-,-)`、`中=(-,+)`、`高=(+,+)`。
fn run_binary(
    features: &[Vec<f32>],
    selected: &[(usize, &Value)],
    centroids: &[Vec<f64>],
    cols: usize,
) -> Run {
    let rows = 2;
    let mut weights = vec![0.0f32; rows * cols];
    for col in 0..cols {
        // bit1：高 vs 低+中；bit0：中+高 vs 低
        let bit1 = centroids[2][col] - (centroids[0][col] + centroids[1][col]) / 2.0;
        let bit0 = (centroids[1][col] + centroids[2][col]) / 2.0 - centroids[0][col];
        weights[col] = f32::from(sign(bit1).to_i8());
        weights[cols + col] = f32::from(sign(bit0).to_i8());
    }
    let expected: Vec<Vec<Trit>> = selected
        .iter()
        .map(|(tier, _)| binary_expect(*tier))
        .collect();
    let bias = vec![0.0f32; rows];
    let (initial, final_) = greedy(&mut weights, &bias, rows, cols, features, &expected);
    let trits: Vec<i8> = weights.iter().map(|&value| value as i8).collect();
    let library = library_loss(&trits, &bias, rows, cols, features, &expected);
    Run {
        name: "binary",
        rows,
        candidates: rows * cols * 2,
        initial,
        final_,
        library_loss: library,
    }
}

fn binary_expect(tier: usize) -> Vec<Trit> {
    match tier {
        0 => vec![Trit::Neg, Trit::Neg],
        1 => vec![Trit::Neg, Trit::Pos],
        _ => vec![Trit::Pos, Trit::Pos],
    }
}

/// 逐点贪心：每步选让失配下降最多的单格，直到不下降或步数用尽。
fn greedy(
    weights: &mut [f32],
    bias: &[f32],
    rows: usize,
    cols: usize,
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
) -> (usize, usize) {
    let initial = total_wrong(weights, bias, rows, cols, features, expected);
    let mut current = initial;
    for _ in 0..MAX_EDITS {
        let mut best: Option<(usize, usize, f32, usize)> = None;
        for row in 0..rows {
            for col in 0..cols {
                let original = weights[row * cols + col];
                for to in [-1.0f32, 0.0, 1.0] {
                    if to == original {
                        continue;
                    }
                    weights[row * cols + col] = to;
                    let wrong = total_wrong(weights, bias, rows, cols, features, expected);
                    weights[row * cols + col] = original;
                    if wrong < best.map_or(current, |entry| entry.3) {
                        best = Some((row, col, to, wrong));
                    }
                }
            }
        }
        let Some((row, col, to, wrong)) = best else {
            break;
        };
        if wrong >= current {
            break;
        }
        weights[row * cols + col] = to;
        current = wrong;
    }
    (initial, current)
}

fn total_wrong(
    weights: &[f32],
    bias: &[f32],
    rows: usize,
    cols: usize,
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
) -> usize {
    let mut wrong = 0usize;
    for (input, want) in features.iter().zip(expected) {
        for row in 0..rows {
            let mut sum = bias[row];
            let base = row * cols;
            for col in 0..cols {
                sum += weights[base + col] * input[col];
            }
            if sign_of(sum) != want[row] {
                wrong += 1;
            }
        }
    }
    wrong
}

/// 用库入口（`grouped_repair::loss`）复核，确保手算不是自说自话。
fn library_loss(
    trits: &[i8],
    bias: &[f32],
    rows: usize,
    cols: usize,
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
) -> f32 {
    let groups = vec![0u32; rows * cols];
    let scales = vec![1.0f32];
    let layer =
        GroupedLayer::from_trits(rows, cols, trits, &groups, &scales, bias).expect("grouped");
    let oracle = Oracle::new(
        features
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&value| match value as i8 {
                        -1 => Trit::Neg,
                        1 => Trit::Pos,
                        _ => Trit::Zero,
                    })
                    .collect()
            })
            .collect(),
        expected.to_vec(),
    )
    .expect("oracle");
    trit_wspace::grouped_repair::loss(&layer, &oracle).expect("loss")
}

/// 每档的差分向量均值（384 维）。
fn centroids(selected: &[(usize, &Value)], cols: usize) -> Vec<Vec<f64>> {
    let mut sums = vec![vec![0.0f64; cols]; TIERS];
    let mut counts = [0usize; TIERS];
    for (tier, item) in selected {
        let a = floats(item, "a");
        let b = floats(item, "b");
        for col in 0..cols {
            sums[*tier][col] += f64::from(a[col] - b[col]);
        }
        counts[*tier] += 1;
    }
    for tier in 0..TIERS {
        let count = counts[tier].max(1) as f64;
        for value in &mut sums[tier] {
            *value /= count;
        }
    }
    sums
}

fn floats(item: &Value, key: &str) -> Vec<f32> {
    item[key]
        .as_array()
        .expect("向量数组")
        .iter()
        .map(|value| value.as_f64().expect("f64") as f32)
        .collect()
}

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

fn sign(value: f64) -> Trit {
    if value > 0.0 {
        Trit::Pos
    } else if value < 0.0 {
        Trit::Neg
    } else {
        Trit::Zero
    }
}

fn sign_of(value: f32) -> Trit {
    if value > 1e-9 {
        Trit::Pos
    } else if value < -1e-9 {
        Trit::Neg
    } else {
        Trit::Zero
    }
}
