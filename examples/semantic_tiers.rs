//! 三档语义编辑：表示对照 + 降维对照。
//!
//! 同一份数据（`sts-bench-pairs.json`，400 对 STS-B 句向量，384 维，score 0..5），
//! 三档 = 低 `<1.5` / 中 `1.5..=3.5` / 高 `>3.5`。两组实验：
//!
//! 1. **表示**：3 行 one-hot vs 2 行二进制（`(-,-)`/`(-,+)`/`(+,+)`）；
//! 2. **降维**：全 384 列贪心 vs 只用「承重 top-k 列」贪心。
//!
//! 降维的收益**不在**「每步下降更多」——贪心本来每步就取全局最优，限制候选列只会
//! 不变或变差。收益在**同等评估预算能走更多步**。所以对照必须按相同评估数比较
//! 最终失配，而不是按相同步数。

use std::env;

use serde_json::Value;
use trit_wspace::grouped::GroupedLayer;
use trit_wspace::oracle::Oracle;
use trit_wspace::safetensors::Weights;
use trit_wspace::trit::Trit;

const DEFAULT_PAIRS: &str = "C:/Users/lbx13/AppData/Local/Temp/sts-bench-pairs.json";
const PER_TIER: usize = 40;
const TIERS: usize = 3;
/// 评估预算：等于 one-hot 全列 5 步的评估数（`5 × 3×384×2`）。
const BUDGET: usize = 5 * 3 * 384 * 2;
const TOP_K: [usize; 2] = [32, 64];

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
    println!("评估预算 = {BUDGET}（= one-hot 全列 5 步）");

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

    let mut runs = Vec::new();
    runs.push(run_one_hot(&features, &selected, &centroids, cols));

    // 二进制表示：全列 + 两个降维档
    let (mut binary_weights, binary_expected) = binary_init(&centroids, &selected, cols);
    let baseline = total_wrong(
        &binary_weights,
        &[0.0f32; 2],
        2,
        cols,
        &features,
        &binary_expected,
    );
    let gains = column_gains(
        &mut binary_weights,
        &[0.0f32; 2],
        2,
        cols,
        &features,
        &binary_expected,
        baseline,
    );
    let mut weights = binary_weights.clone();
    runs.push(run_binary(
        "binary",
        &mut weights,
        2,
        cols,
        &features,
        &binary_expected,
        &(0..cols).collect::<Vec<usize>>(),
    ));
    for k in TOP_K {
        let mut weights = binary_weights.clone();
        runs.push(run_binary(
            &format!("binary/top{k}"),
            &mut weights,
            2,
            cols,
            &features,
            &binary_expected,
            &gains[..k.min(gains.len())],
        ));
    }
    // 复合提议：同一行内**同时改两个 trit**（top-16 列两两组合）
    let mut weights = binary_weights.clone();
    runs.push(run_binary_pair(
        "binary/pair16",
        &mut weights,
        2,
        cols,
        &features,
        &binary_expected,
        &gains[..16.min(gains.len())],
    ));
    // 有序初始化：低–高主轴 + 中档阈值（不用类质心平铺）
    let (mut ordered_weights, ordered_bias, ordered_expected) =
        binary_init_ordered(&centroids, &features, &selected, cols);
    runs.push(run_ordered(
        "binary/ordered",
        &mut ordered_weights,
        &ordered_bias,
        2,
        cols,
        &features,
        &ordered_expected,
    ));
    // 退火/重启：局部最优后随机翻转若干 trit 再继续贪心
    let mut weights = binary_weights.clone();
    runs.push(run_anneal(
        "binary/anneal",
        &mut weights,
        2,
        cols,
        &features,
        &binary_expected,
    ));
    // 整行重算：感知机训练（训练强度 + bias 对照）
    for (name, epochs, rounds) in [
        ("binary/trained20", 20usize, 1usize),
        ("binary/trained200", 200, 1),
        ("binary/trained20x5", 20, 5),
        ("binary/trained20x20", 20, 20),
    ] {
        runs.push(run_trained(
            name,
            &features,
            &binary_expected,
            2,
            cols,
            epochs,
            rounds,
        ));
    }
    // bias 也参与训练（迭代 5 轮）
    let (bias_weights, bias_values) =
        train_iterated_bias(&features, &binary_expected, 2, cols, 5, 20);
    runs.push(run_weights(
        "binary/trained20x5+bias",
        bias_weights,
        bias_values,
        2,
        cols,
        &features,
        &binary_expected,
    ));
    // 3 位编码（多数投票，零非法）：同一训练流程，对比 2 位
    let ternary_expected: Vec<Vec<Trit>> = selected
        .iter()
        .map(|(tier, _)| trit_wspace::semantic_tiers::encode3(*tier).to_vec())
        .collect();
    let mut ternary_weights = train_rows(&features, &ternary_expected, 3, cols, 20);
    for _ in 1..5 {
        ternary_weights =
            train_rows_from(&ternary_weights, &features, &ternary_expected, 3, cols, 20);
    }
    runs.push(run_weights(
        "ternary3/trained20x5",
        ternary_weights,
        vec![0.0f32; 3],
        3,
        cols,
        &features,
        &ternary_expected,
    ));
    // 间隔损失：hinge margin 训练，评估仍用严格符号匹配
    for margin in [1.0f64, 2.0] {
        let (margin_weights, margin_bias) =
            train_iterated_margin(&features, &binary_expected, 2, cols, 5, 20, margin);
        runs.push(run_weights(
            &format!("binary/margin{margin:.0}"),
            margin_weights,
            margin_bias,
            2,
            cols,
            &features,
            &binary_expected,
        ));
    }

    println!("\n=== 对照（评估预算统一为 {BUDGET}）===");
    println!(
        "{:<14} {:>4} {:>5} {:>8} {:>5} {:>8} {:>8} {:>8} {:>8}",
        "表示", "行数", "列数", "候选/步", "步数", "初始失配", "最终", "下降", "库 loss"
    );
    for run in &runs {
        println!(
            "{:<14} {:>4} {:>5} {:>8} {:>5} {:>8} {:>8} {:>8} {:>8.4}",
            run.name,
            run.rows,
            run.cols_used,
            run.candidates,
            run.steps,
            run.initial,
            run.final_,
            run.initial - run.final_,
            run.library_loss
        );
    }
    println!(
        "\n判定总数：one-hot {}、binary {}",
        features.len() * TIERS,
        features.len() * 2
    );
    // 失配构成分析：最优配置（5 轮迭代三值化）剩下的 11 个失配到底是什么
    let mut best_weights = train_rows(&features, &binary_expected, 2, cols, 20);
    for _ in 1..5 {
        best_weights = train_rows_from(&best_weights, &features, &binary_expected, 2, cols, 20);
    }
    let best_bias = vec![0.0f32; 2];
    let best_allowed: Vec<usize> = (0..cols).collect();
    let _ = greedy(
        &mut best_weights,
        &best_bias,
        2,
        cols,
        &features,
        &binary_expected,
        &best_allowed,
    );
    mismatch_report(
        &best_weights,
        &best_bias,
        cols,
        &features,
        &binary_expected,
        &selected,
    );
    split_robustness(items);
    binary_classification(items);
}

/// 二分类对照：把任务从三档换成二分类（用 `label` 字段），同一流程跑上界。
fn binary_classification(items: &[Value]) {
    let mut groups: [Vec<&Value>; 2] = [Vec::new(), Vec::new()];
    for item in items {
        let positive = item["label"].as_str() == Some("positive");
        groups[if positive { 1 } else { 0 }].push(item);
    }
    let take = groups[0].len().min(groups[1].len());
    let selected: Vec<(usize, &Value)> = groups
        .iter()
        .enumerate()
        .flat_map(|(tier, list)| list.iter().take(take).map(move |item| (tier, *item)))
        .collect();
    let cols = floats(selected[0].1, "a").len();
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
    let expected: Vec<Vec<Trit>> = selected
        .iter()
        .map(|(tier, _)| vec![if *tier == 1 { Trit::Pos } else { Trit::Neg }])
        .collect();
    let bias = vec![0.0f32; 1];
    let allowed: Vec<usize> = (0..cols).collect();
    let mut weights = train_rows(&features, &expected, 1, cols, 20);
    for _ in 1..5 {
        weights = train_rows_from(&weights, &features, &expected, 1, cols, 20);
    }
    let (initial, final_, steps) =
        greedy(&mut weights, &bias, 1, cols, &features, &expected, &allowed);
    let trits: Vec<i8> = weights.iter().map(|&value| value as i8).collect();
    let loss = library_loss(&trits, &bias, 1, cols, &features, &expected);
    println!("\n=== 二分类对照（1 位，同一流程）===");
    println!(
        "正/负各 {take} 对，共 {}：初始 {initial}/{}，编辑后 {final_}/{}（{steps} 步），库 loss {loss:.4}",
        features.len(),
        features.len(),
        features.len()
    );
}

/// 带间隔的感知机：`target * score < margin` 时更新（hinge loss）。
///
/// 与普通感知机的差别：不再只在「符号错」时更新，而是要求正确侧也留出 `margin`。
/// 对三值权重来说这是把「判对」变成「判对且有余量」。
#[allow(clippy::too_many_arguments)]
fn train_rows_margin(
    init_w: &[f32],
    init_b: &[f32],
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
    rows: usize,
    cols: usize,
    epochs: usize,
    margin: f64,
) -> (Vec<f32>, Vec<f32>) {
    let mut weights = init_w.to_vec();
    let mut bias = init_b.to_vec();
    for row in 0..rows {
        let mut w: Vec<f64> = (0..cols)
            .map(|col| f64::from(weights[row * cols + col]))
            .collect();
        let b = f64::from(bias[row]);
        for _ in 0..epochs {
            let mut changed = false;
            for (input, want) in features.iter().zip(expected) {
                let target = f64::from(want[row].to_i8());
                let score: f64 = w
                    .iter()
                    .zip(input)
                    .map(|(a, x)| a * f64::from(*x))
                    .sum::<f64>()
                    + b;
                if target * score < margin {
                    for (slot, x) in w.iter_mut().zip(input) {
                        *slot += target * f64::from(*x);
                    }
                    // **bias 冻结**：让 bias 参与训练会把初始失配推到 79/80
                    // （与 §2.9 的 `trained20x5+bias` 同一现象），所以这里只更新权重。
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for col in 0..cols {
            weights[row * cols + col] = f32::from(sign(w[col]).to_i8());
        }
        bias[row] = b as f32;
    }
    (weights, bias)
}

/// 间隔训练 + 迭代三值化。
fn train_iterated_margin(
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
    rows: usize,
    cols: usize,
    rounds: usize,
    epochs: usize,
    margin: f64,
) -> (Vec<f32>, Vec<f32>) {
    let mut weights = vec![0.0f32; rows * cols];
    let mut bias = vec![0.0f32; rows];
    for _ in 0..rounds.max(1) {
        let (next_w, next_b) = train_rows_margin(
            &weights, &bias, features, expected, rows, cols, epochs, margin,
        );
        weights = next_w;
        bias = next_b;
    }
    (weights, bias)
}

/// 切分稳健性：同一份数据用「固定阈值」与「分位数 33/66」两种切法，
/// 各跑「类质心 + 贪心」与「感知机训练 + 贪心」，看结论是否依赖阈值。
fn split_robustness(items: &[Value]) {
    let scores: Vec<f64> = items
        .iter()
        .map(|item| item["score"].as_f64().expect("score"))
        .collect();
    let mut sorted = scores.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).expect("score 可比较"));
    let q33 = sorted[sorted.len() * 33 / 100];
    let q66 = sorted[sorted.len() * 66 / 100];
    println!("\n=== 切分稳健性（同一数据、两种切法，每档仍取 {PER_TIER} 对）===");
    println!("分位点：33% = {q33:.2}，66% = {q66:.2}");
    println!(
        "{:<14} {:>12} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>8}",
        "切分",
        "低/中/高",
        "类质心初始",
        "类质心后",
        "训练初始",
        "训练后",
        "迭代初始",
        "迭代后",
        "库 loss"
    );
    for (label, low, high) in [
        ("固定 1.5/3.5", 1.5_f64, 3.5_f64),
        ("分位数 33/66", q33, q66),
    ] {
        let mut tiers: [Vec<&Value>; TIERS] = [Vec::new(), Vec::new(), Vec::new()];
        for item in items {
            let score = item["score"].as_f64().expect("score");
            let tier = if score < low {
                0
            } else if score <= high {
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
        let bias = vec![0.0f32; 2];
        let allowed: Vec<usize> = (0..cols).collect();

        let (mut weights, expected) = binary_init(&centroids, &selected, cols);
        let (centroid_initial, centroid_final, _) =
            greedy(&mut weights, &bias, 2, cols, &features, &expected, &allowed);

        let mut trained = train_rows(&features, &expected, 2, cols, 20);
        let (trained_initial, trained_final, _) =
            greedy(&mut trained, &bias, 2, cols, &features, &expected, &allowed);
        let (mut iter, iter_bias) = train_iterated_bias(&features, &expected, 2, cols, 5, 20);
        let (iter_initial, iter_final, _) = greedy(
            &mut iter, &iter_bias, 2, cols, &features, &expected, &allowed,
        );
        let iter_trits: Vec<i8> = iter.iter().map(|&value| value as i8).collect();
        let loss = library_loss(&iter_trits, &iter_bias, 2, cols, &features, &expected);
        println!(
            "{:<14} {:>12} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>8.4}",
            label,
            format!("{}/{}/{}", tiers[0].len(), tiers[1].len(), tiers[2].len()),
            centroid_initial,
            centroid_final,
            trained_initial,
            trained_final,
            iter_initial,
            iter_final,
            loss
        );
    }
}

struct Run {
    name: String,
    rows: usize,
    cols_used: usize,
    candidates: usize,
    steps: usize,
    initial: usize,
    final_: usize,
    library_loss: f32,
}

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
    let allowed: Vec<usize> = (0..cols).collect();
    let (initial, final_, steps) = greedy(
        &mut weights,
        &bias,
        rows,
        cols,
        features,
        &expected,
        &allowed,
    );
    let trits: Vec<i8> = weights.iter().map(|&value| value as i8).collect();
    Run {
        name: "one-hot".to_string(),
        rows,
        cols_used: cols,
        candidates: rows * cols * 2,
        steps,
        initial,
        final_,
        library_loss: library_loss(&trits, &bias, rows, cols, features, &expected),
    }
}

fn run_binary(
    name: &str,
    weights: &mut [f32],
    rows: usize,
    cols: usize,
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
    allowed: &[usize],
) -> Run {
    let bias = vec![0.0f32; rows];
    let candidates = allowed.len() * rows * 2;
    let (initial, final_, steps) = greedy(weights, &bias, rows, cols, features, expected, allowed);
    let trits: Vec<i8> = weights.iter().map(|&value| value as i8).collect();
    Run {
        name: name.to_string(),
        rows,
        cols_used: allowed.len(),
        candidates,
        steps,
        initial,
        final_,
        library_loss: library_loss(&trits, &bias, rows, cols, features, expected),
    }
}

fn binary_init(
    centroids: &[Vec<f64>],
    selected: &[(usize, &Value)],
    cols: usize,
) -> (Vec<f32>, Vec<Vec<Trit>>) {
    let mut weights = vec![0.0f32; 2 * cols];
    for col in 0..cols {
        let bit1 = centroids[2][col] - (centroids[0][col] + centroids[1][col]) / 2.0;
        let bit0 = (centroids[1][col] + centroids[2][col]) / 2.0 - centroids[0][col];
        weights[col] = f32::from(sign(bit1).to_i8());
        weights[cols + col] = f32::from(sign(bit0).to_i8());
    }
    let expected = selected
        .iter()
        .map(|(tier, _)| binary_expect(*tier))
        .collect();
    (weights, expected)
}

/// 列级承重探针：每列试遍（行 × 目标值），取最大失配下降量。
fn column_gains(
    weights: &mut [f32],
    bias: &[f32],
    rows: usize,
    cols: usize,
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
    baseline: usize,
) -> Vec<usize> {
    let mut scored: Vec<(usize, isize)> = (0..cols)
        .map(|col| {
            let mut best = 0isize;
            for row in 0..rows {
                let original = weights[row * cols + col];
                for to in [-1.0f32, 0.0, 1.0] {
                    if to == original {
                        continue;
                    }
                    weights[row * cols + col] = to;
                    let wrong = total_wrong(weights, bias, rows, cols, features, expected);
                    weights[row * cols + col] = original;
                    best = best.max(baseline as isize - wrong as isize);
                }
            }
            (col, best)
        })
        .collect();
    scored.sort_by_key(|entry| std::cmp::Reverse(entry.1));
    scored.into_iter().map(|(col, _)| col).collect()
}

fn greedy(
    weights: &mut [f32],
    bias: &[f32],
    rows: usize,
    cols: usize,
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
    allowed: &[usize],
) -> (usize, usize, usize) {
    let initial = total_wrong(weights, bias, rows, cols, features, expected);
    let candidates = allowed.len() * rows * 2;
    let max_edits = (BUDGET / candidates.max(1)).max(1);
    let mut current = initial;
    let mut steps = 0usize;
    for _ in 0..max_edits {
        let mut best: Option<(usize, usize, f32, usize)> = None;
        for row in 0..rows {
            for &col in allowed {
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
        steps += 1;
    }
    (initial, current, steps)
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

fn binary_expect(tier: usize) -> Vec<Trit> {
    match tier {
        0 => vec![Trit::Neg, Trit::Neg],
        1 => vec![Trit::Neg, Trit::Pos],
        _ => vec![Trit::Pos, Trit::Pos],
    }
}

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

/// 复合提议：同一行内同时改两个 trit（`allowed` 两两组合 × 9 种取值）。
fn run_binary_pair(
    name: &str,
    weights: &mut [f32],
    rows: usize,
    cols: usize,
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
    allowed: &[usize],
) -> Run {
    let bias = vec![0.0f32; rows];
    let k = allowed.len();
    // 每步评估数：单点 k×2 + 双点 C(k,2)×9（按行计）
    let per_step = rows * (k * 2 + k * (k - 1) / 2 * 9);
    let max_steps = (BUDGET / per_step.max(1)).max(1);
    let (initial, final_, steps) = greedy_pair(
        weights, &bias, rows, cols, features, expected, allowed, max_steps,
    );
    let trits: Vec<i8> = weights.iter().map(|&value| value as i8).collect();
    Run {
        name: name.to_string(),
        rows,
        cols_used: k,
        candidates: per_step,
        steps,
        initial,
        final_,
        library_loss: library_loss(&trits, &bias, rows, cols, features, expected),
    }
}

/// 每步同时考虑「单点」与「双点（同一行两列）」，取失配最低者。
///
/// 参数确实多：这是实验脚本，`(weights, bias, rows, cols, features, expected, allowed)`
/// 就是「一个带约束的搜索问题」的全部输入，打包成结构体反而更难读。
#[allow(clippy::too_many_arguments)]
fn greedy_pair(
    weights: &mut [f32],
    bias: &[f32],
    rows: usize,
    cols: usize,
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
    allowed: &[usize],
    max_steps: usize,
) -> (usize, usize, usize) {
    let initial = total_wrong(weights, bias, rows, cols, features, expected);
    let mut current = initial;
    let mut steps = 0usize;
    for _ in 0..max_steps {
        let mut best_edits: Vec<(usize, usize, f32)> = Vec::new();
        let mut best_wrong = current;
        // 单点候选
        for row in 0..rows {
            for &col in allowed {
                let original = weights[row * cols + col];
                for to in [-1.0f32, 0.0, 1.0] {
                    if to == original {
                        continue;
                    }
                    weights[row * cols + col] = to;
                    let wrong = total_wrong(weights, bias, rows, cols, features, expected);
                    weights[row * cols + col] = original;
                    if wrong < best_wrong {
                        best_wrong = wrong;
                        best_edits = vec![(row, col, to)];
                    }
                }
            }
        }
        // 双点候选（同一行内两列）
        for row in 0..rows {
            for i in 0..allowed.len() {
                for j in (i + 1)..allowed.len() {
                    let (left, right) = (allowed[i], allowed[j]);
                    let (left_old, right_old) =
                        (weights[row * cols + left], weights[row * cols + right]);
                    for left_to in [-1.0f32, 0.0, 1.0] {
                        for right_to in [-1.0f32, 0.0, 1.0] {
                            if left_to == left_old && right_to == right_old {
                                continue;
                            }
                            weights[row * cols + left] = left_to;
                            weights[row * cols + right] = right_to;
                            let wrong = total_wrong(weights, bias, rows, cols, features, expected);
                            weights[row * cols + left] = left_old;
                            weights[row * cols + right] = right_old;
                            if wrong < best_wrong {
                                best_wrong = wrong;
                                best_edits = vec![(row, left, left_to), (row, right, right_to)];
                            }
                        }
                    }
                }
            }
        }
        if best_edits.is_empty() {
            break;
        }
        for (row, col, to) in &best_edits {
            weights[row * cols + col] = *to;
        }
        current = best_wrong;
        steps += 1;
    }
    (initial, current, steps)
}

/// 有序初始化：三档是**有序**的（低 < 中 < 高），类质心平铺丢掉了顺序。
///
/// 改法：两条主轴 + 各自阈值——
/// - 行 0（bit1）：`高 - 低` 方向，阈值取「高」与「中」投影的中点；
/// - 行 1（bit0）：`中 - 低` 方向，阈值取「中」与「低」投影的中点。
///
/// 主轴只用两端，避免被中档稀释；阈值用 bias 表达，而不是固定 0。
fn binary_init_ordered(
    centroids: &[Vec<f64>],
    features: &[Vec<f32>],
    selected: &[(usize, &Value)],
    cols: usize,
) -> (Vec<f32>, Vec<f32>, Vec<Vec<Trit>>) {
    let mut weights = vec![0.0f32; 2 * cols];
    for col in 0..cols {
        weights[col] = f32::from(sign(centroids[2][col] - centroids[0][col]).to_i8());
        weights[cols + col] = f32::from(sign(centroids[1][col] - centroids[0][col]).to_i8());
    }
    let proj_top: Vec<f32> = features.iter().map(|x| dot(&weights[..cols], x)).collect();
    let proj_mid: Vec<f32> = features.iter().map(|x| dot(&weights[cols..], x)).collect();
    let bias = vec![
        -((mean_of(&proj_top, selected, 2) + mean_of(&proj_top, selected, 1)) / 2.0),
        -((mean_of(&proj_mid, selected, 1) + mean_of(&proj_mid, selected, 0)) / 2.0),
    ];
    let expected = selected
        .iter()
        .map(|(tier, _)| binary_expect(*tier))
        .collect();
    (weights, bias, expected)
}

/// 自定义 bias 的单点贪心（有序初始化用；全列候选）。
fn run_ordered(
    name: &str,
    weights: &mut [f32],
    bias: &[f32],
    rows: usize,
    cols: usize,
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
) -> Run {
    let allowed: Vec<usize> = (0..cols).collect();
    let candidates = allowed.len() * rows * 2;
    let (initial, final_, steps) = greedy(weights, bias, rows, cols, features, expected, &allowed);
    let trits: Vec<i8> = weights.iter().map(|&value| value as i8).collect();
    Run {
        name: name.to_string(),
        rows,
        cols_used: cols,
        candidates,
        steps,
        initial,
        final_,
        library_loss: library_loss(&trits, bias, rows, cols, features, expected),
    }
}

fn dot(weights: &[f32], input: &[f32]) -> f32 {
    weights.iter().zip(input).map(|(w, x)| w * x).sum()
}

/// 某一档在给定投影上的均值（用于取阈值中点）。
fn mean_of(values: &[f32], selected: &[(usize, &Value)], tier: usize) -> f32 {
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for (value, (label, _)) in values.iter().zip(selected) {
        if *label == tier {
            sum += f64::from(*value);
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / count as f64) as f32
    }
}

/// 退火/重启：局部最优后随机翻转若干 trit，再走一步贪心；保留历史最优。
fn run_anneal(
    name: &str,
    weights: &mut [f32],
    rows: usize,
    cols: usize,
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
) -> Run {
    let bias = vec![0.0f32; rows];
    let allowed: Vec<usize> = (0..cols).collect();
    let (initial, final_, steps) = anneal(weights, &bias, rows, cols, features, expected, &allowed);
    let trits: Vec<i8> = weights.iter().map(|&value| value as i8).collect();
    Run {
        name: name.to_string(),
        rows,
        cols_used: cols,
        candidates: allowed.len() * rows * 2,
        steps,
        initial,
        final_,
        library_loss: library_loss(&trits, &bias, rows, cols, features, expected),
    }
}

fn anneal(
    weights: &mut [f32],
    bias: &[f32],
    rows: usize,
    cols: usize,
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
    allowed: &[usize],
) -> (usize, usize, usize) {
    let initial = total_wrong(weights, bias, rows, cols, features, expected);
    let mut best = weights.to_vec();
    let mut best_wrong = initial;
    let mut steps = 0usize;
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;

    // 基线：走到局部最优（受预算约束）
    let (_, wrong, used) = greedy(weights, bias, rows, cols, features, expected, allowed);
    steps += used;
    if wrong < best_wrong {
        best_wrong = wrong;
        best.copy_from_slice(weights);
    }

    // 重启：从历史最优出发，随机翻转 8 个 trit，再走 ≤1 步贪心
    for _ in 0..3 {
        weights.copy_from_slice(&best);
        for _ in 0..8 {
            let row = (next(&mut rng) as usize) % rows;
            let col = allowed[(next(&mut rng) as usize) % allowed.len()];
            weights[row * cols + col] = match next(&mut rng) % 3 {
                0 => -1.0,
                1 => 0.0,
                _ => 1.0,
            };
        }
        let (_, wrong, used) =
            greedy_one_step(weights, bias, rows, cols, features, expected, allowed);
        steps += used;
        if wrong < best_wrong {
            best_wrong = wrong;
            best.copy_from_slice(weights);
        }
    }
    weights.copy_from_slice(&best);
    (initial, best_wrong, steps)
}

/// 只走一步的贪心（退火用）。
fn greedy_one_step(
    weights: &mut [f32],
    bias: &[f32],
    rows: usize,
    cols: usize,
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
    allowed: &[usize],
) -> (usize, usize, usize) {
    let current = total_wrong(weights, bias, rows, cols, features, expected);
    let mut best: Option<(usize, usize, f32, usize)> = None;
    for row in 0..rows {
        for &col in allowed {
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
        return (current, current, 0);
    };
    if wrong >= current {
        return (current, current, 0);
    }
    weights[row * cols + col] = to;
    (current, wrong, 1)
}

fn next(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *seed >> 33
}

/// 整行重算：用感知机在全部样本上直接训练该行的 384 个符号（不是逐格搜索）。
fn train_rows(
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
    rows: usize,
    cols: usize,
    epochs: usize,
) -> Vec<f32> {
    train_rows_from(
        &vec![0.0f32; rows * cols],
        features,
        expected,
        rows,
        cols,
        epochs,
    )
}

/// 从给定三值权重出发继续训练（迭代「三值化 → 继续训练」用）。
fn train_rows_from(
    init: &[f32],
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
    rows: usize,
    cols: usize,
    epochs: usize,
) -> Vec<f32> {
    let mut weights = init.to_vec();
    for row in 0..rows {
        let mut w: Vec<f64> = (0..cols)
            .map(|col| f64::from(weights[row * cols + col]))
            .collect();
        for _ in 0..epochs {
            let mut changed = false;
            for (input, want) in features.iter().zip(expected) {
                let target = f64::from(want[row].to_i8());
                let score: f64 = w.iter().zip(input).map(|(a, b)| a * f64::from(*b)).sum();
                let predicted = if score > 0.0 {
                    1.0
                } else if score < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                if predicted != target {
                    for (slot, x) in w.iter_mut().zip(input) {
                        *slot += target * f64::from(*x);
                    }
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for col in 0..cols {
            weights[row * cols + col] = f32::from(sign(w[col]).to_i8());
        }
    }
    weights
}

/// 感知机训练 + **bias 也参与更新**（误分类时 `b += target`）。
fn train_rows_bias(
    init_w: &[f32],
    init_b: &[f32],
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
    rows: usize,
    cols: usize,
    epochs: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut weights = init_w.to_vec();
    let mut bias = init_b.to_vec();
    for row in 0..rows {
        let mut w: Vec<f64> = (0..cols)
            .map(|col| f64::from(weights[row * cols + col]))
            .collect();
        let mut b = f64::from(bias[row]);
        for _ in 0..epochs {
            let mut changed = false;
            for (input, want) in features.iter().zip(expected) {
                let target = f64::from(want[row].to_i8());
                let score: f64 = w
                    .iter()
                    .zip(input)
                    .map(|(a, x)| a * f64::from(*x))
                    .sum::<f64>()
                    + b;
                let predicted = if score > 0.0 {
                    1.0
                } else if score < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                if predicted != target {
                    for (slot, x) in w.iter_mut().zip(input) {
                        *slot += target * f64::from(*x);
                    }
                    b += target;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for col in 0..cols {
            weights[row * cols + col] = f32::from(sign(w[col]).to_i8());
        }
        bias[row] = b as f32;
    }
    (weights, bias)
}

/// 迭代「训练 → 三值化 → 继续训练」，bias 一起迭代。
fn train_iterated_bias(
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
    rows: usize,
    cols: usize,
    rounds: usize,
    epochs: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut weights = vec![0.0f32; rows * cols];
    let mut bias = vec![0.0f32; rows];
    for _ in 0..rounds.max(1) {
        let (next_w, next_b) =
            train_rows_bias(&weights, &bias, features, expected, rows, cols, epochs);
        weights = next_w;
        bias = next_b;
    }
    (weights, bias)
}

/// 通用 Run 包装：给定权重与 bias，跑同一套贪心并出读数。
fn run_weights(
    name: &str,
    mut weights: Vec<f32>,
    bias: Vec<f32>,
    rows: usize,
    cols: usize,
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
) -> Run {
    let allowed: Vec<usize> = (0..cols).collect();
    let (initial, final_, steps) = greedy(
        &mut weights,
        &bias,
        rows,
        cols,
        features,
        expected,
        &allowed,
    );
    let trits: Vec<i8> = weights.iter().map(|&value| value as i8).collect();
    Run {
        name: name.to_string(),
        rows,
        cols_used: cols,
        candidates: allowed.len() * rows * 2,
        steps,
        initial,
        final_,
        library_loss: library_loss(&trits, &bias, rows, cols, features, expected),
    }
}

/// 失配构成分析：剩下的失配到底是「邻档误判」「跨档误判」还是「越界编码」，
/// 以及它们离档边界有多近。用来判断这些失配是不是标注噪声。
fn mismatch_report(
    weights: &[f32],
    bias: &[f32],
    cols: usize,
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
    selected: &[(usize, &Value)],
) {
    let mut strict = 0usize;
    let mut adjacent = 0usize;
    let mut far = 0usize;
    let mut out_of_range = 0usize;
    let mut mid_involved = 0usize;
    let mut either = 0usize;
    let mut near_boundary = 0usize;
    let mut scores = Vec::new();
    for ((input, want), (tier, item)) in features.iter().zip(expected).zip(selected.iter()) {
        let l0 = dot(&weights[..cols], input) + bias[0];
        let l1 = dot(&weights[cols..], input) + bias[1];
        let bits = (sign_of(l0), sign_of(l1));
        let predicted = match bits {
            (Trit::Neg, Trit::Neg) => Some(0usize),
            (Trit::Neg, Trit::Pos) => Some(1),
            (Trit::Pos, Trit::Pos) => Some(2),
            _ => None,
        };
        if bits.0 == want[0] && bits.1 == want[1] {
            continue;
        }
        strict += 1;
        let gap = predicted.map(|value| value.abs_diff(*tier));
        let is_adjacent = gap == Some(1);
        let is_far = gap.is_some_and(|value| value >= 2);
        let is_out = predicted.is_none();
        let is_mid = *tier == 1 || predicted == Some(1);
        if is_adjacent {
            adjacent += 1;
        }
        if is_far {
            far += 1;
        }
        if is_out {
            out_of_range += 1;
        }
        if is_mid {
            mid_involved += 1;
        }
        if is_adjacent || is_mid {
            either += 1;
        }
        let score = item["score"].as_f64().expect("score");
        scores.push(score);
        if (score - 1.5).abs() < 0.75 || (score - 3.5).abs() < 0.75 {
            near_boundary += 1;
        }
    }
    println!("\n=== 失配构成分析（最优配置 trained20x5）===");
    println!(
        "严格失配 {strict}/{}：邻档 {}、跨两档 {}、越界编码 {}、涉及中档 {}",
        features.len() * 2,
        adjacent,
        far,
        out_of_range,
        mid_involved
    );
    println!("靠近档边界（score 距 1.5/3.5 < 0.75）：{near_boundary}/{strict}");
    if !scores.is_empty() {
        let mean = scores.iter().sum::<f64>() / scores.len() as f64;
        println!(
            "失配样本的 STS score：均值 {mean:.2}，范围 {:.2}..{:.2}",
            scores.iter().copied().fold(f64::MAX, f64::min),
            scores.iter().copied().fold(f64::MIN, f64::max)
        );
    }
    println!(
        "放宽判据后：邻档容忍 → 剩 {}；中档容忍 → 剩 {}；两者都容忍 → 剩 {}",
        strict - adjacent,
        strict - mid_involved,
        strict - either
    );
    // 编码合法化（clamp）：把任意输出映射到最近合法档，看那 3 个越界编码能否清掉
    let mut clamped = 0usize;
    for (input, (tier, _item)) in features.iter().zip(selected.iter()) {
        let left = dot(&weights[..cols], input) + bias[0];
        let right = dot(&weights[cols..], input) + bias[1];
        let predicted = trit_wspace::semantic_tiers::legalize([sign_of(left), sign_of(right)]);
        if predicted != *tier {
            clamped += 1;
        }
    }
    println!(
        "编码合法化（clamp）后失配：{clamped}/{} 个样本（原严格失配 {strict}）",
        features.len()
    );
}

fn run_trained(
    name: &str,
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
    rows: usize,
    cols: usize,
    epochs: usize,
    rounds: usize,
) -> Run {
    let mut weights = train_rows(features, expected, rows, cols, epochs);
    // 迭代「三值化 → 继续训练」，把三值化丢掉的边界样本补回来
    for _ in 1..rounds {
        weights = train_rows_from(&weights, features, expected, rows, cols, epochs);
    }
    let bias = vec![0.0f32; rows];
    let allowed: Vec<usize> = (0..cols).collect();
    let (initial, final_, steps) = greedy(
        &mut weights,
        &bias,
        rows,
        cols,
        features,
        expected,
        &allowed,
    );
    let trits: Vec<i8> = weights.iter().map(|&value| value as i8).collect();
    Run {
        name: name.to_string(),
        rows,
        cols_used: cols,
        candidates: allowed.len() * rows * 2,
        steps,
        initial,
        final_,
        library_loss: library_loss(&trits, &bias, rows, cols, features, expected),
    }
}
