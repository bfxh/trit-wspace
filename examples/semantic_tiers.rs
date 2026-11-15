//! 三档语义编辑：STS-B 相似度切三档 → `GroupedLayer`(3×384) → 编辑降低失配。
//!
//! 数据：`sts-bench-pairs.json`（400 对真实 STS Benchmark 句向量，384 维，score 0..5）。
//! 语义维度：相似度三档——低（< 1.5）/ 中（1.5..=3.5）/ 高（> 3.5）。
//! 输入：`a - b` 三值化；期望：3 维 one-hot ±1（目标档 = `Pos`，其余 = `Neg`）。
//! 初始化：类质心三值化（每档取该档差分向量均值再取符号）。
//! 编辑：逐点贪心，每步选让失配数下降最多的 `(row, col, to)`；`MAX_EDITS` 步封顶。
//!
//! 这条实验回答的问题是：**语义维度能不能像权重一样被离散编辑**，
//! 以及在 384 维、400 样本的真实语义任务上，需要多少步编辑才能降到零失配。

use std::env;

use serde_json::Value;
use trit_wspace::grouped::GroupedLayer;
use trit_wspace::safetensors::Weights;
use trit_wspace::trit::Trit;

const DEFAULT_PAIRS: &str = "C:/Users/lbx13/AppData/Local/Temp/sts-bench-pairs.json";
const PER_TIER: usize = 40;
const MAX_EDITS: usize = 8;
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
    println!("数据 = {path}（{} 对）", items.len());
    println!(
        "三档分布：低 {} / 中 {} / 高 {}",
        tiers[0].len(),
        tiers[1].len(),
        tiers[2].len()
    );

    let selected: Vec<(usize, &Value)> = tiers
        .iter()
        .enumerate()
        .flat_map(|(tier, list)| list.iter().take(PER_TIER).map(move |item| (tier, *item)))
        .collect();
    let cols = floats(selected[0].1, "a").len();
    println!(
        "取每档 {} 对，共 {} 对，维度 {cols}",
        PER_TIER,
        selected.len()
    );

    let mut features = Vec::with_capacity(selected.len());
    let mut expected = Vec::with_capacity(selected.len());
    for (tier, item) in &selected {
        let a = floats(item, "a");
        let b = floats(item, "b");
        let diff: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x - y).collect();
        features.push(
            trit_row(&diff)
                .iter()
                .map(|trit| f32::from(trit.to_i8()))
                .collect::<Vec<f32>>(),
        );
        let mut one_hot = vec![Trit::Neg; TIERS];
        one_hot[*tier] = Trit::Pos;
        expected.push(one_hot);
    }

    // 类质心初始化：每档取该档差分向量的均值，再取符号
    let mut weights = vec![0.0f32; TIERS * cols];
    for tier in 0..TIERS {
        let mut mean = vec![0.0f64; cols];
        let mut count = 0usize;
        for (t, item) in &selected {
            if *t != tier {
                continue;
            }
            let a = floats(item, "a");
            let b = floats(item, "b");
            for (slot, (x, y)) in mean.iter_mut().zip(a.iter().zip(&b)) {
                *slot += f64::from(x - y);
            }
            count += 1;
        }
        for col in 0..cols {
            weights[tier * cols + col] = f32::from(sign(mean[col] / count as f64).to_i8());
        }
    }

    let bias = vec![0.0f32; TIERS];
    let before = total_wrong(&weights, &bias, cols, &features, &expected);
    println!(
        "\n初始头（类质心三值化）：{before}/{} 失配（{:.1}%）",
        features.len() * TIERS,
        100.0 * before as f64 / (features.len() * TIERS) as f64
    );

    // 对照：行级编辑（整行清零）——验证「粒度该不该更粗」
    for row in 0..TIERS {
        let saved: Vec<f32> = (0..cols).map(|col| weights[row * cols + col]).collect();
        for col in 0..cols {
            weights[row * cols + col] = 0.0;
        }
        let wrong = total_wrong(&weights, &bias, cols, &features, &expected);
        for (col, value) in saved.iter().enumerate() {
            weights[row * cols + col] = *value;
        }
        println!("  行 {row} 整行清零：失配 {before} → {wrong}");
    }

    // 逐点贪心：每步选下降最多的单格编辑
    let mut current = before;
    let mut edits: Vec<(usize, usize, i8, i8)> = Vec::new();
    for _ in 0..MAX_EDITS {
        let mut best: Option<(usize, usize, i8, i8, usize)> = None;
        for row in 0..TIERS {
            for col in 0..cols {
                let original = weights[row * cols + col];
                for to in [-1.0f32, 0.0, 1.0] {
                    if to == original {
                        continue;
                    }
                    weights[row * cols + col] = to;
                    let wrong = total_wrong(&weights, &bias, cols, &features, &expected);
                    weights[row * cols + col] = original;
                    if wrong < best.map_or(current, |entry| entry.4) {
                        best = Some((row, col, original as i8, to as i8, wrong));
                    }
                }
            }
        }
        let Some((row, col, from, to, wrong)) = best else {
            break;
        };
        if wrong >= current {
            break;
        }
        weights[row * cols + col] = f32::from(to);
        edits.push((row, col, from, to));
        println!(
            "  步 {}：行 {row} 列 {col} {from:+} → {to:+}，失配 {current} → {wrong}",
            edits.len()
        );
        current = wrong;
    }

    println!("\n编辑 {} 步：{before} → {current} 失配", edits.len());
    let perfect = current == 0;
    println!("是否零失配：{perfect}");

    // 用库入口核对：从 trits 重建 GroupedLayer，再走 grouped_repair::loss
    let trits: Vec<i8> = weights.iter().map(|&value| value as i8).collect();
    let groups = vec![0u32; TIERS * cols];
    let scales = vec![1.0f32];
    let layer =
        GroupedLayer::from_trits(TIERS, cols, &trits, &groups, &scales, &bias).expect("grouped");
    let oracle = trit_wspace::oracle::Oracle::new(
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
        expected.clone(),
    )
    .expect("oracle");
    let library_loss = trit_wspace::grouped_repair::loss(&layer, &oracle).expect("loss");
    println!(
        "库入口 grouped_repair::loss = {library_loss:.4}（自算 {:.4}）",
        current as f32 / (features.len() * TIERS) as f32
    );

    // 回滚：反向编辑必须回到初始失配
    for (row, col, from, _to) in edits.iter().rev() {
        weights[row * cols + col] = f32::from(*from);
    }
    let restored = total_wrong(&weights, &bias, cols, &features, &expected);
    println!("反向编辑回滚后失配 = {restored}（应等于初始 {before}）");
}

fn total_wrong(
    weights: &[f32],
    bias: &[f32],
    cols: usize,
    features: &[Vec<f32>],
    expected: &[Vec<Trit>],
) -> usize {
    let mut wrong = 0usize;
    for (input, want) in features.iter().zip(expected) {
        for row in 0..TIERS {
            let mut sum = bias[row];
            let base = row * cols;
            for col in 0..cols {
                sum += weights[base + col] * input[col];
            }
            let sign = if sum > 1e-9 {
                Trit::Pos
            } else if sum < -1e-9 {
                Trit::Neg
            } else {
                Trit::Zero
            };
            if sign != want[row] {
                wrong += 1;
            }
        }
    }
    wrong
}

fn floats(item: &Value, key: &str) -> Vec<f32> {
    item[key]
        .as_array()
        .expect("向量数组")
        .iter()
        .map(|value| value.as_f64().expect("f64") as f32)
        .collect()
}

/// 与 `editset_sts_repair` 一致的三值化（走 `Weights::to_layer` 的死区规则）。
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
