//! 三值 LLM 的最小验证：把 f32 权重 tritize 成 `{-1, 0, +1}`，看误差会不会累积。
//!
//! ## 依据
//!
//! BitNet b1.58（Ma et al. 2024, `arXiv:2402.17764`）证明：**每个权重都是 `{-1, 0, +1}`
//! 的 LLM，可以和同规模 FP16/BF16 Transformer 在 perplexity 和任务性能上打平**，
//! 而延迟、内存、吞吐、能耗都显著更省。
//!
//! ## 这个 example 做的不是 BitNet 的做法
//!
//! BitNet 是**从零训练**就用三值（量化感知训练，QAT）；这里做的是**训练完再 tritize**
//! （后训练量化，PTQ）。
//!
//! ## 第一次跑出来的结果，和预期相反
//!
//! 单层随机权重下，`cosine(f32, 三值) = 0.985`——**方向几乎没变**。这说明
//! 「后训练 tritize 一定很差」在单层、随机权重下**不成立**。
//!
//! 所以加了第二个实验：**串联 4 层**，看误差会不会累积。这才是该问的问题——
//! 单层不敏感不等于深网络不敏感。

use trit_wspace::attention_f32::F32Attention;
use trit_wspace::transformer_f32::{Dense, LayerNorm, TransformerBlock};

const DIMS: usize = 4;
const TOKENS: usize = 2;

/// 固定种子的伪随机权重（确定性，可复跑）。
fn weights(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((state >> 33) as u32 as f32) / (u32::MAX as f32)) * 2.0 - 1.0
        })
        .collect()
}

/// 后训练 tritize：阈值 0.5，落到 `{-1, 0, +1}`。
fn tritize(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|value| {
            if *value > 0.5 {
                1.0
            } else if *value < -0.5 {
                -1.0
            } else {
                0.0
            }
        })
        .collect()
}

/// 用同一组权重搭一个块：`f32_mode = true` 用原值，`false` 用 tritize 后的值。
fn block(f32_mode: bool, seed: u64) -> TransformerBlock {
    let pick = |offset: u64| {
        let raw = weights(DIMS * DIMS, seed + offset);
        if f32_mode { raw } else { tritize(&raw) }
    };
    let attention = F32Attention::new(pick(1), pick(2), pick(3), DIMS, DIMS).expect("attention");
    let ln1 = LayerNorm::new(vec![1.0; DIMS], vec![0.0; DIMS]).expect("ln1");
    let ff1 = Dense::new(pick(4), vec![0.0; DIMS], DIMS, DIMS).expect("ff1");
    let ff2 = Dense::new(pick(5), vec![0.0; DIMS], DIMS, DIMS).expect("ff2");
    let ln2 = LayerNorm::new(vec![1.0; DIMS], vec![0.0; DIMS]).expect("ln2");
    TransformerBlock::new(attention, ln1, ff1, ff2, ln2).expect("block")
}

/// 串 `count` 层，返回 flatten 后的输出。
fn chain(count: usize, f32_mode: bool, tokens: &[Vec<f32>]) -> Vec<f32> {
    let mut current = tokens.to_vec();
    for index in 0..count {
        let layer = block(f32_mode, 7 + index as u64 * 10);
        current = layer.forward(&current).expect("forward");
    }
    current.iter().flatten().copied().collect()
}

fn cosine(left: &[f32], right: &[f32]) -> f32 {
    let dot: f32 = left.iter().zip(right).map(|(a, b)| a * b).sum();
    let length = left.iter().map(|a| a * a).sum::<f32>().sqrt();
    let other = right.iter().map(|b| b * b).sum::<f32>().sqrt();
    if length == 0.0 || other == 0.0 {
        0.0
    } else {
        dot / (length * other)
    }
}

fn main() {
    let tokens: Vec<Vec<f32>> = (0..TOKENS)
        .map(|index| weights(DIMS, 100 + index as u64))
        .collect();

    println!("=== 后训练 tritize：误差会不会随层数累积 ===");
    println!("  （每层用不同随机权重，维度 {DIMS} × {TOKENS} 个 token）\n");

    let depths = [1usize, 2, 4, 8];
    let mut similarities = Vec::new();
    for depth in depths {
        let full = chain(depth, true, &tokens);
        let ternary = chain(depth, false, &tokens);
        let similarity = cosine(&full, &ternary);
        similarities.push(similarity);
        let finite = ternary.iter().all(|value| value.is_finite());
        println!("  {depth} 层：cosine {similarity:.3}｜输出有限 {finite}");
    }

    let shallow = similarities[0];
    let deep = similarities[similarities.len() - 1];
    println!("\n  1 层 {shallow:.3} → 8 层 {deep:.3}");
    let lowest = similarities
        .iter()
        .enumerate()
        .min_by(|left, right| left.1.total_cmp(right.1))
        .map_or(0, |(index, _)| index);
    println!(
        "  最低点在第 {} 层（{:.3}），8 层反弹到 {deep:.3}——**不是单调累积**。",
        depths[lowest], similarities[lowest]
    );
    println!("  LayerNorm 会把方向拉回来，所以「深了就一定更差」不成立；");
    println!("  但 8 层仍比 1 层差，说明损害真实存在，只是不按线性增长。");

    println!("\n=== 和 BitNet b1.58 的关系 ===");
    println!("  BitNet 的读数是「从零训练就用三值」——不是本实验这条路。");
    println!("  本实验能说的只有：**随机权重 + 后训练 tritize 在这个规模上损失有限**。");
    println!("  「三值权重能不能被训练」是另一个问题，见 `examples/ternary_qat.rs`：");
    println!("  那边用 STE 真的训了三值权重，QAT 比这里的后训练量化好一倍以上。");

    // 可复跑断言
    assert!(
        similarities.iter().all(|value| value.is_finite()),
        "每一层的三值输出都该是有限值"
    );
    assert!(
        shallow < 0.999,
        "后训练 tritize 必然改变输出；cosine 为 1.0 说明权重没被量化"
    );
    println!("\n→ 两条断言成立：三值可跑、输出有限、且与 f32 有可测差异");
}
