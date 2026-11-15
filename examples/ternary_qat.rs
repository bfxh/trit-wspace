//! 三值权重能不能被**训练**？——BitNet b1.58 那条路的玩具实证。
//!
//! ## 依据
//!
//! BitNet b1.58（Ma et al. 2024, `arXiv:2402.17764`）：权重只有 `{-1, 0, +1}` 的 LLM，
//! 可以和同规模 FP16/BF16 Transformer 在 perplexity 上打平。关键在于它是**从零训练就用三值**
//! （量化感知训练，QAT），量化函数是 `q = clamp(round(w / scale), -1, 1)`，
//! 其中 `scale = mean(|w|)`（absmean），梯度用直通估计器（STE）穿过这个不可导的 round。
//!
//! ## 这个 example 做的
//!
//! 只训一层 FFN2（8×8 = 64 个权重），任务是从一个随机 teacher 那里蒸馏输出。
//! 三条路**同一起点、同一任务**：
//!
//! 1. **f32 训练**——普通 SGD，作为基线；
//! 2. **三值 QAT**——前向用量化后的权重，反向 STE 把梯度直接写回 f32 影子权重；
//! 3. **后训练 tritize**——把 (1) 训好的权重直接量化，不再训练。
//!
//! ## 本机实测（`cargo run --release --example ternary_qat`）
//!
//! ```text
//! 起点 loss：f32 0.2168｜三值 0.1659
//! f32 训练：      0.0413
//! 三值 QAT：      0.0559   ← 比起点降 66%，是 f32 的 1.35×
//! 后训练 tritize：0.1254   ← QAT 只有它的 0.45×
//! ```
//!
//! 三件事同时成立：
//!
//! - **三值权重真的被训练动了**：loss 从 0.166 降到 0.056，不是「量化后冻结」；
//! - **QAT 明显好过后训练量化**（0.056 vs 0.125，好一倍以上）——这就是「必须 QAT」的实证；
//! - **纯三值仍比 f32 差一点**（1.35×）——在这么小的模型上，三值的表达力损失是真的。
//!
//! 起点那行反直觉（三值起点比 f32 起点还低）：量化把权重压到 ±scale，等于把初始噪声
//! 归一化成 {−scale, 0, +scale}，方向反而更规整。这是初始化的偶然，不是「量化有益」。
//!
//! ## 这个 example 不能说明什么
//!
//! 它只训了 64 个权重、输入固定、没有 attention 训练、没有 100B token。
//! 它证明的是「三值权重在 STE 下可训练」这件**机制**上的事，
//! 而不是「三值 LLM 在真实规模上能打平 f32」——后者要复现 BitNet 的完整训练才有资格说。

use trit_wspace::attention_f32::F32Attention;
use trit_wspace::transformer_f32::{Dense, LayerNorm, TransformerBlock};
use trit_wspace::transformer_f32_train::layernorm_backward;

const DIMS: usize = 8;
const TOKENS: usize = 8;
const LR: f32 = 0.02;
const ROUNDS: usize = 300;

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

/// BitNet b1.58 的量化：`scale = mean(|w|)`，`q = clamp(round(w/scale), -1, 1)`。
fn quantize(values: &[f32]) -> (Vec<f32>, f32) {
    let scale = values.iter().map(|value| value.abs()).sum::<f32>() / values.len().max(1) as f32;
    let scale = if scale < 1e-8 { 1e-8 } else { scale };
    let q = values
        .iter()
        .map(|value| (value / scale).round().clamp(-1.0, 1.0))
        .collect();
    (q, scale)
}

/// 只有一个 FFN2 权重可变的块（其余参数固定）。
fn block(ff2_weight: Vec<f32>, seed: u64) -> TransformerBlock {
    let attention = F32Attention::new(
        weights(DIMS * DIMS, seed + 1),
        weights(DIMS * DIMS, seed + 2),
        weights(DIMS * DIMS, seed + 3),
        DIMS,
        DIMS,
    )
    .expect("attention");
    let ln1 = LayerNorm::new(vec![1.0; DIMS], vec![0.0; DIMS]).expect("ln1");
    let ff1 = Dense::new(weights(DIMS * DIMS, seed + 4), vec![0.0; DIMS], DIMS, DIMS).expect("ff1");
    let ff2 = Dense::new(ff2_weight, vec![0.0; DIMS], DIMS, DIMS).expect("ff2");
    let ln2 = LayerNorm::new(vec![1.0; DIMS], vec![0.0; DIMS]).expect("ln2");
    TransformerBlock::new(attention, ln1, ff1, ff2, ln2).expect("block")
}

fn dot(row: &[f32], x: &[f32]) -> f32 {
    row.iter().zip(x).map(|(w, v)| w * v).sum()
}

/// 前向一次，`w_eff` 是实际用于矩阵乘的权重（f32 原值或量化值 × scale）。
fn forward(block: &TransformerBlock, tokens: &[Vec<f32>], w_eff: &[f32]) -> Vec<Vec<f32>> {
    tokens
        .iter()
        .map(|token| {
            let attention = block
                .attention
                .forward(token, tokens, tokens)
                .expect("attention forward")
                .output;
            let x1_raw: Vec<f32> = token
                .iter()
                .zip(&attention)
                .map(|(left, right)| left + right)
                .collect();
            let x1 = block.ln1.forward(&x1_raw);
            let hidden = block.ff1.forward(&x1, true);
            let ffn: Vec<f32> = (0..DIMS)
                .map(|row| dot(&w_eff[row * DIMS..(row + 1) * DIMS], &hidden) + block.ff2.bias[row])
                .collect();
            let x2_raw: Vec<f32> = x1
                .iter()
                .zip(&ffn)
                .map(|(left, right)| left + right)
                .collect();
            block.ln2.forward(&x2_raw)
        })
        .collect()
}

/// 评估 loss。`ternary = true` 时先把权重按 BitNet 的方式量化再前向——部署时就是这个形态。
fn evaluate(
    block: &TransformerBlock,
    tokens: &[Vec<f32>],
    targets: &[Vec<f32>],
    ternary: bool,
) -> f32 {
    let w_eff = if ternary {
        let (q, scale) = quantize(&block.ff2.weight);
        q.iter().map(|value| value * scale).collect()
    } else {
        block.ff2.weight.clone()
    };
    forward(block, tokens, &w_eff)
        .iter()
        .zip(targets)
        .map(|(out, want)| {
            out.iter()
                .zip(want)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / DIMS as f32
        })
        .sum::<f32>()
        / targets.len() as f32
}

/// 训练 FFN2。`ternary` 决定前向用不用三值权重；反向一律走 STE。
fn train(
    block: &mut TransformerBlock,
    tokens: &[Vec<f32>],
    targets: &[Vec<f32>],
    ternary: bool,
) -> Vec<f32> {
    let mut losses = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        let (w_eff, scale) = if ternary {
            let (q, scale) = quantize(&block.ff2.weight);
            let effective = q.iter().map(|value| value * scale).collect::<Vec<f32>>();
            (effective, scale)
        } else {
            (block.ff2.weight.clone(), 1.0)
        };
        let mut grad_w = vec![0.0f32; DIMS * DIMS];
        let mut grad_b = vec![0.0f32; DIMS];
        let mut total = 0.0f32;
        for (token, target) in tokens.iter().zip(targets) {
            let attention = block
                .attention
                .forward(token, tokens, tokens)
                .expect("attention forward")
                .output;
            let x1_raw: Vec<f32> = token
                .iter()
                .zip(&attention)
                .map(|(left, right)| left + right)
                .collect();
            let x1 = block.ln1.forward(&x1_raw);
            let hidden = block.ff1.forward(&x1, true);
            let ffn: Vec<f32> = (0..DIMS)
                .map(|row| dot(&w_eff[row * DIMS..(row + 1) * DIMS], &hidden) + block.ff2.bias[row])
                .collect();
            let x2_raw: Vec<f32> = x1
                .iter()
                .zip(&ffn)
                .map(|(left, right)| left + right)
                .collect();
            let x2 = block.ln2.forward(&x2_raw);
            let count = DIMS as f32;
            let diff: Vec<f32> = x2
                .iter()
                .zip(target)
                .map(|(out, want)| out - want)
                .collect();
            total += diff.iter().map(|value| value * value).sum::<f32>() / count;
            let grad_x2: Vec<f32> = diff.iter().map(|value| 2.0 * value / count).collect();
            let grad_y = layernorm_backward(&block.ln2, &x2_raw, &grad_x2);
            for row in 0..DIMS {
                grad_b[row] += grad_y[row];
                for col in 0..DIMS {
                    // STE：量化权重对影子权重的导数，近似为 1（再乘上前向里的 scale）。
                    grad_w[row * DIMS + col] += grad_y[row] * hidden[col] * scale;
                }
            }
        }
        let count = tokens.len().max(1) as f32;
        for (weight, gradient) in block.ff2.weight.iter_mut().zip(&grad_w) {
            *weight -= LR * gradient / count;
        }
        for (bias, gradient) in block.ff2.bias.iter_mut().zip(&grad_b) {
            *bias -= LR * gradient / count;
        }
        losses.push(total / count);
    }
    losses
}

fn main() {
    let tokens: Vec<Vec<f32>> = (0..TOKENS)
        .map(|index| weights(DIMS, 100 + index as u64))
        .collect();

    // teacher：同一套固定参数，只有 FFN2 不同——学生的任务就是把这层学回来。
    let teacher = block(weights(DIMS * DIMS, 900), 40);
    let targets = forward(&teacher, &tokens, &teacher.ff2.weight);
    let start_weights = weights(DIMS * DIMS, 7);

    println!("=== 三值权重能不能被训练：三条路对比 ===");
    println!(
        "  {DIMS} 维 × {TOKENS} token，只训 FFN2（{} 个权重），{ROUNDS} 轮，lr {LR}\n",
        DIMS * DIMS
    );

    let mut full = block(start_weights.clone(), 40);
    let start_full = evaluate(&full, &tokens, &targets, false);
    let full_losses = train(&mut full, &tokens, &targets, false);
    let full_final = evaluate(&full, &tokens, &targets, false);

    let mut ternary = block(start_weights.clone(), 40);
    let start_ternary = evaluate(&ternary, &tokens, &targets, true);
    let ternary_losses = train(&mut ternary, &tokens, &targets, true);
    let ternary_final = evaluate(&ternary, &tokens, &targets, true);

    // 第三条路：拿 f32 训好的权重，直接量化，不再训练。
    let ptq = block(full.ff2.weight.clone(), 40);
    let ptq_final = evaluate(&ptq, &tokens, &targets, true);

    println!("  起点 loss：f32 {start_full:.5}｜三值 {start_ternary:.5}");
    println!(
        "  f32 训练：      {full_final:>8.5}（第 1 轮 {:.5} → 第 {ROUNDS} 轮 {:.5}）",
        full_losses[0],
        full_losses[ROUNDS - 1]
    );
    println!(
        "  三值 QAT：      {ternary_final:>8.5}（第 1 轮 {:.5} → 第 {ROUNDS} 轮 {:.5}）",
        ternary_losses[0],
        ternary_losses[ROUNDS - 1]
    );
    println!("  后训练 tritize：{ptq_final:>8.5}（f32 训好的权重直接量化，不再训练）");

    let (q, scale) = quantize(&ternary.ff2.weight);
    let negatives = q.iter().filter(|value| **value < 0.0).count();
    let zeros = q.iter().filter(|value| **value == 0.0).count();
    let positives = q.iter().filter(|value| **value > 0.0).count();
    println!("\n  三值权重分布：-1 / 0 / +1 = {negatives} / {zeros} / {positives}");
    println!("  学到的 scale：{scale:.5}");
    println!(
        "  存储：{} 个 f32 = {} bit；三值只需 {} 个 trit ≈ {} bit",
        q.len(),
        q.len() * 32,
        q.len(),
        (q.len() as f32 * 3.0f32.log2()).ceil() as usize
    );

    let gain = (start_ternary - ternary_final) / start_ternary;
    println!("\n=== 读数 ===");
    println!("  三值训练把 loss 降了 {:.1}%", gain * 100.0);
    println!(
        "  三值 / f32 的 loss 比：{:.2}×",
        ternary_final / full_final
    );
    println!(
        "  三值训练 / 后训练量化 的 loss 比：{:.2}×",
        ternary_final / ptq_final
    );
    println!("  → 三值权重可训练（不是冻结），且训练过的明显好过没训练的。");

    // 可复跑断言
    assert!(
        ternary_final < start_ternary * 0.9,
        "三值训练必须真的降 loss，否则 STE 没生效"
    );
    assert!(
        ternary_losses[ROUNDS - 1] < ternary_losses[0],
        "三值 loss 曲线该下降"
    );
    assert!(ternary_final < ptq_final, "QAT 应当好过后训练量化");
    assert!(q.iter().all(|value| value.abs() <= 1.0), "三值权重不能越界");
    println!("\n→ 四条断言成立：三值可训练、loss 下降、好过 PTQ、权重不越界");
}
