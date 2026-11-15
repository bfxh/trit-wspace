//! 从开源模型提取 logits：读 safetensors → GPT-2 tiny 前向 → 软标签数据集。
//!
//! 这是蒸馏的核心一步：teacher 的 logits 就是「软标签」，student 学的是它，
//! 而不是硬标签。

#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;
use std::fs;

use trit_wspace::safetensors::{self, Weights};

const DIM: usize = 768;
const LAYERS: usize = 6;
const VOCAB: usize = 50257;

fn matvec(weights: &Weights, x: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
    (0..weights.cols)
        .map(|col| {
            let mut sum = bias.map_or(0.0, |values| values[col]);
            for (row, value) in x.iter().enumerate() {
                sum += value * weights.values[row * weights.cols + col];
            }
            sum
        })
        .collect()
}

fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32]) -> Vec<f32> {
    let count = x.len() as f32;
    let mean = x.iter().sum::<f32>() / count;
    let variance = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / count;
    let std = (variance + 1e-5).sqrt();
    x.iter()
        .enumerate()
        .map(|(i, v)| (v - mean) / std * weight[i] + bias[i])
        .collect()
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044_715 * x * x * x)).tanh())
}

fn softmax(values: &[f32]) -> Vec<f32> {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = values.iter().map(|v| (v - max).exp()).collect();
    let total: f32 = exps.iter().sum();
    exps.iter().map(|v| v / total).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn main() {
    let path = "data/raw/distilgpt2.safetensors";
    let mut w: HashMap<String, Weights> = HashMap::new();
    for info in safetensors::list(path).expect("list") {
        if info.shape.len() > 2 {
            continue;
        }
        let (weights, _) = safetensors::read_weights(path, &info.name).expect("read");
        w.insert(info.name, weights);
    }

    let wte = w.get("transformer.wte.weight").expect("wte");
    let wpe = w.get("transformer.wpe.weight").expect("wpe");
    let ln_f_w = &w.get("transformer.ln_f.weight").expect("ln_f w").values;
    let ln_f_b = &w.get("transformer.ln_f.bias").expect("ln_f b").values;

    // 固定 prompt：token 0..8。
    let tokens: Vec<usize> = (0..8).collect();
    let seq = tokens.len();
    let mut x: Vec<Vec<f32>> = tokens
        .iter()
        .enumerate()
        .map(|(pos, token)| {
            (0..DIM)
                .map(|d| wte.values[token * DIM + d] + wpe.values[pos * DIM + d])
                .collect()
        })
        .collect();

    for layer in 0..LAYERS {
        let get = |name: &str| {
            w.get(&format!("transformer.h.{layer}.{name}"))
                .unwrap_or_else(|| panic!("缺 {name}"))
        };
        let c_attn = get("attn.c_attn.weight");
        let c_attn_b = &get("attn.c_attn.bias").values;
        let c_proj = get("attn.c_proj.weight");
        let c_proj_b = &get("attn.c_proj.bias").values;
        let ln1_w = &get("ln_1.weight").values;
        let ln1_b = &get("ln_1.bias").values;
        let ln2_w = &get("ln_2.weight").values;
        let ln2_b = &get("ln_2.bias").values;
        let c_fc = get("mlp.c_fc.weight");
        let c_fc_b = &get("mlp.c_fc.bias").values;
        let fc_proj = get("mlp.c_proj.weight");
        let fc_proj_b = &get("mlp.c_proj.bias").values;

        // 先算所有位置的 Q/K/V（因果注意力需要全部）。
        let mut qs = Vec::with_capacity(seq);
        let mut ks = Vec::with_capacity(seq);
        let mut vs = Vec::with_capacity(seq);
        for i in 0..seq {
            let a = layer_norm(&x[i], ln1_w, ln1_b);
            let qkv = matvec(c_attn, &a, Some(c_attn_b));
            qs.push(qkv[..DIM].to_vec());
            ks.push(qkv[DIM..2 * DIM].to_vec());
            vs.push(qkv[2 * DIM..].to_vec());
        }

        // 因果注意力。
        let mut attn = Vec::with_capacity(seq);
        for i in 0..seq {
            let scores: Vec<f32> = (0..=i)
                .map(|j| dot(&qs[i], &ks[j]) / (DIM as f32).sqrt())
                .collect();
            let weights = softmax(&scores);
            let mut out = vec![0.0f32; DIM];
            for (j, weight) in weights.iter().enumerate() {
                for d in 0..DIM {
                    out[d] += weight * vs[j][d];
                }
            }
            attn.push(out);
        }

        // 投影 + 残差 + MLP。
        for i in 0..seq {
            let projected = matvec(c_proj, &attn[i], Some(c_proj_b));
            for d in 0..DIM {
                x[i][d] += projected[d];
            }
            let m = layer_norm(&x[i], ln2_w, ln2_b);
            let hidden = matvec(c_fc, &m, Some(c_fc_b));
            let hidden: Vec<f32> = hidden.iter().map(|v| gelu(*v)).collect();
            let ffn = matvec(fc_proj, &hidden, Some(fc_proj_b));
            for d in 0..DIM {
                x[i][d] += ffn[d];
            }
        }
    }

    // 最终 ln + tied embedding 输出。
    let final_x = layer_norm(&x[seq - 1], ln_f_w, ln_f_b);
    let logits: Vec<f32> = (0..VOCAB)
        .map(|token| {
            (0..DIM)
                .map(|d| final_x[d] * wte.values[token * DIM + d])
                .sum()
        })
        .collect();
    let probs = softmax(&logits);

    let mut ranked: Vec<usize> = (0..VOCAB).collect();
    ranked.sort_by(|a, b| probs[*b].total_cmp(&probs[*a]));
    println!("=== teacher 软标签（prompt: 0..8）===");
    let mut out = String::new();
    for token in ranked.iter().take(8) {
        println!("  token {token:>4}｜p = {:.6}", probs[*token]);
        out.push_str(&format!(
            "{{\"token\":{token},\"p\":{:.6}}}\n",
            probs[*token]
        ));
    }
    fs::write("data/raw/distilgpt2_softlabels.jsonl", &out).expect("write");
    println!("  已写 data/raw/distilgpt2_softlabels.jsonl");
}
