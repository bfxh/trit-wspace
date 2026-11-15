//! V0：这批语料到底能不能学？——字符级小模型过拟合实验（第二版）。
//!
//! ## 第一版失败在哪（留在这里当教训）
//!
//! 第一版把**完整 Brief JSON**（约 300 字符）当输入，窗口只有 8：
//! loss 从 6.62 降到 0.30，但生成时会把 JSON 原样复读，再崩成
//! 「我刚刚收到了一个很很的的的很很的…」。原因很明确——
//! 窗口 8 个字符，`<sep>` 一滑出窗口，模型就不知道「该生成句子」了；
//! 大部分训练位置还在学 JSON 结构，真正在学句子的位置很少。
//!
//! ## 第二版改了什么
//!
//! | 项 | 第一版 | 第二版 |
//! |---|---|---|
//! | 输入 | 完整 Brief JSON（~300 字符） | 短读数串（~13 字符）：`s1h0p1a1d0c87` |
//! | 窗口 | 8 | 48（能覆盖读数串 + 整句） |
//! | 解码 | 纯贪心 | 贪心 + 连续三同惩罚 |
//!
//! 判据仍是两条：loss 明显下降；训练集能复现（过拟合的直接证据）。

// 矩阵运算用显式下标比迭代器更清楚；这类循环 clippy 会误报（同 src/learned/gradient.rs）。
#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;
use std::fs;

use serde_json::Value;

const W: usize = 48;
const D: usize = 16;
const H: usize = 48;
const STEPS: usize = 2000;
const BATCH: usize = 2;
const LR: f32 = 0.01;
const MAX_GEN: usize = 40;

const BOS: char = '\u{2}';
const SEP: char = '\u{3}';
const EOS: char = '\u{4}';
const PAD: char = '\u{1}';

struct Pair {
    code: String,
    text: String,
}

/// Brief 压成短读数串：说不说 / 留不留余地 / PAD / 确信度百分数。
fn brief_code(value: &Value) -> String {
    let brief = &value["brief"];
    format!(
        "s{}h{}p{}a{}d{}c{}",
        u8::from(brief["say"].as_bool().unwrap_or(false)),
        u8::from(brief["hedged"].as_bool().unwrap_or(false)),
        brief["pleasure"].as_i64().unwrap_or(0),
        brief["arousal"].as_i64().unwrap_or(0),
        brief["dominance"].as_i64().unwrap_or(0),
        (brief["confidence"].as_f64().unwrap_or(0.0) * 100.0).round() as i64,
    )
}

fn load(path: &str, take: usize) -> Vec<Pair> {
    let raw = fs::read_to_string(path).unwrap_or_else(|_| panic!("读不到 {path}"));
    let mut out = Vec::new();
    for line in raw.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let Ok(value) = serde_json::from_str::<Value>(line) else {
            continue;
        };
        if !value["brief"]["say"].as_bool().unwrap_or(false) {
            continue;
        }
        let text = value["text"].as_str().unwrap_or_default().to_owned();
        if text.is_empty() {
            continue;
        }
        out.push(Pair {
            code: brief_code(&value),
            text,
        });
        if out.len() >= take {
            break;
        }
    }
    out
}

struct Lm {
    vocab: Vec<char>,
    index: HashMap<char, usize>,
    emb: Vec<f32>,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
}

struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    t: f32,
}

impl Adam {
    fn new(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
            t: 0.0,
        }
    }

    fn step(&mut self, params: &mut [f32], grads: &[f32]) {
        self.t += 1.0;
        let (beta1, beta2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let bias1 = 1.0 - beta1.powf(self.t);
        let bias2 = 1.0 - beta2.powf(self.t);
        for i in 0..params.len() {
            self.m[i] = beta1 * self.m[i] + (1.0 - beta1) * grads[i];
            self.v[i] = beta2 * self.v[i] + (1.0 - beta2) * grads[i] * grads[i];
            params[i] -= LR * (self.m[i] / bias1) / ((self.v[i] / bias2).sqrt() + eps);
        }
    }
}

fn xorshift(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    ((*state >> 33) as u32 as f32) / (u32::MAX as f32) * 2.0 - 1.0
}

impl Lm {
    fn new(vocab: Vec<char>) -> Self {
        let v = vocab.len();
        let index = vocab
            .iter()
            .enumerate()
            .map(|(i, ch)| (*ch, i))
            .collect();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut scale = |count: usize| {
            (0..count)
                .map(|_| xorshift(&mut state) * 0.08)
                .collect::<Vec<f32>>()
        };
        let emb = scale(v * D);
        let w1 = scale(H * W * D);
        let b1 = vec![0.0; H];
        let w2 = scale(v * H);
        let b2 = vec![0.0; v];
        Self {
            vocab,
            index,
            emb,
            w1,
            b1,
            w2,
            b2,
        }
    }

    fn len_vocab(&self) -> usize {
        self.vocab.len()
    }

    fn encode(&self, text: &str) -> Vec<usize> {
        text.chars()
            .filter_map(|ch| self.index.get(&ch).copied())
            .collect()
    }

    fn decode(&self, ids: &[usize]) -> String {
        ids.iter().map(|id| self.vocab[*id]).collect()
    }

    fn forward(&self, window: &[usize]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut x = vec![0.0f32; W * D];
        for (pos, id) in window.iter().enumerate() {
            x[pos * D..(pos + 1) * D].copy_from_slice(&self.emb[id * D..(id + 1) * D]);
        }
        let mut h = vec![0.0f32; H];
        for row in 0..H {
            let mut sum = self.b1[row];
            for col in 0..W * D {
                sum += self.w1[row * W * D + col] * x[col];
            }
            h[row] = sum.max(0.0);
        }
        let v = self.len_vocab();
        let mut logits = vec![0.0f32; v];
        for row in 0..v {
            let mut sum = self.b2[row];
            for col in 0..H {
                sum += self.w2[row * H + col] * h[col];
            }
            logits[row] = sum;
        }
        (x, h, logits)
    }

    fn softmax_loss(logits: &[f32], target: usize) -> (f32, Vec<f32>) {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|value| (value - max).exp()).collect();
        let total: f32 = exps.iter().sum();
        let probs: Vec<f32> = exps.iter().map(|value| value / total).collect();
        let loss = -(probs[target].max(1e-9)).ln();
        let mut dlogits = probs;
        dlogits[target] -= 1.0;
        (loss, dlogits)
    }

    fn window_of(seq: &[usize], pad: usize) -> Vec<usize> {
        let start = seq.len().saturating_sub(W);
        let mut window = vec![pad; W];
        for (offset, id) in seq[start..].iter().enumerate() {
            window[W - (seq.len() - start) + offset] = *id;
        }
        window
    }

    /// 贪心解码；连续三同则取次优，避免崩成复读机。
    fn generate(&self, prefix: &[usize], max_len: usize) -> Vec<usize> {
        let pad = *self.index.get(&PAD).expect("缺 PAD");
        let eos = *self.index.get(&EOS).expect("缺 EOS");
        let mut seq = prefix.to_vec();
        for _ in 0..max_len {
            let (_, _, logits) = self.forward(&Self::window_of(&seq, pad));
            let mut ranked: Vec<usize> = (0..logits.len()).collect();
            ranked.sort_by(|left, right| logits[*right].total_cmp(&logits[*left]));
            let repeated = seq.len() >= 2
                && seq[seq.len() - 1] == seq[seq.len() - 2]
                && seq[seq.len() - 1] == ranked[0];
            let best = if repeated {
                ranked.get(1).copied().unwrap_or(ranked[0])
            } else {
                ranked[0]
            };
            if best == eos {
                break;
            }
            seq.push(best);
        }
        seq[prefix.len()..].to_vec()
    }
}

fn main() {
    let mut pairs = load("data/s0.jsonl", 200);
    let take = 300usize.saturating_sub(pairs.len());
    let mut extra = load("data/s1.jsonl", 300);
    extra.drain(..take.min(extra.len()));
    let holdout: Vec<Pair> = extra.into_iter().take(50).collect();
    let mut train = Vec::new();
    train.append(&mut pairs);
    train.extend(load("data/s1.jsonl", 300 - train.len()));

    // 输入不足以区分样本时，「复现」没有意义：只保留 code 唯一的样本，
    // 这样「给定输入 → 确定句子」才成立，过拟合检验才有意义。
    let mut unique: HashMap<String, Pair> = HashMap::new();
    for pair in train.drain(..) {
        unique.entry(pair.code.clone()).or_insert(pair);
    }
    let train: Vec<Pair> = unique.into_values().collect();

    println!("=== V0（第二版）：字符级小模型能不能学 ===");
    println!("  训练 {} 条｜留出 {} 条", train.len(), holdout.len());

    let mut vocab: Vec<char> = vec![PAD, BOS, SEP, EOS];
    let mut seen: HashMap<char, ()> = HashMap::new();
    for pair in &train {
        for ch in pair.code.chars().chain(pair.text.chars()) {
            if seen.insert(ch, ()).is_none() {
                vocab.push(ch);
            }
        }
    }
    let mut lm = Lm::new(vocab);
    println!("  字符表 {} 个｜窗口 {W}｜隐层 {H}", lm.len_vocab());

    let bos = *lm.index.get(&BOS).expect("缺 BOS");
    let sep = *lm.index.get(&SEP).expect("缺 SEP");
    let eos = *lm.index.get(&EOS).expect("缺 EOS");
    let pad = *lm.index.get(&PAD).expect("缺 PAD");
    let sequences: Vec<Vec<usize>> = train
        .iter()
        .map(|pair| {
            let mut seq = vec![bos];
            seq.extend(lm.encode(&pair.code));
            seq.push(sep);
            seq.extend(lm.encode(&pair.text));
            seq.push(eos);
            seq
        })
        .collect();

    let v = lm.len_vocab();
    let mut g_emb = vec![0.0f32; v * D];
    let mut g_w1 = vec![0.0f32; H * W * D];
    let mut g_b1 = vec![0.0f32; H];
    let mut g_w2 = vec![0.0f32; v * H];
    let mut g_b2 = vec![0.0f32; v];
    let mut adam_emb = Adam::new(v * D);
    let mut adam_w1 = Adam::new(H * W * D);
    let mut adam_b1 = Adam::new(H);
    let mut adam_w2 = Adam::new(v * H);
    let mut adam_b2 = Adam::new(v);

    let mut losses: Vec<f32> = Vec::with_capacity(STEPS);
    let mut cursor = 0usize;
    for step in 0..STEPS {
        for buffer in [&mut g_emb, &mut g_w1, &mut g_b1, &mut g_w2, &mut g_b2] {
            for slot in buffer.iter_mut() {
                *slot = 0.0;
            }
        }
        let mut total = 0.0f32;
        let mut count = 0usize;
        for _ in 0..BATCH {
            let seq = &sequences[cursor % sequences.len()];
            cursor += 1;
            for t in 1..seq.len() {
                let window = Lm::window_of(&seq[..t], pad);
                let (x, h, logits) = lm.forward(&window);
                let (loss, dlogits) = Lm::softmax_loss(&logits, seq[t]);
                total += loss;
                count += 1;

                for row in 0..v {
                    g_b2[row] += dlogits[row];
                    for col in 0..H {
                        g_w2[row * H + col] += dlogits[row] * h[col];
                    }
                }
                let mut dh = [0.0f32; H];
                for row in 0..v {
                    for col in 0..H {
                        dh[col] += lm.w2[row * H + col] * dlogits[row];
                    }
                }
                for row in 0..H {
                    if h[row] <= 0.0 {
                        dh[row] = 0.0;
                    }
                    g_b1[row] += dh[row];
                    for col in 0..W * D {
                        g_w1[row * W * D + col] += dh[row] * x[col];
                    }
                }
                let mut dx = vec![0.0f32; W * D];
                for row in 0..H {
                    for col in 0..W * D {
                        dx[col] += lm.w1[row * W * D + col] * dh[row];
                    }
                }
                for (pos, id) in window.iter().enumerate() {
                    for col in 0..D {
                        g_emb[id * D + col] += dx[pos * D + col];
                    }
                }
            }
        }
        let inv = 1.0 / count.max(1) as f32;
        for buffer in [&mut g_emb, &mut g_w1, &mut g_b1, &mut g_w2, &mut g_b2] {
            for slot in buffer.iter_mut() {
                *slot *= inv;
            }
        }
        adam_emb.step(&mut lm.emb, &g_emb);
        adam_w1.step(&mut lm.w1, &g_w1);
        adam_b1.step(&mut lm.b1, &g_b1);
        adam_w2.step(&mut lm.w2, &g_w2);
        adam_b2.step(&mut lm.b2, &g_b2);

        let mean = total / count.max(1) as f32;
        losses.push(mean);
        if step % 250 == 0 || step + 1 == STEPS {
            println!("  第 {:>4} 步｜loss {:.4} nats", step + 1, mean);
        }
    }

    let mut exact = 0usize;
    let mut samples = Vec::new();
    for pair in train.iter().take(50) {
        let mut prefix = vec![bos];
        prefix.extend(lm.encode(&pair.code));
        prefix.push(sep);
        let out = lm.generate(&prefix, MAX_GEN);
        let text = lm.decode(&out);
        if text == pair.text {
            exact += 1;
        }
        if samples.len() < 3 {
            samples.push((pair.text.clone(), text));
        }
    }

    let mut holdout_exact = 0usize;
    for pair in &holdout {
        let mut prefix = vec![bos];
        prefix.extend(lm.encode(&pair.code));
        prefix.push(sep);
        if lm.decode(&lm.generate(&prefix, MAX_GEN)) == pair.text {
            holdout_exact += 1;
        }
    }

    let first = losses[0];
    let last = losses[STEPS - 1];
    println!("\n=== 读数 ===");
    println!(
        "  训练 loss：{first:.4} → {last:.4}（降 {:.1}%）",
        (1.0 - last / first) * 100.0
    );
    let shown = train.len().min(50);
    println!("  训练集 {shown} 条完全复现：{exact}/{shown}");
    println!("  留出集完全复现：{holdout_exact}/{}", holdout.len());
    for (want, got) in &samples {
        println!("    目标：{want}");
        println!("    生成：{got}");
    }

    assert!(last < first * 0.5, "loss 没降下来，模型没学到东西");
    assert!(exact >= 10, "训练集复现太少，过拟合都做不到");
}
