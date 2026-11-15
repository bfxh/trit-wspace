//! 因果注意力字符级模型：把 `voice_*` 的 MLP 换成单头因果自注意力，做同一套对照。
//!
//! ## 为什么要有这一版
//!
//! 前面的 V0–两阶段实验用的都是字符级 MLP（窗口 48、隐层 48）。它能看见历史，
//! 但**没有注意力**：每个位置只能按固定权重看最近 48 个字符，学不到「该看哪里」。
//! 这一版换成带因果掩码的单头注意力，其余（数据、验收、解码、指标）全部不变，
//! 只比较「结构」这一项。
//!
//! ## 结构
//!
//! ```text
//! 字符 embedding(D) → Q/K/V 投影 → 因果 softmax 注意力 → 残差 → ReLU(H) → 字符表
//! ```
//!
//! 单头、无 LayerNorm、残差保留——刻意的精简版，先把「注意力有没有用」问清楚，
//! 不引入训练不稳定因素。
//!
//! ## 判据
//!
//! 同一套：验收 C1–C6、句长 JS、标点 L1、批次重复率。对照对象是 §11.10 的
//! 单阶段多标签+意图（重复率 81%）。

// 矩阵运算用显式下标比迭代器更清楚；这类循环 clippy 会误报。
#![allow(clippy::needless_range_loop)]
#![allow(dead_code)]

use std::collections::HashMap;
use std::fs;

use serde_json::Value;
use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::voice::{Brief, audit, describe};

const W: usize = 48;
const D: usize = 24;
const H: usize = 64;
const STEPS: usize = 20000;
const LR: f32 = 0.01;
const MAX_GEN: usize = 40;
const VALID: usize = 500;

const BOS: char = '\u{2}';
const SEP: char = '\u{3}';
const EOS: char = '\u{4}';
const PAD: char = '\u{1}';

struct Pair {
    brief: Brief,
    code: String,
    text: String,
}

fn trit(value: Option<&Value>) -> Trit {
    match value.and_then(Value::as_i64).unwrap_or(0) {
        1 => Trit::Pos,
        -1 => Trit::Neg,
        _ => Trit::Zero,
    }
}

fn brief_from(value: &Value) -> Brief {
    let brief = &value["brief"];
    let affect = Affect::new(
        trit(brief.get("pleasure")),
        trit(brief.get("arousal")),
        trit(brief.get("dominance")),
    );
    Brief {
        say: brief["say"].as_bool().unwrap_or(false),
        hedged: brief["hedged"].as_bool().unwrap_or(false),
        salience: brief["salience"].as_f64().unwrap_or(0.0),
        confidence: brief["confidence"].as_f64().unwrap_or(0.0),
        affect,
        active: Vec::new(),
        ambivalence: brief["ambivalence"].as_f64().unwrap_or(0.0),
        why: Vec::new(),
        draft: Some(format!("我现在{}。", describe(affect))),
    }
}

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

fn load(path: &str) -> Vec<Pair> {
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
        // 2 字线索：句子前 2 个非标点字符，与 voice_hint 的 MLP 版一致。
        let hint: String = text
            .chars()
            .filter(|ch| !"，。！？、,.!?".contains(*ch))
            .take(2)
            .collect();
        out.push(Pair {
            brief: brief_from(&value),
            code: format!("{}|{hint}", brief_code(&value)),
            text,
        });
    }
    out
}

/// 因果注意力字符级模型。
#[derive(Clone)]
struct Attn {
    vocab: Vec<char>,
    index: HashMap<char, usize>,
    emb: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
}

/// 一组梯度（把梯度计算带出来，供数值检查对照）。
struct Grads {
    emb: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    loss: f32,
}

struct Cache {
    x: Vec<Vec<f32>>,
    q: Vec<Vec<f32>>,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    attn: Vec<Vec<f32>>,
    ctx: Vec<Vec<f32>>,
    r: Vec<Vec<f32>>,
    h: Vec<Vec<f32>>,
    logits: Vec<Vec<f32>>,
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

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

impl Attn {
    fn new(vocab: Vec<char>) -> Self {
        let v = vocab.len();
        let index = vocab.iter().enumerate().map(|(i, ch)| (*ch, i)).collect();
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut scale = |count: usize| {
            (0..count)
                .map(|_| xorshift(&mut state) * 0.1)
                .collect::<Vec<f32>>()
        };
        Self {
            vocab,
            index,
            emb: scale(v * D),
            wq: scale(D * D),
            wk: scale(D * D),
            wv: scale(D * D),
            w1: scale(H * D),
            b1: vec![1.0; H],
            w2: scale(v * H),
            b2: vec![0.0; v],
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

    fn project(&self, w: &[f32], x: &[f32]) -> Vec<f32> {
        (0..D)
            .map(|row| dot(&w[row * D..(row + 1) * D], x))
            .collect()
    }

    /// 前向：对窗口内每个位置做因果注意力。
    fn forward(&self, ids: &[usize]) -> Cache {
        let n = ids.len();
        let mut x = Vec::with_capacity(n);
        let mut q = Vec::with_capacity(n);
        let mut k = Vec::with_capacity(n);
        let mut v = Vec::with_capacity(n);
        let mut attn = Vec::with_capacity(n);
        let mut ctx = Vec::with_capacity(n);
        let mut r = Vec::with_capacity(n);
        let mut h = Vec::with_capacity(n);
        let mut logits = Vec::with_capacity(n);
        let scale = (D as f32).sqrt();

        for i in 0..n {
            let xi = self.emb[ids[i] * D..(ids[i] + 1) * D].to_vec();
            let qi = self.project(&self.wq, &xi);
            let ki = self.project(&self.wk, &xi);
            let vi = self.project(&self.wv, &xi);
            x.push(xi.clone());
            q.push(qi.clone());
            k.push(ki.clone());
            v.push(vi.clone());

            // 因果：只看 j <= i。
            let scores: Vec<f32> = (0..=i).map(|j| dot(&qi, &k[j]) / scale).collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f32 = exps.iter().sum();
            let weights: Vec<f32> = exps.iter().map(|e| e / total).collect();

            let mut ci = vec![0.0f32; D];
            for (j, weight) in weights.iter().enumerate() {
                for d in 0..D {
                    ci[d] += weight * v[j][d];
                }
            }
            let ri: Vec<f32> = (0..D).map(|d| ci[d] + xi[d]).collect();
            let hi: Vec<f32> = (0..H)
                .map(|row| {
                    let mut sum = self.b1[row];
                    for (d, value) in ri.iter().enumerate() {
                        sum += self.w1[row * D + d] * value;
                    }
                    sum.max(0.0)
                })
                .collect();
            let li: Vec<f32> = (0..self.len_vocab())
                .map(|row| {
                    let mut sum = self.b2[row];
                    for (col, value) in hi.iter().enumerate() {
                        sum += self.w2[row * H + col] * value;
                    }
                    sum
                })
                .collect();

            attn.push(weights);
            ctx.push(ci);
            r.push(ri);
            h.push(hi);
            logits.push(li);
        }

        Cache {
            x,
            q,
            k,
            v,
            attn,
            ctx: ctx.clone(),
            r,
            h,
            logits,
        }
    }

    /// 计算一个序列的梯度（不更新参数）——数值检查要用同一份解析梯度。
    fn gradients(&self, ids: &[usize]) -> Grads {
        let cache = self.forward(ids);
        let n = ids.len();
        let v = self.len_vocab();
        let scale = (D as f32).sqrt();

        let mut g_emb = vec![0.0f32; v * D];
        let mut g_wq = vec![0.0f32; D * D];
        let mut g_wk = vec![0.0f32; D * D];
        let mut g_wv = vec![0.0f32; D * D];
        let mut g_w1 = vec![0.0f32; H * D];
        let mut g_b1 = vec![0.0f32; H];
        let mut g_w2 = vec![0.0f32; v * H];
        let mut g_b2 = vec![0.0f32; v];
        let mut total = 0.0f32;
        let mut count = 0usize;

        let mut dx = vec![vec![0.0f32; D]; n];
        let mut dq_all = vec![vec![0.0f32; D]; n];
        let mut dk_all = vec![vec![0.0f32; D]; n];
        let mut dv_all = vec![vec![0.0f32; D]; n];

        for i in 1..n {
            let logits = &cache.logits[i];
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = logits.iter().map(|x| (x - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let mut probs: Vec<f32> = exps.iter().map(|e| e / sum).collect();
            total -= probs[ids[i]].max(1e-9).ln();
            count += 1;
            probs[ids[i]] -= 1.0;

            for row in 0..v {
                let g = probs[row];
                g_b2[row] += g;
                for col in 0..H {
                    g_w2[row * H + col] += g * cache.h[i][col];
                }
            }
            let mut dh = vec![0.0f32; H];
            for row in 0..v {
                let g = probs[row];
                for col in 0..H {
                    dh[col] += self.w2[row * H + col] * g;
                }
            }
            let mut dr = vec![0.0f32; D];
            for row in 0..H {
                let g = if cache.h[i][row] > 0.0 { dh[row] } else { 0.0 };
                g_b1[row] += g;
                for col in 0..D {
                    g_w1[row * D + col] += g * cache.r[i][col];
                }
                for col in 0..D {
                    dr[col] += self.w1[row * D + col] * g;
                }
            }
            for d in 0..D {
                dx[i][d] += dr[d];
            }
            let mut dattn = vec![0.0f32; i + 1];
            for (j, weight) in cache.attn[i].iter().enumerate() {
                for d in 0..D {
                    dv_all[j][d] += weight * dr[d];
                }
                dattn[j] = dot(&dr, &cache.v[j]);
            }
            let weighted: f32 = dattn.iter().zip(&cache.attn[i]).map(|(d, a)| d * a).sum();
            for j in 0..=i {
                let ds = cache.attn[i][j] * (dattn[j] - weighted);
                let g = ds / scale;
                for d in 0..D {
                    dq_all[i][d] += g * cache.k[j][d];
                    dk_all[j][d] += g * cache.q[i][d];
                }
            }
        }
        if count == 0 {
            return Grads {
                emb: g_emb,
                wq: g_wq,
                wk: g_wk,
                wv: g_wv,
                w1: g_w1,
                b1: g_b1,
                w2: g_w2,
                b2: g_b2,
                loss: 0.0,
            };
        }

        for i in 0..n {
            for row in 0..D {
                for col in 0..D {
                    g_wq[row * D + col] += dq_all[i][row] * cache.x[i][col];
                    g_wk[row * D + col] += dk_all[i][row] * cache.x[i][col];
                    g_wv[row * D + col] += dv_all[i][row] * cache.x[i][col];
                }
            }
            for d in 0..D {
                for row in 0..D {
                    dx[i][d] += self.wq[row * D + d] * dq_all[i][row];
                    dx[i][d] += self.wk[row * D + d] * dk_all[i][row];
                    dx[i][d] += self.wv[row * D + d] * dv_all[i][row];
                }
            }
        }

        for (i, id) in ids.iter().enumerate() {
            for d in 0..D {
                g_emb[id * D + d] += dx[i][d];
            }
        }

        Grads {
            emb: g_emb,
            wq: g_wq,
            wk: g_wk,
            wv: g_wv,
            w1: g_w1,
            b1: g_b1,
            w2: g_w2,
            b2: g_b2,
            loss: total / count as f32,
        }
    }

    /// 训练一步：算梯度并更新参数。
    fn train_sequence(&mut self, ids: &[usize], opt: &mut Opt) -> f32 {
        let g = self.gradients(ids);
        opt.apply(
            self, &g.emb, &g.wq, &g.wk, &g.wv, &g.w1, &g.b1, &g.w2, &g.b2,
        );
        g.loss
    }

    /// 只算 loss（数值梯度用）。
    fn loss_of(&self, ids: &[usize]) -> f32 {
        let cache = self.forward(ids);
        let mut total = 0.0f32;
        for i in 1..ids.len() {
            let logits = &cache.logits[i];
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = logits.iter().map(|x| (x - max).exp()).sum();
            total -= ((logits[ids[i]] - max).exp() / sum).max(1e-9).ln();
        }
        total / (ids.len().saturating_sub(1)).max(1) as f32
    }

    /// 数值梯度检查：对几个代表性参数扰动 ±ε，和解析梯度比。
    fn grad_check(&self, ids: &[usize]) -> Vec<(&'static str, f32, f32)> {
        let g = self.gradients(ids);
        let eps = 1e-3;
        let index = ids[0] * D;
        {
            let mut plus = self.clone();
            plus.emb[index] = self.emb[index] + eps;
            let mut minus = self.clone();
            minus.emb[index] = self.emb[index] - eps;
            println!(
                "  [gdbg] index={index} base={:.8} loss+={:.10} loss-={:.10} analytic={:.8}",
                self.emb[index],
                plus.loss_of(ids),
                minus.loss_of(ids),
                g.emb[index]
            );
            let cache = self.forward(ids);
            let v0: f32 = cache.v[0].iter().map(|x| x.abs()).sum();
            let ctx1: f32 = cache.ctx[1].iter().map(|x| x.abs()).sum();
            let r1: f32 = cache.r[1].iter().map(|x| x.abs()).sum();
            let h1: f32 = cache.h[1].iter().map(|x| x.abs()).sum();
            println!(
                "  [gdbg2] attn[1][0]={:.6} |v0|={:.6} |ctx1|={:.6} |r1|={:.6} |h1|={:.6}",
                cache.attn[1][0], v0, ctx1, r1, h1
            );
        }
        vec![
            (
                "emb",
                g.emb[index],
                numeric_grad(self, ids, self.emb[index], |m, v| m.emb[index] = v, eps),
            ),
            (
                "wq",
                g.wq[0],
                numeric_grad(self, ids, self.wq[0], |m, v| m.wq[0] = v, eps),
            ),
            (
                "wk",
                g.wk[0],
                numeric_grad(self, ids, self.wk[0], |m, v| m.wk[0] = v, eps),
            ),
            (
                "wv",
                g.wv[0],
                numeric_grad(self, ids, self.wv[0], |m, v| m.wv[0] = v, eps),
            ),
            (
                "w1",
                g.w1[0],
                numeric_grad(self, ids, self.w1[0], |m, v| m.w1[0] = v, eps),
            ),
            (
                "w2",
                g.w2[0],
                numeric_grad(self, ids, self.w2[0], |m, v| m.w2[0] = v, eps),
            ),
        ]
    }

    /// 贪心生成（带连续重复惩罚）。
    fn generate(&self, prefix: &[usize], max_len: usize) -> Vec<usize> {
        let eos = *self.index.get(&EOS).expect("缺 EOS");
        let mut seq = prefix.to_vec();
        for _ in 0..max_len {
            // 不补 pad：训练用的是完整序列（无 pad），生成必须与之一致。
            let start = seq.len().saturating_sub(W);
            let window: Vec<usize> = seq[start..].to_vec();
            let cache = self.forward(&window);
            let logits = &cache.logits[window.len() - 1];
            let mut ranked: Vec<usize> = (0..logits.len()).collect();
            ranked.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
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

/// 一组参数更新的容器（把 Adam 状态集中，避免手写 8 份）。
/// 数值梯度：扰动 ±ε，用 loss 差商近似。
fn numeric_grad<F: Fn(&mut Attn, f32)>(
    model: &Attn,
    ids: &[usize],
    base: f32,
    set: F,
    eps: f32,
) -> f32 {
    let mut plus = model.clone();
    set(&mut plus, base + eps);
    let mut minus = model.clone();
    set(&mut minus, base - eps);
    (plus.loss_of(ids) - minus.loss_of(ids)) / (2.0 * eps)
}

struct Opt {
    emb: Adam,
    wq: Adam,
    wk: Adam,
    wv: Adam,
    w1: Adam,
    b1: Adam,
    w2: Adam,
    b2: Adam,
}

impl Opt {
    fn new(model: &Attn) -> Self {
        Self {
            emb: Adam::new(model.emb.len()),
            wq: Adam::new(model.wq.len()),
            wk: Adam::new(model.wk.len()),
            wv: Adam::new(model.wv.len()),
            w1: Adam::new(model.w1.len()),
            b1: Adam::new(model.b1.len()),
            w2: Adam::new(model.w2.len()),
            b2: Adam::new(model.b2.len()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply(
        &mut self,
        model: &mut Attn,
        g_emb: &[f32],
        g_wq: &[f32],
        g_wk: &[f32],
        g_wv: &[f32],
        g_w1: &[f32],
        g_b1: &[f32],
        g_w2: &[f32],
        g_b2: &[f32],
    ) {
        self.emb.step(&mut model.emb, g_emb);
        self.wq.step(&mut model.wq, g_wq);
        self.wk.step(&mut model.wk, g_wk);
        self.wv.step(&mut model.wv, g_wv);
        self.w1.step(&mut model.w1, g_w1);
        self.b1.step(&mut model.b1, g_b1);
        self.w2.step(&mut model.w2, g_w2);
        self.b2.step(&mut model.b2, g_b2);
    }
}

fn length_distribution(texts: &[String]) -> Vec<f64> {
    let mut buckets = [0.0f64; 7];
    for text in texts {
        let bucket = match text.chars().count() {
            0..=5 => 0,
            6..=10 => 1,
            11..=15 => 2,
            16..=20 => 3,
            21..=30 => 4,
            31..=40 => 5,
            _ => 6,
        };
        buckets[bucket] += 1.0;
    }
    let total = texts.len().max(1) as f64;
    buckets.iter().map(|v| v / total).collect()
}

fn punctuation_rates(texts: &[String]) -> Vec<f64> {
    let mut counts = [0.0f64; 4];
    let mut total = 0.0f64;
    for text in texts {
        for ch in text.chars() {
            let slot = match ch {
                '，' | ',' => Some(0),
                '。' | '.' => Some(1),
                '？' | '?' => Some(2),
                '！' | '!' => Some(3),
                _ => None,
            };
            if let Some(index) = slot {
                counts[index] += 1.0;
                total += 1.0;
            }
        }
    }
    if total == 0.0 {
        return vec![0.0; 4];
    }
    counts.iter().map(|v| v / total).collect()
}

fn js_divergence(left: &[f64], right: &[f64]) -> f64 {
    let mid: Vec<f64> = left.iter().zip(right).map(|(a, b)| (a + b) / 2.0).collect();
    let kl = |a: &[f64], b: &[f64]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| {
                if *x > 0.0 && *y > 0.0 {
                    x * (x / y).ln()
                } else {
                    0.0
                }
            })
            .sum()
    };
    (kl(left, &mid) + kl(right, &mid)) / 2.0
}

fn l1(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| (a - b).abs()).sum()
}

fn duplicate_rate(texts: &[String]) -> f64 {
    if texts.is_empty() {
        return 0.0;
    }
    let mut seen: HashMap<&str, usize> = HashMap::new();
    for text in texts {
        *seen.entry(text.as_str()).or_insert(0) += 1;
    }
    let repeats: usize = seen
        .values()
        .filter(|count| **count > 1)
        .map(|count| count - 1)
        .sum();
    repeats as f64 / texts.len() as f64
}

fn main() {
    let pairs = load("data/s1.jsonl");
    let split = pairs.len().saturating_sub(VALID);
    let (train_pairs, valid) = pairs.split_at(split);
    assert!(!valid.is_empty(), "没有验证样本");

    println!("=== ATTN：因果注意力字符级模型（对照 MLP 版）===");
    println!(
        "  训练 {} 条｜验证 {} 条｜窗口 {W}｜维 {D}｜隐层 {H}",
        train_pairs.len(),
        valid.len()
    );

    let mut vocab: Vec<char> = vec![PAD, BOS, SEP, EOS];
    let mut seen: HashMap<char, ()> = HashMap::new();
    for pair in train_pairs {
        for ch in pair.code.chars().chain(pair.text.chars()) {
            if seen.insert(ch, ()).is_none() {
                vocab.push(ch);
            }
        }
    }

    let mut model = Attn::new(vocab);
    let mut opt = Opt::new(&model);
    println!("  字符表 {} 个", model.len_vocab());

    let bos = *model.index.get(&BOS).expect("缺 BOS");
    let sep = *model.index.get(&SEP).expect("缺 SEP");
    let eos = *model.index.get(&EOS).expect("缺 EOS");
    let sequences: Vec<Vec<usize>> = train_pairs
        .iter()
        .map(|pair| {
            let mut seq = vec![bos];
            seq.extend(model.encode(&pair.code));
            seq.push(sep);
            seq.extend(model.encode(&pair.text));
            seq.push(eos);
            seq
        })
        .collect();

    // 自检：用只含序列字符的小字符表过拟合，排除大输出层带来的训练不足。
    {
        let short: Vec<usize> = sequences[0].iter().take(20).copied().collect();
        let mut small_vocab: Vec<char> = vec![PAD, BOS, SEP, EOS];
        let mut seen_small: HashMap<char, ()> = HashMap::new();
        for id in &short {
            let ch = model.vocab[*id];
            if seen_small.insert(ch, ()).is_none() {
                small_vocab.push(ch);
            }
        }
        let mut probe = Attn::new(small_vocab);
        let short_ids: Vec<usize> = short
            .iter()
            .map(|id| *probe.index.get(&model.vocab[*id]).expect("字符不在小表"))
            .collect();
        let mut probe_opt = Opt::new(&probe);
        for _ in 0..5000 {
            probe.train_sequence(&short_ids, &mut probe_opt);
        }
        let probe_loss = probe.train_sequence(&short_ids, &mut probe_opt);
        println!(
            "  自检（小字符表 {} 个）：单序列 20 字符过拟合 loss {probe_loss:.4}（应 < 0.2）",
            probe.len_vocab()
        );
        if probe_loss >= 0.5 {
            println!("  ⚠ 自检未通过（{probe_loss:.4} ≥ 0.5），看下面的数值梯度检查");
        }
    }

    // 数值梯度检查：定位解析梯度错在哪一项。
    {
        let short: Vec<usize> = sequences[0].iter().take(6).copied().collect();
        let g = model.gradients(&short);
        println!(
            "\n  [debug] seq0.len()={} short.len()={} g.loss={:.4} loss_of={:.4}",
            sequences[0].len(),
            short.len(),
            g.loss,
            model.loss_of(&short)
        );
        println!("  数值梯度检查（解析 vs 数值）：");
        for (name, analytic, numeric) in model.grad_check(&short) {
            let diff = (analytic - numeric).abs() / numeric.abs().max(1e-3);
            let flag = if diff > 0.05 { " ← 不一致" } else { "" };
            println!(
                "    {name}: 解析 {analytic:+.6}｜数值 {numeric:+.6}｜相对误差 {diff:.3}{flag}"
            );
        }
    }

    let mut first = 0.0f32;
    let mut last = 0.0f32;
    for step in 0..STEPS {
        let seq = &sequences[step % sequences.len()];

        let loss = model.train_sequence(seq, &mut opt);
        if step == 0 {
            first = loss;
        }
        last = loss;
        if step % 500 == 0 || step + 1 == STEPS {
            println!("  第 {:>4} 步｜loss {:.4} nats", step + 1, loss);
        }
    }

    // 验证集：逐条生成 → 验收 + 机器指标。
    let mut passed = 0usize;
    let mut by_code: HashMap<&'static str, usize> = HashMap::new();
    let mut generated: Vec<String> = Vec::new();
    let mut samples = Vec::new();
    for pair in valid {
        let mut prefix = vec![bos];
        for ch in pair.code.chars() {
            if let Some(id) = model.index.get(&ch) {
                prefix.push(*id);
            }
        }
        prefix.push(sep);
        let text = model.decode(&model.generate(&prefix, MAX_GEN));
        let issues = audit(&pair.brief, Some(&text));
        generated.push(text.clone());
        if issues.is_empty() {
            passed += 1;
        } else {
            for issue in &issues {
                *by_code.entry(issue.code).or_insert(0) += 1;
            }
        }
        if samples.len() < 3 {
            samples.push((pair.text.clone(), text, issues));
        }
    }

    let reference: Vec<String> = valid.iter().map(|pair| pair.text.clone()).collect();
    let ref_len = length_distribution(&reference);
    let ref_punct = punctuation_rates(&reference);

    println!("\n=== 读数 ===");
    println!("  训练 loss：{first:.4} → {last:.4}");
    println!(
        "  验收通过：{passed}/{}（{:.1}%）｜句长 JS {:.3}｜标点 L1 {:.3}｜重复率 {:.1}%",
        valid.len(),
        passed as f64 / valid.len().max(1) as f64 * 100.0,
        js_divergence(&ref_len, &length_distribution(&generated)),
        l1(&ref_punct, &punctuation_rates(&generated)),
        duplicate_rate(&generated) * 100.0
    );
    let mut codes: Vec<&&str> = by_code.keys().collect();
    codes.sort();
    for code in codes {
        println!("  {code} 失败 {} 次", by_code[code]);
    }
    for (want, got, issues) in &samples {
        println!("    目标：{want}");
        println!("    生成：{got}");
        println!("    违规：{issues:?}");
    }

    println!("\n→ 对照：MLP（多标签+意图）重复率 81%（§11.10）｜因果注意力（本节）");
}
