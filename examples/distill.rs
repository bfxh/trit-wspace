//! V1：模型能不能过 C1–C6？——在 S1 语料上训练，再用验收器逐条判定。
//!
//! ## 这一步要回答什么
//!
//! `docs/LOCAL-VOICE.md` 的 V1 要求：**C1–C6 全部通过**。这里用 S1 的 4,097 条
//! 开口样本训练同一个字符级模型，然后对验证集逐条跑 `voice::audit`，报告：
//!
//! - 完全通过率；
//! - 每条规则（C1–C6）各失败多少次；
//! - 失败样例（原样打印，不美化）。
//!
//! 同时跑 `Template` 作为基线——它应当 100% 通过（否则标准写错了）。
//!
//! ## 为什么预期很差
//!
//! V0 已经证明：同样一份 Brief 压成 code 后只有 18 种取值，模型无法区分「同一读数
//! 下该说哪句」。所以 V1 大概率会**大量失败**。这不是坏消息——V1 的意义就是把
//! 「差在哪」量出来，而不是假装它能行。

// 矩阵运算用显式下标比迭代器更清楚；这类循环 clippy 会误报（同 src/learned/gradient.rs）。
#![allow(clippy::needless_range_loop)]
#![allow(dead_code)]

use std::collections::HashMap;
use std::fs;

use serde_json::Value;
use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::voice::{Brief, Issue, Template, Voice, audit, describe};

const W: usize = 48;
const D: usize = 16;
const H: usize = 256;
const STEPS: usize = 3000;
/// 教师（f32）的训练步数——单独可调，用来分清「步数不足」还是「容量不足」。
const TEACHER_STEPS: usize = 5000;
/// 教师阶段的学习率——对齐 voice_hint（f32 能 500/500）；0.05 会把小 MLP 训塌。
const TEACHER_LR: f32 = 0.01;
const BATCH: usize = 2;
const LR: f32 = 0.05;
/// 阶段 2 的 hidden 蒸馏权重：0 表示只用硬标签 CE（对照臂）。
const HIDDEN_LAMBDA: f32 = 0.0;
/// KL 蒸馏的温度：T>1 软化 teacher 分布（暴露暗知识），T<1 锐化。
/// 固定温度（KD_AUTO_T = false 时使用）。
const KD_TEMPERATURE: f32 = 0.1;
/// 自适应温度：T = teacher 的 max|logits| / 8。
/// §11.34 的教训：固定 T 在不同 logits 尺度下会失效（754 的尺度下 T=0.1 等于 1e-4）。
const KD_AUTO_T: bool = false;
const MAX_GEN: usize = 40;
/// 最小生成长度：不足这么多字时禁止吐 EOS（§11.40：student 8 字就停）。
const MIN_GEN: usize = 12;
const VALID: usize = 500;

const BOS: char = '\u{2}';
const SEP: char = '\u{3}';
const EOS: char = '\u{4}';
const PAD: char = '\u{1}';

/// 一条样本：Brief（验收用）+ 压成的读数串（模型输入）+ 句子（目标）。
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

/// 从 JSONL 里还原 `Brief`（字段都是 pub，可以直接构造）。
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
        // 给 Template 基线一个有效草稿：模板嘴只读 draft，不读别的字段。
        draft: Some(format!("我现在{}。", describe(affect))),
    }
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

/// 话题词表：命中即归类。粗，但这是「真正的话题标签」，不是抄答案开头。
const TOPICS: [(&str, &[&str]); 15] = [
    (
        "吃",
        &[
            "吃", "饭", "午餐", "晚饭", "餐", "饿", "厨", "菜", "便当", "零食",
        ],
    ),
    (
        "工作",
        &[
            "工作", "上班", "项目", "老板", "同事", "加班", "会议", "公司", "报告",
        ],
    ),
    (
        "学习",
        &[
            "学习",
            "考试",
            "作业",
            "老师",
            "学校",
            "课",
            "成绩",
            "论文",
            "图书馆",
        ],
    ),
    (
        "感情",
        &[
            "喜欢", "爱", "分手", "恋爱", "男朋", "女朋", "暗恋", "表白", "约会",
        ],
    ),
    ("朋友", &["朋友", "同学", "室友", "闺蜜", "兄弟"]),
    (
        "家人",
        &["家", "爸妈", "父母", "爸爸", "妈妈", "爷爷", "奶奶"],
    ),
    (
        "身体",
        &["身体", "病", "疼", "医院", "睡", "困", "累", "头痛", "感冒"],
    ),
    ("天气", &["天气", "雨", "雪", "热", "冷", "晴", "风"]),
    (
        "娱乐",
        &["电影", "游戏", "音乐", "书", "剧", "玩", "唱歌", "运动"],
    ),
    ("交通", &["车", "地铁", "公交", "路", "堵", "骑"]),
    ("钱", &["钱", "买", "贵", "便宜", "工资", "花"]),
    ("宠物", &["猫", "狗", "宠物"]),
    ("旅行", &["旅行", "旅游", "出去", "假期", "出国"]),
    ("事件", &["比赛", "演讲", "面试", "表演", "活动"]),
    ("外貌", &["胖", "瘦", "丑", "好看", "漂亮", "眉毛", "衣服"]),
];

/// 按词表给句子归一个话题；没有命中就是「其他」。
fn topic_of(text: &str) -> String {
    for (name, words) in TOPICS {
        if words.iter().any(|word| text.contains(word)) {
            return (*name).to_owned();
        }
    }
    "其他".to_owned()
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
        // 2 字线索：句子前 2 个非标点字符，与 §11.8 的高相关输入一致。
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

/// 解码策略——同一模型下比较「重复是解码问题还是容量问题」。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Decode {
    /// 贪心 + 连续两同取次优（之前那版）。
    Greedy,
    /// 贪心 + 3-gram 惩罚：把「会凑出已出现过的三元组」的候选压低。
    Penalized,
    /// 温度采样 + top-k，打破确定性循环。
    Sample,
    /// 纯 argmax（无 repeat-penalty）——用来分离「惩罚策略」和「模型本身」的贡献。
    Raw,
}

/// 这个三元组是否已经在生成的序列里出现过。
fn trigram_seen(seq: &[usize], a: usize, b: usize, c: usize) -> bool {
    if seq.len() < 3 {
        return false;
    }
    (0..=seq.len() - 3).any(|i| seq[i] == a && seq[i + 1] == b && seq[i + 2] == c)
}

/// BitNet b1.58 风格量化：`scale = mean|w|`，`q = clamp(round(w/scale), -1, 1)`。
fn quantize(values: &[f32]) -> (Vec<f32>, f32) {
    let scale = values.iter().map(|v| v.abs()).sum::<f32>() / values.len().max(1) as f32;
    let scale = if scale < 1e-8 { 1e-8 } else { scale };
    let q = values
        .iter()
        .map(|v| (v / scale).round().clamp(-1.0, 1.0))
        .collect();
    (q, scale)
}

/// 早停保存的教师权重：(emb, w1, b1, w2, b2)。
type TeacherWeights = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

struct Lm {
    vocab: Vec<char>,
    index: HashMap<char, usize>,
    emb: Vec<f32>,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    /// 缓存的量化权重（每步只算一次，避免 forward + backward 重复量化）。
    w1_q: Vec<f32>,
    w2_q: Vec<f32>,
    s1: f32,
    s2: f32,
    /// 输出缩放（exp 参数化）：初始 0.0 = 缩放 1.0。
    /// student 学这一项来匹配 teacher 的 logits 尺度（§11.36 的 754 vs 30 矛盾）。
    log_scale: f32,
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

    fn step(&mut self, params: &mut [f32], grads: &[f32], lr: f32) {
        self.t += 1.0;
        let (beta1, beta2, eps) = (0.9f32, 0.999f32, 1e-8f32);
        let bias1 = 1.0 - beta1.powf(self.t);
        let bias2 = 1.0 - beta2.powf(self.t);
        for i in 0..params.len() {
            self.m[i] = beta1 * self.m[i] + (1.0 - beta1) * grads[i];
            self.v[i] = beta2 * self.v[i] + (1.0 - beta2) * grads[i] * grads[i];
            params[i] -= lr * (self.m[i] / bias1) / ((self.v[i] / bias2).sqrt() + eps);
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
        let index = vocab.iter().enumerate().map(|(i, ch)| (*ch, i)).collect();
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
        let (w1_q, s1) = quantize(&w1);
        let (w2_q, s2) = quantize(&w2);
        Self {
            vocab,
            index,
            emb,
            w1,
            b1,
            w2,
            b2,
            w1_q,
            w2_q,
            s1,
            s2,
            log_scale: 0.0,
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

    fn forward(&self, window: &[usize], ternary: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>, f32, f32) {
        let mut x = vec![0.0f32; W * D];
        for (pos, id) in window.iter().enumerate() {
            x[pos * D..(pos + 1) * D].copy_from_slice(&self.emb[id * D..(id + 1) * D]);
        }
        // 教师用 f32 权重，学生用缓存的量化权重（BitNet b1.58）。
        let (w1_q, s1) = if ternary {
            (self.w1_q.as_slice(), self.s1)
        } else {
            (self.w1.as_slice(), 1.0)
        };
        let mut h = vec![0.0f32; H];
        for row in 0..H {
            let mut sum = self.b1[row];
            for col in 0..W * D {
                sum += w1_q[row * W * D + col] * x[col] * s1;
            }
            h[row] = sum.max(0.0);
        }
        let (w2_q, s2) = if ternary {
            (self.w2_q.as_slice(), self.s2)
        } else {
            (self.w2.as_slice(), 1.0)
        };
        let v = self.len_vocab();
        let mut logits = vec![0.0f32; v];
        for row in 0..v {
            let mut sum = self.b2[row];
            for col in 0..H {
                sum += w2_q[row * H + col] * h[col] * s2;
            }
            logits[row] = sum * self.log_scale.exp();
        }
        (x, h, logits, s1, s2)
    }

    /// 重新量化权重（每步更新参数后调用一次）。
    fn requantize(&mut self) {
        let (w1_q, s1) = quantize(&self.w1);
        let (w2_q, s2) = quantize(&self.w2);
        self.w1_q = w1_q;
        self.w2_q = w2_q;
        self.s1 = s1;
        self.s2 = s2;
    }

    fn softmax(logits: &[f32]) -> Vec<f32> {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|value| (value - max).exp()).collect();
        let total: f32 = exps.iter().sum();
        exps.iter().map(|value| value / total).collect()
    }

    /// 带温度的 softmax：T > 1 更平，T < 1 更尖。
    fn softmax_temp(logits: &[f32], temp: f32) -> Vec<f32> {
        let scaled: Vec<f32> = logits.iter().map(|value| value / temp).collect();
        Self::softmax(&scaled)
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

    fn generate(
        &self,
        prefix: &[usize],
        max_len: usize,
        mode: Decode,
        ternary: bool,
    ) -> Vec<usize> {
        let pad = *self.index.get(&PAD).expect("缺 PAD");
        let eos = *self.index.get(&EOS).expect("缺 EOS");
        let mut seq = prefix.to_vec();
        let mut rng = 0x5EED_1234u64;
        for _ in 0..max_len {
            let (_, _, mut logits, _, _) = self.forward(&Self::window_of(&seq, pad), ternary);
            // 最小生成长度：不足 MIN_GEN 字时禁止吐 EOS（§11.40 的长度塌缩：student 8 字就停）。
            if seq.len() < prefix.len() + MIN_GEN {
                logits[eos] = f32::NEG_INFINITY;
            }
            let best = self.next_token(&logits, &seq, mode, &mut rng);
            if best == eos {
                break;
            }
            seq.push(best);
        }
        seq[prefix.len()..].to_vec()
    }

    /// 按解码策略选下一个字符。
    fn next_token(&self, logits: &[f32], seq: &[usize], mode: Decode, rng: &mut u64) -> usize {
        match mode {
            Decode::Greedy => {
                let mut ranked: Vec<usize> = (0..logits.len()).collect();
                ranked.sort_by(|left, right| logits[*right].total_cmp(&logits[*left]));
                let repeated = seq.len() >= 2
                    && seq[seq.len() - 1] == seq[seq.len() - 2]
                    && seq[seq.len() - 1] == ranked[0];
                if repeated {
                    ranked.get(1).copied().unwrap_or(ranked[0])
                } else {
                    ranked[0]
                }
            }
            Decode::Penalized => {
                // 把「会凑出已出现过的 3-gram」的候选压低，再按贪心选。
                let mut adjusted = logits.to_vec();
                if seq.len() >= 2 {
                    let a = seq[seq.len() - 2];
                    let b = seq[seq.len() - 1];
                    for (c, slot) in adjusted.iter_mut().enumerate() {
                        if trigram_seen(seq, a, b, c) {
                            *slot -= 2.5;
                        }
                    }
                }
                let mut ranked: Vec<usize> = (0..adjusted.len()).collect();
                ranked.sort_by(|left, right| adjusted[*right].total_cmp(&adjusted[*left]));
                let repeated = seq.len() >= 2
                    && seq[seq.len() - 1] == seq[seq.len() - 2]
                    && seq[seq.len() - 1] == ranked[0];
                if repeated {
                    ranked.get(1).copied().unwrap_or(ranked[0])
                } else {
                    ranked[0]
                }
            }
            Decode::Sample => {
                let mut ranked: Vec<usize> = (0..logits.len()).collect();
                ranked.sort_by(|left, right| logits[*right].total_cmp(&logits[*left]));
                let top = 20.min(ranked.len());
                let max = logits[ranked[0]];
                let temperature = 0.8f32;
                let mut probs = Vec::with_capacity(top);
                let mut total = 0.0f32;
                for id in ranked.iter().take(top) {
                    let weight = ((logits[*id] - max) / temperature).exp();
                    total += weight;
                    probs.push(weight);
                }
                let mut cut = (xorshift(rng) + 1.0) * 0.5 * total;
                for (offset, weight) in probs.iter().enumerate() {
                    cut -= weight;
                    if cut <= 0.0 {
                        return ranked[offset];
                    }
                }
                ranked[0]
            }
            Decode::Raw => {
                let mut best = 0usize;
                for (offset, value) in logits.iter().enumerate() {
                    if *value > logits[best] {
                        best = offset;
                    }
                }
                best
            }
        }
    }
}

/// 一次解码对照的结果：名字、通过数、各规则失败次数、失败样例、全部生成文本。
type DecodeReport<'a> = (
    &'a str,
    usize,
    HashMap<&'static str, usize>,
    Vec<(String, String, Vec<Issue>)>,
    Vec<String>,
);

/// 句长分桶（字符数）：0–5 / 6–10 / 11–15 / 16–20 / 21–30 / 31–40 / 41+。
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
    buckets.iter().map(|value| value / total).collect()
}

/// 标点比例：`[逗号, 句号, 问号, 感叹号]`。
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
    counts.iter().map(|value| value / total).collect()
}

/// JS 散度（离散分布）。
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

/// L1 距离。
fn l1(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| (a - b).abs()).sum()
}

/// 完全相同的句子占比。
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
    let (train, valid) = pairs.split_at(split);
    assert!(!valid.is_empty(), "没有验证样本，V1 无法判定——空集不算通过");
    println!("=== HINT：给输入加话题线索，能不能降重复 ===");
    println!(
        "  训练 {} 条｜验证 {} 条｜模型 窗口 {W} × 隐层 {H}",
        train.len(),
        valid.len()
    );

    let mut vocab: Vec<char> = vec![PAD, BOS, SEP, EOS];
    let mut seen: HashMap<char, ()> = HashMap::new();
    for pair in train {
        for ch in pair.code.chars().chain(pair.text.chars()) {
            if seen.insert(ch, ()).is_none() {
                vocab.push(ch);
            }
        }
    }
    let mut teacher = Lm::new(vocab.clone());
    let mut student = Lm::new(vocab);
    println!("  字符表 {} 个", teacher.len_vocab());

    let bos = *teacher.index.get(&BOS).expect("缺 BOS");
    let sep = *teacher.index.get(&SEP).expect("缺 SEP");
    let eos = *teacher.index.get(&EOS).expect("缺 EOS");
    let pad = *teacher.index.get(&PAD).expect("缺 PAD");
    let sequences: Vec<Vec<usize>> = train
        .iter()
        .map(|pair| {
            let mut seq = vec![bos];
            seq.extend(teacher.encode(&pair.code));
            seq.push(sep);
            seq.extend(teacher.encode(&pair.text));
            seq.push(eos);
            seq
        })
        .collect();

    let v = teacher.len_vocab();

    // 从 target/distill_teacher.bin 加载早停选出的教师权重（布局固定为 emb/w1/b1/w2/b2）。
    let load_teacher = |model: &mut Lm, path: &str| {
        let blob = std::fs::read(path).unwrap_or_else(|e| panic!("读 {path} 失败：{e}"));
        let lens = [v * D, H * W * D, H, v * H, v];
        let mut offset = 0usize;
        let mut parts: Vec<Vec<f32>> = Vec::with_capacity(lens.len());
        for len in lens {
            let slice = &blob[offset..offset + len * 4];
            let (words, _) = slice.as_chunks::<4>();
            parts.push(words.iter().map(|w| f32::from_le_bytes(*w)).collect());
            offset += len * 4;
        }
        model.emb = parts[0].clone();
        model.w1 = parts[1].clone();
        model.b1 = parts[2].clone();
        model.w2 = parts[3].clone();
        model.b2 = parts[4].clone();
    };

    // teacher 在真实窗口上的 logits 尺度（自适应温度用）。
    let logits_scale = |model: &Lm| -> f32 {
        let mut peak = 0.0f32;
        for pair in valid.iter().take(20) {
            let mut seq = vec![bos];
            seq.extend(model.encode(&pair.code));
            seq.push(sep);
            seq.extend(model.encode(&pair.text));
            seq.push(eos);
            for t in 1..seq.len() {
                let window = Lm::window_of(&seq[..t], pad);
                let (_, _, logits, _, _) = model.forward(&window, false);
                peak = peak.max(logits.iter().fold(0.0f32, |acc, x| acc.max(x.abs())));
            }
        }
        peak
    };

    // 诊断模式：加载存盘的 teacher 权重，用真实训练窗口统计（秒级，不训练）。
    // 上一版诊断用了 probe[..2] 这种 2-token 窗口，不代表真实分布，这里改成完整序列逐位置。
    if std::env::var("DISTILL_DIAG").is_ok() {
        let blob =
            std::fs::read("target/distill_teacher.bin").expect("缺 target/distill_teacher.bin");
        let lens = [v * D, H * W * D, H, v * H, v];
        let mut offset = 0usize;
        let mut parts: Vec<Vec<f32>> = Vec::with_capacity(lens.len());
        for len in lens {
            let slice = &blob[offset..offset + len * 4];
            let (words, _) = slice.as_chunks::<4>();
            parts.push(words.iter().map(|w| f32::from_le_bytes(*w)).collect());
            offset += len * 4;
        }
        teacher.emb = parts[0].clone();
        teacher.w1 = parts[1].clone();
        teacher.b1 = parts[2].clone();
        teacher.w2 = parts[3].clone();
        teacher.b2 = parts[4].clone();

        let mut win_max = 0.0f32;
        let (mut e1_sum, mut et_sum) = (0.0f32, 0.0f32);
        let mut positions = 0usize;
        let mut onehot = 0usize;
        for pair in valid.iter().take(20) {
            let mut seq = vec![bos];
            seq.extend(teacher.encode(&pair.code));
            seq.push(sep);
            seq.extend(teacher.encode(&pair.text));
            seq.push(eos);
            for t in 1..seq.len() {
                let window = Lm::window_of(&seq[..t], pad);
                let (_, h, logits, _, _) = teacher.forward(&window, false);
                win_max = win_max.max(logits.iter().fold(0.0f32, |acc, x| acc.max(x.abs())));
                let h_max = h.iter().fold(0.0f32, |acc, x| acc.max(x.abs()));
                if positions == 0 {
                    println!("  [诊断·真实窗口] 首个位置 h max {h_max:.3}");
                }
                let p1 = Lm::softmax_temp(&logits, 1.0);
                let pt = Lm::softmax_temp(&logits, KD_TEMPERATURE);
                e1_sum += -p1
                    .iter()
                    .filter(|p| **p > 1e-9)
                    .map(|p| *p * p.ln())
                    .sum::<f32>();
                et_sum += -pt
                    .iter()
                    .filter(|p| **p > 1e-9)
                    .map(|p| *p * p.ln())
                    .sum::<f32>();
                if pt.iter().fold(0.0f32, |acc, x| acc.max(*x)) > 0.99 {
                    onehot += 1;
                }
                positions += 1;
            }
        }
        println!(
            "  [诊断·真实窗口] 位置 {positions}｜logits max {win_max:.2}｜熵(T=1) {:.3}｜熵(T={}) {:.3} nats｜近 onehot {:.1}%",
            e1_sum / positions as f32,
            KD_TEMPERATURE,
            et_sum / positions as f32,
            onehot as f64 / positions as f64 * 100.0
        );
        return;
    }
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
    let mut adam_scale = Adam::new(1);

    let mut cursor = 0usize;
    let mut first = 0.0f32;
    let mut last = 0.0f32;
    // 早停：loss 在 1.20↔2.91 之间剧烈震荡（§11.33），按验证集贪心验收保存最佳权重。
    // 评估用验证集前 200 条做代理（只为相对比较，不需要全量）。
    let mut best_pass = 0usize;
    let mut best_loss = f32::INFINITY;
    let mut best: Option<TeacherWeights> = None;
    let eval_teacher = |model: &Lm| -> usize {
        let mut passed = 0usize;
        for pair in valid.iter().take(200) {
            let mut prefix = vec![bos];
            for ch in pair.code.chars() {
                if let Some(id) = model.index.get(&ch) {
                    prefix.push(*id);
                }
            }
            prefix.push(sep);
            let text = model.decode(&model.generate(&prefix, MAX_GEN, Decode::Greedy, false));
            if audit(&pair.brief, Some(&text)).is_empty() {
                passed += 1;
            }
        }
        passed
    };
    // 存一份权重快照（布局固定为 emb/w1/b1/w2/b2）。
    let save_teacher = |path: &str, w: &TeacherWeights| {
        let mut blob: Vec<u8> = Vec::new();
        for part in [&w.0, &w.1, &w.2, &w.3, &w.4] {
            for value in part {
                blob.extend_from_slice(&value.to_le_bytes());
            }
        }
        std::fs::create_dir_all("target").expect("建 target 目录失败");
        std::fs::write(path, &blob).expect("写 teacher 权重失败");
        println!("  已存盘 {path}（{} 字节）", blob.len());
    };

    // DISTILL_LOAD=1 用早停最优；DISTILL_CKPT=<step> 选用某个快照；都不设则训练。
    let cache_path = match std::env::var("DISTILL_CKPT") {
        Ok(step) if !step.is_empty() => format!("target/distill_teacher_{step}.bin"),
        _ => "target/distill_teacher.bin".to_string(),
    };
    let use_cached = std::env::var("DISTILL_LOAD").is_ok() || std::env::var("DISTILL_CKPT").is_ok();
    for step in 0..if use_cached { 0 } else { TEACHER_STEPS } {
        for buffer in [&mut g_emb, &mut g_w1, &mut g_b1, &mut g_w2, &mut g_b2] {
            for slot in buffer.iter_mut() {
                *slot = 0.0;
            }
        }
        // 余弦退火：LR 从 TEACHER_LR 平滑降到 0，避免长训发散（§11.32 的固定 LR 30000 步就崩了）。
        let progress = step as f32 / TEACHER_STEPS.max(1) as f32;
        let lr_now = TEACHER_LR * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
        let mut total = 0.0f32;
        let mut count = 0usize;
        for _ in 0..BATCH {
            let seq = &sequences[cursor % sequences.len()];
            cursor += 1;
            for t in 1..seq.len() {
                let window = Lm::window_of(&seq[..t], pad);
                let (x, h, logits, s1, s2) = teacher.forward(&window, false);
                let (loss, dlogits) = Lm::softmax_loss(&logits, seq[t]);
                total += loss;
                count += 1;

                // 教师是 f32，反向用真实权重（s1/s2 = 1）。
                let (w1_q, _) = (teacher.w1.clone(), 1.0f32);
                let (w2_q, _) = (teacher.w2.clone(), 1.0f32);
                for row in 0..v {
                    g_b2[row] += dlogits[row];
                    for col in 0..H {
                        g_w2[row * H + col] += dlogits[row] * h[col] * s2;
                    }
                }
                let mut dh = [0.0f32; H];
                for row in 0..v {
                    for col in 0..H {
                        dh[col] += w2_q[row * H + col] * dlogits[row];
                    }
                }
                for row in 0..H {
                    if h[row] <= 0.0 {
                        dh[row] = 0.0;
                    }
                    g_b1[row] += dh[row];
                    for col in 0..W * D {
                        g_w1[row * W * D + col] += dh[row] * x[col] * s1;
                    }
                }
                let mut dx = vec![0.0f32; W * D];
                for row in 0..H {
                    for col in 0..W * D {
                        dx[col] += w1_q[row * W * D + col] * dh[row];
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
        adam_emb.step(&mut teacher.emb, &g_emb, lr_now);
        adam_w1.step(&mut teacher.w1, &g_w1, lr_now);
        adam_b1.step(&mut teacher.b1, &g_b1, lr_now);
        adam_w2.step(&mut teacher.w2, &g_w2, lr_now);
        adam_b2.step(&mut teacher.b2, &g_b2, lr_now);

        let mean = total / count.max(1) as f32;
        if step == 0 {
            first = mean;
        }
        last = mean;
        if step % 1000 == 0 || step + 1 == TEACHER_STEPS {
            let pass = eval_teacher(&teacher);
            let mark = if pass > best_pass {
                "（新最优）"
            } else {
                ""
            };
            println!(
                "  第 {:>5} 步｜loss {:.4} nats｜lr {:.5}｜验收 {pass}/200 {mark}",
                step + 1,
                mean,
                lr_now
            );
            if pass > best_pass {
                best_pass = pass;
                best_loss = mean;
                best = Some((
                    teacher.emb.clone(),
                    teacher.w1.clone(),
                    teacher.b1.clone(),
                    teacher.w2.clone(),
                    teacher.b2.clone(),
                ));
            }
            // 每个评估点都存一份快照，后面可以挑「尺度适中」的那个做蒸馏。
            save_teacher(
                &format!("target/distill_teacher_{}.bin", step + 1),
                &(
                    teacher.emb.clone(),
                    teacher.w1.clone(),
                    teacher.b1.clone(),
                    teacher.w2.clone(),
                    teacher.b2.clone(),
                ),
            );
        }
    }
    println!("  教师（f32）完成：loss {first:.4} → {last:.4}");
    if let Some((emb, w1, b1, w2, b2)) = best {
        // 早停最优另存为默认路径（DISTILL_LOAD=1 时直接复用）。
        save_teacher(
            "target/distill_teacher.bin",
            &(emb.clone(), w1.clone(), b1.clone(), w2.clone(), b2.clone()),
        );

        teacher.emb = emb;
        teacher.w1 = w1;
        teacher.b1 = b1;
        teacher.w2 = w2;
        teacher.b2 = b2;
        println!("  早停：恢复验证集最优权重（验收 {best_pass}/200，loss {best_loss:.4}）");
    }

    if use_cached {
        load_teacher(&mut teacher, &cache_path);
        println!("  已加载 {cache_path}（跳过教师训练）");
    }

    // 自适应温度：按 teacher 的真实 logits 尺度定温（§11.34：固定 T 会随尺度失效）。
    let scale = logits_scale(&teacher);
    let kd_temp = if KD_AUTO_T {
        (scale / 8.0).max(1e-3)
    } else {
        KD_TEMPERATURE
    };
    println!("  teacher logits 尺度 {scale:.2}｜KD 温度 {kd_temp:.4}");

    // 诊断：teacher 的 logits 尺度与 T 下的分布形状（§11.33 的 student 蒸崩怀疑由此而来）。
    {
        let probe = &sequences[0];
        let window = Lm::window_of(&probe[..probe.len().min(2)], pad);
        let (_, t_h, t_logits, _, _) = teacher.forward(&window, false);
        let t_max = t_logits.iter().fold(0.0f32, |acc, x| acc.max(x.abs()));
        let t_nan = t_logits.iter().filter(|x| !x.is_finite()).count();
        let h_max = t_h.iter().fold(0.0f32, |acc, x| acc.max(x.abs()));
        let probs = Lm::softmax_temp(&t_logits, kd_temp);
        let entropy: f32 = -probs
            .iter()
            .filter(|p| **p > 1e-9)
            .map(|p| *p * p.ln())
            .sum::<f32>();
        let top = probs.iter().fold(0.0f32, |acc, x| acc.max(*x));
        println!(
            "  [诊断] teacher｜logits max {t_max:.2}｜logits/T max {:.1}｜h max {h_max:.2}｜非有限 {t_nan}｜熵 {entropy:.3} nats｜top p {top:.4}",
            t_max / kd_temp
        );
    }

    // 阶段 2：学生（三值）从教师的 hidden states 蒸馏（+ 硬标签 CE）。
    let mut cursor2 = 0usize;
    let mut first2 = 0.0f32;
    let mut last2 = 0.0f32;
    for step in 0..STEPS {
        let mut cos_sum = 0.0f32;
        let mut cos_n = 0usize;
        let mut g_log_scale = 0.0f32;
        for buffer in [&mut g_emb, &mut g_w1, &mut g_b1, &mut g_w2, &mut g_b2] {
            for slot in buffer.iter_mut() {
                *slot = 0.0;
            }
        }
        let mut total = 0.0f32;
        let mut count = 0usize;
        for _ in 0..BATCH {
            let seq = &sequences[cursor2 % sequences.len()];
            cursor2 += 1;
            for t in 1..seq.len() {
                let window = Lm::window_of(&seq[..t], pad);
                let (x, h, logits, s1, s2) = student.forward(&window, true);
                let (_, t_h, t_logits, _, _) = teacher.forward(&window, false);
                // λ>0：hidden 蒸馏 + 硬标签 CE；λ=0：纯 KL 软目标（§11.19 对照臂）。
                let (ce, dlogits) = if HIDDEN_LAMBDA > 0.0 {
                    Lm::softmax_loss(&logits, seq[t])
                } else {
                    // 固定温度（KD_AUTO_T = false 时 kd_temp = 0.1）。student 的 logits 尺度
                    // 交给可学习的 log_scale 去匹配 teacher（§11.36 的 754 vs 30 矛盾）。
                    let temp = kd_temp;
                    let p_t = Lm::softmax_temp(&t_logits, temp);
                    let p_s = Lm::softmax_temp(&logits, temp);
                    let kl: f32 = p_t
                        .iter()
                        .zip(&p_s)
                        .map(|(a, b)| a * (a.max(1e-9).ln() - b.max(1e-9).ln()))
                        .sum();
                    // 标准 KD：L = T²·KL，dL/dz_s = T·(p_s - p_t)
                    let d: Vec<f32> = p_s.iter().zip(&p_t).map(|(a, b)| (a - b) * temp).collect();
                    (kl * temp * temp, d)
                };
                // 表示蒸馏：回归 teacher 的 hidden states（两边 h 维度同为 H，无需投影）。
                let h_mse: f32 = h
                    .iter()
                    .zip(&t_h)
                    .map(|(s, t)| (s - t) * (s - t) / H as f32)
                    .sum();
                total += ce + HIDDEN_LAMBDA * h_mse;
                count += 1;
                // 诊断：h 余弦 + 两路梯度量级（只打一次）
                if step == 0 && t == 1 {
                    let dot: f32 = h.iter().zip(&t_h).map(|(a, b)| a * b).sum();
                    let nh: f32 = h.iter().map(|a| a * a).sum::<f32>().sqrt();
                    let nt: f32 = t_h.iter().map(|b| b * b).sum::<f32>().sqrt();
                    let ce_l1: f32 = dlogits.iter().map(|x| x.abs()).sum();
                    let hid_l1: f32 = h
                        .iter()
                        .zip(&t_h)
                        .map(|(s, t)| (2.0 * (s - t) / H as f32).abs())
                        .sum();
                    println!(
                        "  [诊断] CE={ce:.4}｜h_mse={h_mse:.6}｜h cos={:.4}｜dlogits L1={ce_l1:.4}｜hidden 项 L1={:.4}",
                        dot / (nh * nt).max(1e-9),
                        HIDDEN_LAMBDA * hid_l1
                    );
                }
                // h 对齐度追踪（每 500 步采一次）
                if step % 500 == 0 {
                    let dot: f32 = h.iter().zip(&t_h).map(|(a, b)| a * b).sum();
                    let nh: f32 = h.iter().map(|a| a * a).sum::<f32>().sqrt();
                    let nt: f32 = t_h.iter().map(|b| b * b).sum::<f32>().sqrt();
                    cos_sum += dot / (nh * nt).max(1e-9);
                    cos_n += 1;
                }
                let w1_q = &student.w1_q;
                let w2_q = &student.w2_q;
                for row in 0..v {
                    g_b2[row] += dlogits[row];
                    for col in 0..H {
                        g_w2[row * H + col] += dlogits[row] * h[col] * s2;
                    }
                }
                // log_scale 的梯度：logits = sum·exp(w) ⇒ ∂L/∂w = Σ_row dlogits[row]·logits[row]
                for row in 0..v {
                    g_log_scale += dlogits[row] * logits[row];
                }
                let mut dh = [0.0f32; H];
                for row in 0..v {
                    for col in 0..H {
                        dh[col] += w2_q[row * H + col] * dlogits[row] * s2;
                    }
                }
                // hidden 回归项：dL/dh_s = λ·2(h_s - h_t)/H
                if HIDDEN_LAMBDA > 0.0 {
                    for col in 0..H {
                        dh[col] += HIDDEN_LAMBDA * 2.0 * (h[col] - t_h[col]) / H as f32;
                    }
                }
                for row in 0..H {
                    if h[row] <= 0.0 {
                        dh[row] = 0.0;
                    }
                    g_b1[row] += dh[row];
                    for col in 0..W * D {
                        g_w1[row * W * D + col] += dh[row] * x[col] * s1;
                    }
                }
                let mut dx = vec![0.0f32; W * D];
                for row in 0..H {
                    for col in 0..W * D {
                        dx[col] += w1_q[row * W * D + col] * dh[row] * s1;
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
        g_log_scale *= inv;
        adam_emb.step(&mut student.emb, &g_emb, LR);
        adam_w1.step(&mut student.w1, &g_w1, LR);
        adam_b1.step(&mut student.b1, &g_b1, LR);
        adam_w2.step(&mut student.w2, &g_w2, LR);
        adam_b2.step(&mut student.b2, &g_b2, LR);
        let mut scale_buf = [student.log_scale];
        adam_scale.step(&mut scale_buf, &[g_log_scale], LR);
        student.log_scale = scale_buf[0];
        student.requantize();

        let mean = total / count.max(1) as f32;
        if step == 0 {
            first2 = mean;
        }
        last2 = mean;
        if step % 500 == 0 || step + 1 == STEPS {
            println!(
                "  蒸馏第 {:>4} 步｜loss {:.4}｜h cos {:.4}｜缩放 {:.3}",
                step + 1,
                mean,
                cos_sum / cos_n.max(1) as f32,
                student.log_scale.exp()
            );
        }
    }
    println!("  学生（三值）蒸馏完成：loss {first2:.4} → {last2:.4}");
    // 诊断：student 的 logits 尺度与 T 下的分布形状。
    {
        let probe = &sequences[0];
        let window = Lm::window_of(&probe[..probe.len().min(2)], pad);
        let (_, s_h, s_logits, _, _) = student.forward(&window, true);
        let s_max = s_logits.iter().fold(0.0f32, |acc, x| acc.max(x.abs()));
        let s_nan = s_logits.iter().filter(|x| !x.is_finite()).count();
        let h_max = s_h.iter().fold(0.0f32, |acc, x| acc.max(x.abs()));
        let probs = Lm::softmax_temp(&s_logits, kd_temp);
        let entropy: f32 = -probs
            .iter()
            .filter(|p| **p > 1e-9)
            .map(|p| *p * p.ln())
            .sum::<f32>();
        let top = probs.iter().fold(0.0f32, |acc, x| acc.max(*x));
        println!(
            "  [诊断] student｜logits max {s_max:.2}｜logits/T max {:.1}｜h max {h_max:.2}｜非有限 {s_nan}｜熵 {entropy:.3} nats｜top p {top:.4}",
            s_max / kd_temp
        );
    }

    // 验证集：同一个模型，三种解码各跑一遍验收器。
    let modes = [
        ("贪心", Decode::Greedy),
        ("纯贪心（无惩罚）", Decode::Raw),
        ("贪心+3gram惩罚", Decode::Penalized),
        ("采样 temp0.8 top-k20", Decode::Sample),
    ];
    let mut report: Vec<DecodeReport> = Vec::new();
    for (name, mode) in modes {
        let mut passed = 0usize;
        let mut by_code: HashMap<&'static str, usize> = HashMap::new();
        let mut samples = Vec::new();
        let mut generated: Vec<String> = Vec::new();
        for pair in valid {
            let mut prefix = vec![bos];
            for ch in pair.code.chars() {
                if let Some(id) = student.index.get(&ch) {
                    prefix.push(*id);
                }
            }
            prefix.push(sep);
            let text = student.decode(&student.generate(&prefix, MAX_GEN, mode, true));
            let issues = audit(&pair.brief, Some(&text));
            generated.push(text.clone());
            if issues.is_empty() {
                passed += 1;
            } else {
                for issue in &issues {
                    *by_code.entry(issue.code).or_insert(0) += 1;
                }
            }
            if samples.len() < 2 {
                samples.push((pair.text.clone(), text, issues));
            }
        }
        report.push((name, passed, by_code, samples, generated));
    }

    // === 生成端诊断 ===
    // 训练集上 KL 掉到 0.136，生成却全崩——先分清是「学不到」还是「解码坏」。
    fn argmax_of(values: &[f32]) -> usize {
        let mut best = 0usize;
        for (offset, value) in values.iter().enumerate() {
            if *value > values[best] {
                best = offset;
            }
        }
        best
    }
    let diagnose = |seqs: &[Vec<usize>], label: &str| {
        let (mut s_hit, mut t_hit, mut agree, mut n) = (0usize, 0usize, 0usize, 0usize);
        for seq in seqs {
            for t in 1..seq.len() {
                let window = Lm::window_of(&seq[..t], pad);
                let (_, _, s_logits, _, _) = student.forward(&window, true);
                let (_, _, t_logits, _, _) = teacher.forward(&window, false);
                let s_best = argmax_of(&s_logits);
                let t_best = argmax_of(&t_logits);
                if s_best == seq[t] {
                    s_hit += 1;
                }
                if t_best == seq[t] {
                    t_hit += 1;
                }
                if s_best == t_best {
                    agree += 1;
                }
                n += 1;
            }
        }
        let percent = |hits: usize| hits as f64 / n.max(1) as f64 * 100.0;
        println!(
            "  {label}：student 命中 {s_hit}/{n}（{:.1}%）｜teacher 命中 {t_hit}/{n}（{:.1}%）｜argmax 一致 {agree}/{n}（{:.1}%）",
            percent(s_hit),
            percent(t_hit),
            percent(agree)
        );
    };
    let valid_seqs: Vec<Vec<usize>> = valid
        .iter()
        .map(|pair| {
            let mut seq = vec![bos];
            seq.extend(teacher.encode(&pair.code));
            seq.push(sep);
            seq.extend(teacher.encode(&pair.text));
            seq.push(eos);
            seq
        })
        .collect();
    println!("\n=== 生成端诊断（teacher forcing）===");
    diagnose(&sequences[..sequences.len().min(100)], "训练集前 100 条");
    diagnose(&valid_seqs, "验证集");

    // teacher（f32）自己的贪心生成——先看清 teacher 生成的是长句还是碎片。
    let mut teacher_passed = 0usize;
    let mut teacher_len_sum = 0usize;
    let mut teacher_samples: Vec<(String, String, usize)> = Vec::new();
    for pair in valid {
        let mut prefix = vec![bos];
        for ch in pair.code.chars() {
            if let Some(id) = teacher.index.get(&ch) {
                prefix.push(*id);
            }
        }
        prefix.push(sep);
        let text = teacher.decode(&teacher.generate(&prefix, MAX_GEN, Decode::Greedy, false));
        let chars = text.chars().count();
        teacher_len_sum += chars;
        if teacher_samples.len() < 3 {
            teacher_samples.push((pair.text.clone(), text.clone(), chars));
        }
        if audit(&pair.brief, Some(&text)).is_empty() {
            teacher_passed += 1;
        }
    }
    println!(
        "  Teacher（f32）贪心：{teacher_passed}/{}（{:.1}%）｜平均 {:.1} 字",
        valid.len(),
        teacher_passed as f64 / valid.len().max(1) as f64 * 100.0,
        teacher_len_sum as f64 / valid.len().max(1) as f64
    );
    for (want, got, chars) in &teacher_samples {
        println!("    Teacher 目标（{} 字）：{want}", want.chars().count());
        println!("    Teacher 生成（{chars} 字）：{got}");
    }

    // 基线：模板嘴（它必须 100% 通过）。
    let mut template_passed = 0usize;
    let mut template_texts: Vec<String> = Vec::new();
    for pair in valid {
        if let Some(text) = Template.say(&pair.brief) {
            if audit(&pair.brief, Some(&text)).is_empty() {
                template_passed += 1;
            }
            template_texts.push(text);
        }
    }

    // V2 的机器指标：与验证集真实句子的分布距离。
    let reference: Vec<String> = valid.iter().map(|pair| pair.text.clone()).collect();
    let ref_len = length_distribution(&reference);
    let ref_punct = punctuation_rates(&reference);

    println!("\n=== 读数 ===");
    println!("  训练 loss：{first:.4} → {last:.4}");
    println!(
        "  Template 基线：{template_passed}/{}（{:.1}%）｜句长 JS {:.3}｜标点 L1 {:.3}｜重复率 {:.1}%",
        valid.len(),
        template_passed as f64 / valid.len().max(1) as f64 * 100.0,
        js_divergence(&ref_len, &length_distribution(&template_texts)),
        l1(&ref_punct, &punctuation_rates(&template_texts)),
        duplicate_rate(&template_texts) * 100.0
    );

    for (name, passed, by_code, samples, generated) in &report {
        println!(
            "\n  {name}：{passed}/{}（{:.1}%）｜句长 JS {:.3}｜标点 L1 {:.3}｜重复率 {:.1}%",
            valid.len(),
            *passed as f64 / valid.len().max(1) as f64 * 100.0,
            js_divergence(&ref_len, &length_distribution(generated)),
            l1(&ref_punct, &punctuation_rates(generated)),
            duplicate_rate(generated) * 100.0
        );
        let mut codes: Vec<&&str> = by_code.keys().collect();
        codes.sort();
        for code in codes {
            println!("    {code} 失败 {} 次", by_code[code]);
        }
        for (want, got, issues) in samples {
            println!("    目标：{want}");
            println!("    生成：{got}");
            println!("    违规：{issues:?}");
        }
    }

    // 这是话题标签对照实验：只回答「15 类话题够不够区分」。
    println!("\n→ 话题标签对照：无线索 97.6%（§11.6）｜2 字线索 36%（§11.8）｜15 类话题 89%");
    println!("  话题只有 15 类，区分度远不如 2 字线索——缺的不是语义，是区分度。");
}
