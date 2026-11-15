//! S1 语料生成器：公开中文情绪对话语料 → 自动标注 → 内核真实跑出 `Brief`。
//!
//! ## 数据来源
//!
//! `data/raw/cmed.csv`：`zzhdbw/Simplified_Chinese_Multi-Emotion_Dialogue_Dataset`
//! （HuggingFace，Apache-2.0），`text,label` 两列，4,159 条简体中文对话句。
//!
//! ## 自动标注怎么来的（**不是人工标注**）
//!
//! | 字段 | 依据 |
//! |---|---|
//! | 感受 PAD | 数据集自带的情绪标签映射（平静/开心/关心/生气/惊讶/伤心/厌恶/疑问） |
//! | 观测 4 位 | 规则：第一人称 / 程度词 / 否定词 / 转折词 |
//! | 言语行为标签 | 规则：请求 > 疑问 > 感叹 > 陈述 |
//! | 是否提交修正 | 内容哈希（确定性），用来产生留余地 / 不留余地两种样本 |
//!
//! 规则标注的可靠性低于人工标注：`docs/LOCAL-VOICE.md` 要求 S1 抽样人工校验，
//! 这里只保证**可复算、可批评**——每条都能追到规则。
//!
//! ## 用法
//!
//! ```bash
//! cargo run --release -p trit-wspace --example s1_corpus
//! # data/raw/cmed.csv → data/s1.jsonl
//! ```

use std::collections::HashSet;
use std::fs;

use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::cycle::Cycle;
use trit_wspace::voice::Brief;

const WIDTH: usize = 4;
const MAX_TAKE: usize = 5000;
const MIN_CHARS: usize = 4;
const MAX_CHARS: usize = 60;

/// 解析一行 CSV（支持引号包裹与 `""` 转义）。
fn parse_row(line: &str) -> Option<(String, String)> {
    let line = line.trim_end_matches(['\r', '\n']);
    if line.is_empty() {
        return None;
    }
    let mut fields: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' if quoted && chars.peek() == Some(&'"') => {
                current.push('"');
                chars.next();
            }
            '"' => quoted = !quoted,
            ',' if !quoted => fields.push(std::mem::take(&mut current)),
            other => current.push(other),
        }
    }
    fields.push(current);
    if fields.len() < 2 {
        return None;
    }
    Some((fields[0].clone(), fields[1].trim().to_owned()))
}

/// 情绪标签 → PAD。映射是**人定的**，写在这里就是为了能被批评。
fn pad(emotion: &str) -> Option<Affect> {
    let (p, a, d) = match emotion.trim_start_matches('\u{feff}') {
        "平静" => (0, 0, 0),
        "开心" => (1, 1, 0),
        "关心" => (1, 0, 1),
        "生气" => (-1, 1, 1),
        "惊讶" => (0, 1, -1),
        "伤心" => (-1, -1, -1),
        "厌恶" => (-1, 0, -1),
        "疑问" => (0, 0, -1),
        _ => return None,
    };
    Some(Affect::new(trit(p), trit(a), trit(d)))
}

fn trit(value: i8) -> Trit {
    match value {
        1 => Trit::Pos,
        -1 => Trit::Neg,
        _ => Trit::Zero,
    }
}

/// 观测 4 位：第一人称 / 程度强(- 弱) / 否定 / 转折。
fn observe(text: &str) -> [Trit; WIDTH] {
    let strong = [
        "很", "太", "特别", "真的", "非常", "超", "极了", "死", "完全", "极了",
    ];
    let weak = ["有点", "稍微", "一点", "有些"];
    let negate = ["不", "没", "别", "无", "未"];
    let turn = ["但", "可是", "不过", "却", "然而"];
    [
        if text.contains('我') || text.contains('咱') {
            Trit::Pos
        } else {
            Trit::Zero
        },
        if strong.iter().any(|word| text.contains(word)) {
            Trit::Pos
        } else if weak.iter().any(|word| text.contains(word)) {
            Trit::Neg
        } else {
            Trit::Zero
        },
        if negate.iter().any(|word| text.contains(word)) {
            Trit::Neg
        } else {
            Trit::Zero
        },
        if turn.iter().any(|word| text.contains(word)) {
            Trit::Pos
        } else {
            Trit::Zero
        },
    ]
}

/// 言语行为：请求 > 疑问 > 感叹 > 陈述。
fn speech_act(text: &str) -> usize {
    let request = ["吧", "请", "帮我", "好吗", "能不能", "可以吗", "要不要"];
    if request.iter().any(|word| text.contains(word)) {
        return 3;
    }
    if text.contains('？') || text.contains('?') {
        return 1;
    }
    if text.contains('！') || text.contains('!') {
        return 2;
    }
    0
}

/// 确定性的一半样本「提交修正」——用来同时产生留余地 / 不留余地两种样本。
fn commit_of(text: &str) -> bool {
    let mut hash = 0u64;
    for byte in text.bytes() {
        hash = hash.wrapping_mul(31).wrapping_add(u64::from(byte));
    }
    hash.is_multiple_of(2)
}

fn main() {
    let raw = fs::read_to_string("data/raw/cmed.csv").expect("读不到 data/raw/cmed.csv");
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = String::new();
    let mut taken = 0usize;
    let mut skipped_short = 0usize;
    let mut skipped_long = 0usize;
    let mut duplicates = 0usize;

    for line in raw.lines().skip(1) {
        let Some((text, emotion)) = parse_row(line) else {
            continue;
        };
        let text = text.trim().to_owned();
        let chars = text.chars().count();
        if chars < MIN_CHARS {
            skipped_short += 1;
            continue;
        }
        if chars > MAX_CHARS {
            skipped_long += 1;
            continue;
        }
        if !seen.insert(text.clone()) {
            duplicates += 1;
            continue;
        }
        let Some(affect) = pad(&emotion) else {
            continue;
        };
        if taken >= MAX_TAKE {
            break;
        }

        let mut cycle = Cycle::new(WIDTH).expect("cycle");
        let step = cycle
            .step(affect, &observe(&text), speech_act(&text))
            .expect("step");
        if commit_of(&text) {
            cycle.commit(&step.correction).expect("commit");
        }
        let brief = Brief::of(&cycle.feeling());

        out.push_str(&format!(
            "{{\"text\":{:?},\"emotion\":{:?},\"brief\":{}}}\n",
            text,
            emotion.trim_start_matches('\u{feff}'),
            brief.to_json()
        ));
        taken += 1;
    }

    fs::write("data/s1.jsonl", &out).expect("写不了 data/s1.jsonl");
    println!("=== S1 语料 ===");
    println!("  data/raw/cmed.csv → data/s1.jsonl");
    println!("  取用 {taken} 条｜过短 {skipped_short}｜过长 {skipped_long}｜重复 {duplicates}");
    println!("  感受与观测是规则标注，Brief 由 Cycle 真实跑出");
    assert!(taken > 0, "一条都没生成");
}
