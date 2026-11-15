//! S0 语料生成器：手写句子 + 人工标注的**输入** → 内核真实跑出 `Brief` → JSONL。
//!
//! ## 为什么这样做
//!
//! `docs/LOCAL-VOICE.md` 要求 S0 语料是 `(Brief, 句子)` 对，且**Brief 不许人工编**。
//! 所以这里只标注三样输入：感受（PAD 三值）、观测（4 位）、标签，
//! 然后让 `Cycle` 真跑一拍、必要时 `commit`，最后由 `Feeling` / `Brief` 算出读数。
//!
//! | 字段 | 谁给 |
//! |---|---|
//! | 句子 | 人（本仓库作者） |
//! | 感受 / 观测 / 标签 | 人（输入） |
//! | `Brief` 全部读数 | **内核** |
//!
//! ## 输入格式
//!
//! `data/s0_sentences.txt`，每行一条，`|` 分隔：
//!
//! ```text
//! 句子 | P | A | D | 观测4位 | 标签 | 是否提交修正
//! ```
//!
//! - `P/A/D`：`+` / `0` / `-`（三值）；
//! - 观测 4 位：如 `+-0+`；
//! - 是否提交修正：`1` 表示跑完把实测补进自我描述（覆盖率 1.0），`0` 表示不补（保持空白）。
//!
//! 输出 `data/s0.jsonl`：`{"text": ..., "brief": {...}}`，`brief` 就是 `Brief::to_json()`。

use std::fs;

use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::cycle::Cycle;
use trit_wspace::voice::Brief;

const WOMBAT: usize = 4;

/// 解析一个三值记号。
fn trit(token: &str) -> Trit {
    match token.trim() {
        "+" | "1" => Trit::Pos,
        "0" => Trit::Zero,
        "-" | "-1" => Trit::Neg,
        other => panic!("不认识的三值：{other}"),
    }
}

/// 一条输入（不含任何 Brief 字段）。
struct Row {
    text: String,
    affect: Affect,
    observe: Vec<Trit>,
    label: usize,
    commit: bool,
}

fn parse(line: &str) -> Row {
    let fields: Vec<&str> = line.split('|').map(str::trim).collect();
    assert_eq!(
        fields.len(),
        7,
        "每行要有 7 段（句子|P|A|D|观测|标签|提交）：{line}"
    );
    let observe = fields[4]
        .chars()
        .map(|ch| trit(&ch.to_string()))
        .collect::<Vec<Trit>>();
    assert_eq!(observe.len(), WOMBAT, "观测要 {WOMBAT} 位：{line}");
    Row {
        text: fields[0].to_owned(),
        affect: Affect::new(trit(fields[1]), trit(fields[2]), trit(fields[3])),
        observe,
        label: fields[5].parse().expect("标签要是整数"),
        commit: fields[6] == "1",
    }
}

fn main() {
    let raw = fs::read_to_string("data/s0_sentences.txt").expect("读不到 data/s0_sentences.txt");
    let mut out = String::new();
    let mut count = 0usize;

    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let row = parse(line);

        // 每条都从一个干净的内核开始：读数完全由这一拍的输入决定，可复算。
        let mut cycle = Cycle::new(WOMBAT).expect("cycle");
        let step = cycle
            .step(row.affect, &row.observe, row.label)
            .expect("step");
        if row.commit {
            cycle.commit(&step.correction).expect("commit");
        }
        let feeling = cycle.feeling();
        let brief = Brief::of(&feeling);

        // 句子用 `{:?}` 输出：Rust 的字符串转义与 JSON 兼容（中文原样）。
        out.push_str(&format!(
            "{{\"text\":{:?},\"brief\":{}}}\n",
            row.text,
            brief.to_json()
        ));
        count += 1;
    }

    fs::write("data/s0.jsonl", &out).expect("写不了 data/s0.jsonl");
    println!("=== S0 语料 ===");
    println!("  输入 data/s0_sentences.txt → 输出 data/s0.jsonl");
    println!("  {count} 条；Brief 全部由 Cycle 真实跑出，未人工编造");
    assert!(count > 0, "一条都没生成");
}
