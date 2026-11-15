//! 一个最小的聊天网页：中文 → 观测 → 三值系统 → 中文。
//!
//! **它不懂中文。** 这个 example 是一个翻译外壳：关键词 → 27 态感受 → 系统计算 →
//! 读数翻译回中文。诚实地说，它「听懂」的部分只有下面那张关键词表。
//!
//! 跑法：`cargo run --example chat`，然后打开 <http://127.0.0.1:7878>。

use std::io::{Read, Write};
use std::net::TcpListener;

use serde_json::{Value, json};
use trit_wspace::affect::Affect;
use trit_wspace::cycle::Cycle;
use trit_wspace::trit::Trit;

/// 网页本体（编译期内嵌）。
const PAGE: &str = include_str!("chat.html");
/// 记忆宽度。
const WIDTH: usize = 4;
/// 六位实测断言的名字。
const NAMES: [&str; 6] = ["愉悦", "唤醒", "支配", "记得住", "标签站得住", "行为有效"];

fn contains_any(text: &str, words: &[&str]) -> bool {
    words.iter().any(|word| text.contains(word))
}

/// 关键词 → 感受。**这是整个「懂中文」的全部实现。**
fn feel(text: &str) -> Affect {
    // 负面词优先：中文里「好难过」的「好」是程度副词，不是「好」。
    let pleasure = if contains_any(
        text,
        &["难过", "伤心", "讨厌", "难受", "恨", "烦", "坏", "不开心"],
    ) {
        Trit::Neg
    } else if contains_any(text, &["开心", "高兴", "喜欢", "愉快", "爱", "舒服"]) {
        Trit::Pos
    } else {
        Trit::Zero
    };
    let arousal = if contains_any(text, &["激动", "兴奋", "紧张", "急", "火", "快"]) {
        Trit::Pos
    } else if contains_any(text, &["累", "困", "平静", "慢", "安静"]) {
        Trit::Neg
    } else {
        Trit::Zero
    };
    let dominance = if contains_any(text, &["我能", "我要", "我想", "决定", "控制", "自己"])
    {
        Trit::Pos
    } else if contains_any(
        text,
        &["不能", "没办法", "被迫", "无力", "不得不", "做不了", "不行"],
    ) {
        Trit::Neg
    } else {
        Trit::Zero
    };
    Affect::new(pleasure, arousal, dominance)
}

/// 文本 → 观测（宽度 `width`）。
fn observe(text: &str, width: usize) -> Vec<Trit> {
    (0..width)
        .map(|index| {
            let byte = text.as_bytes().get(index).copied().unwrap_or(0);
            match byte % 3 {
                0 => Trit::Neg,
                1 => Trit::Zero,
                _ => Trit::Pos,
            }
        })
        .collect()
}

/// 三值 → 中文。
fn trit_cn(trit: Trit) -> &'static str {
    match trit {
        Trit::Pos => "是",
        Trit::Zero => "不知道",
        Trit::Neg => "否",
    }
}

/// 跑一拍，返回给前端的 JSON。
fn say(cycle: &mut Cycle, text: &str) -> Value {
    let sense = feel(text);
    let observation = observe(text, WIDTH);
    let step = match cycle.step(sense, &observation, 0) {
        Ok(step) => step,
        Err(error) => return json!({ "reply": format!("出错了：{error}") }),
    };
    let choice = cycle.choose();
    let said: Vec<String> = NAMES
        .iter()
        .zip(&step.truth)
        .map(|(name, value)| format!("{name}={}", trit_cn(*value)))
        .collect();
    let reply = format!(
        "我读到的感受：愉悦={}，唤醒={}，支配={}。\n现在我说：{}。\n说错 {} 位，覆盖 {:.0}%。下一步我想：{}。",
        trit_cn(sense.pleasure),
        trit_cn(sense.arousal),
        trit_cn(sense.dominance),
        said.join("，"),
        step.mismatch,
        step.coverage * 100.0,
        choice.action.label()
    );
    json!({
        "reply": reply,
        "feel": [
            trit_cn(sense.pleasure),
            trit_cn(sense.arousal),
            trit_cn(sense.dominance)
        ],
        "truth": said,
        "choose": choice.action.label(),
        "mismatch": step.mismatch,
        "coverage": step.coverage,
        "tick": step.tick,
    })
}

fn main() {
    let mut cycle = Cycle::new(WIDTH).expect("new");
    let listener = TcpListener::bind("127.0.0.1:7878").expect("bind 127.0.0.1:7878");
    println!("打开 http://127.0.0.1:7878");

    for stream in listener.incoming() {
        let Ok(mut stream) = stream else {
            continue;
        };
        let mut buffer = vec![0u8; 8192];
        let Ok(read) = stream.read(&mut buffer) else {
            continue;
        };
        let request = String::from_utf8_lossy(&buffer[..read]).to_string();
        let first = request.lines().next().unwrap_or("");

        let (status, content_type, body) = if first.starts_with("GET / ") {
            ("200 OK", "text/html; charset=utf-8", PAGE.to_string())
        } else if first.starts_with("POST /api/say") {
            let payload = request.split("\r\n\r\n").nth(1).unwrap_or("");
            let value: Value = serde_json::from_str(payload).unwrap_or_default();
            let text = value["text"].as_str().unwrap_or("");
            let reply = say(&mut cycle, text);
            (
                "200 OK",
                "application/json; charset=utf-8",
                reply.to_string(),
            )
        } else {
            (
                "404 Not Found",
                "text/plain; charset=utf-8",
                "not found".to_string(),
            )
        };

        let response = format!(
            "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.write_all(response.as_bytes());
    }
}
