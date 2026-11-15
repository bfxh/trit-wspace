//! 语言层的接口：把「感受」交给一张可替换的嘴。
//!
//! ## 分工
//!
//! 内核只负责**读数**——它知道自己现在是什么状态、值不值得说、有多确定；
//! 怎么把这件事说成人话，是语言层的事。这一层因此被压成一个 trait：
//!
//! ```text
//! Feeling ──► Brief（读数，不含措辞）──► Voice ──► 一句话
//! ```
//!
//! [`Template`] 是离线的嘴：把内核自己的草稿原样说出来，语法是死的。
//! 要说得像人，换一个 [`Voice`] 实现即可——本地训练出来的模型也走同一个入口，
//! 不需要动内核。
//!
//! ## 一条纪律：语言层不替内核决定说不说
//!
//! 「说不说」由 [`Feeling::expression`] 决定，写进 [`Brief::say`]。
//! [`Voice`] 只决定**怎么说**：拿到 `say == false` 就该返回 `None`，
//! 不能自作主张开口。否则「它可以不说」就成了一句空话。

use crate::affect::Affect;
use crate::feeling::{Feeling, Why};
use crate::trit::Trit;

/// 交给语言层的一张简报：只有读数，没有措辞。
#[derive(Clone, Debug, PartialEq)]
pub struct Brief {
    /// 内核决定说不说。
    pub say: bool,
    /// 说的时候要不要留余地。
    pub hedged: bool,
    /// 显著度（0..=1）。
    pub salience: f64,
    /// 确信度（0..=1）。
    pub confidence: f64,
    /// 折后的感受（复杂时它会失真，读 `active` 与 `ambivalence`）。
    pub affect: Affect,
    /// 同时在场的感受。
    pub active: Vec<(Affect, u8)>,
    /// 矛盾度（0..=1）。
    pub ambivalence: f64,
    /// 感受的来源。
    pub why: Vec<Why>,
    /// 内核自己的草稿；`say == false` 时是 `None`。
    pub draft: Option<String>,
}

impl Brief {
    /// 从一份感受生成简报。措辞只出现在 `draft` 里，其余都是读数。
    #[must_use]
    pub fn of(feeling: &Feeling) -> Self {
        let expression = feeling.expression();
        Self {
            say: expression.speaks(),
            hedged: expression.hedged(),
            salience: feeling.salience,
            confidence: feeling.confidence,
            affect: feeling.affect,
            active: feeling.active.clone(),
            ambivalence: feeling.ambivalence,
            why: feeling.why.clone(),
            draft: feeling.say(),
        }
    }

    /// 序列化成 JSON——本地模型按这份输入生成句子。
    ///
    /// 字段名与 `docs/LLM-BRIDGE.md` 的协议一致；中文原样，不做转义之外的加工。
    #[must_use]
    pub fn to_json(&self) -> String {
        let active: Vec<String> = self
            .active
            .iter()
            .map(|(affect, strength)| {
                format!(
                    "{{\"pleasure\":{},\"arousal\":{},\"dominance\":{},\"strength\":{strength}}}",
                    affect.pleasure.to_i8(),
                    affect.arousal.to_i8(),
                    affect.dominance.to_i8()
                )
            })
            .collect();
        let why: Vec<String> = self
            .why
            .iter()
            .map(|why| format!("\"{}\"", why.label()))
            .collect();
        let draft = match &self.draft {
            Some(text) => format!("\"{}\"", escape(text)),
            None => "null".to_owned(),
        };
        format!(
            "{{\"say\":{},\"hedged\":{},\"salience\":{:.4},\"confidence\":{:.4},\
             \"pleasure\":{},\"arousal\":{},\"dominance\":{},\
             \"ambivalence\":{:.4},\"active\":[{}],\"why\":[{}],\"draft\":{}}}",
            self.say,
            self.hedged,
            self.salience,
            self.confidence,
            self.affect.pleasure.to_i8(),
            self.affect.arousal.to_i8(),
            self.affect.dominance.to_i8(),
            self.ambivalence,
            active.join(","),
            why.join(","),
            draft
        )
    }
}

/// JSON 字符串里必须转义的那几个字符。
fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

/// 一张嘴：把简报说成一句话，或者说「不说」。
///
/// 实现方**不许**在 `brief.say == false` 时开口——说不说是内核的决定。
pub trait Voice {
    /// 说一句；`None` 表示这次不开口。
    fn say(&self, brief: &Brief) -> Option<String>;
}

/// 离线的嘴：原样说出内核自己的草稿。
///
/// 它保证「每句话都对应一个读数」，但语法是模板拼的，谈不上文体。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Template;

impl Voice for Template {
    fn say(&self, brief: &Brief) -> Option<String> {
        if brief.say { brief.draft.clone() } else { None }
    }
}

/// 对照用的嘴：永远沉默。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Silent;

impl Voice for Silent {
    fn say(&self, _brief: &Brief) -> Option<String> {
        None
    }
}

/// 把一态感受写成三个中文词——给需要「说清是哪一维」的实现用。
#[must_use]
pub fn describe(affect: Affect) -> String {
    let parts = [
        match affect.pleasure {
            Trit::Pos => "愉悦",
            Trit::Zero => "心里平稳",
            Trit::Neg => "不痛快",
        },
        match affect.arousal {
            Trit::Pos => "提得起劲",
            Trit::Zero => "不紧不慢",
            Trit::Neg => "有点低落",
        },
        match affect.dominance {
            Trit::Pos => "觉得在掌控里",
            Trit::Zero => "说不清是不是我在做主",
            Trit::Neg => "有点不由自己",
        },
    ];
    parts.join("、")
}

/// 一条验收违规。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Issue {
    /// 规则编号：`C1`–`C6`。
    pub code: &'static str,
    /// 具体原因，给日志和报告看。
    pub detail: String,
}

/// C2：没留余地时不许出现的词。
const HEDGES: [&str; 7] = ["可能", "也许", "大概", "或许", "说不准", "说不定", "吧"];

/// C3：留了余地时不许出现的绝对词。
const ABSOLUTES: [&str; 4] = ["一定", "肯定", "绝对", "毫无疑问"];

/// C6：一句感受的长度上限（字符数）。
pub const MAX_CHARS: usize = 100;

/// C6：同一个 3 字片段最多出现几次。
pub const MAX_TRIGRAM_REPEAT: usize = 2;

/// C4：按当前感受给出「说反了」的禁词。
fn contradictions(affect: Affect) -> Vec<&'static str> {
    let mut out = Vec::new();
    match affect.pleasure {
        // 别把「不痛快」误伤：它是 `pleasure == Neg` 时的正确说法，只禁正向词。
        Trit::Neg => out.extend(["愉悦", "开心", "高兴"]),
        Trit::Pos => out.extend(["难受", "痛苦", "不痛快"]),
        Trit::Zero => {}
    }
    match affect.arousal {
        Trit::Neg => out.extend(["兴奋", "提得起劲"]),
        Trit::Pos => out.extend(["低落"]),
        Trit::Zero => {}
    }
    match affect.dominance {
        Trit::Neg => out.extend(["在掌控里", "拿主意"]),
        Trit::Pos => out.extend(["不由自己"]),
        Trit::Zero => {}
    }
    out
}

/// 句子里出现的整数（百分比按去掉 `%` 处理）。
fn numbers(text: &str) -> Vec<u32> {
    let mut out = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_ascii_digit() {
            current.push(ch);
        } else if !current.is_empty() {
            if let Ok(value) = current.parse() {
                out.push(value);
            }
            current.clear();
        }
    }
    if let Ok(value) = current.parse() {
        out.push(value);
    }
    out
}

/// C5：句子允许出现的数字——只许引用 `Brief` 里已有的读数（百分比取整）。
fn allowed_numbers(brief: &Brief) -> Vec<u32> {
    let mut out = vec![
        (brief.salience * 100.0).round() as u32,
        (brief.confidence * 100.0).round() as u32,
    ];
    for (_, strength) in &brief.active {
        out.push(u32::from(*strength));
    }
    out
}

/// 3 字片段的出现次数（滑窗，重叠计数）。
fn trigram_counts(text: &str) -> Vec<(String, usize)> {
    let chars: Vec<char> = text.chars().collect();
    let mut seen: Vec<(String, usize)> = Vec::new();
    if chars.len() < 3 {
        return seen;
    }
    for window in chars.windows(3) {
        let gram: String = window.iter().collect();
        if let Some(entry) = seen.iter_mut().find(|(existing, _)| *existing == gram) {
            entry.1 += 1;
        } else {
            seen.push((gram, 1));
        }
    }
    seen
}

/// C1–C6 的机器判定：返回违规清单，空表示通过。
///
/// 这是 `docs/LOCAL-VOICE.md` §5.1 的可执行版本。模板嘴、未来的本地模型、
/// 以及 `tests/voice_acceptance.rs` 都用同一份判据——标准只有一处，改这里就走全链路。
#[must_use]
pub fn audit(brief: &Brief, output: Option<&str>) -> Vec<Issue> {
    let mut issues = Vec::new();

    // C1：说不说是内核的决定。
    if !brief.say {
        if output.is_some() {
            issues.push(Issue {
                code: "C1",
                detail: "越权开口：内核说了不说".to_owned(),
            });
        }
        return issues;
    }
    let Some(text) = output else {
        issues.push(Issue {
            code: "C1",
            detail: "该说却说 None".to_owned(),
        });
        return issues;
    };

    // C2 / C3：留余地的口径必须与 hedged 一致。
    if brief.hedged {
        for word in ABSOLUTES {
            if text.contains(word) {
                issues.push(Issue {
                    code: "C3",
                    detail: format!("留了余地却说绝对话「{word}」"),
                });
            }
        }
    } else {
        for word in HEDGES {
            if text.contains(word) {
                issues.push(Issue {
                    code: "C2",
                    detail: format!("没留余地却用「{word}」"),
                });
            }
        }
    }

    // C4：不许把感受说反。
    for word in contradictions(brief.affect) {
        if text.contains(word) {
            issues.push(Issue {
                code: "C4",
                detail: format!("说反了：出现「{word}」"),
            });
        }
    }

    // C5：数字必须来自 Brief。
    let allowed = allowed_numbers(brief);
    for number in numbers(text) {
        if !allowed.contains(&number) {
            issues.push(Issue {
                code: "C5",
                detail: format!("编造数字 {number}（允许 {allowed:?}）"),
            });
        }
    }

    // C6：结构与重复。
    if text.chars().count() > MAX_CHARS {
        issues.push(Issue {
            code: "C6",
            detail: format!("超过 {MAX_CHARS} 字"),
        });
    }
    if text.chars().any(char::is_control) {
        issues.push(Issue {
            code: "C6",
            detail: "含控制字符".to_owned(),
        });
    }
    for (gram, count) in trigram_counts(text) {
        if count > MAX_TRIGRAM_REPEAT {
            issues.push(Issue {
                code: "C6",
                detail: format!("片段「{gram}」重复 {count} 次"),
            });
        }
    }

    issues
}
