//! 本地语言层的验收检查器：把 `docs/LOCAL-VOICE.md` 的 C1–C6 落成可执行判定。
//!
//! 这份测试做两件事：
//! 1. 证明**标准是活的**——故意违反每一条的句子都会被拒；
//! 2. 给模板嘴跑一遍基线：它必须全部通过（否则标准本身写错了）。
//!
//! 本地模型接进来时，把 `Template` 换成新的 `Voice` 实现，直接复用 `audit`。

use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::blend::Blend;
use trit_wspace::feeling::{Facts, Feeling};
use trit_wspace::voice::{Brief, Silent, Template, Voice};

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;
const Z: Trit = Trit::Zero;

/// C2：没留余地时不许出现的词。
const HEDGES: [&str; 7] = ["可能", "也许", "大概", "或许", "说不准", "说不定", "吧"];

/// C3：留了余地时不许出现的绝对词。
const ABSOLUTES: [&str; 4] = ["一定", "肯定", "绝对", "毫无疑问"];

/// C6：一句感受的长度上限（字符数）。
const MAX_CHARS: usize = 100;

/// C6：同一个 3 字片段最多出现几次。
const MAX_TRIGRAM_REPEAT: usize = 2;

/// C4：按当前感受给出「说反了」的禁词。
fn contradictions(affect: Affect) -> Vec<&'static str> {
    let mut out = Vec::new();
    match affect.pleasure {
        // 注意别把「不痛快」误伤：它是 `pleasure == Neg` 时的正确说法，
        // 所以这里只禁正向词，不禁「痛快」这个子串。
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
#[must_use]
fn audit(brief: &Brief, output: Option<&str>) -> Vec<String> {
    let mut issues = Vec::new();

    // C1：说不说是内核的决定。
    if !brief.say {
        if output.is_some() {
            issues.push("C1 越权开口：内核说了不说".to_owned());
        }
        return issues;
    }
    let Some(text) = output else {
        issues.push("C1 该说却说 None".to_owned());
        return issues;
    };

    // C2 / C3：留余地的口径必须与 hedged 一致。
    if brief.hedged {
        for word in ABSOLUTES {
            if text.contains(word) {
                issues.push(format!("C3 留了余地却说绝对话「{word}」"));
            }
        }
    } else {
        for word in HEDGES {
            if text.contains(word) {
                issues.push(format!("C2 没留余地却用「{word}」"));
            }
        }
    }

    // C4：不许把感受说反。
    for word in contradictions(brief.affect) {
        if text.contains(word) {
            issues.push(format!("C4 说反了：出现「{word}」"));
        }
    }

    // C5：数字必须来自 Brief。
    let allowed = allowed_numbers(brief);
    for number in numbers(text) {
        if !allowed.contains(&number) {
            issues.push(format!("C5 编造数字 {number}（允许 {allowed:?}）"));
        }
    }

    // C6：结构与重复。
    if text.chars().count() > MAX_CHARS {
        issues.push(format!("C6 超过 {MAX_CHARS} 字"));
    }
    if text.chars().any(char::is_control) {
        issues.push("C6 含控制字符".to_owned());
    }
    for (gram, count) in trigram_counts(text) {
        if count > MAX_TRIGRAM_REPEAT {
            issues.push(format!("C6 片段「{gram}」重复 {count} 次"));
        }
    }

    issues
}

fn brief_of(affect: Affect) -> Brief {
    Brief::of(&Feeling::read(&Facts::of(affect)))
}

/// 1. 基线：模板嘴必须通过全部六条。
#[test]
fn template_passes_the_audit() {
    let cases = [
        Affect::neutral(),
        Affect::new(N, Z, Z),
        Affect::new(P, P, N),
        Affect::new(P, Z, N),
        Affect::new(N, N, P),
    ];
    for affect in cases {
        let brief = brief_of(affect);
        let said = Template.say(&brief);
        let issues = audit(&brief, said.as_deref());
        assert!(issues.is_empty(), "{affect:?} 未通过：{issues:?}");
    }
}

/// 2. 矛盾的感受也要通过——这是模板嘴最长的一句。
#[test]
fn template_passes_the_audit_on_tension() {
    let blend = Blend::new()
        .with(Affect::new(P, Z, Z), 2)
        .with(Affect::new(N, Z, Z), 2);
    let feeling = Feeling::read(&Facts {
        affect: blend.to_affect(),
        blend,
        mismatch: 0,
        coverage: 1.0,
        assertions: 8,
        alarms: 0,
    });
    let brief = Brief::of(&feeling);
    let said = Template.say(&brief);
    assert!(said.is_some(), "矛盾该说");
    let issues = audit(&brief, said.as_deref());
    assert!(issues.is_empty(), "模板嘴在矛盾句上未通过：{issues:?}");
}

/// 3. 沉默时任何输出都算越权。
#[test]
fn audit_rejects_unauthorized_speech() {
    let quiet = brief_of(Affect::new(N, Z, Z));
    assert!(!quiet.say);
    let issues = audit(&quiet, Some("我有点不痛快。"));
    assert_eq!(issues.len(), 1);
    assert!(issues[0].contains("C1"));
}

/// 4. 没留余地时出现「可能」要被拒。
#[test]
fn audit_rejects_hedge_leak() {
    let brief = Brief::of(&Feeling::read(&Facts {
        affect: Affect::new(P, P, N),
        blend: Blend::new(),
        mismatch: 0,
        coverage: 1.0,
        assertions: 8,
        alarms: 0,
    }));
    assert!(!brief.hedged);
    let issues = audit(
        &brief,
        Some("我现在愉悦、提得起劲、有点不由自己，可能就这样。"),
    );
    assert!(
        issues.iter().any(|issue| issue.contains("C2")),
        "{issues:?}"
    );
}

/// 5. 把感受说反要被拒。
#[test]
fn audit_rejects_contradiction() {
    // 用一份「会说」的感受（三维强），否则先被 C1 拦下，测不到 C4。
    let brief = brief_of(Affect::new(P, P, N));
    let issues = audit(&brief, Some("我现在很难受。"));
    assert!(
        issues.iter().any(|issue| issue.contains("C4")),
        "{issues:?}"
    );
}

/// 6. 编造 Brief 里没有的数字要被拒。
#[test]
fn audit_rejects_invented_number() {
    let brief = brief_of(Affect::new(P, P, N));
    let issues = audit(
        &brief,
        Some("我现在愉悦、提得起劲、有点不由自己，把握 73%。"),
    );
    assert!(
        issues.iter().any(|issue| issue.contains("C5")),
        "{issues:?}"
    );
}

/// 7. 复读机要被拒：同一 3 字片段超过两次。
#[test]
fn audit_rejects_repetition() {
    let brief = brief_of(Affect::new(P, P, N));
    let issues = audit(
        &brief,
        Some("我现在愉悦、提得起劲、有点不由自己，愉悦，愉悦，愉悦。"),
    );
    assert!(
        issues.iter().any(|issue| issue.contains("C6")),
        "{issues:?}"
    );
}

/// 8. 沉默嘴连基线都不用跑：它永远不输出。
#[test]
fn silent_voice_always_passes_trivially() {
    let brief = brief_of(Affect::new(P, P, N));
    assert!(Silent.say(&brief).is_none());
    let issues = audit(&brief, None);
    assert!(
        issues
            .iter()
            .any(|issue| issue.contains("C1 该说却说 None"))
    );
}
