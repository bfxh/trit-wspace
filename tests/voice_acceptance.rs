//! 语言层验收的测试：标准只有一处，在 `trit_wspace::voice::audit`。
//!
//! 这份测试做两件事：
//! 1. 证明标准是活的——故意违反每一条的句子都会被拒；
//! 2. 给模板嘴跑基线：它必须全部通过（否则标准本身写错了）。

use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::blend::Blend;
use trit_wspace::feeling::{Facts, Feeling};
use trit_wspace::voice::{Brief, Silent, Template, Voice, audit};

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;
const Z: Trit = Trit::Zero;

fn brief_of(affect: Affect) -> Brief {
    Brief::of(&Feeling::read(&Facts::of(affect)))
}

fn has(issues: &[trit_wspace::voice::Issue], code: &str) -> bool {
    issues.iter().any(|issue| issue.code == code)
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
    assert!(has(&issues, "C1"), "{issues:?}");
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
    assert!(has(&issues, "C2"), "{issues:?}");
}

/// 5. 把感受说反要被拒。
#[test]
fn audit_rejects_contradiction() {
    // 用一份「会说」的感受（三维强），否则先被 C1 拦下，测不到 C4。
    let brief = brief_of(Affect::new(P, P, N));
    let issues = audit(&brief, Some("我现在很难受。"));
    assert!(has(&issues, "C4"), "{issues:?}");
}

/// 6. 编造 Brief 里没有的数字要被拒。
#[test]
fn audit_rejects_invented_number() {
    let brief = brief_of(Affect::new(P, P, N));
    let issues = audit(
        &brief,
        Some("我现在愉悦、提得起劲、有点不由自己，把握 73%。"),
    );
    assert!(has(&issues, "C5"), "{issues:?}");
}

/// 7. 复读机要被拒：同一 3 字片段超过两次。
#[test]
fn audit_rejects_repetition() {
    let brief = brief_of(Affect::new(P, P, N));
    let issues = audit(
        &brief,
        Some("我现在愉悦、提得起劲、有点不由自己，愉悦，愉悦，愉悦。"),
    );
    assert!(has(&issues, "C6"), "{issues:?}");
}

/// 8. 沉默嘴连基线都不用跑：它永远不输出。
#[test]
fn silent_voice_always_passes_trivially() {
    let brief = brief_of(Affect::new(P, P, N));
    assert!(Silent.say(&brief).is_none());
    let issues = audit(&brief, None);
    assert!(has(&issues, "C1"), "{issues:?}");
}
