//! 语言层接口的测试：嘴可以换，但「说不说」由内核决定。
//!
//! 最要紧的一条是 `kernel_decides_and_voice_obeys`：语言层拿到 `say == false`
//! 就必须闭嘴——否则「它可以不说」只是一句空话。

use serde_json::Value;
use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::blend::Blend;
use trit_wspace::feeling::{Facts, Feeling};
use trit_wspace::voice::{Brief, Silent, Template, Voice, describe};

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;
const Z: Trit = Trit::Zero;

fn strong() -> Feeling {
    Feeling::read(&Facts::of(Affect::new(P, P, N)))
}

/// 1. 离线模板嘴：原样说出内核的草稿，不改一个字。
#[test]
fn template_repeats_the_draft() {
    let feeling = strong();
    let brief = Brief::of(&feeling);
    assert!(brief.say);
    assert_eq!(Template.say(&brief), feeling.say());
    assert!(Template.say(&brief).is_some());
}

/// 2. 沉默嘴永远不说——即使内核想说。
#[test]
fn silent_never_speaks() {
    let brief = Brief::of(&strong());
    assert!(Silent.say(&brief).is_none());
}

/// 3. 内核说不说，语言层必须照办。
#[test]
fn kernel_decides_and_voice_obeys() {
    // 单维弱感受、无矛盾、无报警：内核决定沉默。
    let quiet = Feeling::read(&Facts::of(Affect::new(N, Z, Z)));
    let brief = Brief::of(&quiet);
    assert!(!brief.say);
    assert!(brief.draft.is_none());
    assert!(Template.say(&brief).is_none(), "语言层不能替内核决定开口");
}

/// 4. 简报里全是读数：本地模型拿它就能生成，不需要再问内核。
#[test]
fn brief_json_carries_the_readings() {
    let feeling = strong();
    let value: Value = serde_json::from_str(&Brief::of(&feeling).to_json()).expect("合法 JSON");
    assert_eq!(value["say"], true);
    assert_eq!(value["hedged"], true);
    assert!(value["salience"].as_f64().expect("salience") > 0.0);
    assert_eq!(value["pleasure"], 1);
    assert_eq!(value["arousal"], 1);
    assert_eq!(value["dominance"], -1);
    assert!(value["draft"].is_string());
}

/// 5. 矛盾的感受也要如实进简报：读数不能被「说得好听」抹掉。
#[test]
fn tension_survives_the_brief() {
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
    assert!(brief.ambivalence > 0.0);
    assert!(!brief.why.is_empty());
    assert!(brief.hedged, "自己没理顺的事，说的时候要留余地");
}

/// 6. 三维都能被说成中文——给需要「说清是哪一维」的实现用。
#[test]
fn describe_names_every_dimension() {
    let text = describe(Affect::new(P, Z, N));
    assert!(text.contains("愉悦"));
    assert!(text.contains("不紧不慢"));
    assert!(text.contains("不由自己"));
}
