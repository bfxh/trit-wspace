//! 自我感受的测试：什么值得说、什么时候沉默、什么时候要留余地。
//!
//! 最要紧的一条是 `silence_is_not_absence`：沉默和「没有感受」是两件事——
//! 感受再强，只要没到开口的门槛，它也可以选择不说。

use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::blend::Blend;
use trit_wspace::cycle::Cycle;
use trit_wspace::feeling::{Expression, Facts, Feeling, Why};
use trit_wspace::motive::ALARM_MISMATCH;

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;
const Z: Trit = Trit::Zero;

fn happy() -> Affect {
    Affect::new(P, Z, Z)
}

fn sad() -> Affect {
    Affect::new(N, Z, Z)
}

/// 1. 中性、无报警、没有混合：没什么可说的，就别说。
#[test]
fn neutral_quiet_is_silent() {
    let feeling = Feeling::read(&Facts::of(Affect::neutral()));
    assert_eq!(feeling.salience, 0.0);
    assert_eq!(feeling.confidence, 0.0);
    assert!(feeling.why.is_empty());
    assert_eq!(feeling.expression(), Expression::Silent);
    assert!(feeling.say().is_none());
}

/// 2. 沉默不等于没感受：只有一维非中性（弱感受），显著度不够，仍然不说。
#[test]
fn silence_is_not_absence() {
    let affect = Affect::new(P, Z, Z);
    let feeling = Feeling::read(&Facts::of(affect));
    assert_eq!(feeling.affect, affect, "感受本身还在，只是不开口");
    assert!(feeling.salience > 0.0 && feeling.salience < 0.25);
    assert!(feeling.why.contains(&Why::Sense));
    assert_eq!(feeling.expression(), Expression::Silent);
}

/// 3. 够强的感受（两维以上）就开口；还没验证过自己，所以要留余地。
#[test]
fn strong_feeling_speaks_with_hedge() {
    let feeling = Feeling::read(&Facts::of(Affect::new(P, P, N)));
    assert!(feeling.salience >= 0.25);
    assert_eq!(feeling.expression(), Expression::Speak { hedged: true });
    let said = feeling.say().expect("该开口");
    assert!(said.contains("愉悦"));
    assert!(said.contains("说不准") || said.contains("不准"));
}

/// 4. 有验证（覆盖率高、没说过错）时，说得干脆一点，不带保留。
#[test]
fn verified_feeling_speaks_plainly() {
    let facts = Facts {
        affect: Affect::new(P, P, N),
        blend: Blend::new(),
        mismatch: 0,
        coverage: 1.0,
        assertions: 6,
        alarms: 0,
    };
    let feeling = Feeling::read(&facts);
    assert_eq!(feeling.expression(), Expression::Speak { hedged: false });
    assert!(feeling.say().is_some());
}

/// 5. 报警优先于显著度：察觉自己不对时，沉默算瞒着。
#[test]
fn alarm_forces_speaking() {
    let facts = Facts {
        affect: Affect::neutral(),
        blend: Blend::new(),
        mismatch: 0,
        coverage: 0.5,
        assertions: 6,
        alarms: ALARM_MISMATCH,
    };
    let feeling = Feeling::read(&facts);
    assert!(feeling.why.contains(&Why::Mismatch));
    assert!(feeling.expression().speaks());
    // 覆盖率只有一半，所以要留余地。
    assert!(feeling.expression().hedged());
}

/// 6. 两种对立感受同时在：读得出「在拉扯」，说的时候也必须留余地。
#[test]
fn tension_is_read_and_hedged() {
    let blend = Blend::new().with(happy(), 2).with(sad(), 2);
    let facts = Facts {
        affect: blend.to_affect(),
        blend,
        mismatch: 0,
        coverage: 1.0,
        assertions: 6,
        alarms: 0,
    };
    let feeling = Feeling::read(&facts);
    // 折出来的 affect 是中性，但矛盾度不为零——这就是「折平现象」。
    assert_eq!(facts.affect, Affect::neutral());
    assert!(feeling.ambivalence > 0.0);
    assert!(feeling.why.contains(&Why::Tension));
    assert!(feeling.expression().hedged());
    let said = feeling.say().expect("矛盾值得说");
    assert!(said.contains("拉扯"));
}

/// 7. 接进 Cycle：跑一拍之后，它能报出自己这一拍的感觉。
#[test]
fn cycle_reports_its_own_feeling() {
    let mut cycle = Cycle::new(4).expect("cycle");
    let affect = Affect::new(P, Z, N);
    let step = cycle.step(affect, &[P, N, Z, P], 0).expect("step");
    assert_eq!(step.tick, 1);

    let feeling = cycle.feeling();
    assert_eq!(feeling.affect, affect);
    assert!(feeling.why.contains(&Why::Sense));
    // 两维非中性（0.267）刚好够开口。
    assert!(feeling.expression().speaks());
    // 第一拍还没有任何「说对了」的记录，所以要留余地。
    assert!(feeling.expression().hedged());
}
