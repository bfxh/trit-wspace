//! 多点监视的测试：窗口、趋势、卡住、一直没起来。
//!
//! 核心判据是「持续」——单次越界不算不对，窗口满了还一直这样才算。

use trit_wspace::monitor::{DEFAULT_WINDOW, FLAT, Monitor};

/// 1. 窗口至少 2，否则趋势无意义。
#[test]
fn window_is_clamped_to_two() {
    assert_eq!(Monitor::new(0).window(), 2);
    assert_eq!(Monitor::new(1).window(), 2);
    assert_eq!(Monitor::new(5).window(), 5);
    assert_eq!(Monitor::default().window(), DEFAULT_WINDOW);
    assert!((FLAT - 0.1).abs() < 1e-9);
}

/// 2. 空通道：什么都不知道，也不该编结论。
#[test]
fn empty_channels_report_nothing() {
    let monitor = Monitor::new(4);
    assert!(monitor.latest("x").is_none());
    assert!(monitor.mean("x").is_none());
    assert!(monitor.trend("x").is_none());
    assert!(!monitor.stagnant("x"));
    assert!(!monitor.pinned_below("x", 0.5));
    assert!(monitor.names().is_empty());
}

/// 3. 滑动窗口只留最近几笔。
#[test]
fn window_keeps_only_the_latest() {
    let mut monitor = Monitor::new(3);
    for value in [1.0, 2.0, 3.0, 4.0] {
        monitor.watch("x", value);
    }
    assert_eq!(monitor.series("x"), Some(vec![2.0, 3.0, 4.0]));
    assert_eq!(monitor.latest("x"), Some(4.0));
    assert!((monitor.mean("x").expect("mean") - 3.0).abs() < 1e-9);
}

/// 4. 趋势 = 后半均值 − 前半均值。
#[test]
fn trend_is_back_minus_front() {
    let mut rising = Monitor::new(4);
    for value in [1.0, 1.0, 3.0, 3.0] {
        rising.watch("x", value);
    }
    assert!(
        (rising.trend("x").expect("trend") - 2.0).abs() < 1e-9,
        "后半 3、前半 1"
    );

    let mut falling = Monitor::new(4);
    for value in [3.0, 3.0, 1.0, 1.0] {
        falling.watch("x", value);
    }
    assert!((falling.trend("x").expect("trend") + 2.0).abs() < 1e-9);
}

/// 5. 「卡住了」= 窗口满 + 每笔都有问题 + 趋势平。
#[test]
fn stagnant_requires_full_window_of_positive_and_flat() {
    let mut stuck = Monitor::new(4);
    for value in [1.0, 1.0, 1.0, 1.0] {
        stuck.watch("x", value);
    }
    assert!(stuck.stagnant("x"), "一直有问题且不再变化");

    let mut clean = Monitor::new(4);
    for value in [0.0, 0.0, 0.0, 0.0] {
        clean.watch("x", value);
    }
    assert!(!clean.stagnant("x"), "没有问题时不算卡住");

    let mut worsening = Monitor::new(4);
    for value in [1.0, 1.0, 2.0, 3.0] {
        worsening.watch("x", value);
    }
    assert!(
        !worsening.stagnant("x"),
        "在变坏不算卡住——那是另一种信号，不该混为一谈"
    );
}

/// 6. 窗口没满，不下结论。
#[test]
fn stagnant_requires_a_full_window() {
    let mut monitor = Monitor::new(4);
    for value in [1.0, 1.0, 1.0] {
        monitor.watch("x", value);
    }
    assert!(!monitor.stagnant("x"), "三笔不够，不下结论");
}

/// 7. 「一直没起来」用于本该上升却一直不动的通道。
#[test]
fn pinned_below_catches_what_never_rose() {
    let mut monitor = Monitor::new(4);
    for _ in 0..4 {
        monitor.watch("coverage", 0.0);
    }
    assert!(monitor.pinned_below("coverage", 0.5));
    assert!(
        !monitor.pinned_below("coverage", -1.0),
        "floor 比所有值都低时不该报警"
    );
}

/// 8. 清空与排序。
#[test]
fn clear_and_names() {
    let mut monitor = Monitor::new(4);
    monitor.watch("b", 1.0);
    monitor.watch("a", 1.0);
    assert_eq!(monitor.names(), vec!["a", "b"]);
    monitor.clear();
    assert!(monitor.names().is_empty());
}
