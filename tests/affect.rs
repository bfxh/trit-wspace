//! 情感编码的测试：27 态往返、Net 编码、距离，以及「感受可编辑 + 回滚」。

use trit_wspace::Trit;
use trit_wspace::affect::{Affect, DIMS};
use trit_wspace::edit::{Edit, Patch};

/// 1. 27 种状态。
#[test]
fn all_has_27_states() {
    let all = Affect::all();
    assert_eq!(all.len(), 27);
    // 两两不同
    for i in 0..all.len() {
        for j in (i + 1)..all.len() {
            assert_ne!(all[i], all[j]);
        }
    }
}

/// 2. 3 维 trit 往返。
#[test]
fn encode_decode_roundtrip() {
    for affect in Affect::all() {
        assert_eq!(Affect::decode(affect.encode()), affect);
    }
}

/// 3. `Net` 编码往返（这才是「可编辑工件」的形态）。
#[test]
fn net_roundtrip() {
    for affect in Affect::all() {
        let net = affect.to_net().expect("to_net");
        assert_eq!(Affect::from_net(&net).expect("from_net"), affect);
    }
}

/// 4. 中性状态是三维全 `Zero`。
#[test]
fn neutral_is_all_zero() {
    assert_eq!(Affect::neutral().encode(), [Trit::Zero; DIMS]);
}

/// 5. 距离是 Hamming 距离（0..=3）。
#[test]
fn distance_is_hamming() {
    let base = Affect::neutral();
    assert_eq!(base.distance(&base), 0);
    let one = Affect::new(Trit::Pos, Trit::Zero, Trit::Zero);
    assert_eq!(base.distance(&one), 1);
    let two = Affect::new(Trit::Pos, Trit::Neg, Trit::Zero);
    assert_eq!(base.distance(&two), 2);
    let three = Affect::new(Trit::Pos, Trit::Neg, Trit::Pos);
    assert_eq!(base.distance(&three), 3);
}

/// 6. 「相近」阈值是距离 ≤ 1。
#[test]
fn is_near_threshold() {
    let base = Affect::neutral();
    assert!(base.is_near(&Affect::new(Trit::Pos, Trit::Zero, Trit::Zero)));
    assert!(!base.is_near(&Affect::new(Trit::Pos, Trit::Neg, Trit::Zero)));
}

/// 7. 形状不符的 `Net` 被拒绝。
#[test]
fn from_net_rejects_wrong_shape() {
    use trit_wspace::net::{Layer, Net};
    let wrong =
        Net::new(vec![Layer::new(2, 3, &[0i8; 6], &[0i8; 2]).expect("layer")]).expect("net");
    assert!(Affect::from_net(&wrong).is_err());
}

/// 8. **感受可编辑**：改一维后能逐位回滚。
#[test]
fn affect_is_editable_and_rolls_back() {
    let original = Affect::new(Trit::Pos, Trit::Zero, Trit::Neg);
    let mut net = original.to_net().expect("to_net");

    // 把「唤醒」从 Zero 改成 Pos
    let journal = Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 1,
        to: Trit::Pos,
    }])
    .apply(&mut net)
    .expect("apply");
    let edited = Affect::from_net(&net).expect("from_net");
    assert_eq!(edited, Affect::new(Trit::Pos, Trit::Pos, Trit::Neg));
    assert_eq!(edited.distance(&original), 1, "只动了一维");

    // 回滚
    journal.undo(&mut net);
    assert_eq!(Affect::from_net(&net).expect("from_net"), original);
}

/// 9. 编辑只影响目标维度（另外两维不动）。
#[test]
fn edit_touches_only_target_dimension() {
    let original = Affect::new(Trit::Pos, Trit::Zero, Trit::Neg);
    let mut net = original.to_net().expect("to_net");
    Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 2,
        to: Trit::Pos,
    }])
    .apply(&mut net)
    .expect("apply");
    let edited = Affect::from_net(&net).expect("from_net");
    assert_eq!(edited.pleasure, original.pleasure);
    assert_eq!(edited.arousal, original.arousal);
    assert_eq!(edited.dominance, Trit::Pos);
}
