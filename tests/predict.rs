//! 预测器的测试：投票、犹豫、两种惊讶，以及「243 个状态不许撞表」。
//!
//! 最后那条是这套东西的正确性地基——状态编码一旦撞表，两个不同状态会共享同一个
//! 表项，预测看起来还在工作，但学的东西互相污染，而这种错很难从读数上发现。

use std::collections::HashSet;

use trit_wspace::Trit;
use trit_wspace::predict::{MAX_WIDTH, Predictor, Surprise};

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;
const Z: Trit = Trit::Zero;

/// 所有 `width` 位三值状态（字典序，第 0 位变化最慢）。
fn all_states(width: usize) -> Vec<Vec<Trit>> {
    let mut out = vec![Vec::new()];
    for _ in 0..width {
        let mut next = Vec::new();
        for prefix in &out {
            for trit in Trit::ALL {
                let mut state = prefix.clone();
                state.push(trit);
                next.push(state);
            }
        }
        out = next;
    }
    out
}

/// 1. 尺寸与上限：`3^8 = 6561` 是天花板，0 和超限都报错。
#[test]
fn widths_are_bounded() {
    assert!(Predictor::new(0).is_err());
    let widest = Predictor::new(MAX_WIDTH).expect("到上限为止都可以");
    assert_eq!(widest.states(), 6561);
    assert!(Predictor::new(MAX_WIDTH + 1).is_err());
}

/// 2. 没学过：全 `Zero` 预测，`error == 0` 但 `blind == width`。
#[test]
fn fresh_predictor_knows_nothing() {
    let predictor = Predictor::new(5).expect("new");
    assert_eq!(predictor.width(), 5);
    assert_eq!(predictor.states(), 243);
    assert_eq!(predictor.covered(), 0);

    let state = [P, Z, N, P, Z];
    assert_eq!(predictor.predict(&state).expect("predict"), vec![Z; 5]);
    assert!(!predictor.seen(&state).expect("seen"));

    let surprise = predictor.assess(&state, &[P, P, P, P, P]).expect("assess");
    assert_eq!(surprise.error, 0, "没有预期，就没有落空");
    assert_eq!(surprise.blind, 5, "但它什么都没预料到");
    assert!(!surprise.is_surprised());
    assert!(surprise.is_blind());
}

/// 3. 学一次转移，预测就精确；此时既不惊讶也不瞎。
#[test]
fn learning_one_transition_makes_it_exact() {
    let mut predictor = Predictor::new(5).expect("new");
    let from = [P, Z, N, P, Z];
    let to = [N, P, P, Z, P];
    predictor.learn(&from, &to).expect("learn");

    assert_eq!(predictor.predict(&from).expect("predict"), to.to_vec());
    assert!(predictor.seen(&from).expect("seen"));
    assert_eq!(predictor.covered(), 1);
    assert_eq!(
        predictor.assess(&from, &to).expect("assess"),
        Surprise {
            error: 0,
            blind: 0,
            first_error: None
        }
    );
}

/// 4. 证据打平 → 预测 `Zero`：**没把握就说不知道**，不硬猜。
#[test]
fn conflicting_evidence_makes_it_admit_ignorance() {
    let mut predictor = Predictor::new(1).expect("new");
    predictor.learn(&[P], &[P]).expect("learn");
    predictor.learn(&[P], &[N]).expect("learn");
    assert_eq!(predictor.predict(&[P]).expect("predict"), vec![Z]);
    assert!(predictor.seen(&[P]).expect("seen"), "但确实见过这个状态");
}

/// 5. 多数票胜过平局：两次 `Pos` 一次 `Neg` → `Pos`。
#[test]
fn majority_wins_over_tie() {
    let mut predictor = Predictor::new(1).expect("new");
    predictor.learn(&[Z], &[P]).expect("learn");
    predictor.learn(&[Z], &[P]).expect("learn");
    predictor.learn(&[Z], &[N]).expect("learn");
    assert_eq!(predictor.predict(&[Z]).expect("predict"), vec![P]);
}

/// 6. 惊讶分成两个数：说错一位是 `error`，没把握才是 `blind`。
#[test]
fn surprise_counts_error_and_blind_separately() {
    let mut predictor = Predictor::new(3).expect("new");
    // 预期 [P, Zero, N]：位 1 是「明确预期为中性」，不是「没预料」
    predictor.learn(&[P, Z, N], &[P, Z, N]).expect("learn");

    let surprise = predictor.assess(&[P, Z, N], &[N, Z, N]).expect("assess");
    assert_eq!(surprise.error, 1, "位 0 明确说错");
    assert_eq!(surprise.blind, 0, "位 1 预期就是 Zero，不算盲");
    assert!(surprise.is_surprised());

    // 完全没见过的状态：整条都是盲，但没有说错
    let blind = predictor.assess(&[N, N, N], &[P, P, P]).expect("assess");
    assert_eq!(blind.error, 0, "没有预期，就没有落空");
    assert_eq!(blind.blind, 3);
    assert!(blind.is_blind());
}

/// 7. **正确性地基**：`3^5 = 243` 个状态必须一一落在不同表项上。
#[test]
fn every_state_lands_on_its_own_slot() {
    let states = all_states(5);
    assert_eq!(states.len(), 243);
    let predictor = Predictor::new(5).expect("new");

    let mut slots = HashSet::new();
    for state in &states {
        assert!(
            slots.insert(predictor.index_of(state).expect("index")),
            "状态 {state:?} 与另一个状态撞了同一个表项"
        );
    }
    assert_eq!(slots.len(), 243, "243 个状态必须映射到 243 个不同下标");
}

/// 8. 穷举：每个状态学一个互不相同的目标，预测必须逐位精确——学的东西不互相污染。
#[test]
fn learned_transitions_do_not_pollute_each_other() {
    let states = all_states(5);
    let mut predictor = Predictor::new(5).expect("new");

    let targets: Vec<Vec<Trit>> = states
        .iter()
        .map(|state| {
            state
                .iter()
                .map(|trit| match trit {
                    Trit::Neg => Trit::Pos,
                    Trit::Zero => Trit::Neg,
                    Trit::Pos => Trit::Zero,
                })
                .collect()
        })
        .collect();

    for (state, target) in states.iter().zip(&targets) {
        predictor.learn(state, target).expect("learn");
    }
    assert_eq!(predictor.covered(), 243);

    for (state, target) in states.iter().zip(&targets) {
        assert_eq!(
            predictor.predict(state).expect("predict"),
            *target,
            "状态 {state:?} 的预测被别的状态污染了"
        );
    }
}

/// 9. `covered` 只数不同状态，重复学习同一状态不增加覆盖。
#[test]
fn covered_counts_distinct_states_only() {
    let mut predictor = Predictor::new(2).expect("new");
    assert_eq!(predictor.covered(), 0);
    predictor.learn(&[P, P], &[Z, Z]).expect("learn");
    assert_eq!(predictor.covered(), 1);
    predictor.learn(&[P, P], &[N, N]).expect("learn");
    assert_eq!(predictor.covered(), 1, "同一状态不重复计数");
    predictor.learn(&[N, N], &[Z, Z]).expect("learn");
    assert_eq!(predictor.covered(), 2);
}

/// 10. 同样的学习序列得到同样的预测器与预测（确定性）。
#[test]
fn same_history_gives_same_prediction() {
    let mut left = Predictor::new(4).expect("new");
    let mut right = Predictor::new(4).expect("new");
    for predictor in [&mut left, &mut right] {
        predictor
            .learn(&[P, P, P, P], &[N, N, N, N])
            .expect("learn");
        predictor
            .learn(&[N, N, N, N], &[P, P, P, P])
            .expect("learn");
    }
    assert_eq!(left, right);
    assert_eq!(
        left.predict(&[P, P, P, P]).expect("predict"),
        right.predict(&[P, P, P, P]).expect("predict")
    );
}

/// 11. 长度不符必须报错，不静默按短的一侧比较。
#[test]
fn wrong_length_is_rejected() {
    let mut predictor = Predictor::new(3).expect("new");
    assert!(predictor.predict(&[P, Z]).is_err());
    assert!(predictor.learn(&[P, Z], &[P, Z, P]).is_err());
    assert!(predictor.learn(&[P, Z, P], &[P]).is_err());
    assert!(predictor.assess(&[P, Z], &[P, Z, P]).is_err());
    assert!(predictor.seen(&[P, Z]).is_err());
}

/// 12. 反复学习不会溢出——计数饱和，预测仍然正确。
#[test]
fn repeated_learning_saturates_without_overflow() {
    let mut predictor = Predictor::new(1).expect("new");
    for _ in 0..10_000 {
        predictor.learn(&[P], &[P]).expect("learn");
    }
    assert_eq!(predictor.predict(&[P]).expect("predict"), vec![P]);
}

/// 13. 打平是「没把握」：不算说错，算没预料。
#[test]
fn tie_counts_as_blind_not_error() {
    let mut predictor = Predictor::new(1).expect("new");
    predictor.learn(&[P], &[P]).expect("learn");
    predictor.learn(&[P], &[N]).expect("learn");
    let surprise = predictor.assess(&[P], &[P]).expect("assess");
    assert_eq!(surprise.error, 0, "打平不是「说错了」");
    assert_eq!(surprise.blind, 1, "打平是「我不知道」");
    assert!(surprise.is_blind());
}
