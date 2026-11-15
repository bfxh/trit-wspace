//! 联想记忆的测试：Hebbian 写入 + 完整/部分线索召回 + **容量限制**。

use trit_wspace::Trit;
use trit_wspace::memory::Memory;

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;
const Z: Trit = Trit::Zero;

/// 4 维正交模式（Hadamard 行，两两正交）。
fn orthogonal() -> Vec<Vec<Trit>> {
    vec![
        vec![P, P, P, P],
        vec![P, P, N, N],
        vec![P, N, P, N],
        vec![P, N, N, P],
    ]
}

/// 1. 完整线索必召回原模式。
#[test]
fn store_and_recall_exact() {
    let mut memory = Memory::new(4);
    for pattern in orthogonal() {
        memory.store(&pattern).expect("store");
    }
    for pattern in orthogonal() {
        let recalled = memory.recall(&pattern, 20).expect("recall");
        assert_eq!(recalled, pattern, "完整线索应召回原模式");
    }
    assert_eq!(memory.stored(), 4);
}

/// 2. **容量限制**：Hopfield 容量约 `0.138·n`，`n=4` 装不下 4 个模式的半掩码召回。
///
/// 这不是 bug，是联想记忆的固有性质——权重被所有模式共享，模式数超过容量就串扰。
/// 完整线索仍能召回（测试 1）；半掩码只在容量内可靠（测试 6）。
#[test]
fn capacity_limit_is_documented() {
    let mut memory = Memory::new(4);
    for pattern in orthogonal() {
        memory.store(&pattern).expect("store");
    }
    let mut exact = 0;
    for pattern in orthogonal() {
        let cue = vec![pattern[0], pattern[1], Z, Z];
        if memory
            .recall(&cue, 50)
            .is_ok_and(|recalled| recalled == pattern)
        {
            exact += 1;
        }
    }
    assert!(
        exact < 4,
        "n=4 装不下 4 个模式的半掩码召回（容量 ≈ 0.138·n）：{exact}/4"
    );
}

/// 3. 空记忆保持线索不变（没有外力时是稳定态）。
#[test]
fn empty_memory_keeps_cue() {
    let memory = Memory::new(4);
    let cue = vec![P, N, Z, P];
    assert_eq!(memory.recall(&cue, 20).expect("recall"), cue);
    assert_eq!(memory.stored(), 0);
}

/// 4. 维度不符被拒绝。
#[test]
fn wrong_dimension_rejected() {
    let mut memory = Memory::new(4);
    assert!(memory.store(&[P, N]).is_err());
    assert!(memory.recall(&[P], 5).is_err());
}

/// 5. 距离是 Hamming 距离。
#[test]
fn distance_counts_mismatches() {
    assert_eq!(Memory::distance(&[P, N, Z], &[P, N, Z]), 0);
    assert_eq!(Memory::distance(&[P, N, Z], &[P, P, Z]), 1);
    assert_eq!(Memory::distance(&[P, N, Z], &[N, P, P]), 3);
}

/// 6. **容量内**（`n=16`、单模式）半掩码召回成功。
#[test]
fn partial_cue_within_capacity() {
    let mut memory = Memory::new(16);
    let pattern = vec![P; 16];
    memory.store(&pattern).expect("store");
    let cue: Vec<Trit> = (0..16)
        .map(|index| if index < 8 { pattern[index] } else { Z })
        .collect();
    let recalled = memory.recall(&cue, 100).expect("recall");
    assert_eq!(recalled, pattern, "容量内的半掩码召回应成功");
}

/// 7. 单模式记忆：任何非零线索都应回到它。
#[test]
fn single_pattern_basin() {
    let pattern = vec![P, P, N, N];
    let mut memory = Memory::new(4);
    memory.store(&pattern).expect("store");
    for cue in [vec![P, P, N, N], vec![P, P, Z, Z], vec![P, Z, N, Z]] {
        let recalled = memory.recall(&cue, 50).expect("recall");
        assert_eq!(recalled, pattern, "单模式应吸引其所有线索：{cue:?}");
    }
}

/// 8. 召回是确定性的。
#[test]
fn recall_is_deterministic() {
    let mut memory = Memory::new(4);
    for pattern in orthogonal() {
        memory.store(&pattern).expect("store");
    }
    let cue = vec![P, P, Z, Z];
    assert_eq!(
        memory.recall(&cue, 30).expect("recall"),
        memory.recall(&cue, 30).expect("recall")
    );
}

/// 9. 神经元数与已存数可查。
#[test]
fn metadata_is_visible() {
    let mut memory = Memory::new(6);
    assert_eq!(memory.n(), 6);
    assert_eq!(memory.stored(), 0);
    memory.store(&[P; 6]).expect("store");
    assert_eq!(memory.stored(), 1);
}
