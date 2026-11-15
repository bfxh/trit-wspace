//! 标签体系质量检验的测试：好标签被接受，四类坏标签被逐一点名。
//!
//! 场景用 4 位 trit 对象模拟——「标签是否成立」在这里是完全可算的。

use trit_wspace::Trit;
use trit_wspace::taxonomy::{LabelQuality, check, check_multi, hamming};

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;
const Z: Trit = Trit::Zero;

/// 首组对象：从「全 P」渐次放松到「两个 Z」。
const A1: &[Trit] = &[P, P, P, P];
const A2: &[Trit] = &[P, P, P, Z];
const A3: &[Trit] = &[P, P, Z, Z];
/// 次组对象：从「全 N」渐次放松到「两个 Z」。
const B1: &[Trit] = &[N, N, N, N];
const B2: &[Trit] = &[N, N, N, Z];
const B3: &[Trit] = &[N, N, Z, Z];

/// 1. **好标签**：组内相近、组间远离 → 可用。
#[test]
fn sound_taxonomy_is_accepted() {
    let objects: [(&[Trit], usize); 6] = [(A1, 0), (A2, 0), (A3, 0), (B1, 1), (B2, 1), (B3, 1)];
    let quality = check(&objects);
    assert_eq!(quality.samples, 6);
    assert!(quality.is_sound(), "应判为可用：{quality:?}");
    assert_eq!(quality.verdict(), "标签体系可用");
    // 组内平均 4/3（A 组三对：1+2+1），组间 31/9
    assert!((quality.intra - 4.0 / 3.0).abs() < 1e-9, "{quality:?}");
    assert!((quality.inter - 31.0 / 9.0).abs() < 1e-9, "{quality:?}");
    assert_eq!(quality.inversions, 0);
    assert_eq!(quality.contradictions, 0);
    assert!(
        (quality.granularity - 1.0 / 3.0).abs() < 1e-9,
        "2 标签 / 6 对象"
    );
}

/// 2. **划分错误**：标签把远端对象捆在一起 → 反例被点到，不可用。
#[test]
fn inverted_division_is_rejected() {
    // 标签 0 挂着「全 P」与「全 N」（距离 4），标签 1 挂着两个 Z 居中的对象。
    let objects: [(&[Trit], usize); 4] = [(A1, 0), (B1, 0), (A3, 1), (B3, 1)];
    let quality = check(&objects);
    assert!(!quality.is_sound(), "{quality:?}");
    assert!(
        quality.inversions > 0,
        "同标签内有一对距离 4，必须记为反例：{quality:?}"
    );
    assert_eq!(quality.verdict(), "标签划分与距离矛盾（同标签内反而更远）");
}

/// 3. **内外倒挂**：每个标签只挂一个对象 → 没有概括力，且粒度退化成 ID。
#[test]
fn one_label_per_object_degenerates_to_id() {
    let objects: [(&[Trit], usize); 4] = [(A1, 0), (B1, 1), (A3, 2), (B3, 3)];
    let quality = check(&objects);
    assert!(!quality.is_sound(), "{quality:?}");
    assert!((quality.granularity - 1.0).abs() < 1e-9, "4 标签 / 4 对象");
    assert_eq!(quality.intra, 0.0, "没有同标签对");
    assert!(
        quality.verdict().contains("过度标签化"),
        "{}",
        quality.verdict()
    );
}

/// 4. **矛盾标签**：同一对象同时被贴互斥标签 → 单独计数并被点名。
#[test]
fn conflicting_labels_are_detected() {
    let only: &[usize] = &[0];
    let both: &[usize] = &[0, 1];
    let other: &[usize] = &[1];
    let objects: [(&[Trit], &[usize]); 3] = [(A1, both), (A2, only), (B1, other)];
    let quality = check_multi(&objects, &[(0, 1)]);
    assert_eq!(quality.contradictions, 1, "只有第一个对象同贴 0 和 1");
    assert!(!quality.is_sound(), "{quality:?}");
    assert_eq!(quality.verdict(), "存在矛盾标签（同一对象被贴互斥标签）");
}

/// 5. 没有声明互斥对时，多标签不会凭空产生矛盾。
#[test]
fn multi_label_without_conflicts_is_clean() {
    let only: &[usize] = &[0];
    let single: &[usize] = &[1];
    let both: &[usize] = &[0, 1];
    let objects: [(&[Trit], &[usize]); 3] = [(A1, both), (A2, only), (B1, single)];
    let quality = check_multi(&objects, &[]);
    assert_eq!(quality.contradictions, 0);
}

/// 6. 多标签下「共享至少一个标签」就算同标签——这是单标签语义的自然推广。
#[test]
fn sharing_one_label_counts_as_intra() {
    let left: &[usize] = &[0, 1];
    let right: &[usize] = &[1, 2];
    let objects: [(&[Trit], &[usize]); 2] = [(A1, left), (A3, right)];
    let quality = check_multi(&objects, &[]);
    assert_eq!(
        quality.intra,
        hamming(A1, A3) as f64,
        "共享标签 1 → 记入 intra"
    );
    assert_eq!(quality.inter, 0.0, "没有不共享标签的对");
}

/// 7. 互斥对是无向的：`(1, 0)` 与 `(0, 1)` 一样能检出。
#[test]
fn conflict_pairs_are_undirected() {
    let only: &[usize] = &[0];
    let both: &[usize] = &[0, 1];
    let objects: [(&[Trit], &[usize]); 2] = [(A1, both), (A2, only)];
    assert_eq!(check_multi(&objects, &[(1, 0)]).contradictions, 1);
}

/// 8. 同一对象重复写同一个标签，不会重复计入粒度。
#[test]
fn duplicate_labels_are_deduplicated() {
    let dup: &[usize] = &[0, 0, 0];
    let only: &[usize] = &[0];
    let objects: [(&[Trit], &[usize]); 2] = [(A1, dup), (A2, only)];
    let quality = check_multi(&objects, &[]);
    assert!(
        (quality.granularity - 0.5).abs() < 1e-9,
        "只有 1 个不同标签"
    );
    assert_eq!(quality.contradictions, 0, "标签与其自身不构成矛盾");
}

/// 9. 单个对象不足以评估：明确报「样本不足」，而不是假装可用。
#[test]
fn single_object_is_insufficient() {
    let quality = check(&[(A1, 0)]);
    assert_eq!(quality.samples, 1);
    assert!(!quality.is_sound());
    assert_eq!(quality.verdict(), "样本不足（少于 2 个对象，无法评估）");
}

/// 10. 空输入不 panic，也不被判为可用。
#[test]
fn empty_input_is_reported_not_panicking() {
    let quality = check(&[]);
    assert_eq!(quality.samples, 0);
    assert!(!quality.is_sound());
    assert_eq!(quality.verdict(), "样本不足（少于 2 个对象，无法评估）");
}

/// 11. `hamming` 就是差异位数，且对单点改动敏感。
#[test]
fn hamming_counts_differing_positions() {
    assert_eq!(hamming(A1, A1), 0);
    assert_eq!(hamming(A1, A2), 1);
    assert_eq!(hamming(A1, A3), 2);
    assert_eq!(hamming(A1, B1), 4);
    assert_eq!(hamming(&[P, N, Z], &[P, P, Z]), 1);
}

/// 12. 五个诊断分支各说各话——用直接构造的报告覆盖，避免靠数据凑。
#[test]
fn verdict_covers_every_branch() {
    let base = LabelQuality {
        samples: 4,
        intra: 1.0,
        inter: 2.0,
        granularity: 0.25,
        inversions: 0,
        contradictions: 0,
    };
    assert!(base.is_sound());
    assert_eq!(base.verdict(), "标签体系可用");

    assert_eq!(
        LabelQuality { samples: 1, ..base }.verdict(),
        "样本不足（少于 2 个对象，无法评估）"
    );
    assert_eq!(
        LabelQuality {
            contradictions: 1,
            ..base
        }
        .verdict(),
        "存在矛盾标签（同一对象被贴互斥标签）"
    );
    assert_eq!(
        LabelQuality {
            inversions: 2,
            ..base
        }
        .verdict(),
        "标签划分与距离矛盾（同标签内反而更远）"
    );
    assert_eq!(
        LabelQuality { intra: 3.0, ..base }.verdict(),
        "标签没有概括力（内外距离倒挂）"
    );
    assert!(
        LabelQuality {
            granularity: 0.75,
            ..base
        }
        .verdict()
        .contains("过度标签化")
    );
}
