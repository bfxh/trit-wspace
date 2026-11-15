//! 复合感受的测试：单一 / 同向混合 / 对立混合 / 折平 / 衰减 / 合并。
//!
//! 最要紧的一条是 `blend_flattens_to_neutral_when_opposed`：苦与乐等强时，折成单一
//! 感受会被压成中性——**只看折出来的 `Affect` 会以为它「没感觉」**。要判断复杂，
//! 必须读 `ambivalence`。

use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::blend::{Blend, MAX_STRENGTH, STATES};

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;
const Z: Trit = Trit::Zero;

fn happy() -> Affect {
    Affect::new(P, Z, Z)
}

fn sad() -> Affect {
    Affect::new(N, Z, Z)
}

fn tense() -> Affect {
    Affect::new(Z, P, Z)
}

fn heavy() -> Affect {
    Affect::new(Z, N, Z)
}

/// 1. 空：什么感受都没有，也不该编一个。
#[test]
fn empty_blend_has_no_feeling() {
    let blend = Blend::new();
    assert_eq!(blend.count(), 0);
    assert_eq!(blend.mixedness(), 0.0);
    assert_eq!(blend.ambivalence(), 0.0);
    assert_eq!(blend.clarity(), 0.0);
    assert!(blend.dominant().is_none());
    assert_eq!(blend.to_affect(), Affect::neutral());
}

/// 2. 单一感受：不是混合，主导清晰。
#[test]
fn single_feeling_is_not_mixed() {
    let blend = Blend::new().with(happy(), 2);
    assert_eq!(blend.count(), 1);
    assert!((blend.mixedness() - 1.0 / STATES as f64).abs() < 1e-9);
    assert_eq!(blend.ambivalence(), 0.0);
    assert_eq!(blend.clarity(), 1.0, "没有竞争者，主导清楚");
    assert_eq!(blend.dominant(), Some((happy(), 2)));
    assert_eq!(blend.to_affect(), happy());
}

/// 3. 同向混合：混合度上升，但不矛盾。
#[test]
fn two_aligned_feelings_are_mixed_but_not_ambivalent() {
    let blend = Blend::new().with(happy(), 2).with(tense(), 1);
    assert_eq!(blend.count(), 2);
    assert!(blend.mixedness() > 0.0);
    assert_eq!(blend.ambivalence(), 0.0, "两次都在愉悦维上是 Pos，不冲突");
    assert_eq!(blend.to_affect().pleasure, P);
    assert_eq!(blend.to_affect().arousal, P, "唤醒维只有 Pos 一方");
}

/// 4. **苦乐参半**：愉悦维上同时有 `Pos` 与 `Neg` → 矛盾度 1/3。
#[test]
fn opposing_feelings_are_ambivalent() {
    let blend = Blend::new().with(happy(), 2).with(sad(), 2);
    assert_eq!(blend.count(), 2);
    assert!(
        (blend.ambivalence() - 1.0 / 3.0).abs() < 1e-9,
        "只有愉悦维在拉扯：{}",
        blend.ambivalence()
    );
    assert_eq!(blend.clarity(), 0.0, "两者等强，主导不清晰");
}

/// 5. 矛盾度按维度计数：三维全对立 → 1.0。
#[test]
fn ambivalence_counts_dimensions() {
    let light = Affect::new(P, P, P);
    let dark = Affect::new(N, N, N);
    let blend = Blend::new().with(light, 2).with(dark, 2);
    assert!((blend.ambivalence() - 1.0).abs() < 1e-9);
}

/// 6. **折平现象**：等强的对立混合，折成单一感受后看起来「中性」。
///
/// 这不是 bug——是 PAD 表达力的上限。判断复杂必须看 `ambivalence`。
#[test]
fn blend_flattens_to_neutral_when_opposed() {
    let blend = Blend::new().with(happy(), 2).with(sad(), 2);
    assert_eq!(
        blend.to_affect(),
        Affect::neutral(),
        "折出来是中性，但两种感受都在场"
    );
    assert!(blend.ambivalence() > 0.0, "矛盾度还在");
    assert_eq!(blend.count(), 2, "在场数量还在");
}

/// 7. 不等强时，强的一方决定了折出来的方向。
#[test]
fn stronger_wins_when_not_opposed() {
    let blend = Blend::new().with(happy(), 2).with(sad(), 1);
    assert_eq!(blend.to_affect().pleasure, P);
    assert!(
        (blend.clarity() - 0.5).abs() < 1e-9,
        "强度差 1 / 上限 2 = 0.5"
    );
}

/// 8. `dominant` 取最强的那一种；同强度时按下标稳定排序。
#[test]
fn dominant_picks_strongest() {
    let blend = Blend::new().with(happy(), 1).with(sad(), 2);
    assert_eq!(blend.dominant(), Some((sad(), 2)));
    let tied = Blend::new().with(happy(), 2).with(sad(), 2);
    let first = tied.dominant().expect("有一个");
    let again = tied.dominant().expect("有一个");
    assert_eq!(first, again, "同强度时排序必须稳定");
}

/// 9. 衰减：强度递减，归零后感受消失。
#[test]
fn decay_weakens_and_clears() {
    let mut blend = Blend::new().with(happy(), 2);
    blend.decay(1);
    assert_eq!(blend.strength_of(&happy()), 1);
    assert_eq!(blend.count(), 1, "还剩一点");
    blend.decay(5);
    assert_eq!(blend.strength_of(&happy()), 0);
    assert_eq!(blend.count(), 0, "衰减完了就没有了");
}

/// 10. 合并：逐态取较大强度，不会叠加超上限。
#[test]
fn merge_takes_max() {
    let weak = Blend::new().with(happy(), 1);
    let strong = Blend::new().with(happy(), 2).with(sad(), 1);
    let mut merged = weak;
    merged.merge(&strong);
    assert_eq!(merged.strength_of(&happy()), 2, "取较大的那个");
    assert_eq!(merged.strength_of(&sad()), 1, "新的感受被加进来");
    assert!(merged.count() <= 2);
}

/// 11. 强度上限被夹住：加 9 也不会超过 `MAX_STRENGTH`。
#[test]
fn strength_is_capped() {
    let blend = Blend::new().with(happy(), 9);
    assert_eq!(blend.strength_of(&happy()), MAX_STRENGTH);
}

/// 12. 同样的构造给出同样的读数（确定性）。
#[test]
fn blend_is_deterministic() {
    let build = || {
        Blend::new()
            .with(happy(), 2)
            .with(sad(), 1)
            .with(heavy(), 1)
    };
    assert_eq!(build(), build());
    assert_eq!(build().ambivalence(), build().ambivalence());
    assert_eq!(build().to_affect(), build().to_affect());
}

/// 13. `resolve` 承认一边：等强时保留 `Pos`，矛盾度归零。
#[test]
fn resolve_keeps_the_stronger_side() {
    let mut blend = Blend::new().with(happy(), 2).with(sad(), 2);
    assert!(blend.ambivalence() > 0.0, "一开始是矛盾的");
    assert!(blend.resolve(0), "愉悦维有对立，可以解");
    assert_eq!(blend.ambivalence(), 0.0, "解完就不矛盾了");
    assert_eq!(blend.strength_of(&happy()), 2, "等强时保留 Pos 一侧");
    assert_eq!(blend.strength_of(&sad()), 0, "Neg 一侧被丢掉");
}

/// 14. 没有对立的维度不动——不能凭空丢掉东西。
#[test]
fn resolve_on_clean_dimension_is_noop() {
    let mut blend = Blend::new().with(happy(), 2).with(tense(), 1);
    assert!(!blend.resolve(0), "愉悦维只有 Pos，不矛盾");
    assert_eq!(blend.count(), 2, "什么都不该丢");
}

/// 15. `resolve_all` 返回真正解决了几个维度。
#[test]
fn resolve_all_counts_dimensions() {
    let mut blend = Blend::new()
        .with(Affect::new(P, P, P), 2)
        .with(Affect::new(N, N, N), 2);
    assert!((blend.ambivalence() - 1.0).abs() < 1e-9);
    assert_eq!(blend.resolve_all(), 3, "三维全对立，解三个");
    assert_eq!(blend.ambivalence(), 0.0);
    assert_eq!(blend.count(), 1, "只剩全正那一个（等强保留 Pos）");
}

/// 16. 解释不消除矛盾：`ambivalence` 不变，但 `unexplained` 降下来。
#[test]
fn explain_marks_the_conflict_without_removing_it() {
    let mut blend = Blend::new().with(happy(), 2).with(sad(), 2);
    let before = blend.ambivalence();
    assert!(blend.explain(0), "愉悦维有矛盾，可以解释");
    assert_eq!(blend.ambivalence(), before, "矛盾还在");
    assert_eq!(blend.explained_count(), 1);
    assert!(
        blend.unexplained() < blend.ambivalence(),
        "已解释的部分不算「未解释」"
    );
    assert_eq!(blend.count(), 2, "两侧都还在——这正是与 resolve 的区别");
}

/// 17. 解释之后再取舍：矛盾没了，解释标记也随之失效。
#[test]
fn resolve_clears_the_explanation() {
    let mut blend = Blend::new().with(happy(), 2).with(sad(), 2);
    blend.explain(0);
    assert_eq!(blend.explained_count(), 1);
    assert!(blend.resolve(0));
    assert_eq!(blend.ambivalence(), 0.0);
    assert_eq!(blend.explained_count(), 0, "矛盾没了，解释也就不存在了");
}

/// 18. `explain_all` 返回新解释了几个维度。
#[test]
fn explain_all_counts_dimensions() {
    let mut blend = Blend::new()
        .with(Affect::new(P, P, P), 2)
        .with(Affect::new(N, N, N), 2);
    assert_eq!(blend.explain_all(), 3);
    assert_eq!(blend.explained_count(), 3);
    assert_eq!(blend.ambivalence(), 1.0, "矛盾还在——解释不是消除");
    assert_eq!(blend.unexplained(), 0.0, "但都已被理解");
    assert_eq!(blend.count(), 2, "两侧都还在");
}
