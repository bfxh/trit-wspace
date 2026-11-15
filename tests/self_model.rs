//! 自我模型的测试：可编辑、可回滚、可被实测驳回。
//!
//! 重点是两条容易糊在一起的判据不能混：
//! **「没说错」**（mismatch == 0）与**「说了东西」**（coverage > 0）是两件事，
//! 全 `Zero` 的自我模型满足前者、违反后者。

use trit_wspace::Trit;
use trit_wspace::self_model::SelfModel;

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;
const Z: Trit = Trit::Zero;

/// 实测到的「真实状态」：四位全明确。
const TRUTH: [Trit; 4] = [P, N, N, P];

/// 1. 新建的自我模型「什么都不知道」——不说错，但也没说任何东西。
#[test]
fn new_model_is_ignorant_and_silent() {
    let model = SelfModel::new(4).expect("new");
    assert_eq!(model.size(), 4);
    assert_eq!(model.bits(), vec![Z; 4]);
    assert_eq!(model.ignorance(), 4);
    assert_eq!(model.certainty(), 0);
    assert_eq!(model.coverage(), 0.0);
    // 什么都没说，自然什么都没说错——这只是「沉默」，不是「自知」
    assert_eq!(model.mismatch(&TRUTH).expect("mismatch"), 0);
    assert!(model.is_consistent(&TRUTH).expect("consistent"));
}

/// 2. `claim` 只改一位，且 `Journal` 能逐位撤销。
#[test]
fn claim_changes_one_bit_and_rolls_back() {
    let mut model = SelfModel::new(4).expect("new");
    let journal = model.claim(0, P).expect("claim");
    assert_eq!(model.bits(), vec![P, Z, Z, Z]);
    assert_eq!(model.certainty(), 1);
    assert_eq!(model.mismatch(&TRUTH).expect("mismatch"), 0, "位 0 说对了");

    model.undo(journal);
    assert_eq!(model.bits(), vec![Z; 4], "撤销后逐位还原");
    assert_eq!(model.certainty(), 0);
}

/// 3. 说错会被抓到；撤销这句错误的自我认识后，`mismatch` 归零。
#[test]
fn wrong_claim_is_counted_and_undoes() {
    let mut model = SelfModel::new(4).expect("new");
    let journal = model.claim(1, P).expect("claim"); // 实测是 N
    assert_eq!(model.mismatch(&TRUTH).expect("mismatch"), 1);
    assert!(!model.is_consistent(&TRUTH).expect("consistent"));
    assert_eq!(model.coverage(), 0.25);

    model.undo(journal);
    assert_eq!(model.mismatch(&TRUTH).expect("mismatch"), 0);
    assert_eq!(model.coverage(), 0.0);
}

/// 4. `Zero`（不知道）不计入 `mismatch`——沉默不是错误，但也不是知识。
#[test]
fn unknown_is_not_an_error() {
    let mut model = SelfModel::new(4).expect("new");
    model.claim(2, N).expect("claim"); // 说对一位
    assert_eq!(model.mismatch(&TRUTH).expect("mismatch"), 0);
    assert_eq!(model.ignorance(), 3, "另三位仍不知道");
    assert!((model.coverage() - 0.25).abs() < 1e-9);
}

/// 5. `correct` 后 `mismatch == 0`、覆盖率拉满；再 `correct` 得到空补丁（幂等）。
#[test]
fn correct_reaches_full_coverage_and_is_idempotent() {
    let mut model = SelfModel::new(4).expect("new");
    let patch = model.correct(&TRUTH).expect("correct");
    assert_eq!(patch.len(), 4, "四位都不知道，需要四次改正");
    let journal = model.apply(&patch).expect("apply");
    assert_eq!(model.bits(), TRUTH.to_vec());
    assert_eq!(model.mismatch(&TRUTH).expect("mismatch"), 0);
    assert_eq!(model.coverage(), 1.0);

    let again = model.correct(&TRUTH).expect("correct");
    assert!(again.is_empty(), "已经全对，不该再产生编辑");

    model.undo(journal);
    assert_eq!(model.bits(), vec![Z; 4]);
}

/// 6. 撤销一次修正，`mismatch` 回到修正前的值——「知错」本身可以反悔。
#[test]
fn undoing_a_correction_returns_to_previous_mismatch() {
    let mut model = SelfModel::new(4).expect("new");
    model.claim(0, N).expect("claim"); // 故意说错一位
    model.claim(1, N).expect("claim"); // 说对
    let before = model.mismatch(&TRUTH).expect("mismatch");
    assert_eq!(before, 1);

    let patch = model.correct(&TRUTH).expect("correct");
    let journal = model.apply(&patch).expect("apply");
    assert_eq!(model.mismatch(&TRUTH).expect("mismatch"), 0);

    model.undo(journal);
    assert_eq!(
        model.mismatch(&TRUTH).expect("mismatch"),
        before,
        "撤销修正应回到修正前的说错量"
    );
    assert_eq!(model.bits(), vec![N, N, Z, Z]);
}

/// 7. 全 `Pos`：覆盖率满格，但会被实测大面积驳回——自信与准确是两件事。
#[test]
fn all_positive_is_certain_but_wrong() {
    let model = SelfModel::from_bits(&[P, P, P, P]).expect("from_bits");
    assert_eq!(model.coverage(), 1.0);
    assert_eq!(model.mismatch(&TRUTH).expect("mismatch"), 2, "位 1、2 说错");
    assert!(!model.is_consistent(&TRUTH).expect("consistent"));
}

/// 8. `claim` 越界必须报错，不静默忽略。
#[test]
fn claim_out_of_bounds_is_rejected() {
    let mut model = SelfModel::new(4).expect("new");
    assert!(model.claim(4, P).is_err());
    assert!(model.bit(4).is_none());
    assert_eq!(model.bit(3), Some(Z));
}

/// 9. 空断言表被拒绝——没有断言的「自我」无从编辑或驳回。
#[test]
fn empty_model_is_rejected() {
    assert!(SelfModel::new(0).is_err());
    assert!(SelfModel::from_bits(&[]).is_err());
}

/// 10. 实测长度不符必须报错，而不是按较短的一侧静默比较。
#[test]
fn mismatch_rejects_wrong_length() {
    let model = SelfModel::new(4).expect("new");
    assert!(model.mismatch(&[P, N]).is_err());
    assert!(model.correct(&[P, N, N, P, P]).is_err());
}

/// 11. `certainty + ignorance == size`，`coverage` 与二者自洽。
#[test]
fn readings_agree_with_each_other() {
    let model = SelfModel::from_bits(&[P, Z, N, Z]).expect("from_bits");
    assert_eq!(model.certainty(), 2);
    assert_eq!(model.ignorance(), 2);
    assert_eq!(model.certainty() + model.ignorance(), model.size());
    assert!((model.coverage() - 0.5).abs() < 1e-9);
}

/// 12. 自我描述与权重走同一套工件：单层 `size × 1` 的 `Net`。
#[test]
fn model_is_a_single_layer_artifact() {
    let model = SelfModel::new(5).expect("new");
    let net = model.net();
    assert_eq!(net.depth(), 1);
    assert_eq!(net.output_dim(), 5, "5 条断言");
    assert_eq!(net.input_dim(), 1, "恒定一位自我指示输入");
    assert_eq!(net.arch(), vec![1, 5]);
}

/// 14. 自我指示投影回来的断言表，必须与存储的断言表逐位相同。
#[test]
fn projection_from_the_self_indicator_matches_bits() {
    let model = SelfModel::from_bits(&[P, Z, N, P]).expect("from_bits");
    assert_eq!(model.project().expect("project"), model.bits());
    assert_eq!(model.project().expect("project"), vec![P, Z, N, P]);
}

/// 13. `correct` 是「只改错的」：说对的位不产生编辑。
#[test]
fn correct_only_edits_wrong_bits() {
    let model = SelfModel::from_bits(&[P, N, Z, P]).expect("from_bits");
    let patch = model.correct(&TRUTH).expect("correct");
    assert_eq!(patch.len(), 1, "只有位 2 需要补上");
    assert!(patch.edits().len() == 1);
}
