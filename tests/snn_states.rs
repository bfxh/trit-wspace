//! SNN 状态空间穷举：膜电位初值 × 输入。
//!
//! `Oracle` 穷举输入域；这里补上**膜电位初值**这一维——只看 0 初值会漏掉
//! 「静默时等价、被激励时才不同」的突触改动。

use trit_wspace::snn::{Lif, first_divergence};

/// 4 神经元、阈值 2：`0` 号的电位经 `w[1*4+0]` 补给 `1` 号。
fn chain() -> Lif {
    let n = 4;
    let mut w = vec![0i8; n * n];
    w[n] = 1;
    Lif::new(w, 2).expect("lif")
}

/// 同形状但无突触：永远静默。
fn chain_cut() -> Lif {
    Lif::new(vec![0i8; 4 * 4], 2).expect("lif")
}

/// 1. `run_from` 在空/零初值时必须与 `run` 逐字段相同。
#[test]
fn run_from_zero_matches_run() {
    let lif = chain();
    let input = [1, 0, 0, 0];
    assert_eq!(lif.run_from(&[], &input, 6), lif.run(&input, 6));
    assert_eq!(lif.run_from(&[0, 0, 0, 0], &input, 6), lif.run(&input, 6));
}

/// 2. 非零初值确实能改变轨迹——否则穷举初值没有意义。
#[test]
fn nonzero_initial_state_changes_trace() {
    let lif = chain();
    let quiet = [0, 0, 0, 0];
    let excited = [1, 0, 0, 0];
    assert_ne!(
        lif.run_from(&quiet, &quiet, 3),
        lif.run_from(&excited, &quiet, 3),
        "非零初值应改变脉冲轨迹"
    );
}

/// 3. 同一个网络与自己比对：状态空间内不存在反例。
#[test]
fn first_divergence_none_for_identical() {
    let lif = chain();
    let inputs = vec![vec![0, 0, 0, 0], vec![1, 0, 0, 0]];
    assert_eq!(
        first_divergence(&lif, &lif.clone(), &inputs, 3, 1).expect("search"),
        None
    );
}

/// 4. 单看 0 初值会漏掉突触差异；穷举初值必须找到反例。
#[test]
fn first_divergence_finds_weight_change() {
    let left = chain();
    let right = chain_cut();
    let inputs = vec![vec![0, 0, 0, 0]];
    assert_eq!(
        left.run_from(&[], &inputs[0], 3),
        right.run_from(&[], &inputs[0], 3),
        "0 初值下两者都静默——只看初值会漏"
    );
    let found = first_divergence(&left, &right, &inputs, 3, 1)
        .expect("search")
        .expect("应有反例");
    assert_eq!(found.1, inputs[0]);
    assert!(
        found.0.iter().any(|&p| p != 0),
        "反例必须来自非零初值: {found:?}"
    );
    // 反例可复算：用返回的初值跑，轨迹确实不同
    assert_ne!(
        left.run_from(&found.0, &found.1, 3),
        right.run_from(&found.0, &found.1, 3)
    );
}

/// 5. 神经元数不同无法比较——报错，不假装等价。
#[test]
fn first_divergence_rejects_size_mismatch() {
    let small = chain();
    let other = Lif::new(vec![0i8; 9], 1).expect("lif");
    assert!(first_divergence(&small, &other, &[vec![0, 0, 0, 0]], 3, 1).is_err());
}

/// 6. 状态空间超限必须报错，不得静默给出「等价」的假结论。
#[test]
fn first_divergence_rejects_huge_space() {
    let lif = chain();
    let inputs = vec![vec![0, 0, 0, 0]];
    assert!(first_divergence(&lif, &lif.clone(), &inputs, 3, 1_000).is_err());
}

/// 7. 输入维度不符也报错。
#[test]
fn first_divergence_rejects_bad_input_width() {
    let lif = chain();
    assert!(first_divergence(&lif, &lif.clone(), &[vec![0, 1]], 3, 1).is_err());
}
