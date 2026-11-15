//! 有限状态机的编码性质测试。

use trit_wspace::Trit;
use trit_wspace::state_machine::{ALPHABET, INPUTS, Machine, STATES, all_sequences, one_hot};

/// 1. 状态机是确定性的：同输入同轨迹。
#[test]
fn vending_is_deterministic() {
    let machine = Machine::vending();
    let seq = [0, 1, 1, 2, 0];
    assert_eq!(machine.trace(0, &seq), machine.trace(0, &seq));
}

/// 2. trace 长度 = 输入数 + 1（含初始状态）。
#[test]
fn trace_length_is_inputs_plus_one() {
    let machine = Machine::vending();
    for len in 0..=6 {
        let seq = vec![0usize; len];
        assert_eq!(machine.trace(0, &seq).len(), len + 1, "len={len}");
    }
}

/// 3. 编码矩阵每列**恰好一个** `Pos`（其余 `Neg`）。
#[test]
fn encode_has_exactly_one_pos_per_column() {
    let machine = Machine::vending();
    let trits = machine.encode();
    assert_eq!(trits.len(), STATES * ALPHABET);
    for column in 0..ALPHABET {
        let positives = (0..STATES)
            .filter(|&row| trits[row * ALPHABET + column] == Trit::Pos)
            .count();
        assert_eq!(positives, 1, "列 {column} 应恰有一个 Pos");
    }
}

/// 4. 编码 → 解码往返还原。
#[test]
fn encode_decode_roundtrip() {
    let machine = Machine::vending();
    assert_eq!(Machine::decode(&machine.encode()).expect("decode"), machine);
}

/// 5. 编码里没有 `Zero`（`Zero` 在符号匹配下要求「恰好为 0」，是踩过的坑）。
#[test]
fn encode_has_no_zero() {
    let machine = Machine::vending();
    assert!(
        machine.encode().iter().all(|trit| *trit != Trit::Zero),
        "编码只用 ±1"
    );
}

/// 6. 同列两个 `Pos` → 解码报错（无法确定转移）。
#[test]
fn decode_rejects_multiple_pos() {
    let mut trits = Machine::vending().encode();
    // 给第 0 列再加一个 Pos
    let column = 0usize;
    for row in 0..STATES {
        if trits[row * ALPHABET + column] == Trit::Pos {
            continue;
        }
        trits[row * ALPHABET + column] = Trit::Pos;
        break;
    }
    assert!(Machine::decode(&trits).is_err(), "多 Pos 必须报错");
}

/// 7. 同列没有 `Pos` → 解码报错。
#[test]
fn decode_rejects_missing_pos() {
    let mut trits = Machine::vending().encode();
    for row in 0..STATES {
        trits[row * ALPHABET] = Trit::Neg;
    }
    assert!(Machine::decode(&trits).is_err(), "缺 Pos 必须报错");
}

/// 8. 长度不对 → 解码报错。
#[test]
fn decode_rejects_wrong_length() {
    assert!(Machine::decode(&[Trit::Pos; 3]).is_err());
}

/// 9. 单步验证集有 `STATES * INPUTS` 个样本。
#[test]
fn single_step_oracle_has_all_pairs() {
    let oracle = Machine::vending().single_step_oracle().expect("oracle");
    assert_eq!(oracle.len(), ALPHABET);
}

/// 10. 状态机编码成 `Net` 后，对自己 oracle 零失配。
#[test]
fn self_net_has_zero_loss() {
    let machine = Machine::vending();
    let oracle = machine.single_step_oracle().expect("oracle");
    let net = machine.to_net().expect("net");
    assert_eq!(oracle.loss(&net).expect("loss"), 0);
    assert!(oracle.exact(&net).expect("exact"));
}

/// 11. 改一条转换 → trace 必然变化（状态机无冗余的直接证据）。
#[test]
fn tamper_one_transition_changes_trace() {
    let machine = Machine::vending();
    let mut tampered = machine.clone();
    // 把「已投币 + 选择」从「已选」改成「退币」
    tampered.next[1][1] = 4;
    assert_ne!(
        machine.trace(0, &[0, 1]),
        tampered.trace(0, &[0, 1]),
        "改一条转换必须改变 trace"
    );
}

/// 12. 长度 `n` 的输入序列恰有 `INPUTS^n` 条。
#[test]
fn all_sequences_counts_match() {
    assert_eq!(all_sequences(0).len(), 1);
    assert_eq!(all_sequences(1).len(), INPUTS);
    assert_eq!(all_sequences(3).len(), INPUTS.pow(3));
    assert_eq!(all_sequences(5).len(), INPUTS.pow(5));
}

/// 13. `one_hot` 只有一个 `Pos`，其余全是 `Neg`。
#[test]
fn one_hot_is_single_pos() {
    for state in 0..STATES {
        let row = one_hot(state);
        assert_eq!(row.len(), STATES);
        assert_eq!(row.iter().filter(|trit| **trit == Trit::Pos).count(), 1);
        assert_eq!(row[state], Trit::Pos);
    }
}
