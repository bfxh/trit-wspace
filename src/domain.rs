//! 领域适配层：原始信号 → 三值输入（对标 BioWSP 的 EEG/ECG 迁移）。
//!
//! `Oracle` 只认「Trit 输入向量 + 期望输出」，本模块负责把波形 / 序列映射成 Trit 序列，
//! 让**同一份 `repair` 代码**在布尔域与信号域都能跑（升级路线 2.5 的判据）。

use crate::error::Result;
use crate::oracle::Oracle;
use crate::trit::Trit;

/// 逐样本三值化：`|x| < dead_zone` 记 `0`，否则按符号记 `±1`。
#[must_use]
pub fn tritize(x: f32, dead_zone: f32) -> Trit {
    if x.abs() < dead_zone {
        Trit::Zero
    } else if x > 0.0 {
        Trit::Pos
    } else {
        Trit::Neg
    }
}

/// 波形 → Trit 序列（逐样本三值化）。
#[must_use]
pub fn waveform(xs: &[f32], dead_zone: f32) -> Vec<Trit> {
    xs.iter().map(|&x| tritize(x, dead_zone)).collect()
}

/// 滑窗切分 + 标签函数 → [`Oracle`]。
///
/// `win` 是窗口长度、`hop` 是步长（至少 1）；每个窗口经 `dead_zone` 三值化后作为输入，
/// `label` 给出该窗口的期望输出。窗口数不足一个时返回空 oracle 会报错，由调用方保证。
pub fn windows(
    xs: &[f32],
    win: usize,
    hop: usize,
    dead_zone: f32,
    label: impl Fn(&[f32]) -> Vec<Trit>,
) -> Result<Oracle> {
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    let mut start = 0usize;
    while start + win <= xs.len() {
        let frame = &xs[start..start + win];
        inputs.push(waveform(frame, dead_zone));
        outputs.push(label(frame));
        start += hop.max(1);
    }
    Oracle::new(inputs, outputs)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 死区：`|x| < dead_zone` 判 0，其余按符号。
    #[test]
    fn tritize_respects_dead_zone() {
        assert_eq!(tritize(0.0, 0.1), Trit::Zero);
        assert_eq!(tritize(0.05, 0.1), Trit::Zero);
        assert_eq!(tritize(-0.05, 0.1), Trit::Zero);
        assert_eq!(tritize(0.5, 0.1), Trit::Pos);
        assert_eq!(tritize(-0.5, 0.1), Trit::Neg);
    }

    /// 波形转换保持长度与逐样本语义。
    #[test]
    fn waveform_converts_each_sample() {
        let xs = [0.0f32, 0.5, -0.5, 0.0];
        assert_eq!(
            waveform(&xs, 0.1),
            vec![Trit::Zero, Trit::Pos, Trit::Neg, Trit::Zero]
        );
    }

    /// 滑窗：数量 = floor((len - win) / hop) + 1，标签逐窗对齐。
    #[test]
    fn windows_splits_and_labels() {
        let xs: Vec<f32> = (0..10)
            .map(|i| if i % 2 == 0 { 0.5 } else { -0.5 })
            .collect();
        // win=4, hop=3 → start ∈ {0,3,6} → 3 个窗口
        let oracle = windows(&xs, 4, 3, 0.1, |frame| {
            // 标签：窗口首个样本的符号
            vec![if frame[0] > 0.0 { Trit::Pos } else { Trit::Neg }]
        })
        .expect("oracle");
        assert_eq!(oracle.inputs().len(), 3);
        assert_eq!(oracle.outputs().len(), 3);
    }

    /// 跨域判据：信号域构造的 Oracle 能直接被 `repair` 消费。
    ///
    /// 这里不跑真 repair（那需要 Net），只验证「Oracle 的输入维度一致、可构造」——
    /// 这是 `repair` 能接它的前提。
    #[test]
    fn signal_oracle_is_repair_compatible() {
        let xs: Vec<f32> = (0..16).map(|i| ((i as f32) * 0.3).sin()).collect();
        let oracle = windows(&xs, 4, 4, 0.2, |frame| {
            let s: f32 = frame.iter().sum();
            vec![if s > 0.0 { Trit::Pos } else { Trit::Neg }]
        })
        .expect("oracle");
        assert!(!oracle.inputs().is_empty());
        // 每个输入维度一致（repair 的 Net 需要固定输入宽度）
        let dim = oracle.inputs()[0].len();
        assert!(oracle.inputs().iter().all(|x| x.len() == dim));
    }
}
