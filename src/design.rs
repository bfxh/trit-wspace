//! 设计感（最小版）：耦合 + 承重集中。
//!
//! 回答的是「这个结构设计得好不好」，**不是**「能不能用」——后者是
//! [`crate::diagnose`] 的事。一个 100% 正确的网络完全可能是烂设计：某一行独自扛着
//! 绝大部分行为（单点支柱），或者改任何一处都会牵动别处（耦合地狱）。
//! `diagnose` 对这两种一律说 `exact = true, 没问题`，这里说的恰恰是这些。
//!
//! ## 只有两维，先验证判据站得住
//!
//! 完整设计有六维（耦合 / 承重集中 / 脆弱 / 冗余 / 专一 / 张力，见
//! `docs/DESIGN-SENSE.md`）。这里只做前两维，理由是它们**原料现成、一次调用出读数**，
//! 足以先回答一个问题：这套判据能不能把「好设计」和「单点支柱」区分开。
//!
//! ## 只统计隐藏层
//!
//! 输出层结构固定（单输出网络只有一行），清零它必然全崩，所以它承重是**结构决定的**，
//! 不是设计选择。把输出层算进「承重集中」会让每个网络都被判成单点支柱。
//!
//! ## 两个读数都是「抽样后的」
//!
//! - 承重的分母是**探过的隐藏行**的 `changed` 之和（`probe_budget` 可能抽样）；
//! - 耦合只在**承重行上的部分参数**之间测，不是全参数两两测。
//!
//! 所以读数带 `sampled` 标记，且只在同一判据内可比。
//!
//! 边界：能指出「结构上的问题」，判断不了「美」。目的本身（`Oracle`）是外面给的，
//! 判据错了，结构再好也是对准了错误的目标。

use crate::edit::Edit;
use crate::error::Result;
use crate::interference::analyze_interference;
use crate::net::Net;
use crate::oracle::Oracle;
use crate::probe::{RowImpact, probe_rows_adaptive};
use crate::trit::Trit;

/// 承重集中的上限；超过即「单点支柱」。
///
/// 这是**我们的取舍**，不是文献结论（见 `docs/DESIGN-SENSE.md` §3）。
pub const LOAD_LIMIT: f64 = 0.5;

/// 耦合的上限；超过即「改动不可分离」。
pub const COUPLING_LIMIT: f64 = 0.3;

/// 最重的那一行。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Heaviest {
    /// 层号。
    pub layer: usize,
    /// 行号。
    pub row: usize,
    /// 清零该行后输出变化的样本数。
    pub changed: usize,
    /// 占隐藏层 `changed` 总和的比例（0..=1）。
    pub share: f64,
}

/// 一次设计判断的读数。
#[derive(Clone, Debug, PartialEq)]
pub struct DesignReading {
    /// 耦合：成对编辑里交互项非零的比例（0..=1）。
    pub coupling: f64,
    /// 承重集中：最重的隐藏行占了多少（0..=1）。
    pub load: f64,
    /// 参与耦合分析的编辑对数。
    pub pairs: usize,
    /// 其中交互项非零的对数。
    pub interactive: usize,
    /// 参与评估的隐藏行数。
    pub rows: usize,
    /// 探针是否因预算做了抽样。
    pub sampled: bool,
    /// 最重的隐藏行（没有承重时是 `None`）。
    pub heaviest: Option<Heaviest>,
}

impl DesignReading {
    /// 两条判据是否都过。
    #[must_use]
    pub fn is_sound(&self) -> bool {
        self.load < LOAD_LIMIT && self.coupling < COUPLING_LIMIT
    }

    /// 一句话诊断——**必须指到坐标**，否则就是拍脑袋打分。
    #[must_use]
    pub fn verdict(&self) -> String {
        if self.is_sound() {
            return format!(
                "这个结构我看不出毛病：承重分散（load {:.2}）、改动可分离（coupling {:.2}）",
                self.load, self.coupling
            );
        }
        if let Some(heaviest) = self.heaviest.filter(|_| self.load >= LOAD_LIMIT) {
            return format!(
                "别扭：第 {} 层第 {} 行承担了隐藏层 {:.0}% 的行为（changed {}），它没有替代",
                heaviest.layer,
                heaviest.row,
                heaviest.share * 100.0,
                heaviest.changed
            );
        }
        format!(
            "别扭：{:.0}% 的编辑对不是独立的（coupling {:.2}），改一处会牵动别处",
            self.coupling * 100.0,
            self.coupling
        )
    }
}

/// 评估选项。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DesignOptions {
    /// 行探针预算（探多少行）。
    pub probe_budget: usize,
    /// 最多取多少条编辑做耦合分析。
    pub pair_budget: usize,
    /// 每条承重行取几个参数。
    pub per_row: usize,
}

impl Default for DesignOptions {
    fn default() -> Self {
        Self {
            probe_budget: 64,
            pair_budget: 6,
            per_row: 2,
        }
    }
}

/// 跑一次设计判断。
pub fn design(net: &Net, oracle: &Oracle, options: &DesignOptions) -> Result<DesignReading> {
    oracle.check_arch(net)?;
    let report = probe_rows_adaptive(net, oracle, options.probe_budget, 0)?;

    // 只统计隐藏层：输出层承重是结构决定的，不是设计选择。
    let hidden_depth = net.depth().saturating_sub(1);
    let hidden: Vec<&RowImpact> = report
        .top
        .iter()
        .filter(|impact| impact.layer < hidden_depth)
        .collect();

    let total: usize = hidden.iter().map(|impact| impact.zero.changed).sum();
    let heaviest = hidden
        .iter()
        .filter(|impact| impact.zero.changed > 0)
        .max_by_key(|impact| impact.zero.changed)
        .map(|impact| Heaviest {
            layer: impact.layer,
            row: impact.row,
            changed: impact.zero.changed,
            share: if total == 0 {
                0.0
            } else {
                impact.zero.changed as f64 / total as f64
            },
        });
    let load = heaviest.map_or(0.0, |heaviest| heaviest.share);

    let edits = probe_edits(net, &hidden, options.per_row, options.pair_budget);
    let (pairs, interactive, coupling) = coupling_of(net, oracle, &edits)?;

    Ok(DesignReading {
        coupling,
        load,
        pairs,
        interactive,
        rows: hidden.len(),
        sampled: report.sampled,
        heaviest,
    })
}

/// 在承重行上取若干参数，逐个翻转，作为耦合分析的编辑集。
fn probe_edits(net: &Net, rows: &[&RowImpact], per_row: usize, limit: usize) -> Vec<Edit> {
    let mut edits = Vec::new();
    for impact in rows {
        if edits.len() >= limit {
            break;
        }
        let Some(layer) = net.layer(impact.layer) else {
            continue;
        };
        let Some(values) = layer.row(impact.row) else {
            continue;
        };
        for (col, trit) in values.iter().enumerate().take(per_row) {
            if edits.len() >= limit {
                break;
            }
            edits.push(Edit::SetTrit {
                layer: impact.layer,
                row: impact.row,
                col,
                to: flip(*trit),
            });
        }
    }
    edits
}

/// 成对实测交互项，返回 `(对数, 非零对数, 耦合比例)`。
fn coupling_of(net: &Net, oracle: &Oracle, edits: &[Edit]) -> Result<(usize, usize, f64)> {
    if edits.len() < 2 {
        return Ok((0, 0, 0.0));
    }
    let report = analyze_interference(net, oracle, edits)?;
    let count = report.matrix.len();
    let mut pairs = 0usize;
    let mut interactive = 0usize;
    for left in 0..count {
        for right in (left + 1)..count {
            pairs += 1;
            if report.matrix[left][right] != 0 {
                interactive += 1;
            }
        }
    }
    let coupling = if pairs == 0 {
        0.0
    } else {
        interactive as f64 / pairs as f64
    };
    Ok((pairs, interactive, coupling))
}

/// 三值翻转：保证改后与改前不同。
const fn flip(trit: Trit) -> Trit {
    match trit {
        Trit::Neg => Trit::Pos,
        Trit::Zero => Trit::Neg,
        Trit::Pos => Trit::Zero,
    }
}
