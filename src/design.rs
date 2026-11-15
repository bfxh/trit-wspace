//! 设计感：耦合 / 承重集中 / 脆弱 / 冗余 / 专一 / 张力。
//!
//! 回答的是「这个结构设计得好不好」，**不是**「能不能用」——后者是
//! [`crate::diagnose`] 的事。一个 100% 正确的网络完全可能是烂设计：某一行独自扛着
//! 绝大部分行为、一半样本碰一下就翻、三成参数是摆设、两条编辑互相抵消。
//!
//! ## 六个维度与原料
//!
//! | 维度 | 怎么算 | 原料 |
//! |---|---|---|
//! | 耦合 `coupling` | 成对编辑交互项非零的比例 | [`crate::interference`] |
//! | 承重集中 `load` | `max(changed_i) / Σ changed_i` | [`crate::probe`] |
//! | 脆弱 `fragility` | 「改一位就翻」的样本比例 | [`crate::perturb`] |
//! | 冗余 `redundancy` | 改了没区别的参数比例 | [`crate::attribution`] |
//! | 专一 `specificity` | `lost / changed` 的平均 | [`crate::attribution`] |
//! | 张力 `tension` | 交互项为负（互相抵消）的对数比例 | [`crate::interference`] |
//!
//! ## 只统计隐藏层
//!
//! 输出层结构固定（单输出网络只有一行），清零它必然全崩，所以它承重是**结构决定的**，
//! 不是设计选择。把输出层算进「承重集中」会让每个网络都被判成单点支柱。
//!
//! ## 所有读数都是抽样后的
//!
//! 承重的分母是**探过的隐藏行**；耦合与张力只在**承重行上的部分参数**之间测；冗余与
//! 专一只看**扫过的那批参数**。所以读数带 `sampled` 标记，只在同一判据内可比。
//!
//! ## 判据阈值是我们的取舍
//!
//! `LOAD_LIMIT` / `COUPLING_LIMIT` / `FRAGILITY_LIMIT` / `REDUNDANCY_LIMIT` /
//! `SPECIFICITY_FLOOR` 都是**人给的先验**，不是文献结论（见 `docs/DESIGN-SENSE.md` §3）。
//! 改一个数就换一种「性格」，测试 `defaults_are_pinned` 会立刻报警。
//!
//! 边界：能指出「结构上的问题」，判断不了「美」。目的本身（`Oracle`）是外面给的，
//! 判据错了，结构再好也是对准了错误的目标。

use crate::affect::Affect;
use crate::attribution::{AttributeOptions, Attribution, EditMode, ParamRef, attribute};
use crate::edit::Edit;
use crate::error::Result;
use crate::interference::analyze_interference;
use crate::net::Net;
use crate::oracle::Oracle;
use crate::perturb::{PerturbMode, perturb};
use crate::probe::{RowImpact, probe_rows_adaptive};
use crate::trit::Trit;

/// 承重集中的上限；超过即「单点支柱」。
pub const LOAD_LIMIT: f64 = 0.5;

/// 耦合的上限；超过即「改动不可分离」。
pub const COUPLING_LIMIT: f64 = 0.3;

/// 脆弱的上限；超过即「没有裕量」。
pub const FRAGILITY_LIMIT: f64 = 0.2;

/// 冗余的上限；超过即「结构比它需要的大」。
pub const REDUNDANCY_LIMIT: f64 = 0.3;

/// 专一的下限；低于即「职责不清」。
pub const SPECIFICITY_FLOOR: f64 = 0.8;

/// 诊断里最多列出几个坐标——够定位就行，不必把所有反例都倒出来。
pub const SAMPLE_LIMIT: usize = 4;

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
    /// 脆弱：改一位就翻的样本比例（0..=1）。
    pub fragility: f64,
    /// 冗余：改了没区别的参数比例（0..=1）。
    pub redundancy: f64,
    /// 专一：`lost / changed` 的平均（0..=1）。
    pub specificity: f64,
    /// 张力：交互项为负的对数比例（0..=1）。
    pub tension: f64,
    /// 参与耦合分析的编辑对数。
    pub pairs: usize,
    /// 其中交互项非零的对数。
    pub interactive: usize,
    /// 参与评估的隐藏行数。
    pub rows: usize,
    /// 实际扫描的参数数（冗余与专一的分母）。
    pub params: usize,
    /// 探针是否因预算做了抽样。
    pub sampled: bool,
    /// 最重的隐藏行（没有承重时是 `None`）。
    pub heaviest: Option<Heaviest>,
    /// 最脆的几个样本号。
    pub fragile: Vec<usize>,
    /// 几个纯冗余的参数坐标。
    pub redundant: Vec<ParamRef>,
    /// 专一性最差的那个参数。
    pub loosest: Option<ParamRef>,
    /// 互相抵消的编辑对（最多两对，够指认）。
    pub conflicts: Vec<(ParamRef, ParamRef)>,
}

impl DesignReading {
    /// 六条判据是否都过。
    #[must_use]
    pub fn is_sound(&self) -> bool {
        self.load < LOAD_LIMIT
            && self.coupling < COUPLING_LIMIT
            && self.fragility < FRAGILITY_LIMIT
            && self.redundancy < REDUNDANCY_LIMIT
            && self.specificity >= SPECIFICITY_FLOOR
            && self.tension == 0.0
    }

    /// 一句话诊断——**必须指到坐标**，否则就是拍脑袋打分。
    ///
    /// 多个病灶同时存在时，按「后果严重度」只报第一个：单点支柱 > 内耗 > 玻璃 >
    /// 摆设 > 纠缠 > 职责不清。
    #[must_use]
    pub fn verdict(&self) -> String {
        if self.is_sound() {
            return format!(
                "这个结构我看不出毛病：承重分散（load {:.2}）、改动可分离（coupling {:.2}）、\
                 有裕量（fragility {:.2}）、无摆设（redundancy {:.2}）、职责清楚（specificity {:.2}）、无内耗",
                self.load, self.coupling, self.fragility, self.redundancy, self.specificity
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
        if self.tension > 0.0 {
            let detail = self
                .conflicts
                .first()
                .map(|(left, right)| format!("；例如 {left:?} 与 {right:?}"))
                .unwrap_or_default();
            return format!(
                "别扭：{:.0}% 的编辑对互相抵消（修一处要由另一处来付）{detail}",
                self.tension * 100.0
            );
        }
        if self.fragility >= FRAGILITY_LIMIT {
            return format!(
                "别扭：{:.0}% 的样本「改一位就翻」（例如 {:?}），这结构没有裕量",
                self.fragility * 100.0,
                self.fragile
            );
        }
        if self.redundancy >= REDUNDANCY_LIMIT {
            return format!(
                "别扭：{:.0}% 的参数删了没区别（例如 {:?}），结构比它需要的大",
                self.redundancy * 100.0,
                self.redundant
            );
        }
        if self.coupling >= COUPLING_LIMIT {
            return format!(
                "别扭：{:.0}% 的编辑对不是独立的（coupling {:.2}），改一处会牵动别处",
                self.coupling * 100.0,
                self.coupling
            );
        }
        format!(
            "别扭：职责不清（specificity {:.2} < {:.2}），例如 {:?} 只会搅动无关样本",
            self.specificity, SPECIFICITY_FLOOR, self.loosest
        )
    }

    /// 把六维读数折成「对这份结构的感受」。
    ///
    /// **这是类比，不是测量。** PAD 描述情感，设计读数描述结构质量；把后者折成前者是
    /// 我们的选择，规则写在这里、可以被反驳：
    ///
    /// | 维度 | 规则 |
    /// |---|---|
    /// | 愉悦 | 六维全过 → `Pos`；有硬病灶（单点 / 内耗 / 摆设）→ `Neg`；只有软病灶 → `Zero` |
    /// | 唤醒 | 越界维度 ≥ 3 → `Pos`（紧张）；否则 `Zero`（平静） |
    /// | 支配 | 没病灶 → `Pos`（掌控）；有病灶但能指到坐标 → `Zero`；指不到 → `Neg` |
    ///
    /// 这样的一个直接后果：**能指到坐标，比「没问题」更接近掌控**——有病灶但知道病灶在
    /// 哪，`dominance` 是 `Zero`（知道但还没掌控），而不是 `Neg`（失控）。
    #[must_use]
    pub fn to_affect(&self) -> Affect {
        let hard =
            self.load >= LOAD_LIMIT || self.tension > 0.0 || self.redundancy >= REDUNDANCY_LIMIT;
        let soft = self.coupling >= COUPLING_LIMIT
            || self.fragility >= FRAGILITY_LIMIT
            || self.specificity < SPECIFICITY_FLOOR;
        let breaches = [
            self.load >= LOAD_LIMIT,
            self.coupling >= COUPLING_LIMIT,
            self.fragility >= FRAGILITY_LIMIT,
            self.redundancy >= REDUNDANCY_LIMIT,
            self.specificity < SPECIFICITY_FLOOR,
            self.tension > 0.0,
        ]
        .iter()
        .filter(|breach| **breach)
        .count();

        let pleasure = if hard {
            Trit::Neg
        } else if soft {
            Trit::Zero
        } else {
            Trit::Pos
        };
        let arousal = if breaches >= 3 { Trit::Pos } else { Trit::Zero };
        let located = self.heaviest.is_some()
            || self.loosest.is_some()
            || !self.conflicts.is_empty()
            || !self.redundant.is_empty()
            || !self.fragile.is_empty();
        let dominance = if breaches == 0 {
            Trit::Pos
        } else if located {
            Trit::Zero
        } else {
            Trit::Neg
        };

        Affect::new(pleasure, arousal, dominance)
    }
}

/// 评估选项。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DesignOptions {
    /// 行探针预算（探多少行）。
    pub probe_budget: usize,
    /// 最多取多少条编辑做耦合 / 张力分析。
    pub pair_budget: usize,
    /// 每条承重行取几个参数。
    pub per_row: usize,
    /// 参数归属最多扫多少个参数（0 = 全部）。
    pub scan_params: usize,
}

impl Default for DesignOptions {
    fn default() -> Self {
        Self {
            probe_budget: 64,
            pair_budget: 6,
            per_row: 2,
            scan_params: 256,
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

    // 耦合与张力共用一次成对扫描。
    let edits = probe_edits(net, &hidden, options.per_row, options.pair_budget);
    let pairing = coupling_and_tension(net, oracle, &edits)?;

    // 脆弱：逐样本、逐输入位翻转。
    let perturbed = perturb(net, oracle, PerturbMode::Flip)?;
    let fragile: Vec<usize> = perturbed
        .per_sample
        .iter()
        .filter(|sample| sample.flips > 0)
        .map(|sample| sample.sample)
        .take(SAMPLE_LIMIT)
        .collect();
    let fragility = if perturbed.samples == 0 {
        0.0
    } else {
        let count = perturbed
            .per_sample
            .iter()
            .filter(|sample| sample.flips > 0)
            .count();
        count as f64 / perturbed.samples as f64
    };

    // 冗余与专一：共用一次参数归属扫描。
    let attributed = attribute(
        net,
        oracle,
        &AttributeOptions {
            mode: EditMode::Flip,
            max_params: options.scan_params,
            top: options.scan_params,
            ..AttributeOptions::default()
        },
    )?;
    let redundant: Vec<ParamRef> = attributed
        .top
        .iter()
        .filter(|row| row.lost.is_empty() && row.changed.is_empty())
        .map(|row| row.param)
        .take(SAMPLE_LIMIT)
        .collect();
    let redundancy = if attributed.params == 0 {
        0.0
    } else {
        let count = attributed
            .top
            .iter()
            .filter(|row| row.lost.is_empty() && row.changed.is_empty())
            .count();
        count as f64 / attributed.params as f64
    };
    let scored: Vec<&Attribution> = attributed
        .top
        .iter()
        .filter(|row| !row.changed.is_empty())
        .collect();
    let specificity = if scored.is_empty() {
        1.0
    } else {
        scored.iter().map(|row| row.specificity).sum::<f64>() / scored.len() as f64
    };
    let loosest = scored
        .iter()
        .min_by(|left, right| left.specificity.total_cmp(&right.specificity))
        .map(|row| row.param);

    Ok(DesignReading {
        coupling: pairing.coupling,
        load,
        fragility,
        redundancy,
        specificity,
        tension: pairing.tension,
        pairs: pairing.pairs,
        interactive: pairing.interactive,
        rows: hidden.len(),
        params: attributed.params,
        sampled: report.sampled,
        heaviest,
        fragile,
        redundant,
        loosest,
        conflicts: pairing.conflicts,
    })
}

/// 在承重行上取若干参数，逐个翻转，作为耦合 / 张力分析的编辑集。
fn probe_edits(
    net: &Net,
    rows: &[&RowImpact],
    per_row: usize,
    limit: usize,
) -> Vec<(ParamRef, Edit)> {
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
            edits.push((
                ParamRef {
                    layer: impact.layer,
                    row: impact.row,
                    col: Some(col),
                },
                Edit::SetTrit {
                    layer: impact.layer,
                    row: impact.row,
                    col,
                    to: flip(*trit),
                },
            ));
        }
    }
    edits
}

/// 成对实测的结果：耦合与张力共用一次扫描。
#[derive(Default)]
struct Pairing {
    pairs: usize,
    interactive: usize,
    coupling: f64,
    tension: f64,
    conflicts: Vec<(ParamRef, ParamRef)>,
}

/// 成对实测交互项。
fn coupling_and_tension(net: &Net, oracle: &Oracle, edits: &[(ParamRef, Edit)]) -> Result<Pairing> {
    if edits.len() < 2 {
        return Ok(Pairing::default());
    }
    let list: Vec<Edit> = edits.iter().map(|(_, edit)| edit.clone()).collect();
    let report = analyze_interference(net, oracle, &list)?;
    let count = report.matrix.len();
    let mut pairs = 0usize;
    let mut interactive = 0usize;
    let mut negatives = 0usize;
    let mut conflicts = Vec::new();
    for left in 0..count {
        for right in (left + 1)..count {
            pairs += 1;
            let value = report.matrix[left][right];
            if value != 0 {
                interactive += 1;
            }
            if value < 0 {
                negatives += 1;
                if conflicts.len() < 2 {
                    conflicts.push((edits[left].0, edits[right].0));
                }
            }
        }
    }
    let ratio = |count: usize| {
        if pairs == 0 {
            0.0
        } else {
            count as f64 / pairs as f64
        }
    };
    Ok(Pairing {
        pairs,
        interactive,
        coupling: ratio(interactive),
        tension: ratio(negatives),
        conflicts,
    })
}

/// 三值翻转：保证改后与改前不同。
const fn flip(trit: Trit) -> Trit {
    match trit {
        Trit::Neg => Trit::Pos,
        Trit::Zero => Trit::Neg,
        Trit::Pos => Trit::Zero,
    }
}
