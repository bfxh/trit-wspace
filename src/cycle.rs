//! 一次完整运行：把感受、记忆、标签自检、自我描述、预测、脉冲接成一条通路。
//!
//! 之前几件「器官」各自能跑、各自有判据，但从来没有在同一次运行里互相喂过。
//! 这里把它们串起来，顺序是有依赖的，不是并列的调用清单：
//!
//! ```text
//! 观测 x + 感受 sense + 标签 label
//!      │
//!      ├─→ Memory::store(x)           记忆写入
//!      │     └─→ Memory::recall(x)    召回（验证写入）
//!      │           └─→ 「我记得住东西」= stored > 0
//!      ├─→ taxonomy::check(已见对象)  标签自检
//!      │     └─→ 「我的标签站得住」= is_sound()
//!      │
//!      └─→ 实测断言表 truth
//!            = [愉悦, 唤醒, 支配, 记得住, 标签站得住]
//!              │
//!              ├─→ SelfModel::mismatch/correct       说错了几位、要改哪几位
//!              ├─→ Predictor::assess(上一拍, truth)   我本来以为这一拍会怎样
//!              └─→ Lif::run(truth, 4)                放电读数
//! ```
//!
//! ## 一条纪律：运行不擅自改写自我描述
//!
//! [`Cycle::step`] 只**报告** `truth` 与 `correction`，不改自己。要改必须显式
//! [`Cycle::commit`]，改了还能 [`Cycle::revert`] 撤销。自我模型的价值就在这一步
//! 是可选的——如果每拍都自动改正，「它对自己说了什么」就没有独立地位了。
//!
//! ## 预期：第一次能说「我没想到」
//!
//! 每拍用上一拍的 `truth` 预测本拍（一阶三值转移，见 `crate::predict`），
//! **先评估惊讶、再学习**。第一拍没有上一拍，所以 `predicted` 全 `Zero`、
//! `surprise.blind == ASSERTIONS`——它诚实表示「我还没有任何预期」，而不是假装猜中。
//!
//! 这一步让「问题」第一次有了可计算的入口：`error` 持续不为零，就是「它一直没料到」；
//! `blind` 持续不为零，就是「它一直在盲区里」。两个都要看——只报 `error` 会奖励
//! 不预测的懒惰（什么都不猜就永远不会错）。
//!
//! ## 脉冲那一步的语义
//!
//! 五个神经元全兴奋互连（自反馈为 0）、阈值 3：单条断言的注入只有 ±1，不足以
//! 发放；**两条同号断言同时注入才会点燃**。于是放电数是「这一拍它的自我描述有
//! 多少内部一致」的指纹——而不是又一个与前面无关的模块。
//!
//! ## 自主：自己选下一步
//!
//! [`Cycle::autonomous_step`] 不再接收 `(sense, observation, label)`——它自己看
//! [`Cycle::view`]，按 `crate::motive` 的收益排序选一个动作。世界的答案仍由
//! [`World`] 的实现决定：**它能决定看什么，不能决定看到什么**。
//!
//! 三件事因此第一次连起来：盲区大就去看（好奇）、自我描述有空就补（自知）、
//! 两样都没有就歇着（不瞎忙）。而「什么时候算够」是人给的三条先验参数——
//! 参见 `crate::motive` 的 `OBSERVE_DISCOUNT` / `OBSERVE_COST` / `SPEAK_COST`。
//!
//! ## 读懂：从行为反推感受
//!
//! [`Cycle::step_reading`] 不再接收 `sense`——它用 [`Reader`] 从观测里反推感受，
//! 并带回一个置信度。读法是 [`Cycle::teach`] 教出来的：**不教，它就读不出来**。
//!
//! 读不准的位数会折算进 [`Cycle::view`] 的盲区，所以「我读不准」直接变成
//! 「我该再看一眼」——不需要另造一套机制。（至此第二步与第三步是同一件事的两面。）
//!
//! ## 自我监视：多通道自检
//!
//! 每拍把四个读数记进 [`Monitor`] 的滑动窗口：`surprise.error` / `surprise.blind` /
//! `mismatch` / `coverage`。[`Cycle::self_check`] 用「持续越界 + 趋势不降」判断
//! 「这个行为不对」——单次越界只是噪声，卡住了才是问题。
//!
//! 边界：这是一次**运行**，不是一个人。它串起了五个子系统并给出可复算的读数，
//! 不产生主观体验；能说「我没想到会这样」，说不出「我知道为什么会这样」；
//! 能自己决定做什么，不能自己决定要什么；能读懂被教过的感受，读不懂没人教过的。

use std::collections::HashSet;

use crate::affect::Affect;
use crate::blend::Blend;
use crate::edit::{Journal, Patch};
use crate::error::{Error, Result};
use crate::feeling::{Facts, Feeling};
use crate::memory::Memory;
use crate::monitor::{DEFAULT_WINDOW, Monitor};
use crate::motive::{
    self, ALARM_COVERAGE, ALARM_MISMATCH, ALARM_SURPRISE_BLIND, ALARM_SURPRISE_ERROR, Action,
    Priors, Proposal, View, World,
};
use crate::predict::{Predictor, Surprise};
use crate::reader::{Reader, Reading};
use crate::self_model::SelfModel;
use crate::snn::{Lif, SpikeTrace};
use crate::taxonomy::{self, LabelQuality};
use crate::trit::Trit;

/// 实测断言表的位数：三位感受 + 一位记忆 + 一位标签 + 一位「我的行为有效吗」
/// + 两位自我知识（语言学 / 心理学）。
///
/// 知识位不是外挂的标签：每一位都由**已经在跑的器官**给出实测——
/// 语言学看读心读得准不准（`Reader`），心理学看还有没有没被理解的拉扯（`Blend`）。
///
/// 为什么没有「神经学」这一位：试过用「记忆召回是否精确」当实测，结果它在 Hopfield
/// 容量接近上限时会来回翻——同一段语义里 truth 抖动，一阶预测就永远学不到东西。
/// 抖的读数不该进断言表，宁可少一位。世界那三门（历史 / 政治 / 社会）同理：
/// 内核现在没有它们的实测来源，硬加上去只会变成编出来的「我知道」。
pub const ASSERTIONS: usize = 8;

/// 脉冲模拟的 tick 数。
pub const TICKS: usize = 4;

/// 每次 `retune` 把对应代价降低多少。
pub const RETUNE_STEP: f64 = 0.05;

/// 一次 `step` 之后的全部读数。
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    /// 第几拍（从 1 开始）。
    pub tick: usize,
    /// 这一拍测到的感受。
    pub affect: Affect,
    /// 从记忆召回的模式。
    pub recalled: Vec<Trit>,
    /// 召回是否与写入的模式逐位相同。
    pub recall_exact: bool,
    /// 已见过的对象数（标签自检的样本量）。
    pub objects: usize,
    /// 已用过的不同标签数。
    pub labels: usize,
    /// 标签体系诊断。
    pub label_quality: LabelQuality,
    /// 实测断言表：`[愉悦, 唤醒, 支配, 记得住, 标签站得住]`。
    pub truth: Vec<Trit>,
    /// 对本拍 `truth` 的预测——由上一拍推出；第 1 拍没有上一拍，全 `Zero`。
    pub predicted: Vec<Trit>,
    /// 预期与实际的差：`error` 是有把握却落空，`blind` 是没把握。
    pub surprise: Surprise,
    /// 它自己的说法（自我描述）。
    pub claims: Vec<Trit>,
    /// 说错了几位（`Zero` 不计）。
    pub mismatch: usize,
    /// 覆盖率：明确声称的比例。
    pub coverage: f64,
    /// 照实测改正所需的补丁——**未施加**，由调用方决定。
    pub correction: Patch,
    /// 这一拍的放电读数。
    pub trace: SpikeTrace,
}

impl Step {
    /// 净脉冲总数（兴奋与抑制按绝对值累加）。
    #[must_use]
    pub fn spike_total(&self) -> usize {
        self.trace
            .spikes
            .iter()
            .map(|count| count.unsigned_abs() as usize)
            .sum()
    }

    /// 是否没有说错。
    #[must_use]
    pub fn is_consistent(&self) -> bool {
        self.mismatch == 0
    }
}

/// 一次自主决策的结果：选了什么、为什么、以及（如果看了）那一拍的读数。
#[derive(Clone, Debug, PartialEq)]
pub struct Autonomous {
    /// 选中的动作。
    pub action: Action,
    /// 为什么选它。
    pub rationale: &'static str,
    /// 预期能消掉多少位不确定性。
    pub expected_gain: f64,
    /// `Explain` 真正解释了几个维度的矛盾（其他动作恒为 0）。
    pub explained: usize,
    /// `Resolve` 真正解决了几个维度的矛盾（其他动作恒为 0）。
    pub resolved: usize,
    /// 只有 `Observe` 会产生一次 `step`；`Speak` / `Explain` / `Resolve` / `Reflect` 不消耗世界。
    pub step: Option<Step>,
}

/// 一个把五件器官串起来的运行体。
#[derive(Clone, Debug)]
pub struct Cycle {
    affect: Affect,
    blend: Blend,
    memory: Memory,
    self_model: SelfModel,
    lif: Lif,
    monitor: Monitor,
    predictor: Predictor,
    reader: Reader,
    priors: Priors,
    last_surprise: Surprise,
    last_reading: Option<Reading>,
    last_truth: Option<Vec<Trit>>,
    observed: Vec<(Vec<Trit>, usize)>,
    ticks: usize,
}

impl Cycle {
    /// 新建：记忆宽度 `width`、自我描述 `ASSERTIONS` 位、脉冲网络 `ASSERTIONS` 个神经元。
    ///
    /// 一开始什么都不知道（自我描述全 `Zero`、预测器空），记忆为空，感受中性。
    pub fn new(width: usize) -> Result<Self> {
        if width == 0 {
            return Err(Error::Shape {
                what: "memory width",
                expected: 1,
                got: 0,
            });
        }
        Ok(Self {
            affect: Affect::neutral(),
            blend: Blend::new(),
            memory: Memory::new(width),
            self_model: SelfModel::new(ASSERTIONS)?,
            lif: all_excitatory(ASSERTIONS, 3)?,
            monitor: Monitor::new(DEFAULT_WINDOW),
            predictor: Predictor::new(ASSERTIONS)?,
            reader: Reader::new(width)?,
            priors: Priors::default(),
            last_surprise: Surprise::default(),
            last_reading: None,
            last_truth: None,
            observed: Vec::new(),
            ticks: 0,
        })
    }

    /// 一拍：写记忆 → 召回 → 标签自检 → 实测断言 → 预测/惊讶 → 自我对照 → 放电。
    ///
    /// `sense` 是这一拍测到的感受（由调用方从行为反推），`observation` 是记忆宽度
    /// 的观测模式，`label` 是给它打的标签。
    pub fn step(&mut self, sense: Affect, observation: &[Trit], label: usize) -> Result<Step> {
        // 先做可能失败的两步：出错时不留下「感受已改、记忆未写」的半更新状态。
        self.memory.store(observation)?;
        let recalled = self.memory.recall(observation, 20)?;
        let recall_exact = recalled == observation;

        self.affect = sense;

        // 标签自检：累积的对象越多，诊断越有信息量。
        self.observed.push((observation.to_vec(), label));
        let quality = self.label_quality();

        // 实测：全部由前面的器官产生，不是外部传进来的结论。
        let truth = self.truth(&quality);

        // 预期：用上一拍的 truth 预测本拍；先评估惊讶，再把这次转移学进去。
        let predicted = match &self.last_truth {
            Some(previous) => self.predictor.predict(previous)?,
            None => vec![Trit::Zero; ASSERTIONS],
        };
        let surprise = match &self.last_truth {
            Some(previous) => self.predictor.assess(previous, &truth)?,
            None => Surprise {
                error: 0,
                blind: ASSERTIONS,
                first_error: None,
            },
        };
        self.last_surprise = surprise;
        if let Some(previous) = self.last_truth.take() {
            self.predictor.learn(&previous, &truth)?;
        }
        self.last_truth = Some(truth.clone());

        // 自我描述 vs 实测：只报告，不擅自改写。
        let claims = self.self_model.bits();
        let mismatch = self.self_model.mismatch(&truth)?;
        let coverage = self.self_model.coverage();
        let correction = self.self_model.correct(&truth)?;

        // 脉冲：把断言表当注入电流。
        let injection: Vec<i32> = truth.iter().map(|trit| i32::from(trit.to_i8())).collect();
        let trace = self.lif.run(&injection, TICKS);

        // 多通道自我监视：每拍记一笔，诊断留给 `self_check`。
        self.monitor.watch("surprise.error", surprise.error as f64);
        self.monitor.watch("surprise.blind", surprise.blind as f64);
        self.monitor.watch("mismatch", mismatch as f64);
        self.monitor.watch("coverage", coverage);

        self.ticks += 1;
        Ok(Step {
            tick: self.ticks,
            affect: self.affect,
            recalled,
            recall_exact,
            objects: self.observed.len(),
            labels: self.distinct_labels(),
            label_quality: quality,
            truth,
            predicted,
            surprise,
            claims,
            mismatch,
            coverage,
            correction,
            trace,
        })
    }

    /// 自我监视器（多通道滑动窗口）。
    #[must_use]
    pub fn monitor(&self) -> &Monitor {
        &self.monitor
    }

    /// 设置当前感受（混合形式）——这是「多投注意力」里情感的那一路。
    pub fn feel(&mut self, blend: Blend) {
        self.blend = blend;
    }

    /// 当前感受（混合）。
    #[must_use]
    pub fn blend(&self) -> &Blend {
        &self.blend
    }

    /// 多通道自检：哪些行为「不对」。
    ///
    /// 「不对」不是单次越界，是**持续**越界：通道在窗口里一直有问题、趋势又不降。
    /// 每条发现都带通道名、最新值、均值、趋势——够定位，不只是「感觉不对」。
    #[must_use]
    pub fn self_check(&self) -> Vec<Finding> {
        let mut findings = Vec::new();
        for (channel, verdict, alarm) in [
            (
                "surprise.error",
                "预测一直落空：有把握的判断持续被打破",
                self.monitor.stagnant("surprise.error"),
            ),
            (
                "surprise.blind",
                "一直在盲区：多拍的预测完全没把握",
                self.monitor.stagnant("surprise.blind"),
            ),
            (
                "mismatch",
                "自我描述一直错：说的和实测持续不符",
                self.monitor.stagnant("mismatch"),
            ),
            (
                "coverage",
                "一直没开口：自我描述长期空白",
                self.monitor.pinned_below("coverage", 0.01),
            ),
        ] {
            if !alarm {
                continue;
            }
            let (Some(latest), Some(mean), Some(trend)) = (
                self.monitor.latest(channel),
                self.monitor.mean(channel),
                self.monitor.trend(channel),
            ) else {
                continue;
            };
            findings.push(Finding {
                channel,
                latest,
                mean,
                trend,
                verdict,
            });
        }
        findings
    }

    /// 施加一次自我修正（通常是 `Step::correction`），返回可撤销的日志。
    pub fn commit(&mut self, patch: &Patch) -> Result<Journal> {
        self.self_model.apply(patch)
    }

    /// 撤销一次自我修正。
    pub fn revert(&mut self, journal: Journal) {
        self.self_model.undo(journal);
    }

    /// 让它主动声称一条断言（不经实测）。
    pub fn claim(&mut self, index: usize, value: Trit) -> Result<Journal> {
        self.self_model.claim(index, value)
    }

    /// 当前感受。
    #[must_use]
    pub fn affect(&self) -> Affect {
        self.affect
    }

    /// 它对自己这份感受的读数：是什么、从哪来、有多确定、要不要说。
    ///
    /// 原料全部是已经算好的读数——感受、混合、说错几位、覆盖率、报警位。
    /// 这个函数不新增任何状态，也不替调用方做决定：它只回答「现在这份感受
    /// 值不值得说」，说不说仍然由调用方（或语言层）拿主意。
    #[must_use]
    pub fn feeling(&self) -> Feeling {
        let mismatch = match &self.last_truth {
            Some(truth) => self.self_model.mismatch(truth).unwrap_or(0),
            None => 0,
        };
        Feeling::read(&Facts {
            affect: self.affect,
            blend: self.blend,
            mismatch,
            coverage: self.self_model.coverage(),
            assertions: ASSERTIONS,
            alarms: self.view().alarm_mask,
        })
    }

    /// 记忆。
    #[must_use]
    pub fn memory(&self) -> &Memory {
        &self.memory
    }

    /// 自我模型。
    #[must_use]
    pub fn self_model(&self) -> &SelfModel {
        &self.self_model
    }

    /// 预测器（它学到的一阶转移）。
    #[must_use]
    pub fn predictor(&self) -> &Predictor {
        &self.predictor
    }

    /// 读法（它学到的「什么样子对应什么感受」）。
    #[must_use]
    pub fn reader(&self) -> &Reader {
        &self.reader
    }

    /// 教它一次：「这种样子，是这种感受」。
    ///
    /// 没有这一步它就永远读不出来——读懂是学来的，不是天生的。
    pub fn teach(&mut self, sense: Affect, observation: &[Trit]) -> Result<()> {
        self.reader.teach(observation, &sense)
    }

    /// 上一次读出来的结果（还没读过就是 `None`）。
    #[must_use]
    pub fn last_reading(&self) -> Option<Reading> {
        self.last_reading
    }

    /// **自己读懂这一拍**：从观测反推感受，再走一拍。
    ///
    /// 返回读法和那一拍的读数，调用方能看见「它读成了什么、有多确定」。
    /// 读不准的位数会进入 [`Cycle::view`] 的盲区，于是它更倾向于再去看一眼。
    pub fn step_reading(&mut self, observation: &[Trit], label: usize) -> Result<(Step, Reading)> {
        let reading = self.reader.read(observation)?;
        self.last_reading = Some(reading);
        let step = self.step(reading.affect, observation, label)?;
        Ok((step, reading))
    }

    /// 决策所需的状态视图。
    ///
    /// 还没有任何实测值时，`blind` 报满（它对下一拍确实一无所知）、
    /// `first_unknown` 为 `None`（没有实测值就补不起来），于是只能去看。
    #[must_use]
    pub fn view(&self) -> View {
        let has_truth = self.last_truth.is_some();
        let reading_uncertainty = self.last_reading.map_or(0, |reading| reading.uncertainty());
        let alarm_mask = self
            .self_check()
            .iter()
            .fold(0u8, |mask, finding| mask | alarm_bit(finding.channel));
        View {
            blind: if has_truth {
                (self.last_surprise.blind + reading_uncertainty).min(ASSERTIONS)
            } else {
                ASSERTIONS
            },
            ignorance: self.self_model.ignorance(),
            first_unknown: if has_truth {
                self.self_model
                    .bits()
                    .iter()
                    .position(|trit| *trit == Trit::Zero)
            } else {
                None
            },
            state_seen: self
                .last_truth
                .as_ref()
                .is_some_and(|truth| self.predictor.seen(truth).unwrap_or(false)),
            ambivalence: self.blend.ambivalence(),
            unexplained: self.blend.unexplained(),
            focus: self.last_surprise.first_error,
            alarm_mask,
        }
    }

    /// 所有候选动作，按预期收益降序。
    #[must_use]
    pub fn propose(&self) -> Vec<Proposal> {
        motive::propose_with(&self.view(), &self.priors)
    }

    /// 当前先验（它的「性格」）。
    #[must_use]
    pub fn priors(&self) -> Priors {
        self.priors
    }

    /// 根据报警调整自己的先验——「改变性格」的最小版本。
    ///
    /// - `mismatch` / `coverage` 报警 → 降低 `speak_cost`（更愿意说）
    /// - `surprise` 报警 → 降低 `observe_cost`（更愿意看）
    ///
    /// 返回调整了几项；没有对应报警时不动。
    pub fn retune(&mut self) -> usize {
        let mask = self
            .self_check()
            .iter()
            .fold(0u8, |mask, finding| mask | alarm_bit(finding.channel));
        let mut adjusted = 0;
        if mask & (ALARM_MISMATCH | ALARM_COVERAGE) != 0 {
            self.priors.speak_cost = (self.priors.speak_cost - RETUNE_STEP).max(0.0);
            adjusted += 1;
        }
        if mask & (ALARM_SURPRISE_ERROR | ALARM_SURPRISE_BLIND) != 0 {
            self.priors.observe_cost = (self.priors.observe_cost - RETUNE_STEP).max(0.0);
            adjusted += 1;
        }
        adjusted
    }

    /// 选中收益最高的动作。
    #[must_use]
    pub fn choose(&self) -> Proposal {
        self.propose()
            .into_iter()
            .next()
            .expect("propose 恒至少返回一个动作")
    }

    /// **自主一拍**：自己决定做什么，不再由外面喂观测。
    ///
    /// `Observe` 才会向世界要一拍；`Speak` 只改自己；`Reflect` 什么都不做。
    /// 世界的答案仍由 [`World`] 的实现决定——它能决定看什么，不能决定看到什么。
    pub fn autonomous_step(&mut self, world: &mut impl World) -> Result<Autonomous> {
        let choice = self.choose();
        let mut resolved = 0usize;
        let mut explained = 0usize;
        let step = match choice.action {
            Action::Observe => {
                let focus = self.view().focus;
                let (sense, observation, label) = world.observe_focus(focus);
                Some(self.step(sense, &observation, label)?)
            }
            Action::Speak(index) => {
                let truth = self.last_truth.as_ref().ok_or(Error::Shape {
                    what: "truth for speak",
                    expected: ASSERTIONS,
                    got: 0,
                })?;
                let value = *truth.get(index).ok_or(Error::OutOfBounds {
                    layer: 0,
                    row: index,
                    col: 0,
                })?;
                self.self_model.claim(index, value)?;
                None
            }
            Action::Explain => {
                explained = self.blend.explain_all();
                None
            }
            Action::Resolve => {
                resolved = self.blend.resolve_all();
                None
            }
            Action::Reflect => None,
        };
        Ok(Autonomous {
            action: choice.action,
            rationale: choice.rationale,
            expected_gain: choice.gain,
            explained,
            resolved,
            step,
        })
    }

    /// 已跑了几拍。
    #[must_use]
    pub fn ticks(&self) -> usize {
        self.ticks
    }

    /// 已见过的对象（对象 → 标签）。
    #[must_use]
    pub fn observed(&self) -> &[(Vec<Trit>, usize)] {
        &self.observed
    }

    /// 对已见对象做一次标签自检。
    #[must_use]
    pub fn label_quality(&self) -> LabelQuality {
        let views: Vec<(&[Trit], usize)> = self
            .observed
            .iter()
            .map(|(bits, label)| (bits.as_slice(), *label))
            .collect();
        taxonomy::check(&views)
    }

    /// 实测断言表。
    #[must_use]
    fn truth(&self, quality: &LabelQuality) -> Vec<Trit> {
        vec![
            self.affect.pleasure,
            self.affect.arousal,
            self.affect.dominance,
            if self.memory.stored() > 0 {
                Trit::Pos
            } else {
                Trit::Neg
            },
            if quality.is_sound() {
                Trit::Pos
            } else {
                Trit::Neg
            },
            // 第六位：我的行为有效吗——由自我监视决定。
            // 窗口没满时 `self_check` 恒为空，于是这一位是 `Pos`（暂时没发现问题）。
            if self.self_check().is_empty() {
                Trit::Pos
            } else {
                Trit::Neg
            },
            // 第七位：语言学——我能不能把看到的样子读回成感受。
            // 还没教过它读、或者读得含糊（margin < 2），这一位就是 Neg：
            // 不是「不懂」，是「还读不出来」。
            if self
                .last_reading
                .is_some_and(|reading| reading.is_confident())
            {
                Trit::Pos
            } else {
                Trit::Neg
            },
            // 第八位：心理学——心里有没有还没被理解的拉扯。
            // 已解释的矛盾不算：理解不等于消除，但足以让它不再「堵着」。
            if self.blend.unexplained() == 0.0 {
                Trit::Pos
            } else {
                Trit::Neg
            },
        ]
    }

    /// 用过的不同标签数。
    fn distinct_labels(&self) -> usize {
        let labels: HashSet<usize> = self.observed.iter().map(|(_, label)| *label).collect();
        labels.len()
    }
}

/// 一条自我监视的发现：哪个通道、什么样子、为什么算「不对」。
#[derive(Clone, Debug, PartialEq)]
pub struct Finding {
    /// 通道名。
    pub channel: &'static str,
    /// 最新一笔。
    pub latest: f64,
    /// 窗口均值。
    pub mean: f64,
    /// 趋势（后半窗口减前半窗口）。
    pub trend: f64,
    /// 一句话判断。
    pub verdict: &'static str,
}

/// 通道名 → 报警位。
fn alarm_bit(channel: &str) -> u8 {
    match channel {
        "surprise.error" => ALARM_SURPRISE_ERROR,
        "surprise.blind" => ALARM_SURPRISE_BLIND,
        "mismatch" => ALARM_MISMATCH,
        "coverage" => ALARM_COVERAGE,
        _ => 0,
    }
}

/// `n` 个神经元全兴奋互连（自反馈为 0）、给定阈值。
fn all_excitatory(n: usize, threshold: i32) -> Result<Lif> {
    let mut weights = vec![0i8; n * n];
    for row in 0..n {
        for col in 0..n {
            if row != col {
                weights[row * n + col] = 1;
            }
        }
    }
    Lif::new(weights, threshold)
}
