//! 动机：在可枚举的动作里按「能消掉多少不确定性」来选。
//!
//! 这是「意图」的最小可验证形式——不是自由意志，是**一个有确定偏好序的选择器**：
//! 它自己决定下一步做什么，而不是等外面喂 `(sense, observation, label)`。
//!
//! ## 不确定性只有两种，都以「位」为单位
//!
//! | 来源 | 读数 |
//! |---|---|
//! | 对下一拍没预料 | `blind`（预测里有几位没把握） |
//! | 对自己不知道 | `ignorance`（自我描述里有几位是 `Zero`） |
//!
//! 两者可以相加，所以选择器不需要编造权重——它算的就是「这一动作能消掉几位不知道」。
//!
//! ## 三个动作，各有代价
//!
//! | 动作 | 收益 | 代价 |
//! |---|---|---|
//! | `Observe` | 削掉预测盲区（**期望值**，打个折） | 消耗世界的一拍 |
//! | `Speak(i)` | 补上一条自我断言（**确定**，正好 1 位） | 改自己一次 |
//! | `Resolve` | 消掉一维矛盾（`ambivalence × RESOLVE_GAIN`） | 丢掉那一维的另一侧 |
//! | `Reflect` | 不动，不确定性不增不减 | 无 |
//!
//! 折扣与代价是**人给的先验**，不是它学出来的：
//! [`OBSERVE_DISCOUNT`]（看一眼只是期望收益）、[`SEEN_DISCOUNT`]（见过起点再打个折）、
//! [`OBSERVE_COST`]（看一眼要花钱）、[`SPEAK_COST`]（改自己也花钱）。
//! 这些数字决定了它的「性格」——把 `OBSERVE_COST` 调大，它就变成一个懒得看的家伙。
//! 测试把这些后果钉住了，换参数会立刻有测试报警。
//!
//! ## 于是「好奇」不是外挂的特性
//!
//! 盲区越大，`Observe` 的期望收益越高，它就越倾向于**自己再多看一眼**；
//! 盲区归零，看就变成纯花钱，它歇着。这就是好奇的可计算形式：
//! 不是「被设计成好奇」，是「不知道这件事本身要被降低」。

use crate::affect::Affect;
use crate::trit::Trit;

/// 看一眼世界能消掉的盲区，按这个比例打折（期望收益）。
pub const OBSERVE_DISCOUNT: f64 = 0.5;

/// 起点已经见过时，看一眼的收益再打一次折。
///
/// 见过起点**不等于**知道它的去向：票可能只覆盖了其中几位。所以这里只打折，
/// 不像第一版那样一刀砍成零——那一版会让它在盲区仍满时就不再看，于是永远
/// 攒不出「有把握的预测」，也就永远不会有「惊讶」。
pub const SEEN_DISCOUNT: f64 = 0.5;

/// 看一眼世界的代价（以「位」为单位）。
pub const OBSERVE_COST: f64 = 0.25;

/// 改自己一条断言的代价。
pub const SPEAK_COST: f64 = 0.1;

/// 解决「一维矛盾」能消掉多少位不确定性。
pub const RESOLVE_GAIN: f64 = 2.0;

/// 承认一边的代价（丢掉另一侧的信息不是免费的）。
pub const RESOLVE_COST: f64 = 0.3;

/// 解释一维矛盾能消掉多少「未解释的」不确定性。
pub const EXPLAIN_GAIN: f64 = 2.5;

/// 解释的代价（挂一个解释比直接丢掉一侧便宜，但仍然不是免费的）。
pub const EXPLAIN_COST: f64 = 0.1;

/// 每一条未处理的报警，都会让「什么都不做」变得更贵。
pub const ALARM_COST: f64 = 0.2;

/// 报警位：预测落空。
pub const ALARM_SURPRISE_ERROR: u8 = 1 << 0;
/// 报警位：预测盲区。
pub const ALARM_SURPRISE_BLIND: u8 = 1 << 1;
/// 报警位：自我描述与实测不符。
pub const ALARM_MISMATCH: u8 = 1 << 2;
/// 报警位：自我描述长期空白。
pub const ALARM_COVERAGE: u8 = 1 << 3;

/// 报警指向的动作能多拿多少收益——「知道哪里不对」应该让对应的动作更值。
pub const ALARM_HINT: f64 = 0.5;

/// 一套先验参数——这是它的「性格」。
///
/// 默认值就是上面那些 `pub const`；[`crate::cycle::Cycle`] 持有一份可变的副本，
/// 于是它可以调整自己的性格（见 `Cycle::retune`）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Priors {
    /// `Observe` 的期望收益折扣。
    pub observe_discount: f64,
    /// 起点已见过时的额外折扣。
    pub seen_discount: f64,
    /// 看一眼的代价。
    pub observe_cost: f64,
    /// 改一条断言的代价。
    pub speak_cost: f64,
    /// 解决一维矛盾能消掉多少。
    pub resolve_gain: f64,
    /// 承认一边的代价。
    pub resolve_cost: f64,
    /// 解释一维矛盾能消掉多少。
    pub explain_gain: f64,
    /// 挂一个解释的代价。
    pub explain_cost: f64,
    /// 每条未处理报警让「什么都不做」变贵多少。
    pub alarm_cost: f64,
    /// 报警指向的动作能多拿多少。
    pub alarm_hint: f64,
}

impl Default for Priors {
    fn default() -> Self {
        Self {
            observe_discount: OBSERVE_DISCOUNT,
            seen_discount: SEEN_DISCOUNT,
            observe_cost: OBSERVE_COST,
            speak_cost: SPEAK_COST,
            resolve_gain: RESOLVE_GAIN,
            resolve_cost: RESOLVE_COST,
            explain_gain: EXPLAIN_GAIN,
            explain_cost: EXPLAIN_COST,
            alarm_cost: ALARM_COST,
            alarm_hint: ALARM_HINT,
        }
    }
}

/// 世界：它只能回答「这一拍你看到什么」，不替它决定看什么。
pub trait World {
    /// 世界的一拍：这一拍测到的感受、观测模式、标签。
    fn observe(&mut self) -> (Affect, Vec<Trit>, usize);

    /// 聚焦某一位的观测——默认转发到 [`Self::observe`]。
    ///
    /// 实现可以选择「只揭示这一位」，也可以原样返回全部。
    fn observe_focus(&mut self, _focus: Option<usize>) -> (Affect, Vec<Trit>, usize) {
        self.observe()
    }
}

/// 它能做的动作，全部可枚举。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// 去看世界一眼（消耗世界的一拍）。
    Observe,
    /// 把第 `index` 条自我断言照实测补上。
    Speak(usize),
    /// 给一维矛盾挂一个「解释」——矛盾还在，但它被理解了。
    Explain,
    /// 在一维矛盾上「承认一边」——消掉矛盾，代价是丢掉另一侧。
    Resolve,
    /// 什么都不做。
    Reflect,
}

impl Action {
    /// 平局时的固定次序：先看、再说、最后不动。
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Observe => 0,
            Self::Speak(_) => 1,
            Self::Explain => 2,
            Self::Resolve => 3,
            Self::Reflect => 4,
        }
    }

    /// 给日志看的一句话。
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Observe => "看一眼世界",
            Self::Speak(_) => "补一条自我描述",
            Self::Explain => "给个解释",
            Self::Resolve => "承认一边",
            Self::Reflect => "什么都不做",
        }
    }
}

/// 一个候选动作及其预期收益。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Proposal {
    /// 动作本身。
    pub action: Action,
    /// 预期能消掉多少「位」的不确定性（可为负：净亏）。
    pub gain: f64,
    /// 为什么是这个数（给日志看）。
    pub rationale: &'static str,
}

/// 决策所需的最小状态视图——不依赖 `Cycle` 内部，便于单独测试。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    /// 预测里有几位没把握（`Surprise::blind`）。
    pub blind: usize,
    /// 自我描述里有几位是 `Zero`。
    pub ignorance: usize,
    /// 第一条未知断言的序号——没有实测值时必须是 `None`（无从补起）。
    pub first_unknown: Option<usize>,
    /// 当前起点是否已被预测器见过。
    pub state_seen: bool,
    /// 感受里的矛盾度（0..=1）——同一维度上 Pos 与 Neg 同时在场。
    pub ambivalence: f64,
    /// 其中**还未被解释**的部分（0..=1）——已解释的矛盾不该急着取舍。
    pub unexplained: f64,
    /// 预测里第一处说错的位——`Observe` 会聚焦它。
    pub focus: Option<usize>,
    /// 报警通道的位掩码——不同报警指向不同动作。
    pub alarm_mask: u8,
}

/// 给所有候选动作打分，按收益降序返回。
///
/// 用默认先验打分——向后兼容的入口。
#[must_use]
pub fn propose(view: &View) -> Vec<Proposal> {
    propose_with(view, &Priors::default())
}

/// 用给定的先验打分——[`crate::cycle::Cycle`] 用这个，因为它会调整自己的先验。
///
/// 五个动作总是全部列出（`Speak` 只在有未知断言时出现），所以结果非空——
/// 调用方总能拿到一个选择，包括「什么都不做」。
#[must_use]
pub fn propose_with(view: &View, priors: &Priors) -> Vec<Proposal> {
    let mut proposals = Vec::with_capacity(5);

    // 「说的和实测不符」「一直没开口」这两类报警，指向「补一条自我描述」。
    let speak_hint = if view.alarm_mask & (ALARM_MISMATCH | ALARM_COVERAGE) != 0 {
        priors.alarm_hint
    } else {
        0.0
    };
    if let Some(index) = view.first_unknown {
        proposals.push(Proposal {
            action: Action::Speak(index),
            gain: 1.0 - priors.speak_cost + speak_hint,
            rationale: "有一条关于自己的断言还是空白，照实测补上；收益是确定的",
        });
    }

    // 没有未解释的矛盾时，「解释」和「取舍」根本不是选项——
    // 让它们留在候选里、只给个负收益，会导致「报警时去解释一个不存在的矛盾」。
    if view.unexplained > 0.0 {
        proposals.push(Proposal {
            action: Action::Explain,
            gain: view.unexplained * priors.explain_gain - priors.explain_cost,
            rationale: "有维度在互相拉扯，给它一个解释比丢掉一侧更好",
        });

        proposals.push(Proposal {
            action: Action::Resolve,
            gain: view.unexplained * priors.resolve_gain - priors.resolve_cost,
            rationale: "矛盾还没被理解，只能先承认一边把它压下去",
        });
    }

    // 「预测落空」「一直在盲区」这两类报警，指向「去看一眼」。
    // 报警指向「去看」；另外，如果刚才说错过了哪一位，也值得去看一眼。
    let observe_hint = if view.alarm_mask & (ALARM_SURPRISE_ERROR | ALARM_SURPRISE_BLIND) != 0
        || view.focus.is_some()
    {
        priors.alarm_hint
    } else {
        0.0
    };
    let (gain, rationale) = if view.blind == 0 {
        (-priors.observe_cost, "眼下没有盲区，看一眼纯粹是花钱")
    } else if view.state_seen {
        (
            view.blind as f64 * priors.observe_discount * priors.seen_discount
                - priors.observe_cost,
            "这个起点见过，但它的去向我还没把握透，收益再打个折",
        )
    } else {
        (
            view.blind as f64 * priors.observe_discount - priors.observe_cost,
            "预测里还有没把握的位，看一眼世界能削掉它们（期望收益打折）",
        )
    };
    proposals.push(Proposal {
        action: Action::Observe,
        gain: gain + observe_hint,
        rationale,
    });

    proposals.push(Proposal {
        action: Action::Reflect,
        gain: -(view.alarm_mask.count_ones() as f64 * priors.alarm_cost),
        rationale: if view.alarm_mask == 0 {
            "什么都不做，不确定性不增不减"
        } else {
            "明知有报警还歇着，是有代价的"
        },
    });

    proposals.sort_by(|left, right| {
        right
            .gain
            .total_cmp(&left.gain)
            .then_with(|| left.action.rank().cmp(&right.action.rank()))
    });
    proposals
}
