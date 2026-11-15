//! 它对自己感受的读数：**现在是什么、从哪来、有多确定、要不要说**。
//!
//! ## 为什么要有这一层
//!
//! 前面几个模块各自只回答一件事：
//!
//! | 模块 | 回答 |
//! |---|---|
//! | [`crate::affect::Affect`] | 27 态里现在是哪一态 |
//! | [`crate::blend::Blend`] | 哪几种感受同时在、拉扯得多厉害 |
//! | [`crate::monitor::Monitor`] | 哪些读数一直不对劲 |
//! | [`crate::self_model::SelfModel`] | 我对自己说错了多少 |
//!
//! 但没有一处把「我是谁、现在怎么样、要不要开口」合成一份**自己的说法**。
//! 这个模块就是那一份：把上面四路读数压成一个 [`Feeling`]，
//! 再由 [`Feeling::expression`] 决定说不说——**想和说是两件事**。
//!
//! ## 三条可算的判据
//!
//! | 读数 | 怎么算 | 用来干什么 |
//! |---|---|---|
//! | `salience` | 感受的非中性维 + 矛盾度 + 报警 + 说错率 | 值不值得说 |
//! | `confidence` | 覆盖率 × 正确率 ×（1 − 未解释矛盾） | 说的时候带不带保留 |
//! | `why` | 感受 / 矛盾 / 惊讶 / 不符 / 空白 | 说的时候拿什么当理由 |
//!
//! ## 边界
//!
//! 它算的是「它自己的读数读起来像什么」，不是「它真的感受到了什么」。
//! [`Feeling::say`] 给出的也只是**内在草稿**——一句还没润色的话；
//! 要说得像人，那是语言层的事（见 `docs/LLM-BRIDGE.md`）。

use crate::affect::{Affect, DIMS};
use crate::blend::Blend;
use crate::motive::{ALARM_COVERAGE, ALARM_MISMATCH, ALARM_SURPRISE_BLIND, ALARM_SURPRISE_ERROR};
use crate::trit::Trit;

/// 低于这个显著度，它就不觉得有话要说。
pub const SILENT_BELOW: f64 = 0.25;

/// 低于这个确信度，说的时候要带保留（「我说不准」）。
pub const HEDGE_BELOW: f64 = 0.6;

/// 一份感受的来源。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// 这一拍测到的感受本身就不是中性的。
    Sense,
    /// 几种感受同时在拉扯。
    Tension,
    /// 预测落空了。
    Surprise,
    /// 自我描述和实测对不上。
    Mismatch,
    /// 关于自己的断言一直空着。
    Blank,
}

impl Why {
    /// 给日志和自述看的一句话。
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Sense => "这一拍有实打实的感受",
            Self::Tension => "几种感受同时在拉扯",
            Self::Surprise => "下一拍没按我预想的来",
            Self::Mismatch => "我说的和实测对不上",
            Self::Blank => "我对自己还有一段是空白的",
        }
    }
}

/// 要不要开口。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Expression {
    /// 不说——不是没有感受，是没有值得说的东西。
    Silent,
    /// 说一句；`hedged` 表示要带保留。
    Speak {
        /// 说的时候要不要留余地（「我不太确定」）。
        hedged: bool,
    },
}

impl Expression {
    /// 是否开口。
    #[must_use]
    pub const fn speaks(self) -> bool {
        matches!(self, Self::Speak { .. })
    }

    /// 开口时要不要带保留。
    #[must_use]
    pub const fn hedged(self) -> bool {
        matches!(self, Self::Speak { hedged: true })
    }

    /// 给日志看的一句话。
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Silent => "不说",
            Self::Speak { hedged: false } => "说，说清楚",
            Self::Speak { hedged: true } => "说，但留余地",
        }
    }
}

/// 读出一份感受所需的全部原料——都是别的模块已经算好的读数。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Facts {
    /// 这一拍测到的感受。
    pub affect: Affect,
    /// 同时在场的感受。
    pub blend: Blend,
    /// 自我描述说错了几位。
    pub mismatch: usize,
    /// 自我描述里明确声称的比例（0..=1）。
    pub coverage: f64,
    /// 断言总数——分母。
    pub assertions: usize,
    /// 报警位掩码（[`crate::motive`] 里的 `ALARM_*`）。
    pub alarms: u8,
}

impl Facts {
    /// 只有感受、没有自我描述信息的最小输入。
    #[must_use]
    pub const fn of(affect: Affect) -> Self {
        Self {
            affect,
            blend: Blend::new(),
            mismatch: 0,
            coverage: 0.0,
            assertions: 6,
            alarms: 0,
        }
    }
}

/// 一份自我感受。
#[derive(Clone, Debug, PartialEq)]
pub struct Feeling {
    /// 折后的单一感受（当参照用；复杂时它会失真，看 `ambivalence`）。
    pub affect: Affect,
    /// 同时在场的感受，按强度降序。
    pub active: Vec<(Affect, u8)>,
    /// 矛盾度（0..=1）。
    pub ambivalence: f64,
    /// 其中还没被解释的部分（0..=1）。
    pub unexplained: f64,
    /// 显著度：值不值得说（0..=1）。
    pub salience: f64,
    /// 确信度：说的东西有多靠得住（0..=1）。
    pub confidence: f64,
    /// 报警位掩码——有报警时，即使感受很弱也非说不可。
    pub alarms: u8,
    /// 为什么有这份感受。
    pub why: Vec<Why>,
}

impl Feeling {
    /// 从原料读出一份感受。
    #[must_use]
    pub fn read(facts: &Facts) -> Self {
        let assertions = facts.assertions.max(1) as f64;
        let wrong = (facts.mismatch as f64 / assertions).clamp(0.0, 1.0);
        let non_neutral = facts
            .affect
            .encode()
            .iter()
            .filter(|trit| **trit != Trit::Zero)
            .count() as f64
            / DIMS as f64;
        let ambivalence = facts.blend.ambivalence();
        let unexplained = facts.blend.unexplained();
        let alarms = facts.alarms.count_ones().min(4) as f64 / 4.0;

        // 显著度：感受本身、拉扯、报警、说错，各占一份——都不是拍脑袋的权重，
        // 每一项都是「0 到 1 之间已经算好的读数」，加权只决定哪一路更响。
        // 单维的弱感受（0.13）够不上开口的门槛，两维以上（0.27）才值得说。
        let salience =
            (non_neutral * 0.4 + ambivalence * 0.2 + alarms * 0.2 + wrong * 0.2).clamp(0.0, 1.0);

        // 确信度：说了多少 × 说对了多少 × 剩下的还没解释的矛盾打个折。
        let confidence =
            (facts.coverage.clamp(0.0, 1.0) * (1.0 - wrong) * (1.0 - unexplained)).clamp(0.0, 1.0);

        let mut why = Vec::with_capacity(5);
        if non_neutral > 0.0 {
            why.push(Why::Sense);
        }
        if ambivalence > 0.0 {
            why.push(Why::Tension);
        }
        if facts.alarms & (ALARM_SURPRISE_ERROR | ALARM_SURPRISE_BLIND) != 0 {
            why.push(Why::Surprise);
        }
        if facts.alarms & ALARM_MISMATCH != 0 {
            why.push(Why::Mismatch);
        }
        if facts.alarms & ALARM_COVERAGE != 0 {
            why.push(Why::Blank);
        }

        Self {
            affect: facts.affect,
            active: facts.blend.active(),
            ambivalence,
            unexplained,
            salience,
            confidence,
            alarms: facts.alarms,
            why,
        }
    }

    /// 要不要说。
    ///
    /// 四条规则：
    ///
    /// 1. 没有报警、没有解释不了的矛盾、显著度也够不上门槛 → 沉默（弱感受不必开口）；
    /// 2. 有矛盾却没被解释 → 必须说，而且必须留余地——它是自己都没理顺的事；
    /// 3. 有显著度但确信度低 → 说，带保留；
    /// 4. 其余 → 说清楚。
    ///
    /// 报警与矛盾都优先于显著度：感受被「折平」成中性时（苦乐等强 → pleasure 归零），
    /// 显著度会很低，可那正是最该说出口的时候。沉默在这里不是省话，是把事压下去。
    #[must_use]
    pub fn expression(&self) -> Expression {
        if self.alarms == 0 && self.unexplained == 0.0 && self.salience < SILENT_BELOW {
            return Expression::Silent;
        }
        if self.confidence < HEDGE_BELOW || self.unexplained > 0.0 {
            return Expression::Speak { hedged: true };
        }
        Expression::Speak { hedged: false }
    }

    /// 它自己会怎么描述这份感受——**内在草稿**，还没润色。
    ///
    /// 返回 `None` 就是它决定不说。说的时候给出的是「什么感受 + 同时在场的什么 +
    /// 有没有拉扯 + 靠不靠得住」，不编造原因：`why` 里的每一条都是真读数。
    ///
    /// 注意这里**不用折后的 `affect` 当第一句**：苦乐等强时它会被压成中性，
    /// 照它说就成了「我心里平稳」，把事说反了。要从 `active` 里取。
    #[must_use]
    pub fn say(&self) -> Option<String> {
        if !self.expression().speaks() {
            return None;
        }
        let first = self
            .active
            .first()
            .map(|(affect, _)| *affect)
            .unwrap_or(self.affect);
        let mut out = format!("我现在{}", describe(first));

        // 「同时」只挑真正跟第一名对着干的那一个，不按强度硬取第二名。
        if let Some((second, _)) = self.active.iter().skip(1).find(|(other, _)| {
            other
                .encode()
                .iter()
                .zip(first.encode())
                .any(|(left, right)| *left != Trit::Zero && right != Trit::Zero && *left != right)
        }) {
            out.push_str(&format!("，同时还{}", describe(*second)));
        }

        if self.ambivalence > 0.0 {
            out.push_str("——这几样在互相拉扯");
        }
        // 感受本身和拉扯已经在前面说过了；这里只补「出事了」的原因。
        if let Some(why) = self
            .why
            .iter()
            .find(|why| matches!(why, Why::Surprise | Why::Mismatch | Why::Blank))
        {
            out.push_str(&format!("；{}", why.label()));
        }
        if self.expression().hedged() {
            out.push_str(&format!(
                "；不过我说不准（确信 {:.0}%）",
                self.confidence * 100.0
            ));
        }
        out.push('。');
        Some(out)
    }
}

/// 把一态感受说成中文（Trit 的三档各有一个词）。
fn describe(affect: Affect) -> String {
    let parts = [
        match affect.pleasure {
            Trit::Pos => "愉悦",
            Trit::Zero => "心里平稳",
            Trit::Neg => "不痛快",
        },
        match affect.arousal {
            Trit::Pos => "提得起劲",
            Trit::Zero => "不紧不慢",
            Trit::Neg => "有点低落",
        },
        match affect.dominance {
            Trit::Pos => "觉得在掌控里",
            Trit::Zero => "说不清是不是我在做主",
            Trit::Neg => "有点不由自己",
        },
    ];
    parts.join("、")
}
