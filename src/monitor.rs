//! 自我监视：多通道记录自己的读数，发现「这个行为不对」。
//!
//! 单个读数越界不算「不对」——那可能只是噪声。真正的「不对」是**持续**的：
//! 某个通道在滑动窗口里一直越界，而且趋势不降。这个模块把这件事做成可算的判据。
//!
//! ## 多通道（这就是「多投注意力」的可计算版本）
//!
//! 同时看几类信号，每类一个通道：
//!
//! | 通道 | 看什么 |
//! |---|---|
//! | `surprise.error` | 有把握的预测落空了几位 |
//! | `surprise.blind` | 没预料到几位 |
//! | `mismatch` | 自我描述与实测差了几位 |
//! | `coverage` | 自我描述覆盖了多少 |
//!
//! 判据由调用方给（[`crate::cycle::Cycle::self_check`]），这里只负责**记录与趋势**。
//!
//! ## 「卡住了」和「在变坏」是两件事
//!
//! - **在变坏**：趋势为正（后半窗口比前半高）；
//! - **卡住了**：窗口已满、且每个值都 > 0、且趋势平——一直有问题但不再变化。
//!
//! 后者更隐蔽：它不制造新闻，但也没有在好转。`stagnant` 专门抓这个。
//!
//! 边界：这是「对自己读数的统计监护」，不是「良心」。它能说「这个行为一直在错」，
//! 不能说自己该不该改。

use std::collections::{BTreeMap, VecDeque};

/// 默认窗口长度（拍）。
pub const DEFAULT_WINDOW: usize = 8;

/// 趋势判定：后半均值减前半均值的绝对值小于它，就算「平」。
pub const FLAT: f64 = 0.1;

/// 多通道滑动窗口监视器。
#[derive(Clone, Debug, PartialEq)]
pub struct Monitor {
    window: usize,
    series: BTreeMap<&'static str, VecDeque<f64>>,
}

impl Monitor {
    /// 新建；窗口至少 2，否则趋势无意义。
    #[must_use]
    pub fn new(window: usize) -> Self {
        Self {
            window: window.max(2),
            series: BTreeMap::new(),
        }
    }

    /// 窗口长度。
    #[must_use]
    pub const fn window(&self) -> usize {
        self.window
    }

    /// 记一笔。
    pub fn watch(&mut self, channel: &'static str, value: f64) {
        let slot = self.series.entry(channel).or_default();
        slot.push_back(value);
        while slot.len() > self.window {
            slot.pop_front();
        }
    }

    /// 全部通道名（有序）。
    #[must_use]
    pub fn names(&self) -> Vec<&'static str> {
        self.series.keys().copied().collect()
    }

    /// 某个通道的全部读数（从旧到新）。
    #[must_use]
    pub fn series(&self, channel: &str) -> Option<Vec<f64>> {
        self.series
            .get(channel)
            .map(|series| series.iter().copied().collect())
    }

    /// 最新一笔。
    #[must_use]
    pub fn latest(&self, channel: &str) -> Option<f64> {
        self.series.get(channel)?.back().copied()
    }

    /// 窗口内的均值。
    #[must_use]
    pub fn mean(&self, channel: &str) -> Option<f64> {
        let series = self.series.get(channel)?;
        if series.is_empty() {
            return None;
        }
        Some(series.iter().sum::<f64>() / series.len() as f64)
    }

    /// 趋势：后半窗口均值减去前半窗口均值。正数 = 在变坏（如果通道越大越坏）。
    #[must_use]
    pub fn trend(&self, channel: &str) -> Option<f64> {
        let series = self.series.get(channel)?;
        if series.len() < 2 {
            return None;
        }
        let middle = series.len() / 2;
        let front: f64 = series.iter().take(middle).sum::<f64>() / middle as f64;
        let back_count = series.len() - middle;
        let back: f64 = series.iter().skip(middle).sum::<f64>() / back_count as f64;
        Some(back - front)
    }

    /// 卡住了：窗口已满、每个值都 > 0、趋势平。
    ///
    /// 「一直有问题，但也不再变化」——比「在变坏」更隐蔽。
    #[must_use]
    pub fn stagnant(&self, channel: &str) -> bool {
        let Some(series) = self.series.get(channel) else {
            return false;
        };
        series.len() >= self.window
            && series.iter().all(|value| *value > 0.0)
            && self.trend(channel).is_some_and(|trend| trend.abs() < FLAT)
    }

    /// 一直不达标：窗口已满、每个值都 < `floor`、趋势平。
    ///
    /// 与 [`Self::stagnant`] 相反——用于「本该上升却一直没升」的通道。
    #[must_use]
    pub fn pinned_below(&self, channel: &str, floor: f64) -> bool {
        let Some(series) = self.series.get(channel) else {
            return false;
        };
        series.len() >= self.window
            && series.iter().all(|value| *value < floor)
            && self.trend(channel).is_some_and(|trend| trend.abs() < FLAT)
    }

    /// 清空所有通道。
    pub fn clear(&mut self) {
        self.series.clear();
    }
}

impl Default for Monitor {
    fn default() -> Self {
        Self::new(DEFAULT_WINDOW)
    }
}
