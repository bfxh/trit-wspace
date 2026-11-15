//! 自我模型：它对自己当前状态的描述——**可编辑、可回滚、可被实测驳回**。
//!
//! 这不是「自我意识」。它是把「我认为我现在是什么状态」做成一个与权重同一套
//! 机制的工件，于是它可以被 `Edit` 改、被 `Journal` 逐位撤销、被实测值 `truth`
//! 逐位驳回。
//!
//! ## 工件形状
//!
//! `size × 1` 的层：**恒定输入 `Pos`（自我指示）→ `size` 位断言输出**。于是
//! `forward(&[Pos])` 给出的就是这份自我描述本身，第 `row` 行第 0 列的权重就是
//! 第 `row` 条断言。它和任何权重一样可以逐位编辑。
//!
//! ## 三值在这里的语义
//!
//! | 值 | 含义 |
//! |---|---|
//! | `Pos` | 我声称它是这样 |
//! | `Neg` | 我声称它不是这样 |
//! | `Zero` | 我不知道 |
//!
//! 于是「一致性」有两种失败方式，而它们不等价：
//!
//! - **说错**（`mismatch`）：明确声称了，但与实测相反。这是自欺。
//! - **不知道**（`ignorance`）：没有声称任何东西。这不算错，但没有信息。
//!
//! 由这一点推出一条不讨喜的结论：**全 `Zero` 的自我模型永远不会「说错」，
//! 因为它什么都没说**。所以 [`SelfModel::is_consistent`] 必须与
//! [`SelfModel::coverage`] 一起读——只报「一致」而不报覆盖率，等于奖励沉默。
//!
//! 判据（测试逐条钉住）：
//! 1. `claim` 改一位，`mismatch` 按预期变化；`Journal` 撤销后逐位还原。
//! 2. `correct(truth)` 后 `mismatch == 0`；再 `correct` 一次得到空补丁（幂等）。
//! 3. 撤销那次修正，`mismatch` 回到修正前的值——「知错」本身可以反悔。
//! 4. 全 `Zero`：`mismatch == 0` 但 `coverage == 0`；全 `Pos`：覆盖率高但会被驳回。

use crate::edit::{Edit, Journal, Patch};
use crate::error::{Error, Result};
use crate::net::{Layer, Net};
use crate::trit::Trit;

/// 一份自我描述：`size × 1` 的断言表。
#[derive(Clone, Debug, PartialEq)]
pub struct SelfModel {
    /// 单层 `size × 1`：第 `row` 行就是第 `row` 条断言。
    net: Net,
}

impl SelfModel {
    /// 新建一份「什么都不知道」的自我描述（全 `Zero`）。
    pub fn new(size: usize) -> Result<Self> {
        let bits = vec![Trit::Zero; size];
        Self::from_bits(&bits)
    }

    /// 从断言表构造。空表被拒绝——没有断言的「自我」无从编辑或驳回。
    pub fn from_bits(bits: &[Trit]) -> Result<Self> {
        if bits.is_empty() {
            return Err(Error::Shape {
                what: "self_model size",
                expected: 1,
                got: 0,
            });
        }
        let trits: Vec<i8> = bits.iter().map(|trit| trit.to_i8()).collect();
        let bias = vec![0i8; bits.len()];
        let layer = Layer::new(bits.len(), 1, &trits, &bias)?;
        Ok(Self {
            net: Net::new(vec![layer])?,
        })
    }

    /// 断言条数。
    #[must_use]
    pub fn size(&self) -> usize {
        self.net.output_dim()
    }

    /// 底层的工件（`size × 1` 的 `Net`）——与权重编辑走同一套机制。
    #[must_use]
    pub fn net(&self) -> &Net {
        &self.net
    }

    /// 当前断言表。
    #[must_use]
    pub fn bits(&self) -> Vec<Trit> {
        let layer = self.net.layer(0).expect("自我模型恒为单层");
        (0..self.size())
            .map(|row| layer.trit(row, 0).expect("行号在界内"))
            .collect()
    }

    /// 由自我指示投影出的断言表——必须与 [`Self::bits`] 逐位相同。
    pub fn project(&self) -> Result<Vec<Trit>> {
        self.net.forward(&[Trit::Pos])
    }

    /// 第 `index` 条断言。
    #[must_use]
    pub fn bit(&self, index: usize) -> Option<Trit> {
        self.net.layer(0).and_then(|layer| layer.trit(index, 0))
    }

    /// 明确声称的位数（`Pos` 或 `Neg`）——它「自以为知道多少」。
    #[must_use]
    pub fn certainty(&self) -> usize {
        self.bits()
            .iter()
            .filter(|trit| **trit != Trit::Zero)
            .count()
    }

    /// 「不知道」的位数。
    #[must_use]
    pub fn ignorance(&self) -> usize {
        self.size() - self.certainty()
    }

    /// 覆盖率：明确声称的比例（0..=1）。与「说错率」是两件事。
    #[must_use]
    pub fn coverage(&self) -> f64 {
        if self.size() == 0 {
            return 0.0;
        }
        self.certainty() as f64 / self.size() as f64
    }

    /// **说错了几位**：明确声称、且与实测相反。`Zero`（不知道）不计入。
    pub fn mismatch(&self, truth: &[Trit]) -> Result<usize> {
        self.check_shape(truth)?;
        Ok(self
            .bits()
            .iter()
            .zip(truth)
            .filter(|(claim, fact)| **claim != Trit::Zero && claim != fact)
            .count())
    }

    /// 是否没有说错（仍可能「不知道」——见 [`Self::coverage`]）。
    pub fn is_consistent(&self, truth: &[Trit]) -> Result<bool> {
        Ok(self.mismatch(truth)? == 0)
    }

    /// 声称一位：`claim(index, Trit::Pos)` = 「我声称第 `index` 条成立」。
    ///
    /// 返回的 `Journal` 可以逐位撤销这次自我修改。
    pub fn claim(&mut self, index: usize, value: Trit) -> Result<Journal> {
        if index >= self.size() {
            return Err(Error::OutOfBounds {
                layer: 0,
                row: index,
                col: 0,
            });
        }
        Patch::new(vec![Edit::SetTrit {
            layer: 0,
            row: index,
            col: 0,
            to: value,
        }])
        .apply(&mut self.net)
    }

    /// 生成「照实测改正」的补丁——**不改自己**，由调用方决定是否施加。
    ///
    /// 已经全对时返回空补丁，所以这个操作是幂等的。
    pub fn correct(&self, truth: &[Trit]) -> Result<Patch> {
        self.check_shape(truth)?;
        let edits: Vec<Edit> = self
            .bits()
            .iter()
            .zip(truth)
            .enumerate()
            .filter(|(_, (claim, fact))| claim != fact)
            .map(|(row, (_, fact))| Edit::SetTrit {
                layer: 0,
                row,
                col: 0,
                to: *fact,
            })
            .collect();
        Ok(Patch::new(edits))
    }

    /// 施加一个补丁（通常是 [`Self::correct`] 的产物），返回可撤销的 `Journal`。
    pub fn apply(&mut self, patch: &Patch) -> Result<Journal> {
        patch.apply(&mut self.net)
    }

    /// 撤销一次自我修改或一次自我修正。
    pub fn undo(&mut self, journal: Journal) {
        journal.undo(&mut self.net);
    }

    /// 断言表与实测的长度必须一致，否则无从比对。
    fn check_shape(&self, truth: &[Trit]) -> Result<()> {
        if truth.len() != self.size() {
            return Err(Error::Shape {
                what: "truth",
                expected: self.size(),
                got: truth.len(),
            });
        }
        Ok(())
    }
}
