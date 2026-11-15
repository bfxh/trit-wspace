//! 标签体系的质量检验——「去标签化」的可执行判据。
//!
//! 「去标签化」不是「不用标签」，而是**知道标签什么时候不成立**。具体是四个
//! 可以量化的问题：
//!
//! 1. **划分错误**：同标签的对象本来应该比跨标签的更近。若出现「同一标签下的
//!    一对对象距离 > 跨标签平均距离」的情况，说明这个标签没有概括力（记入
//!    `inversions`）。
//! 2. **内部离散**：同标签内的平均距离（`intra`）本身不该大——标签把一堆互不
//!    相似的东西捆在一起，等于没打标签。
//! 3. **过度标签化**：标签数 / 对象数（`granularity`）趋近 1 时，标签退化成
//!    ID——每个对象一个专属名字，概括力为零。
//! 4. **矛盾标签**：同一个对象被同时贴上互斥的两个标签（例如「静止」与「运动」）。
//!    这需要多标签输入才能检出，单标签接口在结构上不可能违反它。
//!
//! 判据：`samples ≥ 2`、`intra < inter`、`granularity ≤ 0.5`、
//! `inversions == 0`、`contradictions == 0` → 标签体系可用。

use std::collections::HashSet;

use crate::trit::Trit;

/// 两个等长 trit 序列的 Hamming 距离（差异位数）。
///
/// 长度不等时按较短的一侧比较，多出的位不计——调用方应保证长度一致。
#[must_use]
pub fn hamming(left: &[Trit], right: &[Trit]) -> usize {
    left.iter()
        .zip(right)
        .filter(|(left, right)| left != right)
        .count()
}

/// 标签体系的质量报告。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LabelQuality {
    /// 参与评估的对象数。
    pub samples: usize,
    /// 同标签对象对的平均距离。
    pub intra: f64,
    /// 跨标签对象对的平均距离。
    pub inter: f64,
    /// 不同标签数 / 对象数（1.0 = 每个对象一个标签，退化成 ID）。
    pub granularity: f64,
    /// 「同标签内距离 > 跨标签平均」的对象对数。
    pub inversions: usize,
    /// 被同时贴上互斥标签的对象数。
    pub contradictions: usize,
}

impl LabelQuality {
    /// 样本不足（少于 2 个对象）时的占位报告。
    #[must_use]
    fn insufficient(samples: usize, contradictions: usize) -> Self {
        Self {
            samples,
            intra: 0.0,
            inter: 0.0,
            granularity: 0.0,
            inversions: 0,
            contradictions,
        }
    }

    /// 标签体系是否可用。
    #[must_use]
    pub fn is_sound(&self) -> bool {
        self.samples >= 2
            && self.intra < self.inter
            && self.granularity <= 0.5
            && self.inversions == 0
            && self.contradictions == 0
    }

    /// 一句话诊断（给报告用）。顺序与 [`Self::is_sound`] 的判据一一对应。
    #[must_use]
    pub fn verdict(&self) -> &'static str {
        if self.samples < 2 {
            "样本不足（少于 2 个对象，无法评估）"
        } else if self.contradictions > 0 {
            "存在矛盾标签（同一对象被贴互斥标签）"
        } else if self.inversions > 0 {
            "标签划分与距离矛盾（同标签内反而更远）"
        } else if self.intra >= self.inter {
            "标签没有概括力（内外距离倒挂）"
        } else if self.granularity > 0.5 {
            "过度标签化（标签数接近对象数，标签退化成 ID）"
        } else {
            "标签体系可用"
        }
    }
}

/// 检验一组「对象 → 单个标签」。
#[must_use]
pub fn check(objects: &[(&[Trit], usize)]) -> LabelQuality {
    let tagged: Vec<(&[Trit], Vec<usize>)> = objects
        .iter()
        .map(|(bits, label)| (*bits, vec![*label]))
        .collect();
    let views: Vec<(&[Trit], &[usize])> = tagged
        .iter()
        .map(|(bits, labels)| (*bits, labels.as_slice()))
        .collect();
    evaluate(&views, &[])
}

/// 检验一组「对象 → 多个标签」，并检出互斥标签对。
///
/// `conflicts` 是**互斥标签对**（无向）：`(a, b)` 表示 `a` 与 `b` 不能同时成立。
/// 同一个对象同时被贴上某一对的两个标签，就记一次矛盾。
#[must_use]
pub fn check_multi(objects: &[(&[Trit], &[usize])], conflicts: &[(usize, usize)]) -> LabelQuality {
    evaluate(objects, conflicts)
}

/// 内层实现：一次遍历同时算内/外距离、反例、粒度、矛盾。
fn evaluate(objects: &[(&[Trit], &[usize])], conflicts: &[(usize, usize)]) -> LabelQuality {
    let count = objects.len();

    // 矛盾标签：对象身上的标签集合与互斥表有交集。
    let mut contradictions = 0usize;
    for (_, labels) in objects {
        let set: HashSet<usize> = labels.iter().copied().collect();
        let conflicted = conflicts
            .iter()
            .any(|(left, right)| set.contains(left) && set.contains(right));
        if conflicted {
            contradictions += 1;
        }
    }

    if count < 2 {
        return LabelQuality::insufficient(count, contradictions);
    }

    // 第一遍：内 / 跨标签的平均距离。「共享至少一个标签」即算同标签。
    let mut intra_sum = 0usize;
    let mut intra_pairs = 0usize;
    let mut inter_sum = 0usize;
    let mut inter_pairs = 0usize;
    for i in 0..count {
        for j in (i + 1)..count {
            let distance = hamming(objects[i].0, objects[j].0);
            if shares_label(objects[i].1, objects[j].1) {
                intra_sum += distance;
                intra_pairs += 1;
            } else {
                inter_sum += distance;
                inter_pairs += 1;
            }
        }
    }
    let intra = ratio(intra_sum, intra_pairs);
    let inter = ratio(inter_sum, inter_pairs);

    // 第二遍：同标签内「比跨标签平均还远」的反例。跨标签平均未定义时无从比较。
    let mut inversions = 0usize;
    if inter_pairs > 0 {
        for i in 0..count {
            for j in (i + 1)..count {
                if !shares_label(objects[i].1, objects[j].1) {
                    continue;
                }
                if hamming(objects[i].0, objects[j].0) as f64 > inter {
                    inversions += 1;
                }
            }
        }
    }

    let labels: HashSet<usize> = objects
        .iter()
        .flat_map(|(_, labels)| labels.iter().copied())
        .collect();

    LabelQuality {
        samples: count,
        intra,
        inter,
        granularity: labels.len() as f64 / count as f64,
        inversions,
        contradictions,
    }
}

/// 两组标签是否有交集。
fn shares_label(left: &[usize], right: &[usize]) -> bool {
    left.iter().any(|label| right.contains(label))
}

/// 平均值；分母为 0 时返回 0.0（该侧「无对可比较」）。
fn ratio(sum: usize, pairs: usize) -> f64 {
    if pairs == 0 {
        0.0
    } else {
        sum as f64 / pairs as f64
    }
}
