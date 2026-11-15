//! 标签语义：label 到底代表什么，以及它能不能被验证。
//!
//! 结论先写：**label = 这句话在对话里的功能（言语行为）**，四类：
//! 陈述 / 表达 / 提问 / 请求。
//!
//! 为什么不是「话题」或「情绪类别」：
//! - 话题是开放集合，`taxonomy` 没法穷举，也无从判断「同话题是否更近」；
//! - 情绪类别和 `Affect` 重复——affect 已经编码情绪，再拿它当 label 是同一件事说两遍。
//!
//! ## 关键陷阱：label 不能由 observe 推出
//!
//! 如果 label 是「有没有问号」推出来的，而 observe 也这么算，那 `taxonomy` 必然
//! `is_sound()` ——验证就没有意义。所以这里：
//!
//! - **label 是人工标的**（模拟 LLM 的判断）；
//! - **observe 是结构规则**（四类特征位）；
//!
//! `taxonomy` 检验的是：「人工标的类别，是否和结构规则给出的观测一致」。
//!
//! ## observe 的 4 位是一个假设
//!
//! 假设「第一人称 / 请求词 / 问句 / 情绪词」这四个维度，足以解释「这句话在干什么」。
//! 换一批句子可能就不成立——所以 §3 给了一个反例句，演示这个假设的边界。

use trit_wspace::taxonomy;
use trit_wspace::trit::Trit;

const P: Trit = Trit::Pos;
const Z: Trit = Trit::Zero;

/// 四类对话功能。
const STATEMENT: usize = 0;
const EXPRESS: usize = 1;
const ASK: usize = 2;
const REQUEST: usize = 3;

/// 结构规则：把一句话折成 4 位观测。
///
/// 位 0：有第一人称吗；位 1：有请求词吗；位 2：是问句吗；位 3：有情绪词吗。
fn observe(text: &str) -> [Trit; 4] {
    let first_person = if text.contains('我') { P } else { Z };
    let request = if ["请", "帮", "能不能", "麻烦", "吧"]
        .iter()
        .any(|word| text.contains(word))
    {
        P
    } else {
        Z
    };
    let ask = if text.contains('？') || text.contains('吗') || text.contains("什么") {
        P
    } else {
        Z
    };
    let emotion = if ["开心", "难过", "讨厌", "喜欢", "累", "高兴"]
        .iter()
        .any(|word| text.contains(word))
    {
        P
    } else {
        Z
    };
    [first_person, request, ask, emotion]
}

fn main() {
    // 人工标的（模拟 LLM 的判断）——刻意不按 observe 的规则标。
    let corpus: [(&str, usize); 12] = [
        ("今天下雨了", STATEMENT),
        ("会议改到三点", STATEMENT),
        ("他在北京工作", STATEMENT),
        ("我很开心", EXPRESS),
        ("我有点累", EXPRESS),
        ("我讨厌下雨", EXPRESS),
        ("你吃了吗？", ASK),
        ("这个怎么用？", ASK),
        ("明天开会吗？", ASK),
        ("帮我倒杯水", REQUEST),
        ("请把门关上", REQUEST),
        ("能不能快点", REQUEST),
    ];

    let observed: Vec<[Trit; 4]> = corpus.iter().map(|(text, _)| observe(text)).collect();

    println!("=== 1. 每句的观测与人工标签 ===");
    for (index, (text, label)) in corpus.iter().enumerate() {
        let mark = match *label {
            STATEMENT => "陈述",
            EXPRESS => "表达",
            ASK => "提问",
            _ => "请求",
        };
        println!("  {:<10} {mark}  观测 {:?}", text, observed[index]);
    }

    let objects: Vec<(&[Trit], usize)> = observed
        .iter()
        .zip(&corpus)
        .map(|(bits, (_, label))| (bits.as_slice(), *label))
        .collect();
    let quality = taxonomy::check(&objects);

    println!("\n=== 2. 标签自检（检验「人工标的类别」与「结构观测」是否一致）===");
    println!(
        "  组内平均 {:.2}｜组间平均 {:.2}｜粒度 {:.2}｜反例 {}",
        quality.intra, quality.inter, quality.granularity, quality.inversions
    );
    println!("  结论：{}", quality.verdict());

    println!("\n=== 3. 边界：一句四类都沾的话 ===");
    let tricky = "我想请你帮个忙，但是有点不好意思";
    println!("  {tricky} → 观测 {:?}", observe(tricky));
    println!("  （既有「我」又有「请」还有「不好意思」——四类里哪一类都对，也都不对）");

    // 可复跑断言
    assert!(
        quality.is_sound(),
        "假设不成立：{}。这说明这 4 位观测不足以解释「对话功能」——那也是有用的结论",
        quality.verdict()
    );
    assert_eq!(quality.inversions, 0, "不应有「同标签内反而更远」的反例");
    println!("\n→ 假设成立：这 4 位观测足以解释四类对话功能（在这 12 句上）");
    println!("→ 但 §3 的复合句说明：这是**这批数据上**的结论，不是普遍真理");
}
