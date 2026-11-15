//! LLM 桥接的 stub：不接真模型，只验证协议与对照实验。
//!
//! `docs/LLM-BRIDGE.md` §5.4 说：先做对照实验，再谈收益。这个 example 就是那个实验的
//! 骨架——两个 `Parser` 把同一批句子喂给同一个 `Cycle`：
//!
//! - `Keywords`：关键词表（现在的 fallback）；
//! - `StubLlm`：固定表，模拟「LLM 读懂了上下文」之后的结构化输出。
//!
//! **比的是读数，不是话术。** 两个 Parser 都不懂中文；区别只在它们喂给内核的输入
//! 有没有区分度——`observe` 是机械折出来的，还是按语义给的。

use trit_wspace::affect::Affect;
use trit_wspace::cycle::Cycle;
use trit_wspace::trit::Trit;

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;
const Z: Trit = Trit::Zero;

/// LLM 应该返回的结构——协议就是这样。
#[derive(Clone, Debug, PartialEq)]
struct Parsed {
    feel: [Trit; 3],
    observe: [Trit; 4],
    label: usize,
}

/// 把中文折成内核要的输入。
trait Parser {
    fn parse(&self, text: &str) -> Parsed;
}

fn has(text: &str, words: &[&str]) -> bool {
    words.iter().any(|word| text.contains(word))
}

/// 关键词表——现在的 fallback。
struct Keywords;

impl Parser for Keywords {
    fn parse(&self, text: &str) -> Parsed {
        // 负面词优先：中文里「好难过」的「好」是程度副词。
        let pleasure = if has(text, &["难过", "伤心", "讨厌", "难受"]) {
            N
        } else if has(text, &["开心", "高兴", "喜欢", "愉快"]) {
            P
        } else {
            Z
        };
        let arousal = if has(text, &["激动", "兴奋", "紧张"]) {
            P
        } else if has(text, &["累", "困", "平静"]) {
            N
        } else {
            Z
        };
        let dominance = if has(text, &["我能", "我要", "决定", "自己"]) {
            P
        } else if has(text, &["不能", "没办法", "做不了"]) {
            N
        } else {
            Z
        };
        // 关键词表不知道「观测」该长什么样——按字节折，纯机械。
        // 它也不知道「标签」——所有句子都归到 0。
        Parsed {
            feel: [pleasure, arousal, dominance],
            observe: observe_by_bytes(text),
            label: 0,
        }
    }
}

/// 模拟 LLM：假装读懂了上下文，给出有区分度的结构。
struct StubLlm;

impl Parser for StubLlm {
    fn parse(&self, text: &str) -> Parsed {
        match text {
            "我今天很开心，但有点累" => Parsed {
                feel: [P, N, Z],
                observe: [P, P, N, Z],
                label: 0,
            },
            "我好难过，什么都做不了" => Parsed {
                feel: [N, Z, N],
                observe: [N, N, N, Z],
                label: 1,
            },
            "我想自己决定这件事" => Parsed {
                feel: [Z, Z, P],
                observe: [Z, Z, P, P],
                label: 2,
            },
            "没什么特别的" => Parsed {
                feel: [Z, Z, Z],
                observe: [Z, Z, Z, Z],
                label: 3,
            },
            "我又开心又难过" => Parsed {
                feel: [P, Z, Z],
                observe: [P, N, P, N],
                label: 4,
            },
            _ => Parsed {
                feel: [Z, Z, Z],
                observe: [Z; 4],
                label: 5,
            },
        }
    }
}

/// 按字节折——关键词表用的就是它。
fn observe_by_bytes(text: &str) -> [Trit; 4] {
    let mut out = [Z; 4];
    for (index, slot) in out.iter_mut().enumerate() {
        let byte = text.as_bytes().get(index).copied().unwrap_or(0);
        *slot = match byte % 3 {
            0 => N,
            1 => Z,
            _ => P,
        };
    }
    out
}

/// 一拍读数。
struct Row {
    truth: String,
    intra: f64,
    inter: f64,
    granularity: f64,
    surprise: usize,
}

/// 一个 Parser 跑完整批句子。
fn run(parser: &impl Parser, sentences: &[&str]) -> Vec<Row> {
    let mut cycle = Cycle::new(4).expect("new");
    sentences
        .iter()
        .map(|text| {
            let parsed = parser.parse(text);
            let sense = Affect::new(parsed.feel[0], parsed.feel[1], parsed.feel[2]);
            let step = cycle
                .step(sense, &parsed.observe, parsed.label)
                .expect("step");
            Row {
                truth: truth_string(&step.truth),
                intra: step.label_quality.intra,
                inter: step.label_quality.inter,
                granularity: step.label_quality.granularity,
                surprise: step.surprise.error,
            }
        })
        .collect()
}

/// 六位断言折成符号串：`+` / `0` / `-`。
fn truth_string(truth: &[Trit]) -> String {
    truth
        .iter()
        .map(|trit| match trit {
            Trit::Pos => '+',
            Trit::Zero => '0',
            Trit::Neg => '-',
        })
        .collect()
}

fn main() {
    let sentences = [
        "我今天很开心，但有点累",
        "我好难过，什么都做不了",
        "我想自己决定这件事",
        "没什么特别的",
        "我又开心又难过",
    ];

    println!("=== 对照实验：关键词表 vs StubLlm ===");
    println!("（两个都不懂中文。比的是：它们的输入让内核的读数有什么不同）");
    println!("     truth 六位：+ 是 / 0 不知道 / - 否");
    println!("     内/外：同标签内平均距离 / 跨标签平均距离；粒度：标签数 / 对象数\n");

    let with_keywords = run(&Keywords, &sentences);
    let with_stub = run(&StubLlm, &sentences);

    println!("{:<14} | {:<34} | StubLlm", "句子", "关键词表");
    println!("{}", "-".repeat(92));
    for (index, text) in sentences.iter().enumerate() {
        let keyword = &with_keywords[index];
        let stub = &with_stub[index];
        println!(
            "{:<14} | {} 内{:.2} 外{:.2} 粒{:.2} | {} 内{:.2} 外{:.2} 粒{:.2}",
            text,
            keyword.truth,
            keyword.intra,
            keyword.inter,
            keyword.granularity,
            stub.truth,
            stub.intra,
            stub.inter,
            stub.granularity
        );
    }

    let last_keyword = with_keywords.last().expect("非空");
    let last_stub = with_stub.last().expect("非空");
    println!(
        "\n最后一拍：关键词表粒度 {:.2}（所有句子一个标签），StubLlm 粒度 {:.2}（每句一个标签）",
        last_keyword.granularity, last_stub.granularity
    );
    println!(
        "两者的 surprise：关键词表 {}，StubLlm {}",
        last_keyword.surprise, last_stub.surprise
    );

    // 可复跑断言
    assert_eq!(with_keywords.len(), sentences.len());
    assert_eq!(with_stub.len(), sentences.len());
    assert!(
        with_keywords
            .iter()
            .zip(&with_stub)
            .any(|(keyword, stub)| keyword.truth != stub.truth),
        "两种解析喂出的 truth 至少该有一处不同"
    );
    assert!(
        (last_keyword.granularity - 0.2).abs() < 1e-9,
        "关键词表把所有句子归到一个标签：1/5"
    );
    assert!(
        (last_stub.granularity - 1.0).abs() < 1e-9,
        "StubLlm 每句一个标签：5/5"
    );
    println!("\n→ 协议跑通：两个 Parser 喂同一个 Cycle，读数可对照");
    println!("→ 这还不是收益证据：要证明「LLM 更好」，得看上面这些读数在真实语料上是否更合理");
}
