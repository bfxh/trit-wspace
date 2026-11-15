//! 设计感的演示：同一套判据，一个结构说「看不出毛病」，一个点名到坐标。
//!
//! 两个网络都能算出输出——**「能不能用」不是这里的判据**。判据只问一件事：
//! 改起来贵不贵，有没有单点。这正是 `diagnose` 与 `design` 的分工。

use trit_wspace::Trit;
use trit_wspace::cycle::Cycle;
use trit_wspace::design::{DesignOptions, DesignReading, LOAD_LIMIT, design};
use trit_wspace::net::{Layer, Net};
use trit_wspace::oracle::Oracle;

/// 四个隐藏单元各连一种输入组合，每个都承重、互不覆盖。
fn scattered() -> Net {
    let hidden = Layer::new(4, 2, &[1, 1, 1, -1, -1, 1, -1, -1], &[-1, 0, 0, 1]).expect("hidden");
    let out = Layer::new(1, 4, &[1, 1, 1, 1], &[0]).expect("out");
    Net::new(vec![hidden, out]).expect("net")
}

/// 只有第 0 个隐藏单元有非零权重：一行扛下全部。
fn single_pillar() -> Net {
    let hidden = Layer::new(4, 2, &[1, 1, 0, 0, 0, 0, 0, 0], &[0, 0, 0, 0]).expect("hidden");
    let out = Layer::new(1, 4, &[1, 1, 1, 1], &[0]).expect("out");
    Net::new(vec![hidden, out]).expect("net")
}

fn report(title: &str, net: &Net, oracle: &Oracle) -> DesignReading {
    let reading = design(net, oracle, &DesignOptions::default()).expect("design");
    println!("--- {title} ---");
    println!(
        "  隐藏行 {}｜load {:.2}｜coupling {:.2}（{}/{} 对非独立）",
        reading.rows, reading.load, reading.coupling, reading.interactive, reading.pairs
    );
    println!(
        "  脆弱 {:.2}｜冗余 {:.2}｜专一 {:.2}｜张力 {:.2}",
        reading.fragility, reading.redundancy, reading.specificity, reading.tension
    );
    println!("  结论：{}", reading.verdict());
    reading
}

fn main() {
    let reference = scattered();
    let oracle = Oracle::sampled_behavior(&reference, 2, 16, 7).expect("oracle");

    let good = report("分散承重", &reference, &oracle);
    let bad = report("单点支柱", &single_pillar(), &oracle);

    println!("\n两段都「别扭」，但病灶不同：");
    println!(
        "  · 分散承重：只有 coupling {:.0}%（改一处牵动别处），承重/脆弱/冗余/专一/张力都干净",
        good.coupling * 100.0
    );
    println!(
        "  · 单点支柱：load {:.0}% + 脆弱 {:.0}% + 专一 {:.2} + 张力 {:.0}%——四面漏风",
        bad.load * 100.0,
        bad.fragility * 100.0,
        bad.specificity,
        bad.tension * 100.0
    );
    println!("\n一个病灶 vs 四个病灶：这就是六维比两维多出来的分辨力。");
    println!("只报 load 的话，两段都会说「别扭」，看不出后者烂得多。");
    println!("设计判断不是「好/坏」二分，而是「哪里别扭、几处别扭、能不能指到坐标」。");
    println!("`diagnose` 不会说这些，因为它只问「能不能用」。");

    // 可复跑断言
    assert!(good.load < LOAD_LIMIT, "承重是分散的：{}", good.load);
    assert!(bad.load >= LOAD_LIMIT, "一行扛全部应超过上限：{}", bad.load);
    assert!(bad.fragility > good.fragility, "单点支柱更脆");
    assert!(bad.tension > good.tension, "单点支柱有内耗");
    assert!(bad.specificity < good.specificity, "单点支柱的职责更不清");
    assert!(
        !good.verdict().contains("承担了隐藏层"),
        "分散结构不该被说成单点支柱：{}",
        good.verdict()
    );
    let verdict = bad.verdict();
    assert!(verdict.contains("第 0 层第 0 行"), "{verdict}");
    assert_ne!(good.verdict(), verdict, "两个结构的病灶不同");

    println!("\n=== 把设计读数接进认知环 ===");
    let feel = bad.to_affect();
    println!(
        "单点支柱的感受：愉悦={:?} 唤醒={:?} 支配={:?}",
        feel.pleasure, feel.arousal, feel.dominance
    );
    let mut cycle = Cycle::new(4).expect("new");
    let step = cycle.step(feel, &[Trit::Pos; 4], 0).expect("step");
    println!("它把这份感受写进实测前三位：{:?}", &step.truth[..3]);
    println!("（`to_affect` 是类比不是测量：六维质量 → PAD 三维，规则写在 design.rs 里）");

    assert_eq!(feel.pleasure, Trit::Neg, "硬病灶 → 不悦");
    assert_eq!(
        step.truth[..3],
        [Trit::Neg, Trit::Pos, Trit::Zero],
        "设计感受进了实测前三位"
    );
    println!("\n→ 十一条断言成立");
}
