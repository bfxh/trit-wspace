//! 设计感的测试：同一套判据必须把「分散承重」和「单点支柱」区分开。
//!
//! 用 `Oracle::sampled_behavior` 拿网络自身行为当判据——这样**不关心网络对不对**，
//! 只关心结构好不好，正是设计判断要问的问题。

use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::design::{
    COUPLING_LIMIT, DesignOptions, DesignReading, FRAGILITY_LIMIT, LOAD_LIMIT, REDUNDANCY_LIMIT,
    SPECIFICITY_FLOOR, design,
};
use trit_wspace::net::{Layer, Net};
use trit_wspace::oracle::Oracle;

/// 四个隐藏单元各连一种输入组合（AND 类），每个都承重、且互不覆盖。
///
/// 注意不能用「全是 1」的均质结构：那种情况下清零任何一行都不改变输出
/// （`changed` 全为 0），`heaviest` 会是 `None`——**过度冗余等于没有承重**，
/// 那是另一种设计问题（见 `docs/DESIGN-SENSE.md` §4.4），不是我们要测的「分散」。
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

fn reading_of(net: &Net) -> DesignReading {
    let oracle = Oracle::sampled_behavior(net, 2, 16, 7).expect("oracle");
    design(net, &oracle, &DesignOptions::default()).expect("design")
}

/// 一份「六维全过」的读数，用来测判据与感受映射的边界。
fn clean_reading() -> DesignReading {
    DesignReading {
        coupling: 0.0,
        load: 0.0,
        fragility: 0.0,
        redundancy: 0.0,
        specificity: 1.0,
        tension: 0.0,
        pairs: 10,
        interactive: 0,
        rows: 4,
        params: 20,
        sampled: false,
        heaviest: None,
        fragile: Vec::new(),
        redundant: Vec::new(),
        loosest: None,
        conflicts: Vec::new(),
    }
}

/// 1. 分散承重：没有一行占掉一半以上。
#[test]
fn scattered_design_spreads_the_load() {
    let reading = reading_of(&scattered());
    assert_eq!(reading.rows, 4, "四个隐藏行都参与了评估");
    assert!(
        reading.load < LOAD_LIMIT,
        "分散结构不该被判成单点支柱：load = {}",
        reading.load
    );
    assert!(
        reading.heaviest.is_some(),
        "总有最重的一行，只是它不该占比过高"
    );
    assert!(
        reading.heaviest.expect("heaviest").share <= 0.5,
        "最重的隐藏行占比应接近 1/4"
    );
}

/// 2. **单点支柱必须被抓到**：同一套判据，换一个结构就翻脸。
#[test]
fn single_pillar_is_caught() {
    let reading = reading_of(&single_pillar());
    assert!(
        reading.load >= LOAD_LIMIT,
        "一行扛全部应超过上限：load = {}",
        reading.load
    );
    assert!(
        (reading.load - 1.0).abs() < 1e-9,
        "占比应是 100%：{}",
        reading.load
    );
    assert!(!reading.is_sound(), "{}", reading.verdict());
    let heaviest = reading.heaviest.expect("有最重的一行");
    assert_eq!(heaviest.layer, 0);
    assert_eq!(heaviest.row, 0, "承重的是第 0 行");
}

/// 3. 诊断必须**指到坐标**——这是「设计感」与「拍脑袋打分」的分界线。
#[test]
fn verdict_points_to_the_row() {
    let reading = reading_of(&single_pillar());
    let verdict = reading.verdict();
    assert!(verdict.contains("第 0 层第 0 行"), "{verdict}");
    assert!(verdict.contains("100%"), "{verdict}");
}

/// 4. 分散结构即使判据不全过，也不该被指成「单点支柱」。
#[test]
fn scattered_design_is_not_blamed_for_a_pillar() {
    let verdict = reading_of(&scattered()).verdict();
    assert!(
        !verdict.contains("承担了隐藏层"),
        "分散结构不该被说成单点支柱：{verdict}"
    );
}

/// 5. 单层网络没有隐藏行：承重集中无定义，不硬判。
#[test]
fn single_layer_has_no_hidden_rows() {
    let net = Net::new(vec![Layer::new(1, 2, &[1, 1], &[-1]).expect("layer")]).expect("net");
    let oracle = Oracle::sampled_behavior(&net, 2, 16, 3).expect("oracle");
    let reading = design(&net, &oracle, &DesignOptions::default()).expect("design");
    assert_eq!(reading.rows, 0, "没有隐藏层可评估");
    assert_eq!(reading.load, 0.0);
    assert!(reading.heaviest.is_none());
    // 承重无定义，但脆弱/冗余/专一/张力照常可测——只是不许因此编一个「承重」结论
    assert!(
        !reading.verdict().contains("承担了隐藏层"),
        "没有隐藏层时不该编造单点支柱：{}",
        reading.verdict()
    );
}

/// 6. `is_sound` 受六条判据共同约束——任何一条单独越界都要判死。
#[test]
fn is_sound_respects_every_limit() {
    let base = clean_reading();
    assert!(base.is_sound());
    for broken in [
        DesignReading {
            load: LOAD_LIMIT,
            ..base.clone()
        },
        DesignReading {
            coupling: COUPLING_LIMIT,
            ..base.clone()
        },
        DesignReading {
            fragility: FRAGILITY_LIMIT,
            ..base.clone()
        },
        DesignReading {
            redundancy: REDUNDANCY_LIMIT,
            ..base.clone()
        },
        DesignReading {
            specificity: SPECIFICITY_FLOOR - 0.01,
            ..base.clone()
        },
        DesignReading {
            tension: 0.1,
            ..base.clone()
        },
    ] {
        assert!(!broken.is_sound(), "这一条越界没被判死：{broken:?}");
    }
    assert!(
        DesignReading {
            load: LOAD_LIMIT - 0.01,
            coupling: COUPLING_LIMIT - 0.01,
            fragility: FRAGILITY_LIMIT - 0.01,
            redundancy: REDUNDANCY_LIMIT - 0.01,
            specificity: SPECIFICITY_FLOOR,
            ..base
        }
        .is_sound()
    );
}

/// 7. 同样的网络与判据给出同样的读数（确定性）。
#[test]
fn design_is_deterministic() {
    let left = reading_of(&scattered());
    let right = reading_of(&scattered());
    assert_eq!(left, right);
}

/// 8. 默认选项被钉住：改它们会换一种「性格」，测试要立刻报警。
#[test]
fn defaults_are_pinned() {
    let options = DesignOptions::default();
    assert_eq!(options.probe_budget, 64);
    assert_eq!(options.pair_budget, 6);
    assert_eq!(options.per_row, 2);
    assert_eq!(options.scan_params, 256);
    assert!((LOAD_LIMIT - 0.5).abs() < 1e-9);
    assert!((COUPLING_LIMIT - 0.3).abs() < 1e-9);
    assert!((FRAGILITY_LIMIT - 0.2).abs() < 1e-9);
    assert!((REDUNDANCY_LIMIT - 0.3).abs() < 1e-9);
    assert!((SPECIFICITY_FLOOR - 0.8).abs() < 1e-9);
}

/// 9. 耦合读数自洽：非零对数不会超过总对数，比例落在 0..=1。
#[test]
fn coupling_reading_is_consistent() {
    for net in [scattered(), single_pillar()] {
        let reading = reading_of(&net);
        assert!(reading.interactive <= reading.pairs, "{reading:?}");
        assert!((0.0..=1.0).contains(&reading.coupling), "{reading:?}");
        if reading.pairs == 0 {
            assert_eq!(reading.coupling, 0.0, "没有可比的对时耦合不该凭空产生");
        }
    }
}

/// 10. 完美结构：愉悦 / 平静 / 掌控。
#[test]
fn perfect_structure_feels_settled() {
    assert_eq!(
        clean_reading().to_affect(),
        Affect::new(Trit::Pos, Trit::Zero, Trit::Pos)
    );
}

/// 11. 单点支柱：不悦（硬病灶）、紧张（≥3 维越界）、知道问题在哪（Dominance 为 Zero）。
#[test]
fn pillar_feels_uneasy() {
    let reading = reading_of(&single_pillar());
    let feel = reading.to_affect();
    assert_eq!(feel.pleasure, Trit::Neg, "硬病灶 → 不悦：{reading:?}");
    assert_eq!(feel.arousal, Trit::Pos, "至少三维越界才会紧张");
    assert_eq!(
        feel.dominance,
        Trit::Zero,
        "有病灶但指得到坐标——知道问题在哪，还没掌控"
    );
}

/// 12. 只有软病灶：说不出好还是不好（愉悦是 `Zero`，不是 `Neg`）。
#[test]
fn soft_breach_is_only_awkward() {
    let reading = DesignReading {
        coupling: COUPLING_LIMIT,
        ..clean_reading()
    };
    let feel = reading.to_affect();
    assert_eq!(feel.pleasure, Trit::Zero, "软病灶不该报成「不悦」");
    assert_eq!(feel.arousal, Trit::Zero, "只有一维越界，不算紧张");
}

/// 13. 有病灶又指不到坐标 → 失控（Dominance 是 `Neg`）。
#[test]
fn unlocatable_problem_feels_like_losing_control() {
    let reading = DesignReading {
        coupling: COUPLING_LIMIT,
        ..clean_reading()
    };
    assert_eq!(
        reading.to_affect().dominance,
        Trit::Neg,
        "越界了却说不出在哪，才叫失控"
    );
}
