//! 动机的测试：三段式选择（先看、再说、最后不动）、收益排序，以及参数后果。
//!
//! 这些参数（折扣、代价）是**人给的先验**，不是它学出来的。它们决定了它的「性格」，
//! 所以必须被测试钉住——换一个数，行为就会变，测试要立刻报警。

use trit_wspace::motive::{
    ALARM_COST, Action, EXPLAIN_COST, EXPLAIN_GAIN, OBSERVE_COST, OBSERVE_DISCOUNT, Proposal,
    SEEN_DISCOUNT, SPEAK_COST, View, propose,
};

fn choose(view: &View) -> Proposal {
    *propose(view).first().expect("propose 恒非空")
}

/// 1. 第一拍必看：还没有实测值时，除了看世界没别的可做。
#[test]
fn first_step_must_look() {
    let view = View {
        blind: 5,
        ignorance: 5,
        first_unknown: None, // 没有实测值，补不起来
        state_seen: false,
        ambivalence: 0.0,
        unexplained: 0.0,
        focus: None,
        alarm_mask: 0,
    };
    assert_eq!(choose(&view).action, Action::Observe);
}

/// 2. 盲区越大越值得看：4 位盲区的期望收益压过一条确定收益。
#[test]
fn blindness_outweighs_speaking() {
    let view = View {
        blind: 4,
        ignorance: 1,
        first_unknown: Some(0),
        state_seen: false,
        ambivalence: 0.0,
        unexplained: 0.0,
        focus: None,
        alarm_mask: 0,
    };
    let proposal = choose(&view);
    assert_eq!(proposal.action, Action::Observe);
    let observe_gain = 4.0 * OBSERVE_DISCOUNT - OBSERVE_COST;
    assert!((proposal.gain - observe_gain).abs() < 1e-9, "{proposal:?}");
}

/// 3. 起点见过、盲区只剩两三位：再看一眼不划算，改为补自己。
#[test]
fn partially_blind_seen_state_still_prefers_speaking() {
    let view = View {
        blind: 2,
        ignorance: 1,
        first_unknown: Some(0),
        state_seen: true,
        ambivalence: 0.0,
        unexplained: 0.0,
        focus: None,
        alarm_mask: 0,
    };
    let proposal = choose(&view);
    assert_eq!(proposal.action, Action::Speak(0));
    assert!((proposal.gain - (1.0 - SPEAK_COST)).abs() < 1e-9);
}

/// 3b. **见过起点不等于知道它的去向**：盲区仍满时，它还会继续看。
///
/// 第一版把「见过起点」的观察收益一刀砍成零，于是它在盲区还满着的时候就转去
/// 说话，永远攒不出「有把握的预测」——也就永远不会有「惊讶」。这条测试把这个
/// 回归挡住。
#[test]
fn full_blindness_keeps_observing_even_if_state_seen() {
    let view = View {
        blind: 5,
        ignorance: 1,
        first_unknown: Some(0),
        state_seen: true,
        ambivalence: 0.0,
        unexplained: 0.0,
        focus: None,
        alarm_mask: 0,
    };
    let proposal = choose(&view);
    assert_eq!(proposal.action, Action::Observe, "{proposal:?}");
    let expected = 5.0 * OBSERVE_DISCOUNT * SEEN_DISCOUNT - OBSERVE_COST;
    assert!((proposal.gain - expected).abs() < 1e-9, "{proposal:?}");
    assert!(proposal.gain > 1.0 - SPEAK_COST, "满盲区时看比说更值");
}

/// 4. 没有盲区、也没有未知断言：什么都别做。
#[test]
fn nothing_to_do_means_rest() {
    let view = View {
        blind: 0,
        ignorance: 0,
        first_unknown: None,
        state_seen: true,
        ambivalence: 0.0,
        unexplained: 0.0,
        focus: None,
        alarm_mask: 0,
    };
    assert_eq!(choose(&view).action, Action::Reflect);
}

/// 4b. 没有盲区但没见过这个起点：看仍是净亏，所以也歇着——「什么都不做」有存在意义。
#[test]
fn observing_without_blindness_costs_more_than_resting() {
    let view = View {
        blind: 0,
        ignorance: 0,
        first_unknown: None,
        state_seen: false,
        ambivalence: 0.0,
        unexplained: 0.0,
        focus: None,
        alarm_mask: 0,
    };
    let proposals = propose(&view);
    let observe = proposals
        .iter()
        .find(|proposal| proposal.action == Action::Observe)
        .expect("Observe 总在候选里");
    assert_eq!(observe.gain, -OBSERVE_COST);
    assert_eq!(choose(&view).action, Action::Reflect);
}

/// 5. 候选按收益降序，且 `Reflect` 永远在列——总能拿到一个选择。
#[test]
fn proposals_are_sorted_by_gain_and_always_non_empty() {
    let view = View {
        blind: 3,
        ignorance: 2,
        first_unknown: Some(1),
        state_seen: false,
        ambivalence: 0.5,
        unexplained: 0.5,
        focus: None,
        alarm_mask: 0,
    };
    let proposals = propose(&view);
    assert_eq!(proposals.len(), 5, "看、说、解释、解决、不动五者都在");
    for pair in proposals.windows(2) {
        assert!(
            pair[0].gain >= pair[1].gain,
            "必须按收益降序：{:?}",
            proposals
        );
    }
    assert!(
        proposals
            .iter()
            .any(|proposal| proposal.action == Action::Reflect)
    );
}

/// 6. 每个候选都带一句理由——日志要能解释它为什么这么选。
#[test]
fn every_proposal_carries_a_rationale() {
    let view = View {
        blind: 2,
        ignorance: 3,
        first_unknown: Some(0),
        state_seen: false,
        ambivalence: 0.0,
        unexplained: 0.0,
        focus: None,
        alarm_mask: 0,
    };
    for proposal in propose(&view) {
        assert!(!proposal.rationale.is_empty(), "{proposal:?}");
        assert!(!proposal.action.label().is_empty(), "{proposal:?}");
    }
}

/// 7. 四个先验参数就是它的「性格」——钉住当前取值。
#[test]
fn priors_are_pinned() {
    assert!((OBSERVE_DISCOUNT - 0.5).abs() < 1e-9);
    assert!((SEEN_DISCOUNT - 0.5).abs() < 1e-9);
    assert!((OBSERVE_COST - 0.25).abs() < 1e-9);
    assert!((SPEAK_COST - 0.1).abs() < 1e-9);
    // 代价必须小于 1，否则「补一条确定收益」永远是亏的，它就不会说话了
    const { assert!(SPEAK_COST < 1.0) };
    // 折扣必须小于 1，否则看一眼的期望收益会被高估成确定收益
    const { assert!(OBSERVE_DISCOUNT < 1.0) };
    const { assert!(SEEN_DISCOUNT < 1.0) };
    // 满盲区 + 见过起点时，看仍应压过说一句——否则攒不出「有把握的预测」
    let full_blind = 5.0 * OBSERVE_DISCOUNT * SEEN_DISCOUNT - OBSERVE_COST;
    assert!(full_blind > 1.0 - SPEAK_COST);
}

/// 8. 同样的视图给出同样的选择（确定性）。
#[test]
fn choice_is_deterministic() {
    let view = View {
        blind: 2,
        ignorance: 1,
        first_unknown: Some(4),
        state_seen: false,
        ambivalence: 0.0,
        unexplained: 0.0,
        focus: None,
        alarm_mask: 0,
    };
    assert_eq!(propose(&view), propose(&view));
}

/// 9. 没有矛盾时，`Resolve` 是净亏，不会被选。
#[test]
fn resolve_is_a_loss_without_conflict() {
    let view = View {
        blind: 0,
        ignorance: 0,
        first_unknown: None,
        state_seen: true,
        ambivalence: 0.0,
        unexplained: 0.0,
        focus: None,
        alarm_mask: 0,
    };
    assert!(
        !propose(&view)
            .iter()
            .any(|proposal| proposal.action == Action::Resolve),
        "没有未解释的矛盾，取舍根本不是选项"
    );
    assert_eq!(choose(&view).action, Action::Reflect);
}

/// 10. **矛盾重时先解释**：三维全对立时，「给个解释」压过「承认一边」。
#[test]
fn heavy_ambivalence_prefers_explaining() {
    let view = View {
        blind: 0,
        ignorance: 1,
        first_unknown: Some(0),
        state_seen: true,
        ambivalence: 1.0,
        unexplained: 1.0,
        focus: None,
        alarm_mask: 0,
    };
    let proposal = choose(&view);
    assert_eq!(proposal.action, Action::Explain, "{proposal:?}");
    let expected = EXPLAIN_GAIN - EXPLAIN_COST;
    assert!((proposal.gain - expected).abs() < 1e-9, "{proposal:?}");
}

/// 12. **解释之后，矛盾还在但不再急着取舍**。
///
/// `ambivalence` 仍是 1.0，但 `unexplained` 已经是 0——理解不等于消除，
/// 但足以让人不再动手。
#[test]
fn explained_ambivalence_stops_resolving() {
    let view = View {
        blind: 0,
        ignorance: 0,
        first_unknown: None,
        state_seen: true,
        ambivalence: 1.0,
        unexplained: 0.0,
        focus: None,
        alarm_mask: 0,
    };
    assert!(
        !propose(&view)
            .iter()
            .any(|proposal| proposal.action == Action::Resolve),
        "已解释的矛盾不该急着取舍——它根本不在候选里"
    );
    assert_eq!(choose(&view).action, Action::Reflect, "什么都不用做");
}

/// 11. 矛盾轻时，忍着去补自己更值——「不是所有不舒服都值得动手」。
#[test]
fn mild_ambivalence_loses_to_speaking() {
    let view = View {
        blind: 0,
        ignorance: 1,
        first_unknown: Some(0),
        state_seen: true,
        ambivalence: 1.0 / 3.0,
        unexplained: 1.0 / 3.0,
        focus: None,
        alarm_mask: 0,
    };
    assert_eq!(choose(&view).action, Action::Speak(0), "轻度矛盾可以忍");
}

/// 13. 有报警时，「什么都不做」不再是零成本。
#[test]
fn alarms_make_resting_costly() {
    let quiet = View {
        blind: 0,
        ignorance: 0,
        first_unknown: None,
        state_seen: true,
        ambivalence: 0.0,
        unexplained: 0.0,
        focus: None,
        alarm_mask: 0,
    };
    let noisy = View {
        alarm_mask: 0b0111,
        ..quiet
    };
    let rest = |view: &View| {
        propose(view)
            .into_iter()
            .find(|proposal| proposal.action == Action::Reflect)
            .expect("Reflect 总在候选里")
            .gain
    };
    assert_eq!(rest(&quiet), 0.0, "没有报警时，歇着是零成本");
    assert!(rest(&noisy) < 0.0, "有报警还歇着就是亏的");
    assert!((rest(&noisy) - -(3.0 * ALARM_COST)).abs() < 1e-9);
    assert_ne!(
        choose(&noisy).action,
        Action::Reflect,
        "有报警就没法安心歇着"
    );
}
