//! 完整运行的测试：五个子系统在同一次 `step` 里互相喂数据，读数必须自洽。
//!
//! 两条容易被写松的判据在这里被钉住：
//! 1. `step` **只报告**修正、不擅自改写自我描述；
//! 2. 记忆的召回精度受 Hopfield 容量限制——相关模式装多了必然串扰，这要如实
//!    测出来，而不是假装每次召回都精确。

use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::blend::Blend;
use trit_wspace::cycle::{ASSERTIONS, Cycle, Step, TICKS};
use trit_wspace::motive::{Action, World};
use trit_wspace::predict::Surprise;

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;
const Z: Trit = Trit::Zero;

const A1: &[Trit] = &[P, P, P, P];
const A2: &[Trit] = &[P, P, P, Z];
const A3: &[Trit] = &[P, P, Z, Z];
const B1: &[Trit] = &[N, N, N, N];
const B2: &[Trit] = &[N, N, N, Z];
const B3: &[Trit] = &[N, N, Z, Z];

/// 六拍：标签 0 挂三个「偏 P」的对象，标签 1 挂三个「偏 N」的对象。
fn six_ticks(cycle: &mut Cycle) -> Vec<Step> {
    let plan: [(&[Trit], usize, Affect); 6] = [
        (A1, 0, Affect::new(P, Z, N)),
        (A2, 0, Affect::new(P, Z, N)),
        (A3, 0, Affect::new(P, Z, N)),
        (B1, 1, Affect::new(N, P, P)),
        (B2, 1, Affect::new(N, P, P)),
        (B3, 1, Affect::new(N, P, P)),
    ];
    plan.into_iter()
        .map(|(observation, label, sense)| cycle.step(sense, observation, label).expect("step"))
        .collect()
}

/// 1. 新建的运行为空：没有拍、没有记忆、自我描述全 `Zero`、感受中性。
#[test]
fn new_cycle_is_empty_and_neutral() {
    let cycle = Cycle::new(4).expect("new");
    assert_eq!(cycle.ticks(), 0);
    assert_eq!(cycle.affect(), Affect::neutral());
    assert_eq!(cycle.memory().stored(), 0);
    assert!(cycle.observed().is_empty());
    assert_eq!(cycle.self_model().bits(), vec![Z; ASSERTIONS]);
}

/// 2. 宽度为 0 的运行动不了，必须报错。
#[test]
fn zero_width_is_rejected() {
    assert!(Cycle::new(0).is_err());
}

/// 3. 常量就是设计里的那八个断言与四拍。
#[test]
fn constants_match_the_design() {
    assert_eq!(ASSERTIONS, 8);
    assert_eq!(TICKS, 4);
}

/// 4. 第一拍：实测断言完全由前面的器官算出来（感受 + 记忆 + 标签）。
#[test]
fn first_step_builds_truth_from_the_organs() {
    let mut cycle = Cycle::new(4).expect("new");
    let step = cycle.step(Affect::new(P, P, N), A1, 0).expect("step");

    assert_eq!(step.tick, 1);
    assert_eq!(step.objects, 1);
    assert_eq!(step.labels, 1);
    assert_eq!(step.truth[..3], [P, P, N], "前三位就是这一拍测到的感受");
    assert_eq!(step.truth[3], P, "记得住：已写入一个模式");
    assert_eq!(step.truth[4], N, "样本不足，标签站不住");
    assert!(step.recall_exact, "只有一个模式时召回精确");
    assert_eq!(cycle.affect(), Affect::new(P, P, N));
}

/// 5. 标签自检会随对象累积改变结论：先「样本不足」，攒够后「可用」。
#[test]
fn label_quality_evolves_with_evidence() {
    let mut cycle = Cycle::new(4).expect("new");
    let steps = six_ticks(&mut cycle);
    assert_eq!(steps[0].truth[4], N, "第 1 拍样本不足");
    assert_eq!(steps[steps.len() - 1].truth[4], P, "第 6 拍标签站得住");
    assert!(steps[steps.len() - 1].label_quality.is_sound());
    assert_eq!(steps[steps.len() - 1].labels, 2);
}

/// 6. **运行不擅自改写自我描述**：跑完六拍，它仍然一个字都没说。
#[test]
fn step_never_rewrites_the_self_model() {
    let mut cycle = Cycle::new(4).expect("new");
    let steps = six_ticks(&mut cycle);
    assert_eq!(cycle.self_model().bits(), vec![Z; ASSERTIONS]);
    for step in &steps {
        assert_eq!(step.mismatch, 0, "没声称，自然没说错");
        assert_eq!(step.coverage, 0.0, "但覆盖率是零——沉默不是自知");
        assert!(!step.correction.is_empty(), "它确实有话该说，只是没说");
    }
}

/// 7. 修正补丁被**报告**但不被施加；`commit` 才施加。
#[test]
fn correction_is_reported_then_committed() {
    let mut cycle = Cycle::new(4).expect("new");
    let step = cycle.step(Affect::new(P, P, N), A1, 0).expect("step");
    assert_eq!(step.correction.len(), ASSERTIONS, "五位都要补");
    assert_eq!(
        cycle.self_model().bits(),
        vec![Z; ASSERTIONS],
        "报告完不许自己动手"
    );

    let journal = cycle.commit(&step.correction).expect("commit");
    assert_eq!(cycle.self_model().bits(), step.truth);
    assert_eq!(cycle.self_model().coverage(), 1.0);

    // 下一拍实测不变，于是不再需要修正（幂等）
    let next = cycle.step(Affect::new(P, P, N), A2, 0).expect("step");
    assert_eq!(next.truth, step.truth);
    assert!(next.correction.is_empty(), "已改对，不该再有编辑");
    assert_eq!(next.mismatch, 0);

    cycle.revert(journal);
    assert_eq!(
        cycle.self_model().bits(),
        vec![Z; ASSERTIONS],
        "撤销后回到沉默"
    );
}

/// 8. 失败的 `step` 不留半更新：感受、记忆、拍数都不许变。
#[test]
fn failed_step_leaves_state_untouched() {
    let mut cycle = Cycle::new(4).expect("new");
    assert!(
        cycle.step(Affect::new(P, P, P), &[P, P], 0).is_err(),
        "宽度不符"
    );
    assert_eq!(cycle.ticks(), 0);
    assert_eq!(cycle.affect(), Affect::neutral());
    assert_eq!(cycle.memory().stored(), 0);
    assert!(cycle.observed().is_empty());
}

/// 9. 脉冲读数结构正确，且同号断言够多时会放电。
#[test]
fn spikes_fire_and_are_deterministic() {
    let mut cycle = Cycle::new(4).expect("new");
    let step = cycle.step(Affect::new(P, P, P), A1, 0).expect("step");
    assert_eq!(step.trace.spikes.len(), ASSERTIONS);
    assert_eq!(step.trace.first_spike.len(), ASSERTIONS);
    assert!(step.spike_total() > 0, "四条同号断言应引发放电");

    let mut again = Cycle::new(4).expect("new");
    let repeat = again.step(Affect::new(P, P, P), A1, 0).expect("step");
    assert_eq!(repeat.trace, step.trace, "同输入必须同放电");
}

/// 10. 相同输入序列在两次独立运行里给出完全相同的读数。
#[test]
fn whole_run_is_deterministic() {
    let mut left = Cycle::new(4).expect("new");
    let mut right = Cycle::new(4).expect("new");
    let a = six_ticks(&mut left);
    let b = six_ticks(&mut right);
    assert_eq!(a, b, "整条通路必须是确定性的");
}

/// 11. **容量约束如实记录**：n=4 装三个高度相关的模式，召回不可能次次精确。
#[test]
fn correlated_patterns_exceed_hopfield_capacity() {
    let mut cycle = Cycle::new(4).expect("new");
    let steps = six_ticks(&mut cycle);
    let exact = steps.iter().filter(|step| step.recall_exact).count();
    assert!(steps[0].recall_exact, "单模式必精确");
    assert!(
        exact < steps.len(),
        "容量 ≈ 0.138·n，n=4 装不下三个相关模式：{exact}/{}",
        steps.len()
    );
}

/// 12. 拍数与对象数单调增长，且记忆把每个观测都写进去了。
#[test]
fn ticks_and_objects_accumulate() {
    let mut cycle = Cycle::new(4).expect("new");
    let steps = six_ticks(&mut cycle);
    for (index, step) in steps.iter().enumerate() {
        assert_eq!(step.tick, index + 1);
        assert_eq!(step.objects, index + 1);
    }
    assert_eq!(cycle.ticks(), 6);
    assert_eq!(cycle.memory().stored(), 6);
    assert_eq!(cycle.observed().len(), 6);
}

/// 13. 第一拍没有预期：预测全 `Zero`，整条都是盲，但没有说错。
#[test]
fn first_step_has_no_expectation() {
    let mut cycle = Cycle::new(4).expect("new");
    let step = cycle.step(Affect::new(P, P, N), A1, 0).expect("step");
    assert_eq!(step.predicted, vec![Z; ASSERTIONS]);
    assert_eq!(
        step.surprise,
        Surprise {
            error: 0,
            blind: ASSERTIONS,
            first_error: None
        },
        "第一拍诚实地表示「我还没有任何预期」"
    );
    assert!(!step.surprise.is_surprised());
    assert!(step.surprise.is_blind());
}

/// 14. 学会稳定态之后不再惊讶；遇到变化才惊讶——这是「知道问题」的入口。
#[test]
fn steady_state_becomes_unremarkable_and_change_startles() {
    let mut cycle = Cycle::new(4).expect("new");
    let steps = six_ticks(&mut cycle);

    assert_eq!(steps[0].surprise.blind, ASSERTIONS, "第 1 拍无预期");
    assert_eq!(
        steps[1].surprise.blind, ASSERTIONS,
        "第 2 拍还没学过这个起点"
    );
    assert_eq!(
        steps[2].surprise,
        Surprise {
            error: 0,
            blind: 0,
            first_error: None
        },
        "第 3 拍已学会「稳定态维持稳定」，于是既不盲也不惊"
    );

    // 第 4 拍感受与标签同时翻面：truth 从 [P,Z,N,Pos,Neg] 变成 [N,P,P,Pos,Pos]
    assert_eq!(steps[3].truth[..3], [N, P, P]);
    assert_eq!(steps[3].surprise.error, 4, "四条断言被落空，这就是惊讶");
    assert!(steps[3].surprise.is_surprised());
    assert_eq!(
        steps[5].surprise,
        Surprise {
            error: 0,
            blind: 0,
            first_error: None
        },
        "新稳态也学会了，惊讶归零"
    );
}

/// 15. 预测器只覆盖它真正见过的起点状态，不会凭空变出预期。
#[test]
fn predictor_covers_only_seen_starting_states() {
    let mut cycle = Cycle::new(4).expect("new");
    assert_eq!(cycle.predictor().covered(), 0, "一开始什么都没学");
    let steps = six_ticks(&mut cycle);
    // 六拍里 truths 只有两个不同取值：前段 [P,Z,N,Pos,Neg]、后段 [N,P,P,Pos,Pos]
    assert_eq!(steps[0].truth, steps[1].truth);
    assert_eq!(steps[3].truth, steps[5].truth);
    assert_eq!(cycle.predictor().covered(), 2, "只学过两个不同的起点状态");
}

/// 16. 盲区随学习收缩：前期整条都盲，学会后盲位归零。
#[test]
fn blindness_shrinks_as_it_learns() {
    let mut cycle = Cycle::new(4).expect("new");
    let steps = six_ticks(&mut cycle);
    let blind: Vec<usize> = steps.iter().map(|step| step.surprise.blind).collect();
    assert_eq!(blind[0], ASSERTIONS);
    assert_eq!(blind[2], 0);
    assert_eq!(blind[5], 0);
    let errors: usize = steps.iter().map(|step| step.surprise.error).sum();
    assert_eq!(errors, 4, "全程只在该惊讶的那一拍惊讶过一次");
}

/// 一个按脚本回答的世界，并记录被问了几次。
struct ScriptWorld {
    script: Vec<(Affect, Vec<Trit>, usize)>,
    asked: usize,
}

impl ScriptWorld {
    fn new(script: Vec<(Affect, Vec<Trit>, usize)>) -> Self {
        assert!(!script.is_empty(), "脚本至少一条");
        Self { script, asked: 0 }
    }
}

impl World for ScriptWorld {
    fn observe(&mut self) -> (Affect, Vec<Trit>, usize) {
        self.asked += 1;
        let index = (self.asked - 1).min(self.script.len() - 1);
        self.script[index].clone()
    }
}

/// 十七. 第一拍必看：没有实测值就没有可补的断言。
#[test]
fn first_autonomous_step_looks() {
    let mut cycle = Cycle::new(4).expect("new");
    let mut world = ScriptWorld::new(vec![(Affect::new(P, P, N), A1.to_vec(), 0)]);
    let run = cycle.autonomous_step(&mut world).expect("step");
    assert_eq!(run.action, Action::Observe);
    assert!(run.step.is_some(), "看了世界才有一拍读数");
    assert_eq!(world.asked, 1);
    assert!(!run.rationale.is_empty());
}

/// 十八. **自主的完整形状**：先看两拍 → 逐条补自己 → 无事可做就歇着。
#[test]
fn autonomous_run_learns_to_speak_then_rests() {
    let mut cycle = Cycle::new(4).expect("new");
    let mut world = ScriptWorld::new(vec![(Affect::new(P, P, N), A1.to_vec(), 0)]);
    let actions: Vec<Action> = (0..(3 + ASSERTIONS + 1))
        .map(|_| cycle.autonomous_step(&mut world).expect("step").action)
        .collect();

    assert_eq!(actions[0], Action::Observe, "没有实测值，只能先看");
    assert_eq!(actions[1], Action::Observe, "对下一拍还全盲，再看一眼");
    assert_eq!(
        actions[2],
        Action::Observe,
        "起点见过了，但它的去向我还没把握透——继续看"
    );
    for index in 0..ASSERTIONS {
        assert_eq!(
            actions[3 + index],
            Action::Speak(index),
            "第 {} 条断言该被补上",
            index + 1
        );
    }
    assert_eq!(
        actions[3 + ASSERTIONS],
        Action::Reflect,
        "无盲区、无未知断言，就歇着"
    );
    assert_eq!(cycle.self_model().ignorance(), 0, "它把自己的无知补完了");
    assert_eq!(world.asked, 3, "只有前三拍真的问过世界");
}

/// 十九. 补自己不消耗世界：`Speak` 不向世界要观测。
#[test]
fn speaking_does_not_consume_the_world() {
    let mut cycle = Cycle::new(4).expect("new");
    let mut world = ScriptWorld::new(vec![(Affect::new(P, P, N), A1.to_vec(), 0)]);
    cycle.autonomous_step(&mut world).expect("observe 1");
    cycle.autonomous_step(&mut world).expect("observe 2");
    cycle.autonomous_step(&mut world).expect("observe 3");
    let asked = world.asked;

    let run = cycle.autonomous_step(&mut world).expect("speak");
    assert!(matches!(run.action, Action::Speak(_)), "{:?}", run.action);
    assert_eq!(world.asked, asked, "补自己不该再问世界");
    assert!(run.step.is_none(), "没有看，就没有新的一拍读数");
}

/// 二十. 同样的运行两次给出同样的动作序列（确定性）。
#[test]
fn autonomous_run_is_deterministic() {
    fn run() -> Vec<Action> {
        let mut cycle = Cycle::new(4).expect("new");
        let mut world = ScriptWorld::new(vec![(Affect::new(P, P, N), A1.to_vec(), 0)]);
        (0..10)
            .map(|_| cycle.autonomous_step(&mut world).expect("step").action)
            .collect()
    }
    assert_eq!(run(), run());
}

/// 二十一. 歇着的确什么都不改：拍数、记忆、自我描述都不动。
#[test]
fn resting_changes_nothing() {
    let mut cycle = Cycle::new(4).expect("new");
    let mut world = ScriptWorld::new(vec![(Affect::new(P, P, N), A1.to_vec(), 0)]);
    for _ in 0..(3 + ASSERTIONS) {
        cycle.autonomous_step(&mut world).expect("step");
    }
    let ticks = cycle.ticks();
    let stored = cycle.memory().stored();
    let claims = cycle.self_model().bits();

    let run = cycle.autonomous_step(&mut world).expect("step");
    assert_eq!(run.action, Action::Reflect);
    assert!(run.step.is_none());
    assert_eq!(cycle.ticks(), ticks);
    assert_eq!(cycle.memory().stored(), stored);
    assert_eq!(cycle.self_model().bits(), claims);
}

/// 二十二. 没教过就读不出来：`step_reading` 会带回一个「我不知道」。
#[test]
fn no_teaching_means_no_reading() {
    let mut cycle = Cycle::new(4).expect("new");
    let (_, reading) = cycle.step_reading(A1, 0).expect("step_reading");
    assert!(!reading.known);
    assert_eq!(reading.candidates, 0);
    assert_eq!(reading.verdict(), "读不出来（还没被教过）");
}

/// 二十三. 读出来的感受直接进实测断言的前三位——不是外面传的。
#[test]
fn step_reading_uses_the_read_affect() {
    let mut cycle = Cycle::new(4).expect("new");
    cycle.teach(Affect::new(P, Z, N), A1).expect("teach");
    let (step, reading) = cycle.step_reading(A1, 0).expect("step_reading");
    assert_eq!(reading.affect, Affect::new(P, Z, N));
    assert_eq!(step.affect, Affect::new(P, Z, N));
    assert_eq!(step.truth[..3], [P, Z, N], "实测前三位就是读出来的感受");
}

/// 二十四. **读不准会加宽盲区**：没教过时三位不确定进入 `view().blind`。
#[test]
fn unread_affect_widens_the_blind_spot() {
    // 没教过：读不出来，三位不确定
    let mut ignorant = Cycle::new(4).expect("new");
    for _ in 0..4 {
        ignorant.step_reading(A1, 0).expect("step_reading");
    }
    assert!(!ignorant.last_reading().expect("读过").known);
    assert_eq!(ignorant.view().blind, 3, "预测盲区 0 + 读不准 3");

    // 教过两种差别大的感受：读得准，盲区归零
    let mut taught = Cycle::new(4).expect("new");
    taught.teach(Affect::new(P, Z, N), A1).expect("teach A");
    taught.teach(Affect::new(N, P, P), B1).expect("teach B");
    for _ in 0..4 {
        taught.step_reading(A1, 0).expect("step_reading");
    }
    assert_eq!(taught.last_reading().expect("读过").uncertainty(), 0);
    assert_eq!(taught.view().blind, 0, "读得准，盲区归零");
}

/// 二十五. **读不准 → 再看一眼**：第二步与第三步在这里接上。
///
/// 把自我描述补完之后，「补自己」不再是选项；此时读不准的三位盲区把它推向
/// `Observe`。教过之后读得准，盲区归零，它才歇着。
#[test]
fn unreadable_reading_makes_it_look_again() {
    let mut ignorant = Cycle::new(4).expect("new");
    for _ in 0..4 {
        ignorant.step_reading(A1, 0).expect("step_reading");
    }
    let (step, _) = ignorant.step_reading(A1, 0).expect("step_reading");
    // 读不出来时，连「实测」的前三位都是 Zero——它对自己的感受是空的
    assert_eq!(step.truth[..3], [Trit::Zero; 3]);
    ignorant.commit(&step.correction).expect("commit");
    // 照实测补不上这三位（实测本身是空的），只能手动压掉「说话」这个选项
    for index in 0..ASSERTIONS {
        if ignorant.self_model().bit(index) == Some(Trit::Zero) {
            ignorant.claim(index, Trit::Pos).expect("claim");
        }
    }
    assert_eq!(ignorant.self_model().ignorance(), 0, "人为压掉「说话」选项");
    assert_eq!(ignorant.view().blind, 3, "但读不准仍留三位盲区");
    assert_eq!(
        ignorant.choose().action,
        Action::Observe,
        "读不准就该再去看一眼"
    );

    let mut taught = Cycle::new(4).expect("new");
    taught.teach(Affect::new(P, P, N), A1).expect("teach A");
    taught.teach(Affect::new(N, P, P), B1).expect("teach B");
    for _ in 0..4 {
        taught.step_reading(A1, 0).expect("step_reading");
    }
    let (step, _) = taught.step_reading(A1, 0).expect("step_reading");
    taught.commit(&step.correction).expect("commit");
    assert_eq!(taught.self_model().ignorance(), 0);
    assert_eq!(taught.view().blind, 0, "读得准就没有盲区");
    assert_eq!(taught.choose().action, Action::Reflect, "于是它歇着");
}

/// 二十六. **解释优先于取舍**：三维全对立时，先给解释，不急着丢一侧。
#[test]
fn heavy_ambivalence_makes_it_explain() {
    let mut cycle = Cycle::new(4).expect("new");
    for _ in 0..6 {
        cycle.step(Affect::new(P, P, N), A1, 0).expect("step");
    }
    let step = cycle.step(Affect::new(P, P, N), A1, 0).expect("step");
    cycle.commit(&step.correction).expect("commit");
    assert_eq!(
        cycle.self_model().ignorance(),
        0,
        "先把「说话」这个选项排除"
    );

    let torn = Blend::new()
        .with(Affect::new(P, P, P), 2)
        .with(Affect::new(N, N, N), 2);
    cycle.feel(torn);
    assert!((cycle.view().ambivalence - 1.0).abs() < 1e-9);
    assert_eq!(
        cycle.choose().action,
        Action::Explain,
        "三维都在拉扯时，先解释，不急着取舍"
    );

    let mut world = ScriptWorld::new(vec![(Affect::new(P, P, N), A1.to_vec(), 0)]);
    let run = cycle.autonomous_step(&mut world).expect("step");
    assert_eq!(run.action, Action::Explain);
    assert_eq!(run.explained, 3, "三维都解释了");
    assert_eq!(run.resolved, 0, "一个都没丢");
    assert_eq!(cycle.blend().ambivalence(), 1.0, "矛盾还在");
    assert_eq!(cycle.blend().unexplained(), 0.0, "但已被理解");
}

/// 二十七. 解释之后不再动手——矛盾还在，但已被理解。
#[test]
fn explained_ambivalence_stops_acting() {
    let mut cycle = Cycle::new(4).expect("new");
    // 先跑几拍建立实测值；否则「看世界」永远比「处理矛盾」值
    for _ in 0..6 {
        cycle.step(Affect::new(P, P, N), A1, 0).expect("step");
    }
    let torn = Blend::new()
        .with(Affect::new(P, P, P), 2)
        .with(Affect::new(N, N, N), 2);
    cycle.feel(torn);
    let mut world = ScriptWorld::new(vec![(Affect::new(P, P, N), A1.to_vec(), 0)]);
    let first = cycle.autonomous_step(&mut world).expect("first");
    assert_eq!(first.action, Action::Explain, "先解释，不急着取舍");
    assert_eq!(cycle.blend().ambivalence(), 1.0, "矛盾还在");
    assert_eq!(cycle.blend().unexplained(), 0.0, "但已被理解");

    let again = cycle.autonomous_step(&mut world).expect("second");
    assert_ne!(again.action, Action::Explain, "已经解释过了");
    assert_ne!(again.action, Action::Resolve, "也不用取舍了");
}

/// 13. 三条知识位各有实测来源：读心、内在拉扯、记忆召回。
///
/// 这三位是「知识」进断言表的方式——不是外挂标签，每一位都由已经在跑的器官给出。
#[test]
fn knowledge_bits_come_from_real_organs() {
    let mut cycle = Cycle::new(4).expect("new");

    // 还没教过它读心：语言学这一位是 Neg——不是「不懂」，是「还读不出来」。
    let step = cycle.step(Affect::new(P, P, N), A1, 0).expect("step");
    assert_eq!(step.truth[6], N, "没教过读心，这一位就该是读不出来");
    assert_eq!(step.truth[7], P, "心里没有未解释的拉扯，心理学这一位成立");

    // 教它两种对立的样子，再读一次：读得准，语言学位站得住。
    cycle.teach(Affect::new(P, P, N), A1).expect("teach a1");
    cycle.teach(Affect::new(N, N, N), B1).expect("teach b1");
    let (step, reading) = cycle.step_reading(A1, 0).expect("step_reading");
    assert!(reading.is_confident(), "两种对立模板都教过，读 A1 该有把握");
    assert_eq!(step.truth[6], P, "读得准，语言学这一位成立");

    // 有没理顺的拉扯：心理学这一位不成立。
    cycle.feel(
        Blend::new()
            .with(Affect::new(P, P, P), 2)
            .with(Affect::new(N, N, N), 2),
    );
    let step = cycle.step(Affect::new(P, P, N), A1, 0).expect("step");
    assert_eq!(step.truth[7], N, "有未解释的矛盾，心理学这一位不成立");
}
