//! 三块演示：感受可编辑、从行为读感受、用一个神经结构当记忆。

use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::edit::{Edit, Patch};
use trit_wspace::memory::Memory;

/// 把感受投影成「可观测行为」：3 维干净位 + 3 维混淆位（交替排列）。
fn observe(affect: Affect, seed: u64) -> Vec<Trit> {
    let [pleasure, arousal, dominance] = affect.encode();
    let mut rng = seed;
    let mut noise = || {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        match (rng >> 33) % 3 {
            0 => Trit::Neg,
            1 => Trit::Zero,
            _ => Trit::Pos,
        }
    };
    vec![noise(), pleasure, noise(), arousal, noise(), dominance]
}

/// 从行为反推感受：在 27 个候选里找「干净位最匹配」的。
fn infer(observed: &[Trit]) -> Affect {
    let clean = [observed[1], observed[3], observed[5]];
    Affect::all()
        .into_iter()
        .min_by_key(|candidate| {
            candidate
                .encode()
                .iter()
                .zip(clean.iter())
                .filter(|(left, right)| left != right)
                .count()
        })
        .expect("至少 27 个候选")
}

fn main() {
    println!("=== 1. 感受可编辑 ===");
    let original = Affect::new(Trit::Pos, Trit::Zero, Trit::Neg);
    println!(
        "原状态：愉悦={:?}，唤醒={:?}，支配={:?}",
        original.pleasure, original.arousal, original.dominance
    );
    let mut net = original.to_net().expect("to_net");
    let journal = Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 1,
        to: Trit::Pos,
    }])
    .apply(&mut net)
    .expect("apply");
    let edited = Affect::from_net(&net).expect("from_net");
    println!("编辑「唤醒」后：{:?}", edited.encode());
    println!("与原来距离 = {}（只动一维）", edited.distance(&original));
    journal.undo(&mut net);
    let restored = Affect::from_net(&net).expect("from_net");
    println!(
        "回滚后：{:?}（等于原状态：{}）",
        restored.encode(),
        restored == original
    );

    println!("\n=== 2. 从行为读感受 ===");
    let true_affect = Affect::new(Trit::Neg, Trit::Pos, Trit::Zero);
    println!("真实感受：{:?}", true_affect.encode());
    for seed in [1u64, 2, 3] {
        let observed = observe(true_affect, seed);
        let inferred = infer(&observed);
        println!(
            "  seed={seed}：行为 {:?} → 反推 {:?}（命中：{}）",
            observed,
            inferred.encode(),
            inferred == true_affect
        );
    }

    println!("\n=== 3. 联想记忆（Hopfield）===");
    let patterns = [
        vec![Trit::Pos, Trit::Pos, Trit::Pos, Trit::Pos],
        vec![Trit::Pos, Trit::Pos, Trit::Neg, Trit::Neg],
        vec![Trit::Pos, Trit::Neg, Trit::Pos, Trit::Neg],
        vec![Trit::Pos, Trit::Neg, Trit::Neg, Trit::Pos],
    ];
    let mut memory = Memory::new(4);
    for pattern in &patterns {
        memory.store(pattern).expect("store");
    }
    println!("写入 {} 个正交模式", memory.stored());
    for (index, pattern) in patterns.iter().enumerate() {
        let recalled = memory.recall(pattern, 20).expect("recall");
        println!(
            "  模式 {index}：完整线索 {}",
            if recalled == *pattern {
                "命中"
            } else {
                "失配"
            }
        );
    }
    let mut exact = 0;
    for pattern in &patterns {
        let cue = vec![pattern[0], pattern[1], Trit::Zero, Trit::Zero];
        if memory.recall(&cue, 50).expect("recall") == *pattern {
            exact += 1;
        }
    }
    println!("  半掩码线索：{exact}/4 精确召回（容量 ≈ 0.138·n，n=4 装不下 4 个）");

    // 可复跑断言
    assert_eq!(
        Affect::from_net(&original.to_net().expect("net")).expect("from_net"),
        original
    );
    assert_eq!(infer(&observe(true_affect, 1)), true_affect);
    assert_eq!(
        memory.recall(&patterns[0], 20).expect("recall"),
        patterns[0]
    );
    println!("\n→ 三条断言成立");
}
