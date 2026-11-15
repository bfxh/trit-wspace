//! 复合感受的演示：从「一种感受」到「苦乐参半」。
//!
//! 重点是第 3 段：两种对立感受同时在场时，**折成单一感受会变成中性**——
//! 那不代表它没感觉，只代表 PAD 这个三维模型装不下它。要看见「复杂」，得读矛盾度。

use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::blend::Blend;

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;
const Z: Trit = Trit::Zero;

fn show(title: &str, blend: &Blend) {
    println!("--- {title} ---");
    println!(
        "  在场 {} 种｜混合度 {:.2}｜矛盾度 {:.2}｜清晰度 {:.2}",
        blend.count(),
        blend.mixedness(),
        blend.ambivalence(),
        blend.clarity()
    );
    if let Some((affect, strength)) = blend.dominant() {
        println!("  主导 {:?}（强度 {strength}）", affect.encode());
    }
    println!("  折成单一感受：{:?}", blend.to_affect().encode());
}

fn main() {
    let happy = Affect::new(P, Z, Z);
    let sad = Affect::new(N, Z, Z);
    let tense = Affect::new(Z, P, Z);

    println!("=== 1. 单一感受 ===");
    let single = Blend::new().with(happy, 2);
    show("只有愉悦", &single);

    println!("\n=== 2. 同向混合：两种都在愉悦维上是 Pos，不矛盾 ===");
    let aligned = Blend::new().with(happy, 2).with(tense, 1);
    show("愉悦 + 兴奋", &aligned);

    println!("\n=== 3. 苦乐参半：两种对立感受同时在场 ===");
    let bitter = Blend::new().with(happy, 2).with(sad, 2);
    show("愉悦 + 不悦", &bitter);
    println!("  注意「折成单一感受」是中性——那不代表它没感觉，只代表 PAD 装不下它。");

    println!("\n=== 4. 三维全对立 ===");
    let torn = Blend::new()
        .with(Affect::new(P, P, P), 2)
        .with(Affect::new(N, N, N), 2);
    show("全正 vs 全负", &torn);

    println!("\n=== 5. 衰减：情绪会淡 ===");
    let mut fading = bitter;
    for round in 1..=3 {
        fading.decay(1);
        println!(
            "  第 {round} 次衰减：在场 {} 种，矛盾度 {:.2}",
            fading.count(),
            fading.ambivalence()
        );
    }

    // 可复跑断言
    assert_eq!(single.ambivalence(), 0.0, "单一感受不矛盾");
    assert_eq!(single.clarity(), 1.0, "没有竞争者，主导清楚");
    assert_eq!(aligned.ambivalence(), 0.0, "同向混合不矛盾");
    assert!(
        (bitter.ambivalence() - 1.0 / 3.0).abs() < 1e-9,
        "苦乐参半只在愉悦维拉扯"
    );
    assert_eq!(bitter.to_affect(), Affect::neutral(), "折平：PAD 装不下它");
    assert_eq!(bitter.count(), 2, "但两种感受都还在场");
    assert!((torn.ambivalence() - 1.0).abs() < 1e-9, "三维全对立");
    assert_eq!(fading.count(), 0, "衰减完了就是没有");
    println!("\n→ 八条断言成立");
}
