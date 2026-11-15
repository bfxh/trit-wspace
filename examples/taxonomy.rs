//! 去标签化的可执行演示：好标签体系被接受，四类坏标签被逐一点名。
//!
//! 每个对象是 4 位 trit（三值），标签是外部给的整数。所有判据都只依赖距离。

use trit_wspace::Trit;
use trit_wspace::taxonomy::{check, check_multi};

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;
const Z: Trit = Trit::Zero;

/// 对象：A 组从「全 P」渐次放松，B 组从「全 N」渐次放松。
const A1: &[Trit] = &[P, P, P, P];
const A2: &[Trit] = &[P, P, P, Z];
const A3: &[Trit] = &[P, P, Z, Z];
const B1: &[Trit] = &[N, N, N, N];
const B2: &[Trit] = &[N, N, N, Z];
const B3: &[Trit] = &[N, N, Z, Z];

fn report(title: &str, objects: &[(&[Trit], usize)]) {
    let quality = check(objects);
    println!("--- {title} ---");
    println!(
        "  对象 {} 个，标签粒度 {:.2}，组内平均 {:.2}，组间平均 {:.2}，反例 {} 个",
        quality.samples, quality.granularity, quality.intra, quality.inter, quality.inversions
    );
    println!(
        "  结论：{}（可用 = {}）",
        quality.verdict(),
        quality.is_sound()
    );
}

fn main() {
    println!("=== 1. 好标签：组内相近、组间远离 ===");
    report(
        "两标签、各三个对象",
        &[(A1, 0), (A2, 0), (A3, 0), (B1, 1), (B2, 1), (B3, 1)],
    );

    println!("\n=== 2. 划分错误：标签把相距 4 的对象捆在一起 ===");
    report(
        "同标签内有一对距离 4",
        &[(A1, 0), (B1, 0), (A3, 1), (B3, 1)],
    );

    println!("\n=== 3. 过度标签化：每个对象一个专属标签 ===");
    report("4 对象 / 4 标签", &[(A1, 0), (B1, 1), (A3, 2), (B3, 3)]);

    println!("\n=== 4. 矛盾标签：同一对象被贴互斥标签 ===");
    let only_zero: &[usize] = &[0];
    let only_one: &[usize] = &[1];
    let both: &[usize] = &[0, 1];
    let multi: [(&[Trit], &[usize]); 3] = [
        (A1, both), // 「既像 0 又像 1」——若 0 与 1 互斥，这就是矛盾
        (A2, only_zero),
        (B1, only_one),
    ];
    let quality = check_multi(&multi, &[(0, 1)]);
    println!(
        "  矛盾对象 {} 个（互斥对 0↔1），结论：{}",
        quality.contradictions,
        quality.verdict()
    );

    println!("\n=== 5. 同一批多标签，没有互斥声明就不算矛盾 ===");
    let clean = check_multi(&multi, &[]);
    println!(
        "  矛盾对象 {} 个，结论：{}",
        clean.contradictions,
        clean.verdict()
    );

    // 可复跑断言
    let good = check(&[(A1, 0), (A2, 0), (A3, 0), (B1, 1), (B2, 1), (B3, 1)]);
    assert!(good.is_sound(), "{good:?}");
    let inverted = check(&[(A1, 0), (B1, 0), (A3, 1), (B3, 1)]);
    assert!(inverted.inversions > 0, "{inverted:?}");
    assert!(!inverted.is_sound());
    let over = check(&[(A1, 0), (B1, 1), (A3, 2), (B3, 3)]);
    assert!(over.granularity > 0.5 && !over.is_sound(), "{over:?}");
    assert_eq!(quality.contradictions, 1);
    assert!(!quality.is_sound());
    assert!(!clean.is_sound(), "内外距离仍倒挂，只是不叫「矛盾」");
    println!("\n→ 五条断言成立");
}
