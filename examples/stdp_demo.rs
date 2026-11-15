//! 三值 STDP：本地学习规则的收敛演示。

use trit_wspace::Trit;
use trit_wspace::stdp::{Stdp, quantize};

fn main() {
    let params = Stdp::default_params();
    println!("=== 三值 STDP（本地学习规则）===");
    println!("参数：a+ = a- = {}，τ = {}", params.a_plus, params.tau);
    println!(
        "窗口：Δt=1 → {:+.4}，Δt=5 → {:+.4}，Δt=-1 → {:+.4}，Δt=0 → {:.4}",
        params.window(1),
        params.window(5),
        params.window(-1),
        params.window(0)
    );

    // 1. 单步跨不过阈值——这就是为什么必须先浮点累加再三值化
    println!("\n1. 单步 vs 累积（reward=+1，Δt=1）：");
    let mut accumulator = 0.0f32;
    for step in 1..=10 {
        accumulator = params.update_f32(accumulator, Trit::Pos, 1);
        if step <= 8 || step == 10 {
            println!(
                "   {step:>2} 步 = {accumulator:.4} → {:?}",
                quantize(accumulator)
            );
        }
    }
    println!("   ↑ 单步 Δw ≈ 0.082 直接量化永远是 Zero，必须累加");

    // 2. 不同 (Δt, reward) 的收敛方向
    println!("\n2. 从 Zero 出发，10 步收敛：");
    for (label, reward, dt) in [
        ("Δt=+1, reward=+1", Trit::Pos, 1),
        ("Δt=+1, reward=0 ", Trit::Zero, 1),
        ("Δt=-1, reward=+1", Trit::Pos, -1),
        ("Δt=+1, reward=-1", Trit::Neg, 1),
        ("Δt= 0, reward=+1", Trit::Pos, 0),
    ] {
        let out = params.train(Trit::Zero, reward, dt, 10);
        println!("   {label} → {out:?}");
    }

    // 3. 饱和不越界
    println!("\n3. 饱和：1000 步后仍落在三值 ∪");
    println!(
        "   reward=+1 → {:?}，reward=-1 → {:?}",
        params.train(Trit::Zero, Trit::Pos, 1, 1000),
        params.train(Trit::Zero, Trit::Neg, 1, 1000)
    );

    // 可复跑断言
    assert_eq!(params.train(Trit::Zero, Trit::Pos, 1, 1), Trit::Zero);
    assert_eq!(params.train(Trit::Zero, Trit::Pos, 1, 7), Trit::Pos);
    assert_eq!(params.train(Trit::Zero, Trit::Zero, 1, 100), Trit::Zero);
    assert_eq!(params.train(Trit::Zero, Trit::Neg, 1, 7), Trit::Neg);
    assert_eq!(params.train(Trit::Zero, Trit::Pos, 1, 1000), Trit::Pos);
    println!("\n→ 五条断言全部成立（含「1 步不够、7 步跨过」）");
}
