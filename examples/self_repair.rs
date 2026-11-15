//! 自举：训练 → 制造错分 → 修复 → 验证 → 回滚，一条命令跑完五步。
//!
//! 用的全是 trit-wspace 自己的东西：感知机训练出三值权重，`Oracle` 穷举判行为，
//! `repair` 在离散空间找最小补丁（无梯度），`Patch` + `Journal` 做事务回滚。

use trit_wspace::codec;
use trit_wspace::edit::{Edit, Patch};
use trit_wspace::net::{Layer, Net};
use trit_wspace::oracle::Oracle;
use trit_wspace::repair::{RepairOptions, repair};
use trit_wspace::trit::Trit;

/// 三值感知机：在 3 输入 AND 上训练（线性可分）。
fn train_and(n: usize) -> (Vec<i8>, i8) {
    let mut w = vec![0i8; n];
    let mut b = 0i8;
    for _ in 0..30 {
        for mask in 0u32..(1 << n) {
            let x: Vec<i8> = (0..n)
                .map(|i| if mask & (1 << i) != 0 { 1 } else { -1 })
                .collect();
            let want: i8 = if x.iter().all(|&v| v == 1) { 1 } else { -1 };
            let s: i32 = w
                .iter()
                .zip(&x)
                .map(|(&a, &b)| i32::from(a) * i32::from(b))
                .sum::<i32>()
                + i32::from(b);
            if (s >= 0) != (want > 0) {
                for i in 0..n {
                    w[i] = (w[i] + want * x[i]).clamp(-1, 1);
                }
                b = (b + want).clamp(-1, 1);
            }
        }
    }
    (w, b)
}

/// 与 oracle 的失配数。
fn loss(net: &Net, oracle: &Oracle) -> usize {
    let got = oracle.outputs_of(net).expect("forward");
    got.iter()
        .zip(oracle.outputs())
        .filter(|(a, b)| a != b)
        .count()
}

fn main() {
    let n = 2; // 2 输入 AND：阈值 1.5，三值 & bias=-1 正好可表达（3 输入需要 2.5，超出）

    // 1. 训练
    let (w, b) = train_and(n);
    let layer = Layer::new(1, n, &w, &[b]).expect("layer");
    let net = Net::new(vec![layer]).expect("net");
    let oracle = Oracle::boolean_trit(n, |x| {
        if x.iter().all(|&v| v == Trit::Pos) {
            Trit::Pos
        } else {
            Trit::Neg
        }
    })
    .expect("oracle");
    println!("step1 训练: w={w:?} bias={b} loss={}", loss(&net, &oracle));
    assert_eq!(loss(&net, &oracle), 0, "训练后应零失配");

    // 2. 制造错分：把 0 号权重翻成 Neg
    let mut broken = net.clone();
    Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 0,
        to: Trit::Neg,
    }])
    .apply(&mut broken)
    .expect("break");
    println!("step2 制造错分: loss={}", loss(&broken, &oracle));
    assert!(loss(&broken, &oracle) > 0, "破坏后应有失配");

    // 3/4. repair：无梯度、最小编辑
    let opts = RepairOptions {
        max_edits: 2,
        ..Default::default()
    };
    let r = repair(&broken, &oracle, &opts)
        .expect("repair")
        .expect("应能找到补丁");
    println!(
        "step4 修复: edits={} before={} after={} evaluated={}",
        r.patch.edits().len(),
        r.before_loss,
        r.after_loss,
        r.evaluated
    );

    // 5. 应用 → 验证 → 回滚
    let mut fixed = broken.clone();
    let journal = r.patch.apply(&mut fixed).expect("apply");
    let loss_fixed = loss(&fixed, &oracle);
    journal.undo(&mut fixed);
    let h_broken = codec::checksum(&broken);
    let h_rolled = codec::checksum(&fixed);
    println!(
        "step5 验证: loss={loss_fixed} 回滚后哈希不变={}",
        h_broken == h_rolled
    );
    assert_eq!(loss_fixed, 0, "修复后应零失配");
    assert_eq!(h_broken, h_rolled, "回滚后应与坏网络逐位相同");
}
