//! 自举（多输出）：训练 2 类 × 2 维 one-hot 分类器 → 破坏 → repair → 验证 → 回滚。
//!
//! 与单输出 `self_repair` 的区别：输出层是两个神经元（one-hot），
//! 验证 `repair` 在多输出网络上的行为。

use trit_wspace::codec;
use trit_wspace::edit::{Edit, Patch};
use trit_wspace::net::{Layer, Net};
use trit_wspace::oracle::Oracle;
use trit_wspace::repair::{RepairOptions, repair};
use trit_wspace::trit::Trit;

fn main() {
    let n = 2;
    let classes = 2;
    // 类 0：x0 = +1；类 1：x0 = -1（x1 任意）
    let raw: [(i8, i8, usize); 4] = [(1, 1, 0), (1, -1, 0), (-1, 1, 1), (-1, -1, 1)];
    let inputs: Vec<Vec<Trit>> = raw
        .iter()
        .map(|&(a, b, _)| {
            vec![
                if a > 0 { Trit::Pos } else { Trit::Neg },
                if b > 0 { Trit::Pos } else { Trit::Neg },
            ]
        })
        .collect();
    let labels: Vec<usize> = raw.iter().map(|&(_, _, y)| y).collect();

    // 三值感知机：每类一个输出神经元
    let mut w = vec![0i8; classes * n];
    let mut b = vec![0i8; classes];
    for _ in 0..30 {
        for (x, &y) in inputs.iter().zip(&labels) {
            let xi: Vec<i8> = x.iter().map(|&t| i8::from(t)).collect();
            for (c, bc) in b.iter_mut().enumerate() {
                let base = c * n;
                let s: i32 = (0..n)
                    .map(|i| i32::from(w[base + i]) * i32::from(xi[i]))
                    .sum::<i32>()
                    + i32::from(*bc);
                let want: i8 = if c == y { 1 } else { -1 };
                let pred: i8 = if s >= 0 { 1 } else { -1 };
                if pred != want {
                    for i in 0..n {
                        w[base + i] = (w[base + i] + want * xi[i]).clamp(-1, 1);
                    }
                    *bc = (*bc + want).clamp(-1, 1);
                }
            }
        }
    }

    let layer = Layer::new(classes, n, &w, &b).expect("layer");
    let net = Net::new(vec![layer]).expect("net");
    let outputs: Vec<Vec<Trit>> = labels
        .iter()
        .map(|&y| {
            (0..classes)
                .map(|c| if c == y { Trit::Pos } else { Trit::Neg })
                .collect()
        })
        .collect();
    let oracle = Oracle::new(inputs, outputs).expect("oracle");

    let loss = |net: &Net| {
        let got = oracle.outputs_of(net).expect("fwd");
        got.iter()
            .zip(oracle.outputs())
            .filter(|(a, b)| a != b)
            .count()
    };
    println!(
        "step1 训练（2 类 × 2 维 one-hot）: w={w:?} b={b:?} loss={}",
        loss(&net)
    );
    assert_eq!(loss(&net), 0, "训练后应零失配");

    let mut broken = net.clone();
    Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 0,
        to: Trit::Neg,
    }])
    .apply(&mut broken)
    .expect("break");
    println!("step2 制造错分: loss={}", loss(&broken));
    assert!(loss(&broken) > 0);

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

    let mut fixed = broken.clone();
    let journal = r.patch.apply(&mut fixed).expect("apply");
    let loss_fixed = loss(&fixed);
    journal.undo(&mut fixed);
    let h0 = codec::checksum(&broken);
    let h1 = codec::checksum(&fixed);
    println!("step5 验证: loss={loss_fixed} 回滚后哈希不变={}", h0 == h1);
    assert_eq!(loss_fixed, 0, "修复后应零失配");
    assert_eq!(h0, h1, "回滚后应与坏网络逐位相同");
}
