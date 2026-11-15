//! 2.1 实测：外部提议的接受率与一致率。
//!
//! 模拟「外部 LLM 给出提议」：1 条正确（= repair 最优补丁）+ 3 条错误（随机单点编辑），
//! 统计 `wsp_propose_score` 那三个量：accepted / rejected / agreed_with_repair。

use trit_wspace::edit::{Edit, Patch};
use trit_wspace::net::{Layer, Net};
use trit_wspace::oracle::Oracle;
use trit_wspace::repair::{RepairOptions, repair};
use trit_wspace::trit::Trit;

fn main() {
    let n = 2;
    let q = vec![1i8, 1];
    let layer = Layer::new(1, n, &q, &[-1]).expect("layer");
    let net = Net::new(vec![layer]).expect("net");
    let oracle = Oracle::boolean_trit(n, |x| {
        if x.iter().all(|&v| v == Trit::Pos) {
            Trit::Pos
        } else {
            Trit::Neg
        }
    })
    .expect("oracle");

    // 制造错分
    let mut broken = net.clone();
    Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 0,
        to: Trit::Neg,
    }])
    .apply(&mut broken)
    .expect("break");
    let loss_before = oracle.loss(&broken).expect("loss");
    println!("坏网络 loss = {loss_before}");

    // 穷举 repair 的最优补丁
    let opts = RepairOptions {
        max_edits: 2,
        ..Default::default()
    };
    let best = repair(&broken, &oracle, &opts)
        .expect("repair")
        .expect("found");
    println!(
        "repair 最优: edits={} before={} after={}",
        best.patch.edits().len(),
        best.before_loss,
        best.after_loss
    );

    // 外部提议集：1 条正确 + 3 条错误
    let mut proposals: Vec<Patch> = vec![best.patch.clone()];
    for (row, col, to) in [
        (0usize, 0usize, Trit::Pos),
        (0, 1, Trit::Zero),
        (0, 1, Trit::Pos),
    ] {
        proposals.push(Patch::new(vec![Edit::SetTrit {
            layer: 0,
            row,
            col,
            to,
        }]));
    }

    let mut accepted = 0usize;
    let mut agreed = 0usize;
    for (i, p) in proposals.iter().enumerate() {
        let mut work = broken.clone();
        let _journal = p.apply(&mut work).expect("apply");
        let loss = oracle.loss(&work).expect("loss");
        let ok = loss == 0;
        let agree = p.edits() == best.patch.edits();
        if ok {
            accepted += 1;
        }
        if agree {
            agreed += 1;
        }
        println!(
            "  提议 {i}: edits={} loss={loss} accepted={ok} agreed={agree}",
            p.edits().len()
        );
    }
    println!(
        "\n接受率 {accepted}/{}，与 repair 一致 {agreed}/{}",
        proposals.len(),
        proposals.len()
    );
}
