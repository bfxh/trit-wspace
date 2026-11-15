//! 权重空间编程的不变量（性质测试）。
//!
//! 覆盖：编码往返、正 scale 不改行为、Patch+Journal 逐位回滚、repair 零失配、
//! 领域窗口公式、SNN 轨迹确定性、序列级 `max_run`。

use trit_wspace::agree;
use trit_wspace::audit::AuditLog;
use trit_wspace::codec::{checksum, from_wsp, to_wsp};
use trit_wspace::cost;
use trit_wspace::domain;
use trit_wspace::edit::{Edit, Patch};
use trit_wspace::fingerprint;
use trit_wspace::from_wsp2;
use trit_wspace::from_wsp3;
use trit_wspace::from_wsp4;
use trit_wspace::inventory;
use trit_wspace::merge;
use trit_wspace::net::{Layer, Net};
use trit_wspace::oracle::{Behavior, Oracle};
use trit_wspace::program::{Program, Script, ScriptReport};
use trit_wspace::repair::{RepairOptions, repair};
use trit_wspace::shard::ShardedLog;
use trit_wspace::snn::{Lif, enumerate_dedup, prune_rows, prune_trits};
use trit_wspace::to_wsp2;
use trit_wspace::to_wsp3;
use trit_wspace::to_wsp4;
use trit_wspace::trit::Trit;
use trit_wspace::wsp4;

fn and_oracle(n: usize) -> Oracle {
    Oracle::boolean_trit(n, |x| {
        if x.iter().all(|&v| v == Trit::Pos) {
            Trit::Pos
        } else {
            Trit::Neg
        }
    })
    .expect("oracle")
}

fn and_net(n: usize) -> Net {
    let w = vec![1i8; n];
    let b = vec![-1i8];
    Net::new(vec![Layer::new(1, n, &w, &b).expect("layer")]).expect("net")
}

/// 1. WSP1 往返：行为对象与校验和都必须一致。
#[test]
fn wsp_roundtrip_preserves_trits() {
    let net = and_net(3);
    let text = to_wsp(&net);
    let back = from_wsp(&text).expect("from_wsp");
    assert_eq!(back, net);
    assert_eq!(checksum(&back), checksum(&net));
}

/// 2. 正 scale 不改行为（只改 f32 读数）。
#[test]
fn positive_scale_does_not_change_behavior() {
    let net = and_net(3);
    let oracle = and_oracle(3);
    let b0 = Behavior::of(&net, &oracle).expect("behavior");
    let layer = Layer::with_scales(1, 3, &[1, 1, 1], &[-1], vec![2.5]).expect("layer");
    let scaled = Net::new(vec![layer]).expect("net");
    let b1 = Behavior::of(&scaled, &oracle).expect("behavior");
    assert_eq!(b0, b1, "正 scale 不应改变行为");
}

/// 3. Patch 应用后 Journal 能逐位回滚（校验和不变）。
#[test]
fn patch_journal_rolls_back_bit_exact() {
    let net = and_net(3);
    let before = checksum(&net);
    let mut work = net.clone();
    let journal = Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 0,
        to: Trit::Neg,
    }])
    .apply(&mut work)
    .expect("apply");
    assert_ne!(checksum(&work), before, "补丁应改变工件");
    journal.undo(&mut work);
    assert_eq!(checksum(&work), before, "回滚应逐位还原");
}

/// 4. repair 找到的补丁必须让失配归零。
#[test]
fn repair_reaches_zero_loss() {
    let oracle = and_oracle(2);
    let mut broken = and_net(2);
    Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 0,
        to: Trit::Neg,
    }])
    .apply(&mut broken)
    .expect("break");
    assert!(oracle.loss(&broken).expect("loss") > 0, "应先有失配");
    let opts = RepairOptions {
        max_edits: 2,
        ..Default::default()
    };
    let found = repair(&broken, &oracle, &opts)
        .expect("repair")
        .expect("应找到补丁");
    assert_eq!(found.after_loss, 0, "修复后应零失配");
    let mut fixed = broken.clone();
    found.patch.apply(&mut fixed).expect("apply");
    assert_eq!(oracle.loss(&fixed).expect("loss"), 0);
}

/// 5. 领域窗口数 = floor((len - win) / hop) + 1。
#[test]
fn domain_window_count_matches_formula() {
    let xs: Vec<f32> = (0..20).map(|i| (i as f32).sin()).collect();
    let (win, hop) = (4usize, 3usize);
    let oracle = domain::windows(&xs, win, hop, 0.2, |_| vec![Trit::Pos]).expect("oracle");
    let want = (xs.len() - win) / hop + 1;
    assert_eq!(oracle.inputs().len(), want);
}

/// 6. 领域死区：`|x| < dead_zone` 判 0。
#[test]
fn domain_dead_zone_is_strict() {
    assert_eq!(domain::tritize(0.09, 0.1), Trit::Zero);
    assert_eq!(domain::tritize(0.11, 0.1), Trit::Pos);
    assert_eq!(domain::tritize(-0.11, 0.1), Trit::Neg);
}

/// 7. SNN 轨迹确定性：同输入跑两次逐字段相同。
#[test]
fn snn_trace_is_deterministic() {
    let n = 4;
    let mut w = vec![0i8; n * n];
    for i in 0..n {
        w[i * n + (i + 1) % n] = 1;
    }
    let lif = Lif::new(w, 1).expect("lif");
    assert_eq!(lif.run(&[2, 0, 0, 0], 20), lif.run(&[2, 0, 0, 0], 20));
}

/// 8. SNN 输入空间枚举：去重后数量不超过 k^n。
#[test]
fn snn_enumerate_dedup_bounded() {
    let n = 3;
    let mut w = vec![0i8; n * n];
    for i in 0..n {
        w[i * n + (i + 1) % n] = 1;
    }
    let lif = Lif::new(w, 1).expect("lif");
    let out = enumerate_dedup(&lif, &[-1, 0, 1], 5);
    assert!(out.len() <= 27, "去重后不应超过 3^3: {}", out.len());
    for i in 0..out.len() {
        for j in i + 1..out.len() {
            assert_ne!(out[i].1, out[j].1, "轨迹应已去重");
        }
    }
}

/// 9. 序列级 `max_run`：循环序列的最大连续重复。
#[test]
fn behavior_max_run_detects_loop() {
    let row = |v: i8| {
        vec![match v {
            1 => Trit::Pos,
            -1 => Trit::Neg,
            _ => Trit::Zero,
        }]
    };
    let looped = Behavior::from_outputs(vec![row(1), row(1), row(1), row(-1)]);
    assert_eq!(looped.max_run(), 3, "应检出长度 3 的循环");
    let normal = Behavior::from_outputs(vec![row(1), row(-1), row(1)]);
    assert_eq!(normal.max_run(), 1);
}

// ===== 第二批：Edit 六种原语 =====

/// 2×2 小网络：trits `[1,0,0,1]`、bias `[-1,1]`、scale 全 1。
fn two_by_two() -> Net {
    Net::new(vec![
        Layer::new(2, 2, &[1, 0, 0, 1], &[-1, 1]).expect("layer"),
    ])
    .expect("net")
}

/// 隐藏层 2×2 + 输出层 1×2（行置换与行为保持用）。
fn two_layer() -> Net {
    let hidden = Layer::new(2, 2, &[1, 0, 1, 1], &[0, 1]).expect("hidden");
    let out = Layer::new(1, 2, &[1, -1], &[0]).expect("out");
    Net::new(vec![hidden, out]).expect("net")
}

/// 10. `SetBias` 只改偏置，且可逐位回滚。
#[test]
fn edit_set_bias_changes_bias_and_rolls_back() {
    let net = two_by_two();
    let before = checksum(&net);
    let mut work = net.clone();
    let journal = Patch::new(vec![Edit::SetBias {
        layer: 0,
        row: 1,
        to: Trit::Pos,
    }])
    .apply(&mut work)
    .expect("apply");
    let layer = work.layer(0).expect("layer");
    assert_eq!(layer.bias_trit(1), Some(Trit::Pos));
    assert_eq!(layer.trit(1, 0), Some(Trit::Zero), "偏置编辑不该动权重");
    journal.undo(&mut work);
    assert_eq!(checksum(&work), before, "回滚应逐位还原");
}

/// 11. `SetScale` 改读数不改行为（scale 是「行为不变」自由度）。
#[test]
fn edit_set_scale_changes_readout_only() {
    let net = and_net(2);
    let oracle = and_oracle(2);
    let before = Behavior::of(&net, &oracle).expect("behavior");
    let mut work = net.clone();
    let journal = Patch::new(vec![Edit::SetScale {
        layer: 0,
        row: 0,
        to: 3.0,
    }])
    .apply(&mut work)
    .expect("apply");
    assert_eq!(work.layer(0).expect("layer").scale(0), Some(3.0));
    let after = Behavior::of(&work, &oracle).expect("behavior");
    assert_eq!(before, after, "scale 不该改变行为");
    journal.undo(&mut work);
    assert_eq!(work.layer(0).expect("layer").scale(0), Some(1.0));
}

/// 12. `SwapRows` / `NegateRow` 都**不幂等**，Journal 必须逆序才能还原。
#[test]
fn journal_undoes_non_idempotent_edits_in_reverse() {
    let net = two_by_two();
    let before = checksum(&net);
    let mut work = net.clone();
    let journal = Patch::new(vec![
        Edit::SwapRows {
            layer: 0,
            a: 0,
            b: 1,
        },
        Edit::NegateRow { layer: 0, row: 0 },
    ])
    .apply(&mut work)
    .expect("apply");
    assert_eq!(
        work.layer(0).expect("layer").trits(),
        &[Trit::Zero, Trit::Neg, Trit::Pos, Trit::Zero],
        "先换行再取反的净效果"
    );
    journal.undo(&mut work);
    assert_eq!(checksum(&work), before, "Journal 必须逆序撤销");
}

/// 13. `SetTile` 写入矩形块并可回滚；块外保持不动。
#[test]
fn edit_set_tile_writes_rect_and_rolls_back() {
    let net = two_by_two();
    let before = checksum(&net);
    let mut work = net.clone();
    let journal = Patch::new(vec![Edit::SetTile {
        layer: 0,
        row_start: 0,
        rows: 1,
        col_start: 0,
        cols: 2,
        values: vec![Trit::Neg, Trit::Neg],
    }])
    .apply(&mut work)
    .expect("apply");
    let layer = work.layer(0).expect("layer");
    assert_eq!(layer.trit(0, 0), Some(Trit::Neg));
    assert_eq!(layer.trit(0, 1), Some(Trit::Neg));
    assert_eq!(layer.trit(1, 0), Some(Trit::Zero), "块外不该被碰");
    assert_eq!(layer.trit(1, 1), Some(Trit::Pos), "块外不该被碰");
    journal.undo(&mut work);
    assert_eq!(checksum(&work), before);
}

/// 14. `FillTile` 用同一 trit 填满块并可回滚。
#[test]
fn edit_fill_tile_rolls_back() {
    let net = two_by_two();
    let before = checksum(&net);
    let mut work = net.clone();
    let journal = Patch::new(vec![Edit::FillTile {
        layer: 0,
        row_start: 0,
        rows: 2,
        col_start: 0,
        cols: 1,
        to: Trit::Zero,
    }])
    .apply(&mut work)
    .expect("apply");
    assert_eq!(
        work.layer(0).expect("layer").trits(),
        &[Trit::Zero, Trit::Zero, Trit::Zero, Trit::Pos]
    );
    journal.undo(&mut work);
    assert_eq!(checksum(&work), before);
}

/// 15. 逐点与行级编辑交替出现时，逆序撤销仍然精确。
#[test]
fn journal_mixed_edits_roll_back_exactly() {
    let net = two_by_two();
    let before = checksum(&net);
    let mut work = net.clone();
    let journal = Patch::new(vec![
        Edit::SetTrit {
            layer: 0,
            row: 1,
            col: 1,
            to: Trit::Pos,
        },
        Edit::NegateRow { layer: 0, row: 1 },
        Edit::SetBias {
            layer: 0,
            row: 0,
            to: Trit::Zero,
        },
        Edit::SwapRows {
            layer: 0,
            a: 0,
            b: 1,
        },
    ])
    .apply(&mut work)
    .expect("apply");
    assert_ne!(checksum(&work), before);
    journal.undo(&mut work);
    assert_eq!(checksum(&work), before, "混合编辑也必须逐位还原");
}

/// 16. `apply` 是事务：任何一条非法，整批都不生效。
#[test]
fn patch_apply_is_transactional() {
    let net = two_by_two();
    let before = checksum(&net);
    let mut work = net.clone();
    let patch = Patch::new(vec![
        Edit::SetTrit {
            layer: 0,
            row: 0,
            col: 0,
            to: Trit::Neg,
        },
        Edit::SetTrit {
            layer: 9,
            row: 0,
            col: 0,
            to: Trit::Pos,
        },
    ]);
    assert!(patch.validate(&work).is_err());
    assert!(patch.apply(&mut work).is_err());
    assert_eq!(checksum(&work), before, "校验失败不得留下部分修改");
}

/// 17. `cost` 按原语分类计数，`touched` 按形状折算。
#[test]
fn patch_cost_classifies_each_primitive() {
    let net = two_by_two();
    let patch = Patch::new(vec![
        Edit::SetTrit {
            layer: 0,
            row: 0,
            col: 0,
            to: Trit::Zero,
        },
        Edit::SetBias {
            layer: 0,
            row: 0,
            to: Trit::Zero,
        },
        Edit::SetScale {
            layer: 0,
            row: 0,
            to: 2.0,
        },
        Edit::SwapRows {
            layer: 0,
            a: 0,
            b: 1,
        },
        Edit::NegateRow { layer: 0, row: 0 },
        Edit::FillTile {
            layer: 0,
            row_start: 0,
            rows: 1,
            col_start: 0,
            cols: 2,
            to: Trit::Zero,
        },
    ]);
    let cost = patch.cost(&net);
    assert_eq!(cost.edits, 6);
    assert_eq!(cost.trits, 1);
    assert_eq!(cost.biases, 1);
    assert_eq!(cost.scales, 1);
    assert_eq!(cost.row_ops, 2);
    assert_eq!(cost.tile_ops, 1);
    // 逐点 1+1，scale 不计，SwapRows 2*cols+2=6，NegateRow cols+1=3，1×2 tile=2
    assert_eq!(cost.touched, 1 + 1 + 6 + 3 + 2);
}

/// 18. `Patch::diff` 覆盖 trit/bias/scale 三类差异，且应用后等于目标。
#[test]
fn patch_diff_reconstructs_target() {
    let from = two_by_two();
    let mut target = from.clone();
    Patch::new(vec![
        Edit::SetTrit {
            layer: 0,
            row: 0,
            col: 1,
            to: Trit::Pos,
        },
        Edit::SetBias {
            layer: 0,
            row: 1,
            to: Trit::Neg,
        },
        Edit::SetScale {
            layer: 0,
            row: 0,
            to: 0.5,
        },
    ])
    .apply(&mut target)
    .expect("apply");
    let diff = Patch::diff(&from, &target).expect("diff");
    assert_eq!(diff.len(), 3, "三处差异应被完整捕获");
    let mut rebuilt = from.clone();
    diff.apply(&mut rebuilt).expect("apply diff");
    assert_eq!(rebuilt, target);
    assert_eq!(checksum(&rebuilt), checksum(&target));
}

/// 19. 空补丁是无操作，且不产生回滚项。
#[test]
fn empty_patch_is_noop() {
    let net = two_by_two();
    let before = checksum(&net);
    let mut work = net.clone();
    let journal = Patch::new(Vec::new()).apply(&mut work).expect("apply");
    assert_eq!(checksum(&work), before);
    journal.undo(&mut work);
    assert_eq!(checksum(&work), before);
}

// ===== 第三批：线格式 =====

/// 20. 三种二进制格式（wsp2/wsp3/wsp4）都必须往返成同一权重对象。
#[test]
fn all_binary_wire_formats_roundtrip() {
    let net = two_layer();
    let bytes2 = to_wsp2(&net).expect("to_wsp2");
    assert_eq!(from_wsp2(&bytes2).expect("from_wsp2"), net, "wsp2 往返");
    let bytes3 = to_wsp3(&net).expect("to_wsp3");
    assert_eq!(from_wsp3(&bytes3).expect("from_wsp3"), net, "wsp3 往返");
    let bytes4 = to_wsp4(&net).expect("to_wsp4");
    assert_eq!(from_wsp4(&bytes4).expect("from_wsp4"), net, "wsp4 往返");
}

/// 21. 校验和对单个 trit 的变化敏感（漂移检测的底座）。
#[test]
fn checksum_sensitive_to_single_trit() {
    let base = two_by_two();
    let mut drifted = base.clone();
    Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 1,
        col: 1,
        to: Trit::Zero,
    }])
    .apply(&mut drifted)
    .expect("apply");
    assert_ne!(checksum(&base), checksum(&drifted));
    assert_eq!(checksum(&base), checksum(&base.clone()));
}

// ===== 第四批：Oracle 语义 =====

/// 22. 二进制域大小 `2^n`，最后一个变量变化最快（字典序）。
#[test]
fn boolean_domain_last_variable_changes_fastest() {
    let oracle = Oracle::boolean(3, |bits| bits[2]).expect("oracle");
    assert_eq!(oracle.inputs().len(), 8);
    assert_eq!(oracle.inputs()[0], vec![Trit::Neg, Trit::Neg, Trit::Neg]);
    assert_eq!(oracle.inputs()[1], vec![Trit::Neg, Trit::Neg, Trit::Pos]);
    assert_eq!(oracle.inputs()[2], vec![Trit::Neg, Trit::Pos, Trit::Neg]);
    assert_eq!(oracle.inputs()[4], vec![Trit::Pos, Trit::Neg, Trit::Neg]);
}

/// 23. 三值域大小 `3^n`，最后一个变量变化最快。
#[test]
fn ternary_domain_size_and_order() {
    let oracle = Oracle::ternary(2, |row| row[1]).expect("oracle");
    assert_eq!(oracle.inputs().len(), 9);
    assert_eq!(oracle.inputs()[0], vec![Trit::Neg, Trit::Neg]);
    assert_eq!(oracle.inputs()[1], vec![Trit::Neg, Trit::Zero]);
    assert_eq!(oracle.inputs()[2], vec![Trit::Neg, Trit::Pos]);
    assert_eq!(oracle.inputs()[3], vec![Trit::Zero, Trit::Neg]);
}

/// 24. 空域与超限域必须报错，不静默截断。
#[test]
fn oracle_domain_limits_enforced() {
    assert!(Oracle::boolean(0, |_| true).is_err(), "0 变量应报错");
    assert!(Oracle::ternary(0, |_| Trit::Pos).is_err(), "0 变量应报错");
    assert!(Oracle::boolean(21, |_| true).is_err(), "超过 20 变量应报错");
    assert!(
        Oracle::ternary(11, |_| Trit::Pos).is_err(),
        "超过 10 变量应报错"
    );
}

/// 25. `loss` / `accuracy` / `exact` / `mismatches` 四个读数必须互相自洽。
#[test]
fn loss_accuracy_exact_agree() {
    let oracle = and_oracle(2); // 4 个样本
    let net = and_net(2);
    assert_eq!(oracle.loss(&net).expect("loss"), 0);
    assert!(oracle.exact(&net).expect("exact"));
    assert_eq!(oracle.accuracy(&net).expect("accuracy"), 1.0);
    assert!(oracle.mismatches(&net).expect("mismatches").is_empty());

    let mut broken = net.clone();
    Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 0,
        to: Trit::Neg,
    }])
    .apply(&mut broken)
    .expect("break");
    let loss = oracle.loss(&broken).expect("loss");
    assert_eq!(loss, 2, "AND(2) 改一个权重应错 2 个样本");
    assert!(!oracle.exact(&broken).expect("exact"));
    assert_eq!(oracle.mismatches(&broken).expect("mismatches").len(), 2);
    assert_eq!(oracle.accuracy(&broken).expect("accuracy"), 0.5);
}

/// 26. `sampled_behavior` 同 seed 同结果，且「期望输出 = 自身行为」。
#[test]
fn sampled_behavior_deterministic_and_self_consistent() {
    let net = and_net(3);
    let a = Oracle::sampled_behavior(&net, 3, 16, 7).expect("a");
    let b = Oracle::sampled_behavior(&net, 3, 16, 7).expect("b");
    assert_eq!(a, b, "同 seed 必须逐样本相同");
    assert_eq!(a.loss(&net).expect("loss"), 0, "期望输出就是自身行为");
    assert!(!a.is_empty());
}

/// 27. 行为指纹对任何输出变化敏感，对相同输出稳定。
#[test]
fn behavior_signature_tracks_outputs() {
    let a = Behavior::from_outputs(vec![vec![Trit::Pos], vec![Trit::Neg]]);
    let b = Behavior::from_outputs(vec![vec![Trit::Pos], vec![Trit::Pos]]);
    let same = Behavior::from_outputs(vec![vec![Trit::Pos], vec![Trit::Neg]]);
    assert_ne!(a.signature(), b.signature());
    assert_eq!(a.signature(), same.signature());
}

/// 28. `max_run` 对「长度不同的行」不算重复。
#[test]
fn max_run_ignores_different_row_lengths() {
    let b = Behavior::from_outputs(vec![
        vec![Trit::Pos],
        vec![Trit::Pos, Trit::Neg],
        vec![Trit::Pos],
    ]);
    assert_eq!(b.max_run(), 1, "行长度不同就不是同一条输出");
    let single = Behavior::from_outputs(vec![vec![Trit::Pos]]);
    assert_eq!(single.max_run(), 1);
}

// ===== 第五批：Net 的形状与对称性 =====

/// 29. 前向与读出维度必须与 `arch` 一致。
#[test]
fn forward_and_readout_dimensions_match_arch() {
    let net = two_layer();
    assert_eq!(net.input_dim(), 2);
    assert_eq!(net.output_dim(), 1);
    assert_eq!(net.depth(), 2);
    assert_eq!(net.arch(), vec![2, 2, 1], "arch = 输入维度 + 各层行数");
    let out = net.forward(&[Trit::Pos, Trit::Neg]).expect("forward");
    assert_eq!(out.len(), net.output_dim());
    let readout = net.readout(&[0.5, -0.5]).expect("readout");
    assert_eq!(readout.len(), net.output_dim());
}

/// 30. 隐藏单元重命名（行置换）不改变任何输入上的行为。
#[test]
fn permute_hidden_rows_preserves_behavior() {
    let net = two_layer();
    let permuted = net.permute_rows(0, &[1, 0]).expect("permute");
    assert_ne!(permuted, net, "置换应改变权重顺序");
    for a in Trit::ALL {
        for b in Trit::ALL {
            let input = [a, b];
            assert_eq!(
                net.forward(&input).expect("forward"),
                permuted.forward(&input).expect("forward"),
                "隐藏单元重命名不该改变行为：{input:?}"
            );
        }
    }
}

/// 31. 输出层没有重命名对称性，必须拒绝。
#[test]
fn permute_output_layer_is_rejected() {
    let net = two_layer();
    assert!(net.permute_rows(1, &[0]).is_err());
    assert!(net.permute_rows(9, &[0]).is_err(), "越界层也要拒绝");
}

/// 32. `state_hash` 稳定且对单点改动敏感（beam 搜索去重依赖它）。
#[test]
fn state_hash_stable_and_sensitive() {
    let base = two_layer();
    assert_eq!(base.state_hash(), base.clone().state_hash());
    let mut changed = base.clone();
    Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 0,
        to: Trit::Zero,
    }])
    .apply(&mut changed)
    .expect("apply");
    assert_ne!(base.state_hash(), changed.state_hash());
}

// ===== 第六批：领域适配层 =====

/// 33. `waveform` 就是逐点 `tritize`（两者不能漂移）。
#[test]
fn waveform_matches_pointwise_tritize() {
    let xs = [0.5f32, -0.05, -0.9, 0.0];
    let waveform = domain::waveform(&xs, 0.1);
    let expected: Vec<Trit> = xs.iter().map(|&x| domain::tritize(x, 0.1)).collect();
    assert_eq!(waveform, expected);
}

/// 34. `hop == win` 时帧不重叠，数量 = `len / win`。
#[test]
fn windows_hop_equal_win_is_disjoint() {
    let xs: Vec<f32> = (0..9).map(|i| i as f32 * 0.1).collect();
    let oracle = domain::windows(&xs, 3, 3, 0.05, |_| vec![Trit::Pos]).expect("oracle");
    assert_eq!(oracle.inputs().len(), 3);
    assert_eq!(
        oracle.inputs()[0],
        vec![Trit::Zero, Trit::Pos, Trit::Pos],
        "首帧是三值化后的 xs[0..3]"
    );
}

/// 35. 窗口比输入还长 → 空 oracle，必须报错而不是静默返回空。
#[test]
fn windows_too_short_input_is_rejected() {
    let xs = [0.1f32, 0.2];
    assert!(domain::windows(&xs, 4, 1, 0.05, |_| vec![Trit::Pos]).is_err());
}

// ===== 第七批：SNN =====

/// 36. 去重表里的每条轨迹必须等于直接跑出来的轨迹。
#[test]
fn enumerate_dedup_traces_match_direct_run() {
    let n = 3;
    let mut w = vec![0i8; n * n];
    for i in 0..n {
        w[i * n + (i + 1) % n] = 1;
    }
    let lif = Lif::new(w, 1).expect("lif");
    let traces = enumerate_dedup(&lif, &[-1, 0, 1], 4);
    assert!(!traces.is_empty());
    for (input, trace) in &traces {
        assert_eq!(*trace, lif.run(input, 4), "去重表轨迹必须可复现");
    }
}

/// 37. 每神经元只有一种输入时，去重后只剩一条轨迹。
#[test]
fn enumerate_dedup_single_input_per_neuron() {
    let lif = Lif::new(vec![1i8, 0, 0, 1], 1).expect("lif");
    let traces = enumerate_dedup(&lif, &[1], 3);
    assert_eq!(traces.len(), 1, "k=1 时只有一种输入组合");
    assert_eq!(traces[0].0, vec![1, 1]);
}

// ===== 第八批：repair 的边界 =====

/// 38. 已正确的网络 → 返回空补丁，且 `before_loss == 0`。
#[test]
fn repair_already_correct_returns_empty_patch() {
    let net = and_net(2);
    let oracle = and_oracle(2);
    let found = repair(&net, &oracle, &RepairOptions::default())
        .expect("repair")
        .expect("应返回空补丁而非 None");
    assert!(found.patch.is_empty());
    assert_eq!(found.before_loss, 0);
    assert_eq!(found.after_loss, 0);
    assert_eq!(found.evaluated, 0);
}

/// 39. 预算为 0 且确有失配 → 必须返回 `None`，不得假装成功。
#[test]
fn repair_zero_budget_on_broken_net_returns_none() {
    let mut broken = and_net(2);
    Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 0,
        to: Trit::Neg,
    }])
    .apply(&mut broken)
    .expect("break");
    let oracle = and_oracle(2);
    let options = RepairOptions {
        max_edits: 0,
        ..Default::default()
    };
    assert!(
        repair(&broken, &oracle, &options)
            .expect("repair")
            .is_none()
    );
}

/// 40. 结果补丁不得超过 `max_edits`，且修复后失配必须归零。
#[test]
fn repair_respects_max_edits_and_verifies() {
    let mut broken = and_net(2);
    Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 0,
        to: Trit::Neg,
    }])
    .apply(&mut broken)
    .expect("break");
    let oracle = and_oracle(2);
    let options = RepairOptions {
        max_edits: 1,
        ..Default::default()
    };
    let found = repair(&broken, &oracle, &options)
        .expect("repair")
        .expect("半径 1 应能修好");
    assert!(found.patch.len() <= options.max_edits);
    assert_eq!(found.after_loss, 0);
    let mut fixed = broken.clone();
    found.patch.apply(&mut fixed).expect("apply");
    assert!(oracle.exact(&fixed).expect("exact"));
}

// ===== 第九批：program / script 的后置条件与回滚 =====

/// 41. 前置不成立：补丁不应用，工件不动。
#[test]
fn program_skips_when_before_not_met() {
    let net = and_net(2);
    let oracle = and_oracle(2);
    let impossible = Behavior::from_outputs(vec![vec![Trit::Zero]; oracle.len()]);
    let patch = Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 0,
        to: Trit::Neg,
    }]);
    let mut work = net.clone();
    let report = Program::new("noop", patch)
        .require_before(impossible)
        .run(&mut work, &oracle)
        .expect("run");
    assert!(!report.applied, "前置不成立不得应用");
    assert!(!report.before_ok);
    assert_eq!(report.final_signature, report.before_signature);
    assert_eq!(checksum(&work), checksum(&net), "前置不成立不得改工件");
}

/// 42. 后置不成立：先应用，再整批回滚，最终逐位回到起点。
#[test]
fn program_rolls_back_when_after_fails() {
    let net = and_net(2);
    let oracle = and_oracle(2);
    let before = Behavior::of(&net, &oracle).expect("behavior");
    let patch = Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 0,
        to: Trit::Neg,
    }]);
    let mut work = net.clone();
    let report = Program::new("bad", patch)
        .require_before(before.clone())
        .require_after(before)
        .run(&mut work, &oracle)
        .expect("run");
    assert!(report.applied);
    assert!(report.rolled_back, "后置不成立应回滚");
    assert!(!report.after_ok);
    assert_eq!(report.final_signature, report.before_signature);
    assert_ne!(
        report.changed_signature, report.before_signature,
        "中间态确实变过"
    );
    assert_eq!(checksum(&work), checksum(&net), "回滚必须逐位还原");
}

/// 43. 后置成立：补丁留下，最终指纹 = 应用后指纹。
#[test]
fn program_applies_when_postcondition_holds() {
    let oracle = and_oracle(2);
    let good = and_net(2);
    let want = Behavior::of(&good, &oracle).expect("behavior");
    let mut broken = good.clone();
    Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 0,
        to: Trit::Neg,
    }])
    .apply(&mut broken)
    .expect("break");
    let fix = Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 0,
        to: Trit::Pos,
    }]);
    let report = Program::new("fix", fix)
        .require_after(want)
        .run(&mut broken, &oracle)
        .expect("run");
    assert!(report.applied && !report.rolled_back && report.after_ok);
    assert_eq!(report.final_signature, report.changed_signature);
    assert!(oracle.exact(&broken).expect("exact"), "修好后应零失配");
}

/// 44. 原子序列：后半段失败 → 整段恢复原样（前半段的改动也要撤）。
#[test]
fn script_atomic_sequence_rolls_back_on_failure() {
    let net = and_net(2);
    let oracle = and_oracle(2);
    let current = Behavior::of(&net, &oracle).expect("behavior");
    let mut work = net.clone();
    let scale = Script::step(Program::new(
        "scale",
        Patch::new(vec![Edit::SetScale {
            layer: 0,
            row: 0,
            to: 2.0,
        }]),
    ));
    let bad = Script::step(
        Program::new(
            "bad",
            Patch::new(vec![Edit::SetTrit {
                layer: 0,
                row: 0,
                col: 0,
                to: Trit::Neg,
            }]),
        )
        .require_after(current),
    );
    let report = Script::sequence("atomic", vec![scale, bad])
        .run(&mut work, &oracle)
        .expect("run");
    assert!(report.failed(), "后置不满足的步骤应让序列失败");
    assert_eq!(
        work.layer(0).expect("layer").scale(0),
        Some(1.0),
        "首步也要撤"
    );
    assert_eq!(checksum(&work), checksum(&net), "原子序列失败应整体恢复");
}

/// 45. `when` 按当前行为选分支：行为相等走 `then`。
#[test]
fn script_when_selects_matching_branch() {
    let net = and_net(2);
    let oracle = and_oracle(2);
    let current = Behavior::of(&net, &oracle).expect("behavior");
    let then_step = Script::step(Program::new(
        "then",
        Patch::new(vec![Edit::SetScale {
            layer: 0,
            row: 0,
            to: 2.0,
        }]),
    ));
    let else_step = Script::step(Program::new(
        "else",
        Patch::new(vec![Edit::SetScale {
            layer: 0,
            row: 0,
            to: 4.0,
        }]),
    ));
    let script = Script::when("branch", current, then_step, Some(else_step));
    let mut work = net.clone();
    let report = script.run(&mut work, &oracle).expect("run");
    match &report {
        ScriptReport::When {
            matched, chosen, ..
        } => {
            assert!(*matched, "行为相等应走 then");
            assert!(chosen.is_some());
        }
        other => panic!("应是 When 报告：{other:?}"),
    }
    assert!(!report.failed());
    assert_eq!(
        work.layer(0).expect("layer").scale(0),
        Some(2.0),
        "应执行 then 分支"
    );
}

// ===== 第十批：指纹 / 成本 / 清单 / 体积 =====

/// 46. 指纹：干净工件全匹配；改动后摘要与失配样本都变。
#[test]
fn fingerprint_detects_drift() {
    let net = and_net(3);
    let oracle = and_oracle(3);
    let fp = fingerprint::emit(&net, &oracle).expect("emit");
    let clean = fingerprint::check(&net, &oracle, &fp, 8).expect("check");
    assert_eq!(clean.samples, fp.samples);
    assert_eq!(clean.matched, fp.samples);
    assert!(clean.mismatched.is_empty());
    assert!(clean.digest_match);

    let mut drifted = net.clone();
    Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 0,
        to: Trit::Neg,
    }])
    .apply(&mut drifted)
    .expect("drift");
    let dirty = fingerprint::check(&drifted, &oracle, &fp, 8).expect("check");
    assert!(!dirty.digest_match, "摘要必须变");
    assert!(!dirty.mismatched.is_empty(), "必须列出失配样本");
    assert!(dirty.matched < fp.samples);
}

/// 47. 成本报告自洽：样本数、total/max/mean 的关系、top 截断。
#[test]
fn cost_report_is_self_consistent() {
    let net = and_net(3);
    let oracle = and_oracle(3); // 8 个样本
    let report = cost::cost(&net, &oracle, 3).expect("cost");
    assert_eq!(report.samples, 8);
    assert!(report.total > 0);
    assert!(report.max <= report.total);
    assert!(report.top.len() <= 3);
    let mean = report.total as f64 / report.samples as f64;
    assert!(
        (report.mean - mean).abs() < 1e-9,
        "mean 应等于 total/samples"
    );
}

/// 48. 组件清单与手工计数一致（含死行统计）。
#[test]
fn inventory_counts_structure() {
    let net = two_layer(); // arch [2, 2, 1]
    let inv = inventory::inventory(&net);
    assert_eq!(inv.arch, vec![2, 2, 1]);
    assert_eq!(inv.layers.len(), 2);
    assert_eq!(inv.neurons, 3, "2 + 1 个神经元");
    assert_eq!(inv.trits, 4 + 2, "隐藏层 4 + 输出层 2");
    assert_eq!(inv.bias, 2 + 1);
    assert_eq!(inv.zero_rows, 0, "two_layer 没有死行");
}

/// 49. 体积测量与两个编码器的实际输出一致。
#[test]
fn agree_measure_matches_codec_sizes() {
    let net = two_layer();
    let size = agree::measure(&net).expect("measure");
    assert_eq!(size.trits, 6 + 3, "权重 6 + bias 3");
    assert_eq!(size.wsp1, to_wsp(&net).len());
    assert_eq!(size.wsp2, to_wsp2(&net).expect("wsp2").len());
}

// ===== 第十一批：审计日志与分片 =====

/// 两条记录的审计日志（第一条逐点改，第二条改偏置）。
fn audit_two_entries() -> AuditLog {
    let net = and_net(2);
    let mut log = AuditLog::new();
    let mut first = net.clone();
    let p1 = Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 0,
        to: Trit::Neg,
    }]);
    p1.apply(&mut first).expect("apply");
    log.record("step-one", &net, &first, p1, true, false)
        .expect("record");
    let mut second = first.clone();
    let p2 = Patch::new(vec![Edit::SetBias {
        layer: 0,
        row: 0,
        to: Trit::Zero,
    }]);
    p2.apply(&mut second).expect("apply");
    log.record("step-two", &first, &second, p2, true, false)
        .expect("record");
    log
}

/// 50. 审计重放必须逐条复现，最终工件与记录时的 after 一致。
#[test]
fn audit_replay_reproduces_final_artifact() {
    let original = and_net(2);
    let mut after = original.clone();
    let patch = Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 0,
        to: Trit::Neg,
    }]);
    patch.apply(&mut after).expect("apply");
    let mut log = AuditLog::new();
    log.record("edit", &original, &after, patch, true, false)
        .expect("record");
    log.verify_chain().expect("chain");
    let (report, replayed) = log.replay_net(&original).expect("replay");
    assert_eq!(report.entries, 1);
    assert_eq!(report.applied, 1);
    assert_eq!(checksum(&replayed), checksum(&after), "重放应复现最终工件");
}

/// 51. JSONL 往返：条数、链头、哈希链都要保住。
#[test]
fn audit_jsonl_roundtrip_preserves_chain() {
    let log = audit_two_entries();
    log.verify_chain().expect("chain");
    let text = log.to_jsonl();
    let back = AuditLog::from_jsonl(&text).expect("from_jsonl");
    assert_eq!(back.len(), log.len());
    assert_eq!(back.head(), log.head());
    back.verify_chain().expect("链头一致后仍须可验");
}

/// 52. 篡改任一字段 → 哈希链必须断开（这是审计的整个价值）。
#[test]
fn audit_tampered_jsonl_breaks_chain() {
    let log = audit_two_entries();
    let text = log.to_jsonl();
    let tampered = text.replacen("step-one", "step-evil", 1);
    assert_ne!(tampered, text);
    let back = AuditLog::from_jsonl(&tampered).expect("parse");
    assert!(back.verify_chain().is_err(), "篡改内容必须让哈希链断开");
}

/// 53. 分片往返：片数、链与重放结果都不变。
#[test]
fn shard_roundtrip_preserves_replay() {
    let original = and_net(2);
    let log = audit_two_entries();
    let (_, expected) = log.replay_net(&original).expect("replay");
    let sharded = log.clone().into_shards(1).expect("into_shards");
    assert_eq!(sharded.shard_count(), 2, "2 条记录按每片 1 条应成 2 片");
    let texts = sharded.to_texts();
    let back = ShardedLog::from_texts(&texts).expect("from_texts");
    assert_eq!(back.shard_count(), sharded.shard_count());
    back.verify_chain().expect("chain");
    let (_, replayed) = back.replay_net(&original).expect("replay");
    assert_eq!(checksum(&replayed), checksum(&expected), "分片重放等价");
}

// ===== 第十二批：合并对称性与 WSP4 码流 =====

/// 54. 对齐消掉隐藏单元置换；先对齐再投票应还原原模型。
#[test]
fn merge_align_restores_permuted_model() {
    let reference = two_layer();
    let permuted = reference.permute_rows(0, &[1, 0]).expect("permute");
    let aligned = merge::align(&reference, &permuted).expect("align");
    assert_eq!(aligned, reference, "对齐应消掉隐藏单元置换");
    let merged = merge::merge_aligned(&reference, &permuted).expect("merge");
    assert_eq!(merged, reference, "先对齐再投票应还原原模型");
}

/// 55. huffman 编解码往返，含空输入。
#[test]
fn wsp4_huffman_roundtrip() {
    let data: Vec<u8> = (0..128u32).map(|i| ((i * 7) % 11) as u8).collect();
    let encoded = wsp4::huffman_encode(&data).expect("encode");
    let decoded = wsp4::huffman_decode(&encoded, data.len()).expect("decode");
    assert_eq!(decoded, data);

    let empty = wsp4::huffman_encode(&[]).expect("empty");
    let decoded_empty = wsp4::huffman_decode(&empty, 0).expect("decode empty");
    assert!(decoded_empty.is_empty());
}

/// 56. `decode_auto` 按 magic 认出三种格式。
#[test]
fn wsp4_auto_decode_recognizes_each_format() {
    let net = two_layer();
    for format in ["wsp2", "wsp3", "wsp4"] {
        let bytes = wsp4::encode(&net, format).expect("encode");
        let back = wsp4::decode_auto(&bytes).expect("decode_auto");
        assert_eq!(back, net, "format={format} 应被自动识别");
    }
}

// ===== 第十三批：scale-only 短路（行为等价快速通道）=====

/// 57. `is_behavior_neutral` 只对「全是 SetScale」或空补丁为真。
#[test]
fn behavior_neutral_patch_detection() {
    assert!(
        Patch::new(Vec::new()).is_behavior_neutral(),
        "空补丁行为中立"
    );
    assert!(
        Patch::new(vec![Edit::SetScale {
            layer: 0,
            row: 0,
            to: 2.0,
        }])
        .is_behavior_neutral(),
        "只改 scale 行为中立"
    );
    assert!(
        !Patch::new(vec![
            Edit::SetScale {
                layer: 0,
                row: 0,
                to: 2.0,
            },
            Edit::SetTrit {
                layer: 0,
                row: 0,
                col: 0,
                to: Trit::Neg,
            },
        ])
        .is_behavior_neutral(),
        "混入 trit 编辑就不再中立"
    );
    assert!(
        !Patch::new(vec![Edit::NegateRow { layer: 0, row: 0 }]).is_behavior_neutral(),
        "行取反会改行为"
    );
}

/// 58. 短路的结果必须与「真去重算」逐位一致——这是快速通道的正确性判据。
#[test]
fn program_scale_only_short_circuit_matches_direct_behavior() {
    let net = and_net(2);
    let oracle = and_oracle(2);
    let program = Program::new(
        "rescale",
        Patch::new(vec![Edit::SetScale {
            layer: 0,
            row: 0,
            to: 2.5,
        }]),
    )
    .require_before(Behavior::of(&net, &oracle).expect("behavior"));
    let mut work = net.clone();
    let report = program.run(&mut work, &oracle).expect("run");
    assert!(report.behavior_neutral, "只改 scale 应走短路");
    assert!(report.applied && !report.rolled_back && report.after_ok);
    assert_eq!(report.changed_signature, report.before_signature);
    let direct = Behavior::of(&work, &oracle).expect("behavior");
    assert_eq!(
        report.changed_signature,
        direct.signature(),
        "短路报告必须等于真实重算"
    );
    assert_eq!(report.before_signature, direct.signature(), "行为确实没变");
    assert_eq!(work.layer(0).expect("layer").scale(0), Some(2.5));
}

/// 59. scale-only + 后置不满足 → 回滚，scale 与指纹都回到起点。
#[test]
fn program_scale_only_rolls_back_when_postcondition_fails() {
    let net = and_net(2);
    let oracle = and_oracle(2);
    let different = Behavior::from_outputs(vec![vec![Trit::Zero]; oracle.len()]);
    let program = Program::new(
        "rescale",
        Patch::new(vec![Edit::SetScale {
            layer: 0,
            row: 0,
            to: 2.5,
        }]),
    )
    .require_after(different);
    let mut work = net.clone();
    let report = program.run(&mut work, &oracle).expect("run");
    assert!(report.behavior_neutral);
    assert!(report.applied && report.rolled_back && !report.after_ok);
    assert_eq!(report.final_signature, report.before_signature);
    assert_eq!(
        work.layer(0).expect("layer").scale(0),
        Some(1.0),
        "回滚应还原 scale"
    );
    assert_eq!(checksum(&work), checksum(&net), "回滚逐位还原");
}

/// 60. 对照：逐点编辑不走短路，报告里 `behavior_neutral == false`。
#[test]
fn program_reports_non_neutral_for_point_edits() {
    let net = and_net(2);
    let oracle = and_oracle(2);
    let program = Program::new(
        "edit",
        Patch::new(vec![Edit::SetTrit {
            layer: 0,
            row: 0,
            col: 0,
            to: Trit::Neg,
        }]),
    );
    let mut work = net.clone();
    let report = program.run(&mut work, &oracle).expect("run");
    assert!(!report.behavior_neutral);
    assert!(report.applied && !report.rolled_back);
    assert_ne!(report.changed_signature, report.before_signature);
}

// ===== 第十四批：三值可分预检 =====

/// 61. 矛盾样本（同输入两种期望）→ 任何确定性网络都不可达。
#[test]
fn precheck_flags_contradictory_samples() {
    let same = vec![Trit::Pos, Trit::Neg];
    let oracle = Oracle::new(
        vec![same.clone(), same],
        vec![vec![Trit::Pos], vec![Trit::Neg]],
    )
    .expect("oracle");
    let net = and_net(2);
    assert_eq!(
        trit_wspace::repair::reachable(&net, &oracle, 200_000),
        trit_wspace::repair::Reachability::Unreachable
    );
}

/// 62. 单层三值感知机表达不了 XOR —— 预检必须证明它不可达。
#[test]
fn precheck_rejects_single_layer_xor() {
    let net = Net::new(vec![Layer::new(1, 2, &[1, 1], &[-1]).expect("layer")]).expect("net");
    let oracle = Oracle::boolean(2, |bits| bits[0] ^ bits[1]).expect("oracle");
    assert_eq!(
        trit_wspace::repair::reachable(&net, &oracle, 200_000),
        trit_wspace::repair::Reachability::Unreachable,
        "XOR 线性不可分，单层无从表达"
    );
}

/// 63. 单层 AND 可达（不能把可达目标误判成不可达）。
#[test]
fn precheck_accepts_single_layer_and() {
    let net = and_net(2);
    let oracle = and_oracle(2);
    assert_eq!(
        trit_wspace::repair::reachable(&net, &oracle, 200_000),
        trit_wspace::repair::Reachability::Reachable
    );
}

/// 64. 多层网络不做穷举判定 —— 返回 `Unknown`，让 repair 照常搜。
#[test]
fn precheck_unknown_for_multilayer() {
    let net = two_layer();
    let oracle = and_oracle(2);
    assert_eq!(
        trit_wspace::repair::reachable(&net, &oracle, 200_000),
        trit_wspace::repair::Reachability::Unknown,
        "多层参数空间不可穷举"
    );
}

/// 65. 不可达目标：repair 直接返回 `None`（预检兜住，无需求索）。
#[test]
fn repair_returns_none_for_unreachable_single_layer_target() {
    let net = and_net(2);
    let oracle = Oracle::boolean(2, |bits| bits[0] ^ bits[1]).expect("oracle");
    let options = RepairOptions::default();
    assert!(repair(&net, &oracle, &options).expect("repair").is_none());
}

/// 66. 预检不得误杀：损坏的单层 AND 仍判可达，且 repair 真能修好。
#[test]
fn precheck_does_not_reject_repairable_net() {
    let oracle = and_oracle(2);
    let mut broken = and_net(2);
    Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 0,
        to: Trit::Neg,
    }])
    .apply(&mut broken)
    .expect("break");
    assert_eq!(
        trit_wspace::repair::reachable(&broken, &oracle, 200_000),
        trit_wspace::repair::Reachability::Reachable,
        "预检不得把可修目标判死"
    );
    let found = repair(&broken, &oracle, &RepairOptions::default())
        .expect("repair")
        .expect("应能修好");
    assert_eq!(found.after_loss, 0);
}

// ===== 第十五批：SNN readout 与剪枝 =====

/// 4 神经元环 0→1→2→3→0，阈值 1（输入直接点燃）。
fn ring_lif() -> Lif {
    let n = 4;
    let mut w = vec![0i8; n * n];
    for i in 0..n {
        w[i * n + (i + 1) % n] = 1;
    }
    Lif::new(w, 1).expect("lif")
}

/// 只有 0→1 一条突触，阈值 2：1 号必须靠「输入 + 突触」才点燃。
fn propagation_lif() -> Lif {
    let n = 4;
    let mut w = vec![0i8; n * n];
    w[n] = 1;
    Lif::new(w, 2).expect("lif")
}

/// 67. 脉冲率与符号 readout：rate 是净脉冲/ticks，readout 是符号化。
#[test]
fn snn_rate_and_sign_readout() {
    let lif = ring_lif();
    let trace = lif.run(&[1, 0, 0, 0], 20);
    let rate = trace.rate(20);
    assert_eq!(rate.len(), lif.n);
    for (i, value) in rate.iter().enumerate() {
        let want = f64::from(trace.spikes[i]) / 20.0;
        assert!((value - want).abs() < 1e-12, "rate 应为净脉冲/ticks");
    }
    let readout = trace.readout();
    assert_eq!(readout.len(), lif.n);
    for (i, value) in readout.iter().enumerate() {
        let want = match trace.spikes[i].cmp(&0) {
            std::cmp::Ordering::Greater => Trit::Pos,
            std::cmp::Ordering::Less => Trit::Neg,
            std::cmp::Ordering::Equal => Trit::Zero,
        };
        assert_eq!(*value, want, "readout 是净脉冲符号");
    }
    assert_eq!(trace.rate(0), vec![0.0; lif.n], "0 tick 不得除零");
}

/// 68. `Lif → Net → Lif` 往返：突触矩阵、神经元数、阈值都保持不变。
#[test]
fn snn_to_net_roundtrip() {
    let lif = propagation_lif();
    let net = lif.to_net().expect("to_net");
    assert_eq!(net.depth(), 1);
    assert_eq!(net.input_dim(), lif.n);
    assert_eq!(net.output_dim(), lif.n);
    let back = Lif::from_net(&net, lif.th).expect("from_net");
    assert_eq!(back.w, lif.w);
    assert_eq!(back.n, lif.n);
    assert_eq!(back.th, lif.th);
}

/// 69. `Lif::oracle` 的期望输出必须等于直接 `run(...).readout()`。
#[test]
fn snn_oracle_matches_direct_readout() {
    let lif = propagation_lif();
    let inputs = vec![vec![1, 1, 0, 0], vec![1, 0, 0, 0], vec![0, 0, 0, 0]];
    let oracle = lif.oracle(&inputs, 6).expect("oracle");
    assert_eq!(oracle.len(), inputs.len());
    for (i, input) in inputs.iter().enumerate() {
        assert_eq!(
            oracle.outputs()[i],
            lif.run(input, 6).readout(),
            "Oracle 期望输出必须与直接 readout 一致"
        );
    }
    assert_eq!(
        oracle.inputs()[0],
        vec![Trit::Pos, Trit::Pos, Trit::Zero, Trit::Zero],
        "输入也必须三值化后原样保留"
    );
}

/// 70. 超出 `{-1,0,+1}` 的 SNN 输入必须报错，不静默截断。
#[test]
fn snn_oracle_rejects_non_ternary_input() {
    let lif = ring_lif();
    assert!(lif.oracle(&[vec![2, 0, 0, 0]], 5).is_err());
    assert!(lif.oracle(&[vec![0, 0, 0]], 5).is_err(), "维度不符也要报错");
}

/// 71. 行级剪枝：整行清零、其他行不动、`Journal` 可逐位回滚。
#[test]
fn prune_rows_clears_whole_row_and_rolls_back() {
    let lif = ring_lif();
    let net = lif.to_net().expect("net");
    let before = checksum(&net);
    let mut work = net.clone();
    let patch = prune_rows(&net, &[1]).expect("plan");
    let journal = patch.apply(&mut work).expect("apply");
    let layer = work.layer(0).expect("layer");
    for col in 0..lif.n {
        assert_eq!(
            layer.trit(1, col),
            Some(Trit::Zero),
            "第 1 行应整行清零（col={col}）"
        );
    }
    assert_eq!(layer.trit(0, 1), Some(Trit::Pos), "其他行不受影响");
    journal.undo(&mut work);
    assert_eq!(checksum(&work), before, "行级剪枝必须逐位可回滚");
}

/// 72. 逐点精修：只清一个突触，其余不动，同样可回滚。
#[test]
fn prune_trits_clears_single_cell_and_rolls_back() {
    let lif = ring_lif();
    let net = lif.to_net().expect("net");
    let before = checksum(&net);
    let mut work = net.clone();
    let patch = prune_trits(&net, &[(0, 1)]).expect("plan");
    let journal = patch.apply(&mut work).expect("apply");
    let layer = work.layer(0).expect("layer");
    assert_eq!(layer.trit(0, 1), Some(Trit::Zero));
    assert_eq!(layer.trit(1, 2), Some(Trit::Pos), "其他突触不动");
    journal.undo(&mut work);
    assert_eq!(checksum(&work), before);
}

/// 73. 后置条件闭环：剪掉传播突触 → 行为改变；`program` 补回后必须恢复原行为。
#[test]
fn program_restores_snn_behavior_after_prune() {
    let lif = propagation_lif();
    let inputs = vec![vec![1, 1, 0, 0], vec![1, 0, 0, 0], vec![0, 0, 0, 0]];
    let oracle = lif.oracle(&inputs, 6).expect("oracle");
    let net = lif.to_net().expect("net");
    let want = Behavior::of(&net, &oracle).expect("behavior");

    let mut pruned = net.clone();
    prune_rows(&net, &[1])
        .expect("plan")
        .apply(&mut pruned)
        .expect("prune");
    assert_ne!(
        Behavior::of(&pruned, &oracle).expect("behavior"),
        want,
        "剪掉唯一传播突触后 Net 行为应改变"
    );

    let restore = Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 1,
        col: 0,
        to: Trit::Pos,
    }]);
    let report = Program::new("restore", restore)
        .require_after(want.clone())
        .run(&mut pruned, &oracle)
        .expect("run");
    assert!(report.applied && !report.rolled_back && report.after_ok);
    assert_eq!(checksum(&pruned), checksum(&net), "补回后应逐位等于原网络");
    assert_eq!(
        Behavior::of(&pruned, &oracle).expect("behavior"),
        want,
        "补回后 Net 行为应完全恢复"
    );
}
