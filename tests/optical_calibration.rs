//! 光学校准闭环：标定斜率 → 写入 → 读回（误差 + 串扰 + 噪声）→ 证书判定。
//!
//! 判据来自 `docs/DIRECTIONS-OPTICAL-SNN.md` §1.2：
//! 校准误差在阈值内时可逐位还原；超阈值时漂移必须被 `certify` 抓到。

use trit_wspace::certify::{CertifyOptions, certify_nets};
use trit_wspace::codec::checksum;
use trit_wspace::net::Layer;
use trit_wspace::optical_write::{WriteProtocol, write_artifact};
use trit_wspace::{Net, Oracle, Trit};

fn and_net(n: usize) -> Net {
    let w = vec![1i8; n];
    let b = vec![-1i8];
    Net::new(vec![Layer::new(1, n, &w, &b).expect("layer")]).expect("net")
}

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

/// 1. 预算内（5% 校准误差 + c=0.2 + σ=0.3）必须逐位还原。
#[test]
fn calibration_within_budget_is_bit_exact() {
    let net = and_net(3);
    let nominal = WriteProtocol::new(2.0, 0.2);
    assert!(nominal.crosstalk_ok());
    let (readback, wrong) = write_artifact(&net, nominal, 2.0 * 1.05, 0.3, 7).expect("write");
    assert_eq!(wrong, 0, "预算内不该有误判");
    assert_eq!(checksum(&readback), checksum(&net), "应逐位还原");
}

/// 2. 校准误差超出阈值时必然误判——否则判据没有反面。
#[test]
fn calibration_beyond_budget_breaks_bits() {
    let net = and_net(2);
    let nominal = WriteProtocol::new(2.0, 0.0);
    let (readback, wrong) = write_artifact(&net, nominal, 2.0 * 1.6, 0.0, 7).expect("write");
    assert!(wrong > 0, "60% 斜率偏差应把相位推到错桶");
    assert_ne!(checksum(&readback), checksum(&net));
}

/// 3. 闭环的另一半：光学漂移必须被 `certify` 抓进 keep 报告。
#[test]
fn certify_catches_optical_drift() {
    let base = and_net(2);
    let oracle = and_oracle(2);
    let nominal = WriteProtocol::new(2.0, 0.0);
    let (readback, wrong) = write_artifact(&base, nominal, 2.0 * 1.6, 0.0, 7).expect("write");
    assert!(wrong > 0);
    let cert =
        certify_nets(&base, &readback, &oracle, None, &CertifyOptions::default()).expect("certify");
    assert!(
        cert.keep.regressed + cert.keep.drifted > 0,
        "漂移必须出现在 keep 报告里: {cert:?}"
    );
}

/// 4. 读回不得改写 scale（scale 不在光学权重域里）。
#[test]
fn write_artifact_preserves_scales() {
    let layer = Layer::with_scales(1, 2, &[1, 1], &[-1], vec![2.5]).expect("layer");
    let net = Net::new(vec![layer]).expect("net");
    let (readback, wrong) =
        write_artifact(&net, WriteProtocol::new(2.0, 0.0), 2.0, 0.0, 1).expect("write");
    assert_eq!(wrong, 0);
    assert_eq!(readback.layer(0).expect("layer").scale(0), Some(2.5));
}
