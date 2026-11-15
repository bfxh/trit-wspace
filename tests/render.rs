//! 渲染参数的四条判据：可写性、行为等价、回滚、耦合预算。

use trit_wspace::Trit;
use trit_wspace::codec::checksum;
use trit_wspace::edit::{Edit, Patch};
use trit_wspace::render::{
    RenderParams, all_params, params_net, params_of, pixel_diff, render, signature,
};

/// 判据 1：量化到最近档位，极端值落在端点，等距时取较小档。
#[test]
fn quantize_is_nearest_and_bounded() {
    assert_eq!(
        RenderParams::new(-1.0, -1.0, 0).quantized(),
        RenderParams::new(0.5, 0.1, 1),
        "低于下界应落到最小档"
    );
    assert_eq!(
        RenderParams::new(99.0, 99.0, 999).quantized(),
        RenderParams::new(2.0, 0.9, 16),
        "高于上界应落到最大档"
    );
    assert_eq!(
        RenderParams::new(0.75, 0.3, 2).quantized(),
        RenderParams::new(0.5, 0.1, 1),
        "等距时取较小档（确定性规则）"
    );
    for params in all_params() {
        assert_eq!(params.quantized(), params, "档位值本身量化后不变");
    }
}

/// 判据 2（行为等价）：小幅连续扰动量化后，三值签名必须不变。
#[test]
fn small_perturbation_keeps_signature() {
    for params in all_params() {
        let perturbed = RenderParams::new(
            params.exposure * 1.02,
            (params.roughness + 0.01).min(0.99),
            params.samples,
        );
        assert_eq!(
            signature(&render(params)),
            signature(&render(perturbed.quantized())),
            "2% 曝光 + 0.01 粗糙度的扰动量化后不该改变签名: {params:?}"
        );
    }
}

/// 判据 2 的反面：跨档必须能改变签名（否则档位没有表达力）。
#[test]
fn crossing_steps_changes_signature() {
    let dark = RenderParams::new(0.5, 0.5, 4);
    let bright = RenderParams::new(2.0, 0.5, 4);
    assert_ne!(
        signature(&render(dark)),
        signature(&render(bright)),
        "曝光跨两档应改变行为签名"
    );
    assert!(
        pixel_diff(&render(dark), &render(bright)) > 0.1,
        "像素差也应显著"
    );
}

/// 判据 3（回滚）：参数编码成单层 `Net`，`Patch` + `Journal` 逐位还原。
#[test]
fn params_patch_rolls_back() {
    let original = RenderParams::new(1.0, 0.5, 4);
    let net = params_net(original).expect("params net");
    let before = checksum(&net);
    let mut work = net.clone();
    let journal = Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 2,
        to: Trit::Neg,
    }])
    .apply(&mut work)
    .expect("apply");
    assert_eq!(
        params_of(&work).expect("params").samples,
        1,
        "第 3 列是采样档位"
    );
    journal.undo(&mut work);
    assert_eq!(checksum(&work), before, "回滚必须逐位还原");
    assert_eq!(params_of(&work).expect("params"), original);
}

/// 判据 3 的配套：27 组档位全部往返一致。
#[test]
fn params_net_roundtrip() {
    for params in all_params() {
        let net = params_net(params).expect("net");
        assert_eq!(params_of(&net).expect("params"), params);
    }
}

/// 判据 4（耦合预算）：曝光的影响应显著大于采样数（后者只影响噪声）。
#[test]
fn exposure_dominates_sample_count() {
    let base = RenderParams::new(1.0, 0.5, 16);
    let exposure_step = RenderParams::new(2.0, 0.5, 16);
    let samples_step = RenderParams::new(1.0, 0.5, 1);
    let exposure_impact = pixel_diff(&render(base), &render(exposure_step));
    let samples_impact = pixel_diff(&render(base), &render(samples_step));
    // 实测：曝光 0.3600、采样 0.1846，比例约 1.95×；取 1.5× 作为判据余量。
    assert!(
        exposure_impact > 1.5 * samples_impact,
        "曝光影响 {exposure_impact:.4} 应显著大于采样数影响 {samples_impact:.4}"
    );
    assert!(samples_impact > 0.0, "采样数的噪声必须真实存在");
}

/// 渲染必须确定性：同一参数两次给出同一张图。
#[test]
fn render_is_deterministic() {
    let params = RenderParams::new(1.0, 0.5, 4);
    assert_eq!(render(params), render(params));
}

/// 固定阈值下签名的分辨力有限：曝光跨档只改 1~2 个像素（实测 2/64）。
///
/// 这是「签名死区过宽」的证据，也是玩具渲染器的已知局限——真实场景应
/// 按参考图的亮度分布标定 `SIGN_LOW` / `SIGN_HIGH`，或改用像素差做判据。
/// 把它写成断言，是为了让这个局限不会悄悄消失。
#[test]
fn signature_resolution_is_coarse() {
    let base = RenderParams::new(1.0, 0.5, 16);
    let bright = RenderParams::new(2.0, 0.5, 16);
    let left = signature(&render(base));
    let right = signature(&render(bright));
    let changed = left.iter().zip(&right).filter(|(a, b)| a != b).count();
    assert!(changed >= 1, "跨档至少要改变一个像素的签名");
    assert!(
        changed <= 8,
        "固定阈值下不该大面积翻转（实测 {changed}/64）"
    );
}
