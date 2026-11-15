//! 三档语义编码与判据的性质测试。
//!
//! 全部是纯函数枚举：9 种 trit 组合 × 3 档 × 3 种判据，不依赖外部数据文件。

use trit_wspace::Trit;
use trit_wspace::semantic_tiers::{
    Criterion, TIERS, decode, decode3, encode, encode3, legalize, matches,
};

const ALL_BITS: [[Trit; 2]; 9] = [
    [Trit::Neg, Trit::Neg],
    [Trit::Neg, Trit::Zero],
    [Trit::Neg, Trit::Pos],
    [Trit::Zero, Trit::Neg],
    [Trit::Zero, Trit::Zero],
    [Trit::Zero, Trit::Pos],
    [Trit::Pos, Trit::Neg],
    [Trit::Pos, Trit::Zero],
    [Trit::Pos, Trit::Pos],
];

const ALL_TIERS: [usize; TIERS] = [0, 1, 2];
const ALL_CRITERIA: [Criterion; 3] = [Criterion::Strict, Criterion::Adjacent, Criterion::Mid];

/// 1. 三档编码两两不同。
#[test]
fn encode_covers_three_tiers() {
    let codes: Vec<_> = ALL_TIERS.iter().map(|&tier| encode(tier)).collect();
    assert_eq!(codes.len(), TIERS);
    for i in 0..codes.len() {
        for j in (i + 1)..codes.len() {
            assert_ne!(codes[i], codes[j], "档位 {i} 与 {j} 编码重复");
        }
    }
}

/// 2. 合法编码往返还原。
#[test]
fn decode_roundtrip_for_legal() {
    for tier in ALL_TIERS {
        assert_eq!(decode(encode(tier)), Some(tier), "档位 {tier} 往返失败");
    }
}

/// 3. 9 种组合里恰有 3 个合法、6 个非法。
#[test]
fn decode_rejects_six_illegal_combinations() {
    let legal = ALL_BITS
        .iter()
        .filter(|bits| decode(**bits).is_some())
        .count();
    assert_eq!(legal, TIERS, "合法组合应恰有 {TIERS} 个");
    assert_eq!(ALL_BITS.len() - legal, 6, "非法组合应恰有 6 个");
}

/// 4. `legalize` 幂等。
#[test]
fn legalize_is_idempotent() {
    for bits in ALL_BITS {
        let tier = legalize(bits);
        assert_eq!(legalize(encode(tier)), tier, "legalize 应幂等：{bits:?}");
    }
}

/// 5. 合法组合上 `legalize` 与 `decode` 一致。
#[test]
fn legalize_agrees_with_decode_on_legal() {
    for bits in ALL_BITS {
        if let Some(tier) = decode(bits) {
            assert_eq!(legalize(bits), tier, "合法组合上两者必须一致：{bits:?}");
        }
    }
}

/// 6. 档位就等于 `Pos` 的个数。
#[test]
fn legalize_counts_pos() {
    for bits in ALL_BITS {
        let pos = bits.iter().filter(|trit| **trit == Trit::Pos).count();
        assert_eq!(legalize(bits), pos, "档位应等于 Pos 的个数：{bits:?}");
    }
}

/// 7. 结果永不越界。
#[test]
fn legalize_never_out_of_range() {
    for bits in ALL_BITS {
        assert!(legalize(bits) < TIERS, "档位越界：{bits:?}");
    }
}

/// 8. 矛盾组合有确定解释：`(Pos, Neg)` 折中到中档，`(Zero, Zero)` 落到低档。
#[test]
fn legalize_handles_contradictory_bits() {
    assert_eq!(legalize([Trit::Pos, Trit::Neg]), 1, "矛盾组合折中到中档");
    assert_eq!(legalize([Trit::Zero, Trit::Zero]), 0, "全零落到低档");
    assert_eq!(legalize([Trit::Pos, Trit::Zero]), 1, "缺中档信号取中档");
    assert_eq!(legalize([Trit::Zero, Trit::Pos]), 1, "缺高档信号取中档");
}

/// 9. 严格判据只认精确匹配（全枚举）。
#[test]
fn criterion_strict_only_exact() {
    for expected in ALL_TIERS {
        for predicted in ALL_TIERS {
            assert_eq!(
                matches(Criterion::Strict, expected, Some(predicted)),
                expected == predicted,
                "严格判据：{expected}/{predicted}"
            );
        }
    }
}

/// 10. 邻档判据接受 |差| ≤ 1（全枚举）。
#[test]
fn criterion_adjacent_accepts_neighbors() {
    for expected in ALL_TIERS {
        for predicted in ALL_TIERS {
            assert_eq!(
                matches(Criterion::Adjacent, expected, Some(predicted)),
                expected.abs_diff(predicted) <= 1,
                "邻档判据：{expected}/{predicted}"
            );
        }
    }
}

/// 11. 中档判据接受「涉及中档」的组合（全枚举）。
#[test]
fn criterion_mid_accepts_mid_involved() {
    for expected in ALL_TIERS {
        for predicted in ALL_TIERS {
            assert_eq!(
                matches(Criterion::Mid, expected, Some(predicted)),
                expected == predicted || expected == 1 || predicted == 1,
                "中档判据：{expected}/{predicted}"
            );
        }
    }
}

/// 12. 跨两档在任何判据下都不算对。
#[test]
fn criterion_never_accepts_far() {
    for criterion in ALL_CRITERIA {
        assert!(
            !matches(criterion, 0, Some(2)),
            "0→2 不得算对：{criterion:?}"
        );
        assert!(
            !matches(criterion, 2, Some(0)),
            "2→0 不得算对：{criterion:?}"
        );
    }
}

/// 13. 非法编码在任何判据下都算错。
#[test]
fn criterion_rejects_illegal_encoding() {
    for criterion in ALL_CRITERIA {
        for expected in ALL_TIERS {
            assert!(
                !matches(criterion, expected, None),
                "非法编码一律算错：{criterion:?}/{expected}"
            );
        }
    }
}

/// 14. 邻档与中档判据都是严格判据的超集。
#[test]
fn criterion_relaxations_are_supersets() {
    for expected in ALL_TIERS {
        for predicted in ALL_TIERS {
            if matches(Criterion::Strict, expected, Some(predicted)) {
                assert!(matches(Criterion::Adjacent, expected, Some(predicted)));
                assert!(matches(Criterion::Mid, expected, Some(predicted)));
            }
        }
    }
}

/// 15. 全枚举自洽：合法编码时，用 `decode` 与用 `legalize` 判定结果一致。
#[test]
fn all_combinations_are_consistent() {
    for bits in ALL_BITS {
        let decoded = decode(bits);
        let tier = legalize(bits);
        for expected in ALL_TIERS {
            for criterion in ALL_CRITERIA {
                let by_decode = matches(criterion, expected, decoded);
                if decoded.is_some() {
                    assert_eq!(
                        by_decode,
                        matches(criterion, expected, Some(tier)),
                        "{bits:?} 的两个入口不一致"
                    );
                } else {
                    assert!(!by_decode, "{bits:?} 是非法编码，必须算错");
                }
            }
        }
    }
}

/// 16. 编码合法化能把「单比特噪声」的输出拉回合法档（不跳两档）。
#[test]
fn legalize_recovers_from_single_bit_noise() {
    for tier in ALL_TIERS {
        let bits = encode(tier);
        for noisy in [[bits[0], Trit::Zero], [Trit::Zero, bits[1]]] {
            let got = legalize(noisy);
            assert!(
                got.abs_diff(tier) <= 1,
                "单比特噪声不该跳两档：{tier} → {noisy:?} → {got}"
            );
        }
    }
}

/// 17. 已知局限：**双位**都置零时，高档会跳两档（`(+,+)` → `(0,0)` → 低档）。
///
/// 这是 2-trit 编码的固有代价——两个信息位同时失效时无法还原档位。
/// 写成断言是为了让这个局限不消失。
#[test]
fn legalize_can_drop_two_tiers_under_double_noise() {
    assert_eq!(legalize([Trit::Zero, Trit::Zero]), 0);
    assert_eq!(legalize(encode(2)), 2);
    assert_eq!(
        legalize(encode(2)).abs_diff(legalize([Trit::Zero, Trit::Zero])),
        2,
        "双位噪声对高档会跳两档"
    );
}

// ==== 3 位编码（多数投票，零非法）====

const ALL_TRITS: [Trit; 3] = [Trit::Neg, Trit::Zero, Trit::Pos];
const TIERS3_ALL: [usize; 3] = [0, 1, 2];

/// 18. 三档的 3 位编码两两不同。
#[test]
fn encode3_covers_three_tiers() {
    let codes = [encode3(0), encode3(1), encode3(2)];
    for i in 0..codes.len() {
        for j in (i + 1)..codes.len() {
            assert_ne!(codes[i], codes[j], "档位 {i} 与 {j} 编码重复");
        }
    }
}

/// 19. 3 位编码往返还原。
#[test]
fn decode3_roundtrip() {
    for tier in TIERS3_ALL {
        assert_eq!(decode3(encode3(tier)), tier, "档位 {tier} 往返失败");
    }
}

/// 20. **27 种组合全部有定义**（与 2 位编码的 6 个非法形成对比）。
#[test]
fn decode3_defines_all_combinations() {
    let mut seen = 0usize;
    for left in ALL_TRITS {
        for middle in ALL_TRITS {
            for right in ALL_TRITS {
                let tier = decode3([left, middle, right]);
                assert!(tier < 3, "组合必须有定义：{left:?}/{middle:?}/{right:?}");
                seen += 1;
            }
        }
    }
    assert_eq!(seen, 27, "应覆盖全部 27 种组合");
}

/// 21. 多数投票正确（两位压一位）。
#[test]
fn decode3_majority_vote() {
    assert_eq!(decode3([Trit::Pos, Trit::Pos, Trit::Neg]), 2);
    assert_eq!(decode3([Trit::Neg, Trit::Pos, Trit::Pos]), 2);
    assert_eq!(decode3([Trit::Neg, Trit::Neg, Trit::Pos]), 0);
    assert_eq!(decode3([Trit::Zero, Trit::Zero, Trit::Pos]), 1);
}

/// 22. 三票各一时取较小档（确定性 tie-break）。
#[test]
fn decode3_ties_go_to_lower_tier() {
    for bits in [
        [Trit::Neg, Trit::Zero, Trit::Pos],
        [Trit::Neg, Trit::Pos, Trit::Zero],
        [Trit::Zero, Trit::Neg, Trit::Pos],
        [Trit::Zero, Trit::Pos, Trit::Neg],
        [Trit::Pos, Trit::Neg, Trit::Zero],
        [Trit::Pos, Trit::Zero, Trit::Neg],
    ] {
        assert_eq!(decode3(bits), 0, "三票各一应取低档：{bits:?}");
    }
}

/// 23. **单比特噪声不改变档位**——这是 3 位编码相对 2 位的核心优势。
#[test]
fn decode3_single_bit_noise_tolerant() {
    for tier in TIERS3_ALL {
        let bits = encode3(tier);
        for slot in 0..3 {
            for replacement in ALL_TRITS {
                if replacement == bits[slot] {
                    continue;
                }
                let mut noisy = bits;
                noisy[slot] = replacement;
                assert_eq!(
                    decode3(noisy),
                    tier,
                    "单比特噪声不该改变档位：tier={tier} {noisy:?}"
                );
            }
        }
    }
}

/// 24. 已知局限：**双比特**同向噪声会把低档推成高档（2 位变成多数）。
#[test]
fn decode3_double_noise_can_shift_two_tiers() {
    assert_eq!(decode3([Trit::Pos, Trit::Pos, Trit::Neg]), 2);
    assert_eq!(
        decode3(encode3(0)).abs_diff(decode3([Trit::Pos, Trit::Pos, Trit::Neg])),
        2,
        "双比特噪声对低档会跳两档"
    );
}
