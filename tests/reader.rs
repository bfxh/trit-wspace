//! 读懂感受的测试：没教过读不出、教过能读、置信度保守、分不开时承认分不开。
//!
//! 两条容易写松的判据在这里钉住：
//! 1. **只学过一种感受不算确定**（没有比较对象，`margin` 记 1 而不记满分）；
//! 2. **两种感受看着一样就承认分不开**（`margin == 0`，不确定位数报满）。

use trit_wspace::Trit;
use trit_wspace::affect::Affect;
use trit_wspace::reader::Reader;

const P: Trit = Trit::Pos;
const N: Trit = Trit::Neg;
const Z: Trit = Trit::Zero;

/// 感受 A：愉悦、平静、顺从。
fn a() -> Affect {
    Affect::new(P, Z, N)
}

/// 感受 B：不悦、兴奋、掌控。
fn b() -> Affect {
    Affect::new(N, P, P)
}

/// A 的样子。
const A_OBS: [Trit; 4] = [P, P, Z, N];
/// B 的样子（与 A 每一位都不同）。
const B_OBS: [Trit; 4] = [N, N, P, P];

/// 1. 没教过：什么都没有，读不出，也不假装知道。
#[test]
fn new_reader_reads_nothing() {
    let reader = Reader::new(4).expect("new");
    let reading = reader.read(&A_OBS).expect("read");
    assert!(!reading.known);
    assert_eq!(reading.candidates, 0);
    assert_eq!(reading.uncertainty(), 3, "三位感受全不知道");
    assert_eq!(reading.verdict(), "读不出来（还没被教过）");
    assert_eq!(reader.taught_count(), 0);
}

/// 2. 教一次就能读出来，且距离为 0。
#[test]
fn teaching_makes_it_readable() {
    let mut reader = Reader::new(4).expect("new");
    reader.teach(&A_OBS, &a()).expect("teach");
    let reading = reader.read(&A_OBS).expect("read");
    assert!(reading.known);
    assert_eq!(reading.affect, a());
    assert_eq!(reading.distance, 0);
    assert!(reader.knows(&a()));
    assert_eq!(reader.taught_count(), 1);
}

/// 3. **只学过一种不算确定**：没有比较对象，`margin` 只记 1。
#[test]
fn single_template_is_not_confident() {
    let mut reader = Reader::new(4).expect("new");
    reader.teach(&A_OBS, &a()).expect("teach");
    let reading = reader.read(&A_OBS).expect("read");
    assert_eq!(reading.candidates, 1);
    assert_eq!(reading.margin, 1, "没有第二候选，不许自称确定");
    assert!(!reading.is_confident());
    assert_eq!(reading.uncertainty(), 1);
    assert_eq!(reading.verdict(), "勉强读（只差一位，像是在猜）");
}

/// 4. 两种差得远的感受：读哪一个都确定。
#[test]
fn two_distinct_templates_are_confident() {
    let mut reader = Reader::new(4).expect("new");
    reader.teach(&A_OBS, &a()).expect("teach A");
    reader.teach(&B_OBS, &b()).expect("teach B");

    let left = reader.read(&A_OBS).expect("read");
    assert_eq!(left.affect, a());
    assert_eq!(left.margin, 4, "两个模板每位都不同");
    assert!(left.is_confident());
    assert_eq!(left.uncertainty(), 0);
    assert_eq!(left.verdict(), "读得准");

    let right = reader.read(&B_OBS).expect("read");
    assert_eq!(right.affect, b());
    assert!(right.is_confident());
}

/// 5. **看着一样就承认分不开**：两种感受教了同一种样子。
#[test]
fn identical_templates_cannot_be_told_apart() {
    let mut reader = Reader::new(4).expect("new");
    let twin = Affect::new(P, Z, Z);
    reader.teach(&A_OBS, &a()).expect("teach a");
    reader.teach(&A_OBS, &twin).expect("teach twin");

    let reading = reader.read(&A_OBS).expect("read");
    assert_eq!(reading.candidates, 2);
    assert_eq!(reading.margin, 0, "两个模板距离相同，分不开");
    assert!(!reading.is_confident());
    assert_eq!(reading.uncertainty(), 3, "读不准就报满三位");
    assert_eq!(reading.verdict(), "分不开（两种感受看起来一样）");
}

/// 6. 适度噪声仍读得对（拉开 2 位就还算确定），噪声太大就分不开。
#[test]
fn noise_is_tolerated_until_it_is_not() {
    let mut reader = Reader::new(4).expect("new");
    reader.teach(&A_OBS, &a()).expect("teach A");
    reader.teach(&B_OBS, &b()).expect("teach B");

    // 改一位：与 A 差 1、与 B 差 3 → 仍确定
    let light = reader.read(&[P, P, Z, P]).expect("read");
    assert_eq!(light.affect, a());
    assert_eq!(light.distance, 1);
    assert!(light.is_confident());

    // 改两位：与两个模板都差 2 → 分不开
    let heavy = reader.read(&[P, N, Z, P]).expect("read");
    assert_eq!(heavy.margin, 0);
    assert_eq!(heavy.uncertainty(), 3);
}

/// 7. 同一感受教多次不同样子：模板取多数票。
#[test]
fn majority_wins_within_one_template() {
    let mut reader = Reader::new(4).expect("new");
    reader.teach(&[P, P, Z, N], &a()).expect("teach 1");
    reader.teach(&[P, P, Z, N], &a()).expect("teach 2");
    reader.teach(&[P, P, P, N], &a()).expect("teach 3");

    // 位 2 上 Z 得两票、P 得一票，模板取 Z
    let plain = reader.read(&[P, P, Z, N]).expect("read");
    assert_eq!(plain.distance, 0);
    let odd = reader.read(&[P, P, P, N]).expect("read");
    assert_eq!(odd.distance, 1, "少数派的样子要多算一位差距");
}

/// 8. 观测长度不符必须报错。
#[test]
fn wrong_length_is_rejected() {
    let mut reader = Reader::new(4).expect("new");
    assert!(reader.read(&[P, Z]).is_err());
    assert!(reader.teach(&[P, Z, P], &a()).is_err());
}

/// 9. 宽度为 0 的读法建不出来。
#[test]
fn zero_width_is_rejected() {
    assert!(Reader::new(0).is_err());
}

/// 10. 教过的种类数只增不减，`knows` 与之自洽。
#[test]
fn taught_count_tracks_distinct_affects() {
    let mut reader = Reader::new(4).expect("new");
    assert_eq!(reader.taught_count(), 0);
    assert!(!reader.knows(&a()));
    reader.teach(&A_OBS, &a()).expect("teach A");
    reader.teach(&A_OBS, &a()).expect("teach A again");
    assert_eq!(reader.taught_count(), 1, "同一种感受不重复计数");
    reader.teach(&B_OBS, &b()).expect("teach B");
    assert_eq!(reader.taught_count(), 2);
    assert!(reader.knows(&a()) && reader.knows(&b()));
}

/// 11. 同样的教法给出同样的读法（确定性）。
#[test]
fn same_teaching_gives_same_reading() {
    let build = || {
        let mut reader = Reader::new(4).expect("new");
        reader.teach(&A_OBS, &a()).expect("teach A");
        reader.teach(&B_OBS, &b()).expect("teach B");
        reader
    };
    assert_eq!(build(), build());
    assert_eq!(
        build().read(&[P, Z, Z, N]).expect("read"),
        build().read(&[P, Z, Z, N]).expect("read")
    );
}
