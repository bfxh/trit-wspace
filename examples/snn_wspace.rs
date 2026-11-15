//! SNN ↔ 权重空间编程桥接：三值突触矩阵作为 WSP1 工件，修剪并验证行为。
//!
//! 判据：
//! 1. WSP1 往返逐 trit 相等；
//! 2. 修剪后 `Journal` 能逐位回滚；
//! 3. 修剪一个活跃突触会改变 tick 序列（证明编辑真的作用到行为上）。

use trit_wspace::codec;
use trit_wspace::edit::{Edit, Patch};
use trit_wspace::net::{Layer, Net};
use trit_wspace::trit::Trit;

/// 离散 LIF：整数膜电位、三值突触、阈值 ±th、泄漏 1/4、不应期 2 tick。
struct Lif {
    w: Vec<i8>,
    n: usize,
    th: i32,
}

impl Lif {
    fn run(&self, input: &[i32], ticks: usize) -> Vec<i32> {
        let mut v = vec![0i32; self.n];
        let mut refr = vec![0usize; self.n];
        let mut spikes = vec![0i32; self.n];
        for _ in 0..ticks {
            for i in 0..self.n {
                if refr[i] > 0 {
                    refr[i] -= 1;
                    continue;
                }
                let mut s = v[i] - v[i] / 4 + input[i];
                let row = &self.w[i * self.n..(i + 1) * self.n];
                for (weight, potential) in row.iter().zip(&v) {
                    s += i32::from(*weight) * potential.signum();
                }
                v[i] = s;
                if s >= self.th {
                    spikes[i] += 1;
                    v[i] = 0;
                    refr[i] = 2;
                } else if s <= -self.th {
                    spikes[i] -= 1;
                    v[i] = 0;
                    refr[i] = 2;
                }
            }
        }
        spikes
    }
}

fn trits_of(net: &Net) -> Vec<i8> {
    net.layers()[0]
        .trits()
        .iter()
        .map(|&t| i8::from(t))
        .collect()
}

fn main() {
    let n = 4;
    // 环 0→1→2→3→0，再加一条抑制边 3→0
    let mut q = vec![0i8; n * n];
    for i in 0..n {
        q[i * n + (i + 1) % n] = 1;
    }
    q[3 * n] = -1;

    let layer = Layer::new(n, n, &q, &vec![0; n]).expect("layer");
    let net = Net::new(vec![layer]).expect("net");

    // 判据 1：WSP1 往返
    let text = codec::to_wsp(&net);
    let back = codec::from_wsp(&text).expect("from_wsp");
    let same = trits_of(&back) == q;
    println!("判据 1  WSP1 往返逐 trit 相等: {same}");
    assert!(same);

    // 判据 2/3：修剪 0 号神经元的兴奋出边（0→1）
    let input = vec![2, 0, 0, 0];
    let before = Lif {
        w: q.clone(),
        n,
        th: 3,
    }
    .run(&input, 20);

    let mut edited = net.clone();
    let patch = Patch::new(vec![Edit::SetTrit {
        layer: 0,
        row: 0,
        col: 1,
        to: Trit::Zero,
    }]);
    let journal = patch.apply(&mut edited).expect("apply");
    let after = Lif {
        w: trits_of(&edited),
        n,
        th: 3,
    }
    .run(&input, 20);
    println!(
        "判据 3  修剪后 tick 序列改变: {}（before={before:?} after={after:?}）",
        after != before
    );

    journal.undo(&mut edited);
    let ok = trits_of(&edited) == q;
    println!("判据 2  Journal 逐位回滚: {ok}");
    assert!(ok);
}
