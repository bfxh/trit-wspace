//! 指纹钉子：打印 XOR 网络在固定挑战集上的 digest 与行为 signature。
//!
//! 用途是**跨机器 / 跨编译比对**：同一份代码 + 同一个挑战集必须给出同一读数。
//! 若另一台机器的读数不同，说明指纹算法或挑战集构造漂移了（审计与分片的身份
//! 会随之失效）。`digest` 与 `signature` 都只用整数哈希（FNV-1a 64），不读浮点、
//! 不依赖 HashMap 迭代序、不做端序转换，因此与平台无关。
//!
//! 对应测试：`tests/fingerprint.rs::digest_and_signature_are_pinned`。

use serde_json::json;
use trit_wspace::fingerprint;
use trit_wspace::oracle::Behavior;
use trit_wspace::{Layer, Net, Oracle};

fn xor_net() -> Net {
    Net::new(vec![
        Layer::new(2, 2, &[-1, -1, -1, -1], &[-1, 1]).expect("l0"),
        Layer::new(1, 2, &[-1, 1], &[-1]).expect("l1"),
    ])
    .expect("xor net")
}

fn xor_oracle() -> Oracle {
    trit_wspace::wire::oracle_from_value(&json!({
        "domain": "boolean", "vars": 2, "table": "0110"
    }))
    .expect("oracle")
}

fn main() {
    let net = xor_net();
    let oracle = xor_oracle();
    let fingerprint = fingerprint::emit(&net, &oracle).expect("emit");
    let behavior = Behavior::of(&net, &oracle).expect("behavior");
    println!("samples   = {}", fingerprint.samples);
    println!("digest    = {:016x}", fingerprint.digest);
    println!("signature = {:016x}", behavior.signature());
}
