//! 从开源模型提取：读 safetensors → 张量清单 → embedding → 数据集。
//!
//! 这是「蒸馏」的第一步：先把开源模型里的东西**取出来**，变成我们能读的数据集。
//! 读得出来，才谈得上用它当教师。

use std::fs;

use trit_wspace::safetensors;

fn main() {
    let path = "data/raw/tiny_gpt2.safetensors";
    let infos = safetensors::list(path).expect("list");

    println!("=== 张量清单（{} 个）===", infos.len());
    for info in &infos {
        println!("  {:<45} {:?}", info.name, info.shape);
    }

    // 提取 embedding，写成数据集：每行一个 token，取前 8 维。
    for info in &infos {
        if !info.name.ends_with("wte.weight") {
            continue;
        }
        let (weights, _) = safetensors::read_weights(path, &info.name).expect("read");
        println!(
            "\n=== embedding：{}（{}×{}）===",
            info.name, weights.rows, weights.cols
        );

        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut sum = 0.0f64;
        for value in &weights.values {
            min = min.min(*value);
            max = max.max(*value);
            sum += f64::from(*value);
        }
        let mean = sum / weights.values.len().max(1) as f64;
        println!("  值域 [{min:.4}, {max:.4}]｜均值 {mean:.6}");

        let dim = weights.cols.min(8);
        let mut out = String::new();
        for row in 0..weights.rows {
            let vec: Vec<String> = (0..dim)
                .map(|col| format!("{:.6}", weights.values[row * weights.cols + col]))
                .collect();
            out.push_str(&format!(
                "{{\"token\":{row},\"vec\":[{}]}}\n",
                vec.join(",")
            ));
        }
        fs::write("data/raw/tiny_gpt2_embedding.jsonl", &out).expect("write");
        println!(
            "  已写 data/raw/tiny_gpt2_embedding.jsonl（{} 条，每行前 {dim} 维）",
            weights.rows
        );
    }
}
