//! Paired prefill/decode timing: matmul attention (the CPU path before 2026-12-22) vs exact.
//!
//! `exact_bench <model.gguf> <rounds> <prompt lengths, comma separated>`; f16 K/V, 512-token
//! chunks, last-position logits, 32 decode steps, arm order alternating. CSV on stdout.
use std::time::Instant;

use candle_core::{DType, Device};
use mininfer::kv_cache::{build_cache, CacheKind, KvCache};
use mininfer::model::{LlamaModel, Logits};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let mut m = LlamaModel::load(std::path::Path::new(&a[1]), &Device::Cpu)?;
    m.warmup()?;
    let rounds: usize = a[2].parse()?;
    println!("round,arm,n,prefill_tok_s,decode_tok_s");
    for n in a[3].split(',').map(|s| s.parse::<usize>()) {
        let n = n?;
        let toks: Vec<u32> = (0..n as u32).map(|i| 1000 + (i * 7919) % 30000).collect();
        let g = m.kv_geometry(n + 48, DType::F16);
        for r in 0..rounds {
            for i in 0..2 {
                let exact = (i + r) % 2 == 1;
                let mut c: Box<dyn KvCache> = if exact {
                    build_cache(CacheKind::Contiguous, g, &Device::Cpu)?
                } else {
                    build_cache(CacheKind::ContiguousMatmul, g, &Device::Cpu)?
                };
                let t = Instant::now();
                for chunk in toks.chunks(512) {
                    let last = c.len() + chunk.len() == n;
                    m.forward(
                        chunk,
                        &mut *c,
                        if last { Logits::Last } else { Logits::None },
                    )?;
                }
                let p = t.elapsed().as_secs_f64();
                let t = Instant::now();
                for k in 0..32 {
                    m.forward(&[2000 + k], &mut *c, Logits::Last)?;
                }
                let d = t.elapsed().as_secs_f64();
                println!(
                    "{r},{},{n},{:.1},{:.1}",
                    if exact { "exact" } else { "matmul" },
                    n as f64 / p,
                    32.0 / d
                );
            }
        }
    }
    Ok(())
}
