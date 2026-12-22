//! Paired prefill/decode timing of CPU caches.
//!
//! `exact_bench <model.gguf> <rounds> <prompt lengths, comma separated> [arms, comma separated]`
//!
//! Arms: `exact` and `exact-f32` (the default contiguous cache with f16 and f32 K/V), `matmul` (the matmul baseline
//! with this version's weight kernels, f16 K/V; it is not what older versions did for decode), and with the
//! `kvcachex` feature `blocks-f32`, `blocks-f16`, `blocks-int8`. Default `matmul,exact`. 512-token chunks,
//! last-position logits, 32 decode steps; the order of the arms rotates. CSV on stdout.
use std::time::Instant;

use candle_core::{DType, Device};
use mininfer::kv_cache::{build_cache, CacheKind, KvCache, KvGeometry};
use mininfer::model::{LlamaModel, Logits};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

fn cache(arm: &str, m: &LlamaModel, max_ctx: usize) -> Res<Box<dyn KvCache>> {
    let g = |dtype| -> KvGeometry { m.kv_geometry(max_ctx, dtype) };
    let (kind, geom) = match arm {
        "matmul" => (CacheKind::ContiguousMatmul, g(DType::F16)),
        "exact" => (CacheKind::Contiguous, g(DType::F16)),
        "exact-f32" => (CacheKind::Contiguous, g(DType::F32)),
        "blocks-f32" => (CacheKind::Kvcachex, g(DType::F32)),
        "blocks-f16" => (CacheKind::Kvcachex, g(DType::F16)),
        "blocks-int8" => (CacheKind::Kvcachex, g(mininfer::kv_cache::KV_INT8)),
        _ => return Err(format!("unknown arm {arm}").into()),
    };
    Ok(build_cache(kind, geom, &Device::Cpu)?)
}

fn main() -> Res<()> {
    let a: Vec<String> = std::env::args().collect();
    let mut m = LlamaModel::load(std::path::Path::new(&a[1]), &Device::Cpu)?;
    m.warmup()?;
    let rounds: usize = a[2].parse()?;
    let arms = a.get(4).map_or("matmul,exact", String::as_str);
    let arms: Vec<&str> = arms.split(',').collect();
    println!("round,arm,n,prefill_tok_s,decode_tok_s,kv_mib");
    for n in a[3].split(',').map(|s| s.parse::<usize>()) {
        let n = n?;
        let toks: Vec<u32> = (0..n as u32).map(|i| 1000 + (i * 7919) % 30000).collect();
        for r in 0..rounds {
            for i in 0..arms.len() {
                let arm = arms[(i + r) % arms.len()];
                let mut c = cache(arm, &m, n + 48)?;
                let t = Instant::now();
                for chunk in toks.chunks(512) {
                    let last = c.len() + chunk.len() == n;
                    let logits = if last { Logits::Last } else { Logits::None };
                    m.forward(chunk, &mut *c, logits)?;
                }
                let p = t.elapsed().as_secs_f64();
                let t = Instant::now();
                for k in 0..32 {
                    m.forward(&[2000 + k], &mut *c, Logits::Last)?;
                }
                let d = t.elapsed().as_secs_f64();
                println!(
                    "{r},{arm},{n},{:.1},{:.1},{:.1}",
                    n as f64 / p,
                    32.0 / d,
                    c.used_bytes() as f64 / (1 << 20) as f64
                );
            }
        }
    }
    Ok(())
}
