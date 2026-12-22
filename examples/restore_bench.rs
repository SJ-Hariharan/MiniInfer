//! Time to bring an evicted prefix back from host memory, against computing it again.
//!
//! `restore_bench <model.gguf> <rounds> <prompt lengths> [f16|int8]`. The pool holds one prompt, so two
//! prompts evict each other. For every round and length it times the prefill of a prompt that is in neither
//! the pool nor the tier, and the admission of the same prompt when the tier holds it. CSV on stdout.
#[cfg(feature = "kvcachex")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use candle_core::{DType, Device};
    use mininfer::kv_cache::{KvCache, KV_INT8};
    use mininfer::kvx_adapter::KvxPool;
    use mininfer::model::{LlamaModel, Logits};
    use std::time::Instant;

    const BLOCK: usize = 16;
    let a: Vec<String> = std::env::args().collect();
    let mut m = LlamaModel::load(std::path::Path::new(&a[1]), &Device::Cpu)?;
    m.warmup()?;
    let rounds: u32 = a[2].parse()?;
    let format = a.get(4).map_or("f16", String::as_str);
    let dtype = match format {
        "f16" => DType::F16,
        "int8" => KV_INT8,
        other => return Err(format!("unknown format {other}").into()),
    };
    println!("round,format,n,compute_ms,restore_ms,restored_positions");
    for n in a[3].split(',').map(|s| s.parse::<usize>()) {
        // One more position than whole blocks: the last one always has to be computed.
        let n = n?.next_multiple_of(BLOCK) + 1;
        let blocks = n.div_ceil(BLOCK);
        for r in 0..rounds {
            let pool = KvxPool::new(m.kv_geometry(n, dtype), &m.device, BLOCK, blocks, true)?;
            pool.enable_host_tier(2 * blocks)?;
            let prompt = |k: u32| -> Vec<u32> {
                (0..n as u32)
                    .map(|i| 1000 + (i * 7919 + k * 101 + r * 31) % 30000)
                    .collect()
            };
            let mut compute = 0.0;
            for p in [prompt(0), prompt(1)] {
                let mut c = pool.sequence(false);
                let t = Instant::now();
                c.start_request(&p)?;
                for chunk in p.chunks(512) {
                    let last = c.len() + chunk.len() == n;
                    m.forward(
                        chunk,
                        &mut c,
                        if last { Logits::Last } else { Logits::None },
                    )?;
                }
                compute = t.elapsed().as_secs_f64() * 1e3;
            }
            let mut c = pool.sequence(false);
            let t = Instant::now();
            let kept = c.start_request(&prompt(0))?.unwrap_or(0);
            let restore = t.elapsed().as_secs_f64() * 1e3;
            println!("{r},{format},{n},{compute:.1},{restore:.2},{kept}");
        }
    }
    Ok(())
}

#[cfg(not(feature = "kvcachex"))]
fn main() {
    eprintln!("restore_bench needs --features kvcachex");
}
