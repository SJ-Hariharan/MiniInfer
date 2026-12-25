//! Time of one decode step by the number of tokens it carries (the certain one and guesses, [`mininfer::draft`]).
//!
//!     cargo run --release --example guess_cost -- model.gguf [threads] [rounds] > out.csv
//!
//! For each context length, steps of every width run in turn; the order rotates. Prints the median milliseconds and the ratio to a
//! plain step of one token. The cache is the default one with f16 K/V.

use std::time::Instant;

use candle_core::{DType, Device};
use mininfer::kv_cache::{build_cache, CacheKind};
use mininfer::model::{LlamaModel, Logits, MixedSegment};

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if let Some(t) = args.get(2) {
        std::env::set_var("RAYON_NUM_THREADS", t);
    }
    let rounds: usize = args.get(3).map_or(Ok(15), |r| r.parse())?;
    let model = LlamaModel::load(args[1].as_ref(), &Device::Cpu)?;
    println!("context,width,ms_median,ratio_to_plain_step");
    for ctx in [128, 1024, 3072] {
        let geom = model.kv_geometry(ctx + 64, DType::F16);
        let mut cache = build_cache(CacheKind::Contiguous, geom, &Device::Cpu)?;
        let text: Vec<u32> = (0..ctx as u32 + 16).map(|i| 5 + i * 31 % 900).collect();
        for part in text[..ctx].chunks(512) {
            model.forward(part, cache.as_mut(), Logits::None)?;
        }
        // Width 0 stands for the plain step.
        let widths = [0, 1, 2, 3, 4, 5, 6, 8, 12, 16];
        let mut ms = vec![Vec::new(); widths.len()];
        for r in 0..rounds + 1 {
            for i in 0..widths.len() {
                let k = (i + r) % widths.len();
                let t0 = Instant::now();
                let rows = if widths[k] == 0 {
                    model.forward(&text[ctx..ctx + 1], cache.as_mut(), Logits::Last)?
                } else {
                    let seg = MixedSegment {
                        tokens: &text[ctx..ctx + widths[k]],
                        cache: cache.as_mut(),
                        want_logits: true,
                        guesses: true,
                    };
                    model.forward_mixed(&mut [seg])?.remove(0)
                };
                std::hint::black_box(rows);
                let t = t0.elapsed().as_secs_f64() * 1e3;
                cache.truncate(ctx)?;
                if r > 0 {
                    ms[k].push(t);
                }
            }
        }
        let median = |v: &Vec<f64>| {
            let mut v = v.clone();
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        for (w, v) in widths.iter().zip(&ms) {
            println!(
                "{ctx},{w},{:.2},{:.2}",
                median(v),
                median(v) / median(&ms[0])
            );
        }
    }
    Ok(())
}
