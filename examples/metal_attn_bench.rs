//! Metal microbenchmark: one decode-step attention (SmolLM2 geometry: 5 kv heads x 3 groups,
//! d = 64) over a preallocated cache view of length L, grouped matmul (MiniInfer's reference
//! path) vs Candle's fused `sdpa`. Times 32 calls (one token's worth of layers) per sample,
//! synchronising the device before stopping the clock; reports the median of 30 samples.
//! Usage: metal_attn_bench [L...]   (needs `--features metal`)
use std::time::Instant;

use candle_core::{DType, Device, Tensor};

fn median_us(
    mut f: impl FnMut() -> candle_core::Result<()>,
    dev: &Device,
) -> candle_core::Result<f64> {
    for _ in 0..5 {
        f()?;
    }
    dev.synchronize()?;
    let mut v = Vec::new();
    for _ in 0..30 {
        let t = Instant::now();
        for _ in 0..32 {
            f()?;
        }
        dev.synchronize()?;
        v.push(t.elapsed().as_secs_f64() * 1e6);
    }
    v.sort_by(f64::total_cmp);
    Ok(v[v.len() / 2])
}

fn main() -> candle_core::Result<()> {
    let dev = Device::new_metal(0)?;
    let (kvh, g, d, max) = (5usize, 3usize, 64usize, 2048usize);
    let ls: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    let ls = if ls.is_empty() {
        vec![64, 1024, 1984]
    } else {
        ls
    };
    println!(
        "{:>6} {:>16} {:>16} {:>8}",
        "L", "matmul us/32", "sdpa us/32", "ratio"
    );
    let kc = Tensor::randn(0f32, 1., (kvh, max, d), &dev)?;
    let vc = Tensor::randn(0f32, 1., (kvh, max, d), &dev)?;
    let q = Tensor::randn(0f32, 1., (1, kvh * g, 1, d), &dev)?;
    for l in ls {
        let (k, v) = (kc.narrow(1, 0, l)?, vc.narrow(1, 0, l)?);
        let scale = 0.125f64;
        let mm = median_us(
            || {
                let qg = q.reshape((kvh, g, d))?;
                let att = (qg.matmul(&k.t()?)?.to_dtype(DType::F32)? * scale)?;
                let att = candle_nn::ops::softmax_last_dim(&att)?;
                att.matmul(&v)?.reshape((1, kvh * g * d))?;
                Ok(())
            },
            &dev,
        )?;
        let (k4, v4) = (k.unsqueeze(0)?, v.unsqueeze(0)?);
        let sd = median_us(
            || {
                candle_nn::ops::sdpa(&q, &k4, &v4, None, false, scale as f32, 1.0)?
                    .reshape((1, kvh * g * d))?;
                Ok(())
            },
            &dev,
        )?;
        println!("{l:>6} {mm:>16.0} {sd:>16.0} {:>8.2}", mm / sd);
    }
    Ok(())
}
