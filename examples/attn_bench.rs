//! Microbenchmark of one decode-step attention (SmolLM2-360M geometry: 5 kv heads x 3 groups,
//! head_dim 64) against a KV cache of length L, comparing K/V access strategies.
//! Usage: attn_bench [L...]
use std::time::Instant;

use candle_core::{DType, Device, Tensor};

fn time<F: FnMut() -> candle_core::Result<Tensor>>(mut f: F, iters: usize) -> f64 {
    for _ in 0..3 {
        f().unwrap();
    }
    let t = Instant::now();
    for _ in 0..iters {
        f().unwrap();
    }
    t.elapsed().as_secs_f64() * 1e6 / iters as f64
}

fn main() -> candle_core::Result<()> {
    let dev = Device::Cpu;
    let (kvh, g, d, max) = (5usize, 3usize, 64usize, 4096usize);
    let ls: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    let ls = if ls.is_empty() {
        vec![64, 512, 2048]
    } else {
        ls
    };
    println!(
        "{:>6} {:>12} {:>12} {:>12} {:>12} {:>12}",
        "L", "view us", "contig us", "kT-cache us", "qk only us", "f16 view us"
    );
    for l in ls {
        let q = Tensor::randn(0f32, 1., (kvh, g, d), &dev)?;
        let kc = Tensor::randn(0f32, 1., (kvh, max, d), &dev)?;
        let vc = Tensor::randn(0f32, 1., (kvh, max, d), &dev)?;
        let k = kc.narrow(1, 0, l)?;
        let v = vc.narrow(1, 0, l)?;
        let attend = |k: &Tensor, v: &Tensor| -> candle_core::Result<Tensor> {
            let att = (q.matmul(&k.t()?)? * 0.125)?;
            let att = candle_nn::ops::softmax_last_dim(&att)?;
            att.matmul(v)
        };
        let a = time(|| attend(&k, &v), 200);
        let b = time(|| attend(&k.contiguous()?, &v.contiguous()?), 200);
        // K stored pre-transposed (kvh, d, max): q @ kT is a plain row-major matmul
        let kt_cache = kc.transpose(1, 2)?.contiguous()?;
        let kt = kt_cache.narrow(2, 0, l)?;
        let c = time(
            || {
                let att = (q.matmul(&kt)? * 0.125)?;
                let att = candle_nn::ops::softmax_last_dim(&att)?;
                att.matmul(&v)
            },
            200,
        );
        let qk = time(|| q.matmul(&k.t()?), 200);
        let k16 = kc.to_dtype(DType::F16)?.narrow(1, 0, l)?;
        let v16 = vc.to_dtype(DType::F16)?.narrow(1, 0, l)?;
        let q16 = q.to_dtype(DType::F16)?;
        let e = time(
            || {
                let att = (q16.matmul(&k16.t()?)?.to_dtype(DType::F32)? * 0.125)?;
                let att = candle_nn::ops::softmax_last_dim(&att)?;
                att.to_dtype(DType::F16)?.matmul(&v16)
            },
            200,
        );
        println!("{l:>6} {a:>12.1} {b:>12.1} {c:>12.1} {qk:>12.1} {e:>12.1}");
    }
    Ok(())
}
