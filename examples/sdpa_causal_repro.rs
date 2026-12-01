//! Minimal reproduction of a causal-masking bug in Candle 0.11.1's Metal SDPA "full" kernel
//! (`candle_nn::ops::sdpa(q, k, v, None, do_causal = true, ..)` with q_len > 1).
//!
//! For each (q_len, k_len) it runs the fused kernel and an independent CPU reference
//! (explicit bottom-right-aligned causal mask: query i may see keys 0..=k_len - q_len + i),
//! and prints the max |difference|. Inputs are random f32, 1 batch, 4 query heads, 4 KV heads,
//! head_dim 64 (tile BQ = BK = 32). Only MiniInfer-independent Candle APIs are used.
//!
//!     cargo run --release --features metal --example sdpa_causal_repro
//!
//! On non-Metal builds it exits with a message.

#[cfg(not(feature = "metal"))]
fn main() {
    eprintln!("this reproduction needs `--features metal` on Apple silicon");
}

#[cfg(feature = "metal")]
fn main() -> candle_core::Result<()> {
    use candle_core::{DType, Device, Tensor, D};

    let metal = Device::new_metal(0)?;
    let (h, d) = (4usize, 64usize);
    let scale = 1.0 / (d as f64).sqrt();

    // Independent reference on the CPU: softmax(q k^T * scale + mask) v.
    let reference = |q: &Tensor, k: &Tensor, v: &Tensor, ql: usize, kl: usize| {
        let off = kl - ql;
        let mask: Vec<f32> = (0..ql)
            .flat_map(|i| (0..kl).map(move |j| if j > off + i { f32::NEG_INFINITY } else { 0.0 }))
            .collect();
        let mask = Tensor::from_vec(mask, (ql, kl), &Device::Cpu)?;
        let att = (q.matmul(&k.t()?)? * scale)?.broadcast_add(&mask)?;
        candle_nn::ops::softmax_last_dim(&att)?.matmul(v)
    };

    println!("q_len k_len  max|fused - reference|  status");
    let mut bad = 0;
    let mut cases = 0;
    for &kl in &[64usize, 96, 100, 128, 800] {
        for &ql in &[2usize, 7, 17, 31, 32, 33, 34, 63, 64, 65] {
            if ql > kl {
                continue;
            }
            let q = Tensor::randn(0f32, 1.0, (1, h, ql, d), &Device::Cpu)?;
            let k = Tensor::randn(0f32, 1.0, (1, h, kl, d), &Device::Cpu)?;
            let v = Tensor::randn(0f32, 1.0, (1, h, kl, d), &Device::Cpu)?;
            let want = reference(&q, &k, &v, ql, kl)?;
            let got = candle_nn::ops::sdpa(
                &q.to_device(&metal)?,
                &k.to_device(&metal)?,
                &v.to_device(&metal)?,
                None,
                true,
                scale as f32,
                1.0,
            )?
            .to_device(&Device::Cpu)?;
            let err = (got - want)?
                .abs()?
                .flatten_all()?
                .max(D::Minus1)?
                .to_dtype(DType::F32)?
                .to_scalar::<f32>()?;
            let ok = err.is_finite() && err < 1e-3;
            cases += 1;
            bad += usize::from(!ok);
            println!(
                "{ql:>5} {kl:>5}  {err:>22.3e}  {}",
                if ok { "ok" } else { "WRONG" }
            );
        }
    }
    println!("{bad} of {cases} shapes wrong");
    Ok(())
}
