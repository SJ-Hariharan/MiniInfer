//! One weight product on the CPU, Candle's kernel vs `mininfer::packed`: `weight_bench [n k]`.
use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{Device, Module, Tensor};
use mininfer::packed::Packed;
use std::time::Instant;

fn best(reps: usize, mut f: impl FnMut()) -> f64 {
    let t = (0..reps).map(|_| {
        let t = Instant::now();
        f();
        t.elapsed().as_secs_f64()
    });
    t.fold(f64::MAX, f64::min)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<usize> = std::env::args()
        .skip(1)
        .map(|s| s.parse())
        .collect::<Result<_, _>>()?;
    let (n, k) = if a.len() == 2 {
        (a[0], a[1])
    } else {
        (2560, 1024)
    };
    let noise = |i: usize| ((i * 7 % 10_007) as f32 * 1.7).sin();
    let w = Tensor::from_vec(
        (0..n * k).map(noise).collect::<Vec<_>>(),
        (n, k),
        &Device::Cpu,
    )?;
    for t in [
        GgmlDType::Q8_0,
        GgmlDType::Q4K,
        GgmlDType::Q5K,
        GgmlDType::Q6K,
    ] {
        let p = Packed::new(&QTensor::quantize(&w, t)?)?.expect("handled format");
        let q = QMatMul::from_qtensor(QTensor::quantize(&w, t)?)?;
        for (m, reps) in [(1, 300), (128, 8)] {
            let xs: Vec<f32> = (0..m * k).map(noise).collect();
            let x = Tensor::from_vec(xs.clone(), (m, k), &Device::Cpu)?;
            let g = |s: f64| (m * n * k) as f64 / s / 1e9;
            let c = best(reps, || drop(q.forward(&x).expect("candle")));
            let o = best(reps, || drop(p.matmul(&xs)));
            println!(
                "{t:?} m={m:<4} candle {:6.1} GMAC/s   packed {:6.1} GMAC/s   {:.2}x",
                g(c),
                g(o),
                c / o
            );
        }
    }
    Ok(())
}
