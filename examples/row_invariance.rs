//! Probe: does a row's result depend on how many rows share the call? One line per weight format.
use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{Device, Module, Result, Tensor, D};

fn gauss(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut u = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            ((-2.0 * u().max(1e-300).ln()).sqrt() * (std::f64::consts::TAU * u()).cos()) as f32
        })
        .collect()
}

/// Rows of `f(x)` whose bits differ from `f` applied to that row alone.
fn differing(x: &Tensor, m: usize, f: &dyn Fn(&Tensor) -> Result<Tensor>) -> Result<usize> {
    let rows = x.dim(0)?;
    let mut bad = 0;
    for a in (0..rows).step_by(m) {
        let part = x.narrow(0, a, m.min(rows - a))?.contiguous()?;
        let many = f(&part)?.to_vec2::<f32>()?;
        for (i, r) in many.iter().enumerate() {
            let one = f(&part.narrow(0, i, 1)?.contiguous()?)?.to_vec2::<f32>()?;
            bad += usize::from(
                r.iter()
                    .zip(&one[0])
                    .any(|(p, q)| p.to_bits() != q.to_bits()),
            );
        }
    }
    Ok(bad)
}

fn main() -> Result<()> {
    let dev = Device::Cpu;
    let (rows, n) = (64usize, 512usize);
    for k in [960usize, 1024, 2560] {
        let w = Tensor::from_vec(gauss(7, n * k), (n, k), &dev)?;
        let x = Tensor::from_vec(gauss(11, rows * k), (rows, k), &dev)?;
        let mut line = |name: &str, f: &dyn Fn(&Tensor) -> Result<Tensor>| -> Result<()> {
            let v: Vec<String> = [2, 3, 4, 7, 8, 16, 33, 64]
                .iter()
                .map(|&m| Ok(format!("m={m}:{}", differing(&x, m, f)?)))
                .collect::<Result<_>>()?;
            println!(
                "k={k:<5}{name:<10} differing rows of {rows}: {}",
                v.join(" ")
            );
            Ok(())
        };
        for t in [
            GgmlDType::F32,
            GgmlDType::F16,
            GgmlDType::Q8_0,
            GgmlDType::Q4_0,
            GgmlDType::Q4_1,
            GgmlDType::Q5_0,
            GgmlDType::Q5_1,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
        ] {
            if k % t.block_size() != 0 {
                continue;
            }
            let q = QMatMul::from_qtensor(QTensor::quantize(&w, t)?)?;
            line(&format!("{t:?}"), &|x| q.forward(x))?;
        }
        let nw = Tensor::from_vec(gauss(3, k), k, &dev)?;
        line("rms_norm", &|x| candle_nn::ops::rms_norm(x, &nw, 1e-5))?;
        line("silu", &|x| candle_nn::ops::silu(x))?;
        line("softmax", &|x| candle_nn::ops::softmax(x, D::Minus1))?;
    }
    Ok(())
}
