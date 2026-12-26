//! The parts of a transformer layer around its weight products, for the CPU.
//!
//! Run as separate tensor operations, each of these steps allocates its result, walks through memory that no longer fits in
//! the cache, and wakes the threads once more. Here a row is normalized (or passed through the activation function) by the
//! thread that is about to quantize it for the next product, and the MLP takes [`SLICE`] rows at a time. A row's result does
//! not depend on the others, so none of this changes a bit.
#![allow(unsafe_code)] // One call of an AVX2 build, after checking for the feature.

use candle_core::{CpuStorage, InplaceOp1, Layout, Result, Tensor};

use crate::exact_attention::exp_neg;
use crate::packed::{Input, Packed};
use crate::row_matmul::with_f32;

/// Rows that go through the MLP together: few enough that the values between its products stay in the cache.
const SLICE: usize = 96;

/// `candle_nn::ops::rms_norm` of `x` (rows of `w.len()` values), the same bits.
pub(crate) fn rms_norm_rows(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = w.len();
    let one = |x: &[f32], sum: f32, out: &mut [f32]| {
        let m = (sum / n as f32 + eps).sqrt();
        for ((o, x), w) in out.iter_mut().zip(x).zip(w) {
            *o = x / m * w;
        }
    };
    // The squares are added in order. Four rows at a time hide the wait for each addition.
    let whole = x.len() / (4 * n) * (4 * n);
    let ((x4, x1), (o4, o1)) = (x.split_at(whole), out.split_at_mut(whole));
    for (x, out) in x4.chunks_exact(4 * n).zip(o4.chunks_exact_mut(4 * n)) {
        let rows: [&[f32]; 4] = std::array::from_fn(|r| &x[r * n..(r + 1) * n]);
        let mut sums = [0f32; 4];
        for (((a, b), c), d) in rows[0].iter().zip(rows[1]).zip(rows[2]).zip(rows[3]) {
            sums = [
                sums[0] + a * a,
                sums[1] + b * b,
                sums[2] + c * c,
                sums[3] + d * d,
            ];
        }
        for ((x, out), sum) in rows.into_iter().zip(out.chunks_exact_mut(n)).zip(sums) {
            one(x, sum, out);
        }
    }
    for (x, out) in x1.chunks_exact(n).zip(o1.chunks_exact_mut(n)) {
        one(x, x.iter().map(|x| x * x).sum(), out);
    }
}

/// `x * sigmoid(x)`. Written out so that it gives the same bits on every machine, which the exponential function of the
/// system's library does not.
#[inline(always)]
fn silu(x: f32) -> f32 {
    let e = exp_neg(-x.abs());
    (if x < 0.0 { x * e } else { x }) / (1.0 + e)
}

/// `silu(gate) * up`.
pub(crate) fn silu_mul(gate: &[f32], up: &[f32], out: &mut [f32]) {
    #[inline(always)]
    fn run(gate: &[f32], up: &[f32], out: &mut [f32]) {
        for ((o, g), u) in out.iter_mut().zip(gate).zip(up) {
            *o = silu(*g) * u;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if crate::exact_attention::use_avx2() {
        #[target_feature(enable = "avx2,fma")]
        fn run_avx2(gate: &[f32], up: &[f32], out: &mut [f32]) {
            run(gate, up, out)
        }
        // SAFETY: `use_avx2` checks for the features.
        return unsafe { run_avx2(gate, up, out) };
    }
    run(gate, up, out)
}

/// Changes a contiguous f32 CPU tensor where it is.
struct InPlace<F>(F);

impl<F: Fn(&mut [f32])> InplaceOp1 for InPlace<F> {
    fn name(&self) -> &'static str {
        "in-place"
    }
    fn cpu_fwd(&self, storage: &mut CpuStorage, layout: &Layout) -> Result<()> {
        let (Some((a, b)), CpuStorage::F32(x)) = (layout.contiguous_offsets(), storage) else {
            candle_core::bail!("expected contiguous f32 values")
        };
        (self.0)(&mut x[a..b]);
        Ok(())
    }
}

/// `x += y * w^T`. Nothing else may hold `x`'s values.
pub(crate) fn add_product(x: &Tensor, y: &Tensor, w: &Packed) -> Result<()> {
    let (n, k) = w.dims();
    let rows = x.elem_count() / n;
    if y.elem_count() != rows * k {
        candle_core::bail!("product: {:?} for a weight of width {k}", y.dims());
    }
    let y = y.contiguous()?;
    with_f32(&y, |y| {
        x.inplace_op1(&InPlace(|x: &mut [f32]| {
            Packed::products(&[w], rows, Input::Values(y), &mut [x], true)
        }))
    })?
}

/// The products of `rms_norm(x)` with each weight, `(rows, outputs)` values each.
pub(crate) fn norm_products(
    x: &Tensor,
    norm: &Tensor,
    eps: f32,
    ws: &[&Packed],
) -> Result<Vec<Vec<f32>>> {
    let k = norm.elem_count();
    let rows = x.elem_count() / k;
    with_f32(x, |x| {
        with_f32(norm, |norm| {
            let input =
                |r: usize, out: &mut [f32]| rms_norm_rows(&x[r * k..][..out.len()], norm, eps, out);
            let mut ys: Vec<Vec<f32>> = ws.iter().map(|w| vec![0f32; rows * w.dims().0]).collect();
            let mut outs: Vec<&mut [f32]> = ys.iter_mut().map(|y| &mut y[..]).collect();
            Packed::products(ws, rows, Input::Rows(&input), &mut outs, false);
            ys
        })
    })?
}

/// The MLP: `x += (silu(gate) * up) * down^T`, where the gate and up values are the products of `rms_norm(x)` with `gate_up`,
/// one weight that holds both or two. Nothing else may hold `x`'s values.
pub(crate) fn add_mlp(
    x: &Tensor,
    norm: &Tensor,
    eps: f32,
    gate_up: &[&Packed],
    down: &Packed,
) -> Result<()> {
    let (k, ff) = (norm.elem_count(), down.dims().1);
    let width: usize = gate_up.iter().map(|w| w.dims().0).sum();
    if width != 2 * ff || down.dims().0 != k || gate_up.iter().any(|w| w.dims().1 != k) {
        candle_core::bail!("MLP weights do not fit together");
    }
    let run = |x: &mut [f32], norm: &[f32]| {
        let mut buf = vec![0f32; SLICE.min(x.len() / k) * width];
        for x in x.chunks_mut(SLICE * k) {
            let rows = x.len() / k;
            let normed =
                |r: usize, out: &mut [f32]| rms_norm_rows(&x[r * k..][..out.len()], norm, eps, out);
            let buf = &mut buf[..rows * width];
            let mut outs: Vec<&mut [f32]> = buf.chunks_mut(rows * width / gate_up.len()).collect();
            Packed::products(gate_up, rows, Input::Rows(&normed), &mut outs, false);
            // Gate and up values of row `r`: next to each other, or in halves of the buffer.
            let (stride, up) = match gate_up.len() {
                1 => (width, ff),
                _ => (ff, rows * ff),
            };
            let buf = &*buf;
            let hidden = |r0: usize, out: &mut [f32]| {
                for (r, out) in out.chunks_exact_mut(ff).enumerate() {
                    let g = (r0 + r) * stride;
                    silu_mul(&buf[g..][..ff], &buf[g + up..][..ff], out);
                }
            };
            Packed::products(&[down], rows, Input::Rows(&hidden), &mut [x], true);
        }
    };
    with_f32(norm, |norm| {
        x.inplace_op1(&InPlace(|x: &mut [f32]| run(x, norm)))
    })?
}

/// `silu(gate) * up` for weights that are not packed.
pub(crate) fn silu_mul_tensors(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    let (g, u) = (gate.contiguous()?, up.contiguous()?);
    let mut y = vec![0f32; g.elem_count()];
    with_f32(&g, |g| with_f32(&u, |u| silu_mul(g, u, &mut y)))??;
    Tensor::from_vec(y, gate.shape(), gate.device())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn noise(seed: usize, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i * 13 + seed) as f32 * 0.7).sin() * (1 + (i * 29 + seed) % 23) as f32)
            .collect()
    }

    fn bits(x: &[f32]) -> Vec<u32> {
        x.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn norm_gives_candles_bits() {
        for (rows, n) in [(1, 64), (4, 960), (7, 128), (40, 576)] {
            let (x, w) = (noise(1, rows * n), noise(2, n));
            let mut y = vec![0f32; rows * n];
            rms_norm_rows(&x, &w, 1e-5, &mut y);
            let t = |v: Vec<f32>, s: &[usize]| Tensor::from_vec(v, s, &Device::Cpu).unwrap();
            let want = candle_nn::ops::rms_norm(&t(x, &[rows, n]), &t(w, &[n]), 1e-5).unwrap();
            let want: Vec<f32> = want.flatten_all().unwrap().to_vec1().unwrap();
            assert!(bits(&y) == bits(&want), "{rows} rows of {n}");
        }
    }

    #[test]
    fn silu_is_accurate_and_the_same_alone_and_in_a_loop() {
        let g: Vec<f32> = (-400_000..400_000).map(|i| i as f32 * 2.7e-4).collect();
        let mut y = vec![0f32; g.len()];
        silu_mul(&g, &vec![1.0; g.len()], &mut y);
        for (&g, &y) in g.iter().zip(&y) {
            let mut one = [0f32];
            silu_mul(&[std::hint::black_box(g)], &[1.0], &mut one);
            assert_eq!(one[0].to_bits(), y.to_bits());
            let want = g as f64 / (1.0 + (-g as f64).exp());
            // Below -87 the exact value is under 2e-36 and the function gives 0.
            let ok = (y as f64 - want).abs() <= 4e-7 * want.abs() || (g < -87.0 && y == 0.0);
            assert!(ok, "silu({g}) = {y}, want {want}");
        }
        assert!(silu(f32::NAN).is_nan());
        assert_eq!((silu(f32::INFINITY), silu(0.0)), (f32::INFINITY, 0.0));
    }
}
