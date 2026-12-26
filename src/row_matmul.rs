//! Weight products `y = x * W^T` on the CPU whose rows do not depend on which rows share the call,
//! so a token gets the same bits in a prefill chunk of any size, a decode step or a batch.
//!
//! * **Q8_0, Q4_K, Q5_K, Q6_K** run [`crate::packed`] where the CPU has a SIMD kernel for it.
//!
//! Most of Candle 0.11.1's kernels already have the property. The exceptions handled here:
//!
//! * **Q5_K, Q6_K on aarch64** (only where [`crate::packed`] is not used): the 4-row tile rounds twice per block (`vmlaq_f32`), the one-row
//!   kernel once (`vfmaq_f32`), and rows past the last multiple of 4 take the latter. The input is
//!   padded to whole tiles, so every row takes the tile.
//! * **F32, F16 (dequantized) weights**: `gemm` picks its kernel by matrix size. [`dense`] computes
//!   each output as the same fixed dot product.
//!
//! [`is_row_invariant`] checks the property on the running machine.

use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{DType, Module, Result, Tensor, D};

use crate::exact_attention::{dots, fma, J, R};
use crate::packed::Packed;

/// A 2-D weight in the form its products use.
pub enum Weight {
    Candle(QMatMul),
    Packed(Box<Packed>),
}

impl Weight {
    /// Packs CPU weights [`Packed`] handles (the GGUF copy is dropped), else keeps Candle's form.
    pub fn new(t: QTensor) -> Result<Self> {
        if t.device().is_cpu() && Packed::available() {
            if let Some(p) = Packed::new(&t)? {
                return Ok(Weight::Packed(Box::new(p)));
            }
        }
        Ok(Weight::Candle(QMatMul::from_qtensor(t)?))
    }

    /// The quantized tensor, unless the weight is packed or dequantized.
    pub fn qtensor(&self) -> Option<&std::sync::Arc<QTensor>> {
        match self {
            Weight::Candle(QMatMul::QTensor(q)) => Some(q),
            _ => None,
        }
    }

    /// The packed weight, if it is one.
    pub(crate) fn packed(&self) -> Option<&Packed> {
        match self {
            Weight::Packed(p) => Some(p),
            Weight::Candle(_) => None,
        }
    }

    /// Name of the stored format.
    pub fn format(&self) -> String {
        match self {
            Weight::Packed(p) => format!("{:?} (packed)", p.dtype()),
            Weight::Candle(QMatMul::QTensor(q)) => format!("{:?}", q.dtype()),
            Weight::Candle(QMatMul::Tensor(t) | QMatMul::TensorF16(t)) => {
                format!("{:?}", t.dtype())
            }
        }
    }

    /// Output columns.
    pub fn outputs(&self) -> usize {
        match self {
            Weight::Packed(p) => p.dims().0,
            Weight::Candle(QMatMul::QTensor(q)) => q.shape().dims()[0],
            Weight::Candle(QMatMul::Tensor(t) | QMatMul::TensorF16(t)) => t.dims()[0],
        }
    }

    pub fn elements(&self) -> usize {
        match self {
            Weight::Packed(p) => p.dims().0 * p.dims().1,
            Weight::Candle(QMatMul::QTensor(q)) => q.shape().elem_count(),
            Weight::Candle(QMatMul::Tensor(t) | QMatMul::TensorF16(t)) => t.elem_count(),
        }
    }

    /// Rows `ids` of the weight, dequantized: token embeddings when it is the tied output head.
    pub fn embedding(&self, ids: &Tensor) -> Result<Tensor> {
        match self {
            Weight::Packed(p) => {
                let (n, k) = p.dims();
                let ids: Vec<u32> = ids.to_vec1()?;
                let mut x = vec![0f32; ids.len() * k];
                for (&id, x) in ids.iter().zip(x.chunks_exact_mut(k)) {
                    if id as usize >= n {
                        candle_core::bail!("embedding id {id} out of range ({n})");
                    }
                    p.row(id as usize, x);
                }
                Tensor::from_vec(x, (ids.len(), k), &candle_core::Device::Cpu)
            }
            Weight::Candle(QMatMul::QTensor(q)) => q.embedding(ids),
            Weight::Candle(QMatMul::Tensor(t) | QMatMul::TensorF16(t)) => t.index_select(ids, 0),
        }
    }
}

/// [`matmul`] for several weights with the same input.
pub fn matmul_all<const N: usize>(ws: [&Weight; N], x: &Tensor) -> Result<[Tensor; N]> {
    let packed: Vec<&Packed> = ws
        .iter()
        .filter_map(|w| match w {
            Weight::Packed(p) => Some(&**p),
            _ => None,
        })
        .collect();
    let ys: Vec<Tensor> = if packed.len() == N && N > 0 {
        let k = packed[0].dims().1;
        if x.dim(D::Minus1)? != k || packed.iter().any(|p| p.dims().1 != k) {
            candle_core::bail!("matmul: x {:?} for weights of width {k}", x.dims());
        }
        let ys = with_f32(&x.contiguous()?, |x| Packed::matmul_all(&packed, x))?;
        ys.into_iter()
            .zip(&packed)
            .map(|(y, p)| {
                let mut shape = x.dims().to_vec();
                *shape.last_mut().expect("rank >= 1") = p.dims().0;
                Tensor::from_vec(y, shape, x.device())
            })
            .collect::<Result<_>>()?
    } else {
        ws.iter().map(|w| matmul(w, x)).collect::<Result<_>>()?
    };
    Ok(ys.try_into().expect("one output per weight"))
}

/// `w.forward(x)` with rows independent of each other (CPU; other devices run Candle's product).
pub fn matmul(w: &Weight, x: &Tensor) -> Result<Tensor> {
    let w = match w {
        Weight::Packed(_) => {
            let [y] = matmul_all([w], x)?;
            return Ok(y);
        }
        Weight::Candle(w) => w,
    };
    if !x.device().is_cpu() {
        return w.forward(x);
    }
    match w {
        QMatMul::QTensor(q)
            if cfg!(target_arch = "aarch64")
                && matches!(q.dtype(), GgmlDType::Q5K | GgmlDType::Q6K) =>
        {
            in_whole_tiles(w, x)
        }
        QMatMul::Tensor(w) if w.dtype() == DType::F32 && x.dtype() == DType::F32 => dense(w, x),
        _ => w.forward(x),
    }
}

/// `w.forward` on `x` padded to a multiple of 4 rows with copies of its last row.
fn in_whole_tiles(w: &QMatMul, x: &Tensor) -> Result<Tensor> {
    let k = x.dim(D::Minus1)?;
    let m = x.elem_count() / k;
    let pad = m.next_multiple_of(4) - m;
    if pad == 0 {
        return w.forward(x);
    }
    let rows = x.reshape((m, k))?;
    let last = rows.narrow(0, m - 1, 1)?.expand((pad, k))?;
    let y = w.forward(&Tensor::cat(&[&rows, &last], 0)?)?;
    let mut shape = x.dims().to_vec();
    *shape.last_mut().expect("rank >= 1") = y.dim(1)?;
    y.narrow(0, 0, m)?.contiguous()?.reshape(shape)
}

/// `x (.., k) * w^T` for f32 `w (n, k)`; see [`dense_rows`].
fn dense(w: &Tensor, x: &Tensor) -> Result<Tensor> {
    let (n, k) = w.dims2()?;
    if x.dim(D::Minus1)? != k {
        candle_core::bail!("matmul: x {:?}, w {:?}", x.dims(), w.dims());
    }
    let (w, x) = (w.contiguous()?, x.contiguous()?);
    let mut y = vec![0f32; x.elem_count() / k * n];
    with_f32(&w, |w| with_f32(&x, |x| dense_rows(w, x, k, &mut y)))??;
    let mut shape = x.dims().to_vec();
    *shape.last_mut().expect("rank >= 1") = n;
    Tensor::from_vec(y, shape, x.device())
}

/// The values of a contiguous f32 CPU tensor, borrowed.
pub(crate) fn with_f32<T>(t: &Tensor, f: impl FnOnce(&[f32]) -> T) -> Result<T> {
    let (s, l) = t.storage_and_layout();
    match &*s {
        candle_core::Storage::Cpu(c) => {
            let o = l.start_offset();
            Ok(f(&c.as_slice::<f32>()?[o..o + t.elem_count()]))
        }
        _ => candle_core::bail!("expected a CPU tensor"),
    }
}

/// `y[i][j]` = dot product of row `i` of `x` and row `j` of `w` (both `.. x k`): 8 lanes over the
/// whole 8s, then the remaining elements in order. Grouping rows only interleaves these sums.
fn dense_rows(w: &[f32], x: &[f32], k: usize, y: &mut [f32]) {
    const ROWS: usize = 4 * R;
    const COLS: usize = 16 * J;
    let (m, n) = (x.len() / k, w.len() / k);
    let (items_m, items_n) = (m.div_ceil(ROWS), n.div_ceil(COLS));
    let blocks: Vec<std::sync::OnceLock<Vec<f32>>> =
        (0..items_m * items_n).map(|_| Default::default()).collect();
    candle_core::utils::barrier_pool().execute_chunked(blocks.len(), |range| {
        for item in range {
            let (i0, j0) = (item / items_n * ROWS, item % items_n * COLS);
            let x = &x[i0 * k..(i0 + ROWS).min(m) * k];
            let w = &w[j0 * k..(j0 + COLS).min(n) * k];
            let _ = blocks[item].set(dense_block(w, x, k));
        }
    });
    for (item, b) in blocks.iter().enumerate() {
        let (i0, j0) = (item / items_n * ROWS, item % items_n * COLS);
        let cols = COLS.min(n - j0);
        for (r, row) in b
            .get()
            .expect("every item runs")
            .chunks_exact(cols)
            .enumerate()
        {
            y[(i0 + r) * n + j0..][..cols].copy_from_slice(row);
        }
    }
}

/// One block of [`dense_rows`].
fn dense_block(w: &[f32], x: &[f32], k: usize) -> Vec<f32> {
    #[cfg(target_arch = "x86_64")]
    if crate::exact_attention::use_avx2() {
        #[target_feature(enable = "avx2,fma")]
        fn dense_block_avx2(w: &[f32], x: &[f32], k: usize) -> Vec<f32> {
            dense_block_in::<true>(w, x, k)
        }
        // SAFETY: `use_avx2` checks for the features.
        #[allow(unsafe_code)]
        return unsafe { dense_block_avx2(w, x, k) };
    }
    dense_block_in::<false>(w, x, k)
}

#[inline(always)]
fn dense_block_in<const AVX2: bool>(w: &[f32], x: &[f32], k: usize) -> Vec<f32> {
    let (m, n, dp) = (x.len() / k, w.len() / k, k - k % 8);
    let xr = |i: usize| &x[i * k..(i + 1) * k];
    let wr = |j: usize| &w[j * k..(j + 1) * k];
    let mut out = vec![0f32; m * n];
    let mut put = |i: usize, j: usize, s: f32| {
        let tail = xr(i)[dp..].iter().zip(&wr(j)[dp..]);
        out[i * n + j] = tail.fold(s, |s, (&a, &b)| fma(a, b, s));
    };
    for i0 in (0..m).step_by(R) {
        for j0 in (0..n).step_by(J) {
            if i0 + R <= m && j0 + J <= n {
                let xs = std::array::from_fn(|r| xr(i0 + r));
                let d = dots::<AVX2, R, J>(xs, std::array::from_fn(|c| wr(j0 + c)), dp);
                for (r, d) in d.iter().enumerate() {
                    d.iter()
                        .enumerate()
                        .for_each(|(c, &s)| put(i0 + r, j0 + c, s));
                }
                continue;
            }
            for i in i0..(i0 + R).min(m) {
                if j0 + J <= n {
                    let [d] = dots::<AVX2, 1, J>([xr(i)], std::array::from_fn(|c| wr(j0 + c)), dp);
                    d.iter().enumerate().for_each(|(c, &s)| put(i, j0 + c, s));
                } else {
                    for j in j0..n {
                        put(i, j, dots::<AVX2, 1, 1>([xr(i)], [wr(j)], dp)[0][0]);
                    }
                }
            }
        }
    }
    out
}

/// Whether each row of `w`'s product is the same bits alone, at any place in a 4-row tile, and in a
/// longer call. 65 synthetic rows: Candle switches kernels at 4 rows, and for AMX at 32.
pub fn is_row_invariant(w: &Weight) -> Result<bool> {
    let (k, dev) = match w {
        Weight::Packed(p) => (p.dims().1, candle_core::Device::Cpu),
        Weight::Candle(QMatMul::QTensor(q)) => (q.shape().dims2()?.1, q.device()),
        Weight::Candle(QMatMul::Tensor(t) | QMatMul::TensorF16(t)) => {
            (t.dims2()?.1, t.device().clone())
        }
    };
    const M: usize = 65;
    let x: Vec<f32> = (0..M * k)
        .map(|i| ((i * i % 7919) as f32 * 0.37).sin() * (1.0 + (i % 13) as f32))
        .collect();
    let x = Tensor::from_vec(x, (M, k), &dev)?;
    let rows = |a: usize, m: usize| -> Result<Vec<u32>> {
        let y = matmul(w, &x.narrow(0, a, m)?.contiguous()?)?.flatten_all()?;
        Ok(y.to_dtype(DType::F32)?
            .to_vec1::<f32>()?
            .iter()
            .map(|v| v.to_bits())
            .collect())
    };
    let alone = (0..M)
        .map(|i| rows(i, 1))
        .collect::<Result<Vec<_>>>()?
        .concat();
    let n = alone.len() / M;
    for (a, m) in [
        (0, M),
        (0, 32),
        (7, 33),
        (0, 9),
        (0, 8),
        (1, 8),
        (0, 4),
        (3, 5),
        (5, 3),
        (2, 2),
    ] {
        if rows(a, m)? != alone[a * n..(a + m) * n] {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    fn noise(seed: usize, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| ((i + seed) as f32 * 1.7).sin() * ((i * 31 + seed) % 17) as f32 * 0.1)
            .collect()
    }

    #[test]
    fn every_weight_format_is_row_invariant() {
        use GgmlDType::*;
        // widths Candle's tiled kernels take, and ones they refuse
        for n in [64usize, 50] {
            let w = Tensor::from_vec(noise(3, n * 512), (n, 512), &Device::Cpu).unwrap();
            for t in [F32, F16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4K, Q5K, Q6K] {
                let q = || QTensor::quantize(&w, t).unwrap();
                let candle = Weight::Candle(QMatMul::from_qtensor(q()).unwrap());
                let used = Weight::new(q()).unwrap();
                assert!(is_row_invariant(&used).unwrap(), "{t:?} n={n}");
                // Candle's own kernels depend on the number of rows with Q6_K on AVX2 and with Q4_K
                // on i8mm. CPUs with those always take the packed form, so its own form only has
                // to pass on the others.
                #[cfg(target_arch = "aarch64")]
                let newer = std::arch::is_aarch64_feature_detected!("i8mm");
                #[cfg(not(target_arch = "aarch64"))]
                let newer = true;
                if newer && matches!(used, Weight::Packed(_)) {
                    continue;
                }
                assert!(
                    is_row_invariant(&candle).unwrap(),
                    "{t:?} n={n}, Candle's form"
                );
            }
        }
    }

    #[test]
    fn dense_product_matches_f64() {
        for (m, n, k) in [(1, 1, 5), (3, 50, 17), (21, 100, 64), (5, 7, 96)] {
            let (x, w) = (noise(1, m * k), noise(2, n * k));
            let mut y = vec![0f32; m * n];
            dense_rows(&w, &x, k, &mut y);
            for i in 0..m {
                for j in 0..n {
                    let want: f64 = (0..k)
                        .map(|e| x[i * k + e] as f64 * w[j * k + e] as f64)
                        .sum();
                    assert!(
                        (y[i * n + j] as f64 - want).abs() < 1e-5 * (1.0 + want.abs()),
                        "{m} {n} {k}: {i} {j}"
                    );
                }
            }
        }
    }
}
