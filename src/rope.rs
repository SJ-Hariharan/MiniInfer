//! Rotary position embedding on the CPU, without a second thread pool.
//!
//! Candle's `rope_i` splits steps of two or more tokens over rayon's threads. The matrix products run on Candle's other pool,
//! whose threads keep spinning for a moment after each product. So the two compete for the cores, twice per layer, for work that
//! takes microseconds: about 5 ms per step on an M1 with SmolLM2-360M, half the time of a whole decode step. Here small steps
//! run on the calling thread and large ones on the pool that is awake. The arithmetic is Candle's, so are the bits.

use std::sync::OnceLock;

use candle_core::{DType, Result, Tensor};

use crate::row_matmul::with_f32;

/// Values that the calling thread rotates sooner than others could help.
const ALONE: usize = 1 << 16;

/// `candle_nn::rotary_emb::rope_i`: `x` is `(b, heads, s, d)`, `cos` and `sin` are `(s, d / 2)`.
pub fn rope_i(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (b, h, s, d) = x.dims4()?;
    let fits = |t: &Tensor| t.dims() == [s, d / 2] && t.dtype() == DType::F32 && t.is_contiguous();
    let ours = x.device().is_cpu() && x.dtype() == DType::F32 && x.is_contiguous();
    if !ours || !fits(cos) || !fits(sin) || d % 2 != 0 {
        return candle_nn::rotary_emb::rope_i(x, cos, sin);
    }
    let y = with_f32(x, |x| {
        with_f32(cos, |cos| with_f32(sin, |sin| rotate(x, cos, sin, s * d)))
    })????;
    Tensor::from_vec(y, (b, h, s, d), x.device())
}

/// The heads of `x`, `(1, s, n * d)`, one after the other: `(1, n, s, d)`, rotated by `(cos, sin)` if given. What
/// `reshape`, `transpose`, `contiguous` and [`rope_i`] do in four passes; the bits are the same.
pub fn split_heads(
    x: &Tensor,
    n: usize,
    d: usize,
    rotation: Option<(&Tensor, &Tensor)>,
) -> Result<Tensor> {
    let (one, s, _) = x.dims3()?;
    let fits = |t: &Tensor| t.dims() == [s, d / 2] && t.dtype() == DType::F32 && t.is_contiguous();
    let ours = x.device().is_cpu() && x.dtype() == DType::F32 && one == 1;
    if !ours || !d.is_multiple_of(2) || !rotation.is_none_or(|(cos, sin)| fits(cos) && fits(sin)) {
        let x = x.reshape((one, s, n, d))?.transpose(1, 2)?;
        return match rotation {
            Some((cos, sin)) => rope_i(&x.contiguous()?, cos, sin),
            None => Ok(x),
        };
    }
    let values = |t: Option<&Tensor>| t.map_or(Ok(Vec::new()), |t| with_f32(t, <[f32]>::to_vec));
    let (cos, sin) = (
        values(rotation.map(|r| r.0))?,
        values(rotation.map(|r| r.1))?,
    );
    let (storage, layout) = x.storage_and_layout();
    let candle_core::Storage::Cpu(data) = &*storage else {
        candle_core::bail!("expected a CPU tensor")
    };
    // Rows of a fused product: `n * d` values every `stride`.
    let (stride, dims) = (layout.stride()[1], layout.dims());
    if layout.stride()[2] != 1 || dims[2] != n * d {
        candle_core::bail!("split_heads: {n} heads of {d} from {dims:?}");
    }
    let x = &data.as_slice::<f32>()?[layout.start_offset()..];
    // At most this many rows of one head per work item.
    const ROWS: usize = 64;
    let mut out = vec![0f32; n * s * d];
    let one = |h: usize, i0: usize, out: &mut [f32]| {
        for (i, out) in (i0..).zip(out.chunks_exact_mut(d)) {
            let x = &x[i * stride + h * d..][..d];
            if rotation.is_none() {
                out.copy_from_slice(x);
                continue;
            }
            let (cos, sin) = (&cos[i * d / 2..][..d / 2], &sin[i * d / 2..][..d / 2]);
            let pairs = out
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(x.as_chunks::<2>().0);
            for ((o, x), (c, s)) in pairs.zip(cos.iter().zip(sin)) {
                *o = [x[0] * c - x[1] * s, x[0] * s + x[1] * c];
            }
        }
    };
    let parts = (out.chunks_mut(s * d).enumerate()).flat_map(|(h, out)| {
        (0..)
            .step_by(ROWS)
            .zip(out.chunks_mut(ROWS * d))
            .map(move |x| (h, x))
    });
    if n * s * d <= ALONE {
        parts.for_each(|(h, (i0, out))| one(h, i0, out));
    } else {
        let parts: Vec<_> = parts.map(std::sync::Mutex::new).collect();
        candle_core::utils::barrier_pool().execute_chunked(parts.len(), |range| {
            for p in &parts[range] {
                let (h, (i0, out)) = &mut *p.lock().expect("no panic while locked");
                one(*h, *i0, out);
            }
        });
    }
    Tensor::from_vec(out, (1, n, s, d), &candle_core::Device::Cpu)
}

/// Rotates every pair of neighbours in each head of `head` values.
fn rotate(x: &[f32], cos: &[f32], sin: &[f32], head: usize) -> Result<Vec<f32>> {
    let one = |x: &[f32], y: &mut Vec<f32>| {
        for ((x, c), s) in x.as_chunks::<2>().0.iter().zip(cos).zip(sin) {
            y.extend([x[0] * c - x[1] * s, x[0] * s + x[1] * c]);
        }
    };
    let mut y = Vec::with_capacity(x.len());
    if x.len() <= ALONE {
        x.chunks_exact(head).for_each(|x| one(x, &mut y));
        return Ok(y);
    }
    let heads: Vec<OnceLock<Vec<f32>>> = (0..x.len() / head).map(|_| OnceLock::new()).collect();
    candle_core::utils::barrier_pool().execute_chunked(heads.len(), |range| {
        for i in range {
            let mut y = Vec::with_capacity(head);
            one(&x[i * head..(i + 1) * head], &mut y);
            let _ = heads[i].set(y);
        }
    });
    for h in heads {
        let h = h.into_inner();
        y.extend(h.ok_or_else(|| candle_core::Error::Msg("rope: a head is missing".into()))?);
    }
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn gives_candles_bits() {
        let cpu = Device::Cpu;
        for (b, h, s, d) in [
            (1, 15, 1, 64),
            (1, 5, 4, 64),
            (2, 3, 7, 34),
            (1, 9, 300, 64),
        ] {
            let t = |shape: (usize, usize), k: f32| {
                let v: Vec<f32> = (0..shape.0 * shape.1)
                    .map(|i| (i as f32 * k).sin())
                    .collect();
                Tensor::from_vec(v, shape, &cpu).unwrap()
            };
            let x = t((b * h, s * d), 0.37).reshape((b, h, s, d)).unwrap();
            let (cos, sin) = (t((s, d / 2), 0.11), t((s, d / 2), 0.23));
            let bits = |t: Tensor| -> Vec<u32> {
                let v: Vec<f32> = t.flatten_all().unwrap().to_vec1().unwrap();
                v.iter().map(|x| x.to_bits()).collect()
            };
            let ours = rope_i(&x, &cos, &sin).unwrap();
            assert_eq!(ours.dims(), x.dims());
            let candle = candle_nn::rotary_emb::rope_i(&x, &cos, &sin).unwrap();
            assert!(bits(ours) == bits(candle), "{:?}", x.dims());
        }
    }

    #[test]
    fn heads_split_in_one_pass_give_the_same_bits() {
        let cpu = Device::Cpu;
        for (n, s, d) in [(3, 1, 64), (5, 70, 34), (9, 300, 64)] {
            // K of a fused product: columns 10.. of wider rows.
            let wide: Vec<f32> = (0..s * (n * d + 17)).map(|i| (i as f32).sin()).collect();
            let wide = Tensor::from_vec(wide, (1, s, n * d + 17), &cpu).unwrap();
            let x = wide.narrow(2, 10, n * d).unwrap();
            let t = |k: f32| {
                let v: Vec<f32> = (0..s * d / 2).map(|i| (i as f32 * k).sin()).collect();
                Tensor::from_vec(v, (s, d / 2), &cpu).unwrap()
            };
            let (cos, sin) = (t(0.11), t(0.23));
            let heads = x.reshape((1, s, n, d)).unwrap();
            let heads = heads.transpose(1, 2).unwrap().contiguous().unwrap();
            let rotated = candle_nn::rotary_emb::rope_i(&heads, &cos, &sin).unwrap();
            for (rotation, want) in [(None, heads), (Some((&cos, &sin)), rotated)] {
                let got = split_heads(&x, n, d, rotation).unwrap();
                assert_eq!(got.dims(), want.dims());
                let bits = |t: &Tensor| -> Vec<u32> {
                    let v: Vec<f32> = t.flatten_all().unwrap().to_vec1().unwrap();
                    v.iter().map(|x| x.to_bits()).collect()
                };
                assert!(bits(&got) == bits(&want), "{n} heads, {s} rows of {d}");
            }
        }
    }
}
