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
}
