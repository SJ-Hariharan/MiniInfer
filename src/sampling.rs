//! Token selection. Greedy is the default and the only mode used for correctness tests and
//! benchmarks; temperature / top-p sampling uses a seeded PRNG so runs are reproducible.

use std::sync::Arc;

use crate::error::{MiError, Result};
use crate::json::{Json, Tokens};
use candle_core::Tensor;

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct SamplingParams {
    /// 0.0 means greedy (argmax).
    pub temperature: f32,
    /// Nucleus threshold in (0, 1]; 1.0 disables it.
    pub top_p: f32,
    /// Sample only from the `top_k` most likely tokens; 0 disables it. Applied before `top_p`.
    pub top_k: usize,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            seed: 42,
        }
    }
}

pub struct Sampler {
    params: SamplingParams,
    state: u64,
    /// The answer must be a JSON document; it is at this place now.
    json: Option<(Arc<Tokens>, Json)>,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        Self {
            params,
            state: params.seed.max(1),
            json: None,
        }
    }

    /// Chooses only tokens that keep the answer a document that `from` can go on to, and ends it when it is complete.
    pub fn json(mut self, tokens: Arc<Tokens>, from: Json) -> Self {
        self.json = Some((tokens, from));
        self
    }

    fn next_f32(&mut self) -> f32 {
        // xorshift64*
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        let r = self.state.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (r >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Always the token with the largest logit: the only mode the CUDA device-resident decode supports.
    pub fn is_greedy(&self) -> bool {
        self.params.temperature <= 0.0 && self.json.is_none()
    }

    /// Pick the next token from a `(vocab,)` logits tensor. Logits containing NaN or +inf,
    /// or with no finite value at all, are an error: picking a token from them would hide a
    /// numerical failure upstream (argmax over NaN silently returns index 0).
    pub fn sample(&mut self, logits: &Tensor) -> Result<u32> {
        let mut logits: Vec<f32> = logits.to_dtype(candle_core::DType::F32)?.to_vec1()?;
        check_logits(&logits)?;
        if let Some((tokens, at)) = &self.json {
            // Mostly the model's choice is fine, and the rest of the vocabulary need not be looked at.
            let fine = self.params.temperature <= 0.0 && tokens.next(at, argmax(&logits)).is_some();
            if !fine {
                tokens.mask(at, &mut logits)?;
            }
        }
        let id = self.sample_slice(&logits);
        if let Some((tokens, at)) = &mut self.json {
            *at = tokens.next(at, id).ok_or_else(|| {
                MiError::Numerical(format!(
                    "token {id} was chosen, but cannot continue the JSON"
                ))
            })?;
        }
        Ok(id)
    }

    pub fn sample_slice(&mut self, logits: &[f32]) -> u32 {
        if self.params.temperature <= 0.0 {
            return argmax(logits);
        }
        let t = self.params.temperature;
        let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| (i as u32, ((l - m) / t).exp()))
            .collect();
        let k = self.params.top_k;
        if k > 0 || self.params.top_p < 1.0 {
            probs.sort_by(|a, b| b.1.total_cmp(&a.1));
        }
        if k > 0 {
            probs.truncate(k);
        }
        let sum: f32 = probs.iter().map(|p| p.1).sum();
        probs.iter_mut().for_each(|p| p.1 /= sum);
        if self.params.top_p < 1.0 {
            let mut acc = 0.0;
            let mut keep = probs.len();
            for (i, p) in probs.iter().enumerate() {
                acc += p.1;
                if acc >= self.params.top_p {
                    keep = i + 1;
                    break;
                }
            }
            probs.truncate(keep);
            let s: f32 = probs.iter().map(|p| p.1).sum();
            probs.iter_mut().for_each(|p| p.1 /= s);
        }
        pick(&probs, self.next_f32())
    }
}

/// The token at `r` (0 to 1) on the line on which every token takes up as much room as it is likely.
fn pick(probs: &[(u32, f32)], r: f32) -> u32 {
    let mut acc = 0.0;
    for &(id, p) in probs {
        acc += p;
        if r < acc {
            return id;
        }
    }
    // The sum was rounded to less than `r`. An impossible token is not the answer to that.
    let last = probs.iter().rev().find(|p| p.1 > 0.0);
    last.or(probs.last()).map_or(0, |p| p.0)
}

/// Rejects logits that cannot define a distribution: any NaN or +inf, or no finite entry.
/// (`-inf` entries are legitimate masked tokens.)
pub fn check_logits(v: &[f32]) -> Result<()> {
    if let Some(i) = v.iter().position(|x| x.is_nan() || *x == f32::INFINITY) {
        return Err(MiError::Numerical(format!(
            "logit {i} is {} (of {} logits)",
            v[i],
            v.len()
        )));
    }
    if !v.iter().any(|x| x.is_finite()) {
        return Err(MiError::Numerical(format!(
            "no finite logit among {} values",
            v.len()
        )));
    }
    Ok(())
}

/// Index of the maximum; ties resolve to the lowest index (deterministic).
pub fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_finite_logits_are_rejected_not_sampled() {
        // Regression: argmax over [NaN, ...] returned 0 and generation went on silently.
        let mut s = Sampler::new(SamplingParams::default());
        let t = |v: &[f32]| Tensor::new(v, &candle_core::Device::Cpu).unwrap();
        assert!(s.sample(&t(&[f32::NAN, 1.0, 2.0])).is_err());
        assert!(s.sample(&t(&[0.0, f32::INFINITY])).is_err());
        assert!(s.sample(&t(&[f32::NEG_INFINITY; 3])).is_err());
        assert_eq!(s.sample(&t(&[f32::NEG_INFINITY, 0.5, 0.1])).unwrap(), 1);
    }

    #[test]
    fn greedy_is_argmax_with_lowest_tie() {
        let mut s = Sampler::new(SamplingParams::default());
        assert_eq!(s.sample_slice(&[0.1, 3.0, -1.0, 3.0]), 1);
    }

    #[test]
    fn seeded_sampling_is_reproducible_and_respects_top_p() {
        let p = SamplingParams {
            temperature: 1.0,
            top_p: 0.5,
            top_k: 0,
            seed: 7,
        };
        let logits = [5.0, 4.9, 0.0, -2.0];
        let a: Vec<u32> = {
            let mut s = Sampler::new(p);
            (0..50).map(|_| s.sample_slice(&logits)).collect()
        };
        let b: Vec<u32> = {
            let mut s = Sampler::new(p);
            (0..50).map(|_| s.sample_slice(&logits)).collect()
        };
        assert_eq!(a, b);
        assert!(
            a.iter().all(|&t| t <= 1),
            "top-p 0.5 keeps only the two leading tokens"
        );
    }

    #[test]
    fn an_impossible_token_is_never_picked() {
        let probs = [(0, 0.5), (1, 0.499_999_9), (2, 0.0), (3, 0.0)];
        assert_eq!(pick(&probs, 0.2), 0);
        assert_eq!(pick(&probs, 0.6), 1);
        assert_eq!(pick(&probs, 1.0 - f32::EPSILON / 2.0), 1);
    }

    #[test]
    fn top_k_keeps_the_k_most_likely_tokens_wherever_they_are() {
        let mut s = Sampler::new(SamplingParams {
            temperature: 5.0,
            top_k: 2,
            ..Default::default()
        });
        let mut seen = [0; 4];
        for _ in 0..200 {
            seen[s.sample_slice(&[0.0, 4.0, 1.0, 4.5]) as usize] += 1;
        }
        assert_eq!((seen[0], seen[2]), (0, 0));
        assert!(seen[1] > 0 && seen[3] > 0);
    }
}
