//! Perplexity evaluation, following llama.cpp's `llama-perplexity` method so the two runtimes
//! can be compared on the same GGUF and text:
//! - the whole text is tokenized once, with a leading BOS when llama.cpp's tokenizer would add
//!   one (the caller decides; see `add_bos_token` in main.rs), and BOS then also replaces the
//!   first token of every chunk, as llama.cpp does;
//! - the tokens are cut into `n_chunk = len / n_ctx` non-overlapping chunks (the remainder is
//!   dropped); each chunk is evaluated from an empty KV cache;
//! - only the second half is scored: logits at positions `n_ctx/2 .. n_ctx-2` predict tokens
//!   `n_ctx/2 + 1 .. n_ctx-1`, i.e. `n_ctx - 1 - n_ctx/2` tokens per chunk;
//! - PPL = exp(mean NLL); uncertainty = PPL * sqrt(var(NLL) / (count - 1)) (llama.cpp's estimate).

use candle_core::{DType, Device, D};
use serde::Serialize;

use crate::error::{MiError, Result};
use crate::kv_cache::{build_cache, CacheKind, KvCache};
use crate::model::{LlamaModel, Logits};

#[derive(Debug, Clone, Serialize)]
pub struct PplReport {
    pub n_ctx: usize,
    pub n_tokens: usize,
    pub n_chunks: usize,
    pub scored_tokens: usize,
    pub add_bos: bool,
    pub mean_nll: f64,
    pub ppl: f64,
    pub ppl_uncertainty: f64,
    /// Running PPL after each chunk (llama.cpp prints the same sequence).
    pub running_ppl: Vec<f64>,
    pub seconds: f64,
    /// Per scored position, in order (chunk by chunk): the model's top-1 token and the
    /// log-probability of the actual next token. For token-agreement comparisons between two
    /// runs over the same tokens (`perplexity --dump-scored`); not serialized.
    #[serde(skip)]
    pub scored: Vec<(u32, f32)>,
}

/// Evaluate perplexity of `tokens` with chunks of `n_ctx` tokens, prefilling in pieces of
/// `batch` tokens. `max_chunks` limits the number of chunks (like `--chunks`).
pub fn perplexity(
    model: &LlamaModel,
    tokens: &[u32],
    n_ctx: usize,
    batch: usize,
    kv_dtype: DType,
    add_bos: Option<u32>,
    max_chunks: Option<usize>,
) -> Result<PplReport> {
    let geom = model.kv_geometry(n_ctx, kv_dtype);
    perplexity_with(
        model,
        tokens,
        n_ctx,
        batch,
        add_bos,
        max_chunks,
        &mut || build_cache(CacheKind::Contiguous, geom, &model.device),
    )
}

/// [`perplexity`] with a fresh cache per chunk from `new_cache` (for KV-format experiments that
/// wrap a cache, e.g. a fake-quantizing one; the cache must hold `n_ctx` positions).
pub fn perplexity_with(
    model: &LlamaModel,
    tokens: &[u32],
    n_ctx: usize,
    batch: usize,
    add_bos: Option<u32>,
    max_chunks: Option<usize>,
    new_cache: &mut dyn FnMut() -> Result<Box<dyn KvCache>>,
) -> Result<PplReport> {
    if n_ctx < 4 || n_ctx > model.max_positions() {
        return Err(MiError::Config(format!(
            "n_ctx {n_ctx} must be in 4..={}",
            model.max_positions()
        )));
    }
    let mut n_chunks = tokens.len() / n_ctx;
    if let Some(m) = max_chunks {
        n_chunks = n_chunks.min(m);
    }
    if n_chunks == 0 {
        return Err(MiError::Config(format!(
            "text has {} tokens, fewer than one chunk of {n_ctx}",
            tokens.len()
        )));
    }
    let t0 = std::time::Instant::now();
    let first = n_ctx / 2;
    let (mut nll, mut nll2, mut count) = (0f64, 0f64, 0usize);
    let mut running = Vec::with_capacity(n_chunks);
    let mut all_scored: Vec<(u32, f32)> = Vec::new();
    for c in 0..n_chunks {
        let mut chunk = tokens[c * n_ctx..(c + 1) * n_ctx].to_vec();
        if let Some(bos) = add_bos {
            chunk[0] = bos;
        }
        let mut cache = new_cache()?;
        let mut scored = Vec::new();
        let mut pos = 0;
        for piece in chunk.chunks(batch.max(1)) {
            let logits = model
                .forward(piece, cache.as_mut(), Logits::All)?
                .ok_or_else(|| MiError::Config("forward returned no logits".into()))?; // (s, vocab)
            let s = piece.len();
            // positions pos..pos+s; keep those in first..n_ctx-1 (they predict the next token)
            let lo = first.max(pos);
            let hi = (n_ctx - 1).min(pos + s);
            if lo < hi {
                let rows = logits.narrow(0, lo - pos, hi - lo)?;
                let top1 = rows
                    .argmax(D::Minus1)?
                    .to_device(&Device::Cpu)?
                    .to_vec1::<u32>()?;
                let lp = candle_nn::ops::log_softmax(&rows, D::Minus1)?;
                let targets: Vec<u32> = chunk[lo + 1..hi + 1].to_vec();
                let idx =
                    candle_core::Tensor::new(targets.as_slice(), &model.device)?.unsqueeze(1)?;
                let picked = lp
                    .gather(&idx, 1)?
                    .squeeze(1)?
                    .to_device(&Device::Cpu)?
                    .to_vec1::<f32>()?;
                all_scored.extend(top1.iter().copied().zip(picked.iter().copied()));
                scored.extend(picked);
            }
            pos += s;
        }
        for lp in scored {
            let v = -(lp as f64);
            nll += v;
            nll2 += v * v;
            count += 1;
        }
        running.push((nll / count as f64).exp());
    }
    let mean = nll / count as f64;
    let ppl = mean.exp();
    let var = (nll2 / count as f64 - mean * mean).max(0.0);
    let unc = if count > 1 {
        ppl * (var / (count - 1) as f64).sqrt()
    } else {
        f64::NAN
    };
    Ok(PplReport {
        n_ctx,
        n_tokens: tokens.len(),
        n_chunks,
        scored_tokens: count,
        add_bos: add_bos.is_some(),
        mean_nll: mean,
        ppl,
        ppl_uncertainty: unc,
        running_ppl: running,
        seconds: t0.elapsed().as_secs_f64(),
        scored: all_scored,
    })
}
