//! Session and generation loop: chunked prefill, incremental decode, stop conditions, timing.

use std::time::Instant;

use candle_core::DType;
use serde::Serialize;

use crate::draft::{choose, Drafter, MAX_GUESSES};
use crate::error::{MiError, Result};
use crate::kv_cache::{build_cache_with, CacheKind, CacheOptions, KvCache};
use crate::model::{dur_ms, LlamaModel, Logits, MixedSegment};
use crate::sampling::Sampler;

#[derive(Debug, Clone, Copy, Serialize)]
pub struct SessionConfig {
    pub max_ctx: usize,
    pub cache: CacheKind,
    #[serde(serialize_with = "ser_dtype")]
    pub kv_dtype: DType,
    /// Maximum tokens per prefill forward; bounds transient activation memory.
    pub prefill_chunk: usize,
    /// Reuse the longest common token prefix with the previous request in this session.
    pub reuse_prefix: bool,
    /// KVCacheX block pool size, in multiples of `max_ctx` (ignored by native caches).
    pub kvx_pool_contexts: usize,
}

fn ser_dtype<S: serde::Serializer>(d: &DType, s: S) -> std::result::Result<S::Ok, S::Error> {
    s.serialize_str(d.as_str())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    Eos,
    MaxTokens,
    ContextFull,
    /// Ended by the caller ([`crate::batch::BatchEngine::cancel`]).
    Cancelled,
}

#[derive(Debug, Clone, Serialize)]
pub struct GenStats {
    pub prompt_tokens: usize,
    /// Prompt tokens whose KV was already in the session cache (not recomputed).
    pub reused_tokens: usize,
    pub prefilled_tokens: usize,
    pub prefill_ms: f64,
    /// Time from request start to the first generated token being selected.
    pub ttft_ms: f64,
    pub generated_tokens: usize,
    /// Tokens that were guessed and checked together with the token before them ([`crate::draft`]), and how many were right.
    pub guessed_tokens: usize,
    pub right_guesses: usize,
    /// Time for the decode forwards (tokens 2..n), excluding prefill.
    pub decode_ms: f64,
    /// Part of `decode_ms` spent on the host inside the model's forward calls (graph
    /// construction and kernel launches; device work is asynchronous on CUDA/Metal). Close to
    /// `decode_ms` means decode is bound by host-side dispatch, not by the device.
    pub decode_forward_ms: f64,
    /// Part of `decode_ms` spent selecting tokens, including the wait for the device.
    pub decode_sample_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub total_ms: f64,
    pub stop: StopReason,
    pub kv_used_bytes: usize,
    pub kv_allocated_bytes: usize,
    /// Cache-specific counters (KVCacheX hit statistics), if any.
    pub cache_stats: serde_json::Value,
}

/// One user's conversation state: a KV cache plus the tokens it holds.
pub struct Session<'m> {
    model: &'m LlamaModel,
    cfg: SessionConfig,
    cache: Box<dyn KvCache>,
    /// Tokens whose K/V are in `cache`, in order.
    history: Vec<u32>,
    drafter: Option<Box<dyn Drafter>>,
}

/// A decode step that carries guesses: `tokens[0]` is certain, and `rows` are the logits after each token.
struct Checked {
    tokens: Vec<u32>,
    rows: candle_core::Tensor,
    /// The row that the last token was sampled from.
    at: usize,
}

impl<'m> Session<'m> {
    /// The CUDA device-resident decode state for this request, when it applies: CUDA device,
    /// greedy sampling, the contiguous cache in f32/f16 or the contiguous int8 cache (E59;
    /// `MININFER_CUDA_DECODE_INT8=off` keeps int8 on the ordinary path), head_dim <= 256, at most
    /// 8 query heads per KV head, `MININFER_CUDA_DECODE` not `off`, and more than one token to
    /// generate.
    /// `None` means the ordinary decode path.
    #[cfg(feature = "cuda")]
    fn device_step(
        &mut self,
        sampler: &Sampler,
        max_new: usize,
    ) -> Result<Option<crate::cuda_decode::DeviceStep>> {
        use crate::cuda_decode::{
            DecodeMode, DeviceStep, Dims, GemvK, GemvMode, MAX_GROUP, MAX_HEAD_DIM,
        };
        if DecodeMode::from_env() == DecodeMode::Off
            || !self.model.device.is_cuda()
            || !sampler.is_greedy()
            || max_new < 2
            // The step has its own projection code, without the biases and norms of Qwen.
            || self.model.cfg.architecture != "llama"
        {
            return Ok(None);
        }
        let g = self.cache.geometry();
        let c = &self.model.cfg;
        // E59: the contiguous int8 cache also runs on the device step.
        let k_transposed = if let Some(cc) = self.cache.as_contiguous_mut() {
            if !matches!(g.dtype, DType::F32 | DType::F16) {
                return Ok(None);
            }
            cc.k_transposed()
        } else if self.cache.as_int8_mut().is_some()
            && std::env::var("MININFER_CUDA_DECODE_INT8").as_deref() != Ok("off")
        {
            false
        } else {
            return Ok(None);
        };
        if c.head_dim > MAX_HEAD_DIM || c.n_kv_head == 0 || c.n_head / c.n_kv_head > MAX_GROUP {
            return Ok(None);
        }
        let dims = Dims {
            n_head: c.n_head,
            n_kv_head: c.n_kv_head,
            head_dim: c.head_dim,
            max_ctx: g.max_ctx,
            k_transposed,
            kv_dtype: g.dtype,
            // E32: 0 (Candle's matmuls) unless every layer projection is Q8_0 (or, with the E57
            // k-quant switch, Q4_K / Q6_K / Q8_0); builds the GEMV weights on first use, outside
            // any graph capture.
            q8_in: self.model.q8_input_len(GemvMode::from_env())?,
            gemv: self.model.resolve_gemv(GemvMode::from_env())?,
            gemv_k: GemvK::for_device(&self.model.device),
        };
        Ok(Some(DeviceStep::new(&self.model.device, dims)?))
    }

    #[cfg(feature = "cuda")]
    fn cfg_capture_graph(&self) -> bool {
        crate::cuda_decode::DecodeMode::from_env() == crate::cuda_decode::DecodeMode::Graph
    }

    pub fn new(model: &'m LlamaModel, cfg: SessionConfig) -> Result<Self> {
        if cfg.max_ctx == 0 || cfg.max_ctx > model.max_positions() {
            return Err(MiError::Config(format!(
                "max_ctx {} must be in 1..={} (model training context)",
                cfg.max_ctx,
                model.max_positions()
            )));
        }
        if cfg.prefill_chunk == 0 {
            return Err(MiError::Config("prefill_chunk must be > 0".into()));
        }
        let geom = model.kv_geometry(cfg.max_ctx, cfg.kv_dtype);
        let opts = CacheOptions {
            prefix_caching: cfg.reuse_prefix,
            block_size: 16,
            pool_contexts: cfg.kvx_pool_contexts,
        };
        let cache = build_cache_with(cfg.cache, geom, &model.device, opts)?;
        if cfg.reuse_prefix {
            model.require_exact_reuse(cache.as_ref())?;
        }
        Ok(Self {
            model,
            cfg,
            cache,
            history: Vec::new(),
            drafter: None,
        })
    }

    pub fn cache(&self) -> &dyn KvCache {
        self.cache.as_ref()
    }

    pub fn history(&self) -> &[u32] {
        &self.history
    }

    /// Requests from now on find only what requests of the same namespace left in a KVCacheX pool (0 at first). With a number
    /// that was never used, and after [`Self::reset`], the next prompt is computed in full.
    pub fn set_namespace(&mut self, namespace: u64) {
        self.cache.set_namespace(namespace);
    }

    /// Guess tokens ahead and check them together with the next one ([`crate::draft`]). This changes the speed, never the
    /// answer. Returns `false`, and guesses nothing, where that is not so: on GPUs and with the baseline caches.
    pub fn set_drafter(&mut self, d: Option<Box<dyn Drafter>>) -> bool {
        let exact = self.model.guesses_are_exact(self.cache.as_ref());
        self.drafter = d.filter(|_| exact);
        exact
    }

    /// Runs a step with guesses, if any are worth it. The caller ends it with [`Self::close`].
    fn guess(&mut self, text: &[u32], next: u32, max: usize) -> Option<Checked> {
        let d = self.drafter.as_mut()?;
        let (mut guesses, chance) = d.guess(text, max.min(MAX_GUESSES));
        guesses.truncate(choose(&[(guesses.len(), chance)], text.len())[0]);
        if guesses.is_empty() {
            return None;
        }
        guesses.insert(0, next);
        let seg = MixedSegment {
            tokens: &guesses,
            cache: self.cache.as_mut(),
            want_logits: true,
            guesses: true,
        };
        // A failure may be the fault of a wrong guess, and nothing is committed yet: the plain step decides.
        let rows = self.model.forward_mixed(&mut [seg]).ok()?.pop()??;
        Some(Checked {
            tokens: guesses,
            rows,
            at: 0,
        })
    }

    /// Keeps the tokens of a step up to the row that was used last. `checked` guesses were compared with the answer.
    fn close(&mut self, c: &Checked, checked: usize) -> Result<()> {
        self.cache.commit_first(c.at + 1)?;
        self.history.extend_from_slice(&c.tokens[..=c.at]);
        if let Some(d) = &mut self.drafter {
            d.learn(checked, c.at);
        }
        Ok(())
    }

    /// Forget all cached state (the allocation is kept).
    pub fn reset(&mut self) -> Result<()> {
        self.cache.truncate(0)?;
        self.history.clear();
        Ok(())
    }

    /// Generate up to `max_new` tokens after `prompt`. `on_token` sees each generated id
    /// (including a final stop token) and may return `false` to stop early.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sampler: &mut Sampler,
        mut on_token: impl FnMut(u32) -> Result<bool>,
        is_stop: impl Fn(u32) -> bool,
    ) -> Result<(Vec<u32>, GenStats)> {
        if prompt.is_empty() {
            return Err(MiError::Config("empty prompt".into()));
        }
        if max_new == 0 {
            return Err(MiError::Config("max_new must be > 0".into()));
        }
        if prompt.len() > self.cfg.max_ctx {
            return Err(MiError::ContextFull {
                needed: prompt.len(),
                max_ctx: self.cfg.max_ctx,
            });
        }
        let t0 = Instant::now();

        // In-session prefix reuse. At least one prompt token is always recomputed because its
        // logits are needed to choose the first output token.
        let keep = match self.cache.start_request(prompt)? {
            // the cache matched the prompt against its own prefix index
            Some(kept) => {
                self.history.clear();
                self.history.extend_from_slice(&prompt[..kept]);
                kept
            }
            None => {
                let mut keep = 0;
                if self.cfg.reuse_prefix {
                    keep = self
                        .history
                        .iter()
                        .zip(prompt)
                        .take_while(|(a, b)| a == b)
                        .count();
                    keep = keep.min(prompt.len() - 1);
                }
                self.cache.truncate(keep)?;
                self.history.truncate(keep);
                keep
            }
        };

        // Chunked prefill of the remaining prompt.
        let rest = &prompt[keep..];
        let mut logits = None;
        let n_chunks = rest.len().div_ceil(self.cfg.prefill_chunk);
        for (i, chunk) in rest.chunks(self.cfg.prefill_chunk).enumerate() {
            let mode = if i + 1 == n_chunks {
                Logits::Last
            } else {
                Logits::None
            };
            logits = self.model.forward(chunk, self.cache.as_mut(), mode)?;
            self.history.extend_from_slice(chunk);
        }
        let logits = logits.ok_or_else(|| MiError::Config("prefill produced no logits".into()))?;
        let mut next = sampler.sample(&logits)?; // forces device sync
        let prefill_ms = dur_ms(t0.elapsed());
        let ttft_ms = prefill_ms;

        // Device-step setup (two small buffers; the NVRTC compile happens once per process,
        // like model load) is outside the decode timing.
        #[cfg(feature = "cuda")]
        let mut dev_step = self.device_step(sampler, max_new)?;
        let mut out = Vec::new();
        let td = Instant::now();
        let (mut fwd_ms, mut smp_ms) = (0.0, 0.0);
        let mut text = prompt.to_vec();
        let mut open: Option<Checked> = None;
        let (mut guessed, mut right) = (0, 0);
        let stop;
        loop {
            out.push(next);
            let cont = on_token(next)?;
            if is_stop(next) {
                stop = StopReason::Eos;
                break;
            }
            if !cont || out.len() >= max_new {
                stop = StopReason::MaxTokens;
                break;
            }
            let cached = self.cache.len() + open.as_ref().map_or(0, |c| c.at + 1);
            if cached >= self.cfg.max_ctx {
                stop = StopReason::ContextFull;
                break;
            }
            if let Some(c) = &mut open {
                if c.tokens.get(c.at + 1) == Some(&next) {
                    // The guess was right, so the row after it is the one that a step of its own would give.
                    c.at += 1;
                    right += 1;
                    let ts = Instant::now();
                    next = sampler.sample(&c.rows.get(c.at)?)?;
                    smp_ms += dur_ms(ts.elapsed());
                    continue;
                }
            }
            if let Some(c) = open.take() {
                self.close(&c, c.tokens.len() - 1)?;
            }
            if self.drafter.is_some() {
                text.truncate(prompt.len());
                text.extend_from_slice(&out);
                let tf = Instant::now();
                let room = (max_new - out.len()).min(self.cfg.max_ctx - cached) - 1;
                if let Some(c) = self.guess(&text, next, room) {
                    fwd_ms += dur_ms(tf.elapsed());
                    guessed += c.tokens.len() - 1;
                    let ts = Instant::now();
                    next = sampler.sample(&c.rows.get(0)?)?;
                    smp_ms += dur_ms(ts.elapsed());
                    open = Some(c);
                    continue;
                }
            }
            #[cfg(feature = "cuda")]
            if let Some(ds) = dev_step.as_mut() {
                // E31: device-resident greedy step (optionally a replayed CUDA graph).
                let tf = Instant::now();
                let pos = self.cache.len();
                if ds.steps == 0 {
                    ds.set(next, pos)?;
                }
                let capture = self.cfg_capture_graph() && ds.steps >= 2;
                let model = self.model;
                if let Some(cache) = self.cache.as_int8_mut() {
                    ds.run(capture, |st| {
                        model.decode_step_device(st, crate::cuda_decode::DevKv::Int8(cache))
                    })?;
                    fwd_ms += dur_ms(tf.elapsed());
                    cache.advance(1)?;
                } else {
                    let cache = self.cache.as_contiguous_mut().ok_or_else(|| {
                        MiError::Config("device decode needs the contiguous cache".into())
                    })?;
                    ds.run(capture, |st| {
                        model.decode_step_device(st, crate::cuda_decode::DevKv::Contiguous(cache))
                    })?;
                    fwd_ms += dur_ms(tf.elapsed());
                    cache.advance(1)?;
                }
                self.history.push(next);
                let ts = Instant::now();
                next = ds.token()?;
                smp_ms += dur_ms(ts.elapsed());
                continue;
            }
            let tf = Instant::now();
            let l = self
                .model
                .forward(&[next], self.cache.as_mut(), Logits::Last)?
                .ok_or_else(|| MiError::Config("decode produced no logits".into()))?;
            fwd_ms += dur_ms(tf.elapsed());
            self.history.push(next);
            let ts = Instant::now();
            next = sampler.sample(&l)?;
            smp_ms += dur_ms(ts.elapsed());
        }
        if let Some(c) = open {
            self.close(&c, c.at)?;
        }
        let decode_ms = dur_ms(td.elapsed());
        let decoded = out.len().saturating_sub(1); // the first token came from prefill
        let stats = GenStats {
            prompt_tokens: prompt.len(),
            reused_tokens: keep,
            prefilled_tokens: rest.len(),
            prefill_ms,
            ttft_ms,
            generated_tokens: out.len(),
            guessed_tokens: guessed,
            right_guesses: right,
            decode_ms,
            decode_forward_ms: fwd_ms,
            decode_sample_ms: smp_ms,
            prefill_tok_s: rest.len() as f64 / (prefill_ms / 1e3),
            decode_tok_s: if decoded > 0 {
                decoded as f64 / (decode_ms / 1e3)
            } else {
                0.0
            },
            total_ms: dur_ms(t0.elapsed()),
            stop,
            kv_used_bytes: self.cache.used_bytes(),
            kv_allocated_bytes: self.cache.allocated_bytes(),
            cache_stats: self.cache.stats_json(),
        };
        Ok((out, stats))
    }
}
