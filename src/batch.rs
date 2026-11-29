//! Multi-sequence execution: several independent requests decoded together.
//!
//! [`BatchEngine`] keeps a queue of requests and a set of active sequences, each with its own
//! KV cache (its own KVCacheX sequence in a shared block pool, or its own contiguous buffer).
//! One [`BatchEngine::step`] is one scheduler iteration:
//!
//! 1. **admission**: while there is room (`max_batch`, and for a KVCacheX pool enough blocks
//!    for the request's worst-case length), the next queued request is admitted and its prompt
//!    is prefilled on its own (chunked, like [`crate::generate::Session`]); its first token is
//!    sampled from the prefill logits;
//! 2. **batched decode**: every active sequence forwards its last token in **one**
//!    [`LlamaModel::forward_decode_batch`] call (batched projections/MLP/output head; attention
//!    per sequence against its own cache, each at its own position);
//! 3. **completion**: a sequence that hit EOS, its token budget or its context limit leaves the
//!    batch at once and its cache is released, so a waiting request can join next iteration.
//!
//! Requests therefore join and leave the running batch between decode iterations
//! (iteration-level scheduling). What this is **not**: prefill is not mixed into decode
//! batches (a joining request's prefill runs alone, stalling decode for its duration), there is
//! no preemption, and attention itself is not batched across sequences.
//!
//! Admission against a KVCacheX pool reserves `ceil(min(prompt + max_new, max_ctx) / block)`
//! blocks per request, so a running sequence can never fail to allocate mid-decode; requests
//! that could never fit are rejected at submission. Shared prefix blocks are counted once per
//! request (conservative).

use std::collections::VecDeque;
use std::time::Instant;

use candle_core::{DType, Device};

use crate::error::{MiError, Result};
use crate::generate::StopReason;
use crate::kv_cache::{build_cache, CacheKind, KvCache, KvGeometry};
use crate::model::{dur_ms, LlamaModel, Logits};
use crate::sampling::{Sampler, SamplingParams};

/// One generation request.
#[derive(Debug, Clone)]
pub struct Request {
    pub id: usize,
    pub prompt: Vec<u32>,
    /// Maximum generated tokens (including a final stop token), >= 1.
    pub max_new: usize,
    pub sampling: SamplingParams,
}

/// Outcome of one request.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RequestResult {
    pub id: usize,
    pub tokens: Vec<u32>,
    pub stop: StopReason,
    pub prompt_tokens: usize,
    /// Prompt tokens served from the KVCacheX prefix cache.
    pub reused_tokens: usize,
    /// Scheduler iterations at admission and completion.
    pub admitted_step: u64,
    pub finished_step: u64,
    /// Milliseconds from engine start: admission, first token, completion.
    pub admitted_ms: f64,
    pub first_token_ms: f64,
    pub finished_ms: f64,
}

/// Aggregate counters of a run.
#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct BatchStats {
    pub steps: u64,
    /// Batched decode forwards and the sequences they carried in total.
    pub decode_forwards: u64,
    pub decode_rows: u64,
    pub max_active: usize,
    pub prefill_tokens: u64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct BatchConfig {
    /// Maximum concurrently active sequences.
    pub max_batch: usize,
    /// Per-sequence context limit.
    pub max_ctx: usize,
    pub prefill_chunk: usize,
}

/// Where each sequence's KV cache comes from.
pub enum CacheSource {
    /// A separate native cache per sequence (`max_ctx` positions each, preallocated).
    Native { kind: CacheKind, device: Device },
    /// One shared KVCacheX block pool; each sequence is a KVCacheX sequence in it.
    #[cfg(feature = "kvcachex")]
    Kvx {
        pool: crate::kvx_adapter::KvxPool,
        gather_only: bool,
    },
}

struct Active {
    req: Request,
    cache: Box<dyn KvCache>,
    sampler: Sampler,
    out: Vec<u32>,
    /// Blocks reserved at admission (KVCacheX pools; 0 otherwise).
    reserved: usize,
    reused: usize,
    admitted_step: u64,
    admitted_ms: f64,
    first_token_ms: f64,
}

pub struct BatchEngine<'m> {
    model: &'m LlamaModel,
    cfg: BatchConfig,
    source: CacheSource,
    geom: KvGeometry,
    queue: VecDeque<Request>,
    active: Vec<Active>,
    done: Vec<RequestResult>,
    reserved_blocks: usize,
    t0: Instant,
    stats: BatchStats,
}

impl<'m> BatchEngine<'m> {
    pub fn new(model: &'m LlamaModel, cfg: BatchConfig, source: CacheSource) -> Result<Self> {
        if cfg.max_batch == 0 || cfg.prefill_chunk == 0 {
            return Err(MiError::Config(
                "max_batch and prefill_chunk must be > 0".into(),
            ));
        }
        if cfg.max_ctx == 0 || cfg.max_ctx > model.max_positions() {
            return Err(MiError::Config(format!(
                "max_ctx {} must be in 1..={}",
                cfg.max_ctx,
                model.max_positions()
            )));
        }
        let geom = model.kv_geometry(cfg.max_ctx, DType::F32);
        #[cfg(feature = "kvcachex")]
        if let CacheSource::Kvx { pool, .. } = &source {
            let pg = pool.sequence(false).geometry();
            if (pg.n_layer, pg.n_kv_head, pg.head_dim)
                != (geom.n_layer, geom.n_kv_head, geom.head_dim)
                || pg.max_ctx < cfg.max_ctx
            {
                return Err(MiError::Config(format!(
                    "pool geometry {pg:?} does not fit the model / max_ctx {geom:?}"
                )));
            }
        }
        Ok(Self {
            model,
            cfg,
            source,
            geom,
            queue: VecDeque::new(),
            active: Vec::new(),
            done: Vec::new(),
            reserved_blocks: 0,
            t0: Instant::now(),
            stats: BatchStats::default(),
        })
    }

    fn total_blocks(&self) -> Option<usize> {
        match &self.source {
            CacheSource::Native { .. } => None,
            #[cfg(feature = "kvcachex")]
            CacheSource::Kvx { pool, .. } => Some(pool.stats().total_blocks as usize),
        }
    }

    /// Blocks a request may occupy at most (0 for native caches).
    fn reservation(&self, r: &Request) -> usize {
        match &self.source {
            CacheSource::Native { .. } => {
                let _ = r;
                0
            }
            #[cfg(feature = "kvcachex")]
            CacheSource::Kvx { pool, .. } => {
                pool.blocks_for((r.prompt.len() + r.max_new).min(self.cfg.max_ctx))
            }
        }
    }

    /// Queue a request. Invalid requests (empty prompt, prompt over `max_ctx`, `max_new == 0`,
    /// or more blocks than the whole pool) are rejected here, never admitted.
    pub fn submit(&mut self, r: Request) -> Result<()> {
        if r.prompt.is_empty() {
            return Err(MiError::Config(format!("request {}: empty prompt", r.id)));
        }
        if r.max_new == 0 {
            return Err(MiError::Config(format!(
                "request {}: max_new must be >= 1",
                r.id
            )));
        }
        if r.prompt.len() > self.cfg.max_ctx {
            return Err(MiError::ContextFull {
                needed: r.prompt.len(),
                max_ctx: self.cfg.max_ctx,
            });
        }
        if let Some(total) = self.total_blocks() {
            let need = self.reservation(&r);
            if need > total {
                return Err(MiError::OutOfMemory(format!(
                    "request {} needs up to {need} KV blocks; the pool has {total}",
                    r.id
                )));
            }
        }
        self.queue.push_back(r);
        Ok(())
    }

    pub fn active(&self) -> usize {
        self.active.len()
    }

    pub fn queued(&self) -> usize {
        self.queue.len()
    }

    pub fn stats(&self) -> BatchStats {
        self.stats
    }

    fn new_cache(&self) -> Result<Box<dyn KvCache>> {
        match &self.source {
            CacheSource::Native { kind, device } => build_cache(*kind, self.geom, device),
            #[cfg(feature = "kvcachex")]
            CacheSource::Kvx { pool, gather_only } => Ok(Box::new(pool.sequence(*gather_only))),
        }
    }

    fn now_ms(&self) -> f64 {
        dur_ms(self.t0.elapsed())
    }

    /// Admit and prefill one request; returns `false` if it must wait for capacity.
    fn try_admit(&mut self, is_stop: &dyn Fn(u32) -> bool) -> Result<bool> {
        let Some(r) = self.queue.front() else {
            return Ok(false);
        };
        let need = self.reservation(r);
        if let Some(total) = self.total_blocks() {
            if self.reserved_blocks + need > total {
                return Ok(false);
            }
        }
        let Some(req) = self.queue.pop_front() else {
            return Ok(false);
        };
        let admitted_ms = self.now_ms();
        let mut cache = self.new_cache()?;
        let tp = Instant::now();
        let keep = cache.start_request(&req.prompt)?.unwrap_or(0);
        let rest = &req.prompt[keep..];
        let n_chunks = rest.len().div_ceil(self.cfg.prefill_chunk);
        let mut logits = None;
        for (i, chunk) in rest.chunks(self.cfg.prefill_chunk).enumerate() {
            let mode = if i + 1 == n_chunks {
                Logits::Last
            } else {
                Logits::None
            };
            logits = self.model.forward(chunk, cache.as_mut(), mode)?;
        }
        let logits = logits.ok_or_else(|| MiError::Config("prefill produced no logits".into()))?;
        let mut sampler = Sampler::new(req.sampling);
        let first = sampler.sample(&logits)?;
        self.stats.prefill_ms += dur_ms(tp.elapsed());
        self.stats.prefill_tokens += rest.len() as u64;
        self.reserved_blocks += need;
        let now = self.now_ms();
        let mut a = Active {
            req,
            cache,
            sampler,
            out: Vec::new(),
            reserved: need,
            reused: keep,
            admitted_step: self.stats.steps,
            admitted_ms,
            first_token_ms: now,
        };
        if let Some(stop) = Self::push_token(&mut a, first, self.cfg.max_ctx, is_stop) {
            self.finish(a, stop);
        } else {
            self.active.push(a);
        }
        Ok(true)
    }

    /// Records a generated token; returns the stop reason if the sequence is finished.
    fn push_token(
        a: &mut Active,
        t: u32,
        max_ctx: usize,
        is_stop: &dyn Fn(u32) -> bool,
    ) -> Option<StopReason> {
        a.out.push(t);
        if is_stop(t) {
            Some(StopReason::Eos)
        } else if a.out.len() >= a.req.max_new {
            Some(StopReason::MaxTokens)
        } else if a.cache.len() >= max_ctx {
            Some(StopReason::ContextFull)
        } else {
            None
        }
    }

    fn finish(&mut self, a: Active, stop: StopReason) {
        self.reserved_blocks -= a.reserved;
        let finished_ms = self.now_ms();
        self.done.push(RequestResult {
            id: a.req.id,
            prompt_tokens: a.req.prompt.len(),
            reused_tokens: a.reused,
            tokens: a.out,
            stop,
            admitted_step: a.admitted_step,
            finished_step: self.stats.steps,
            admitted_ms: a.admitted_ms,
            first_token_ms: a.first_token_ms,
            finished_ms,
        });
        // `a.cache` drops here: a KVCacheX sequence is released back to the pool.
    }

    /// One scheduler iteration (admission + one batched decode step). Returns `false` when
    /// there is nothing left to do.
    pub fn step(&mut self, is_stop: &dyn Fn(u32) -> bool) -> Result<bool> {
        if self.queue.is_empty() && self.active.is_empty() {
            return Ok(false);
        }
        while self.active.len() < self.cfg.max_batch && self.try_admit(is_stop)? {}
        if self.active.is_empty() {
            if self.queue.is_empty() {
                return Ok(false);
            }
            // Nothing active and the head request does not fit: impossible after submit's
            // check unless the pool is used outside this engine.
            return Err(MiError::OutOfMemory(
                "no active sequence and the next request does not fit the KV pool".into(),
            ));
        }
        let td = Instant::now();
        let mut tokens = Vec::with_capacity(self.active.len());
        for a in &self.active {
            // Invariant: a sequence becomes active only after its first token was sampled.
            let t = a.out.last().copied().ok_or_else(|| {
                MiError::Config(format!("request {} active without a token", a.req.id))
            })?;
            tokens.push(t);
        }
        let logits = {
            let mut caches: Vec<&mut (dyn KvCache + 'static)> =
                self.active.iter_mut().map(|a| a.cache.as_mut()).collect();
            self.model.forward_decode_batch(&tokens, &mut caches)?
        };
        let rows = logits.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
        self.stats.decode_ms += dur_ms(td.elapsed());
        self.stats.decode_forwards += 1;
        self.stats.decode_rows += tokens.len() as u64;
        self.stats.max_active = self.stats.max_active.max(self.active.len());
        // Sample every row before changing any state, so an error leaves the batch intact.
        let mut next = Vec::with_capacity(self.active.len());
        for (i, a) in self.active.iter_mut().enumerate() {
            next.push(a.sampler.sample(&rows.get(i)?)?);
        }
        let mut keep = Vec::with_capacity(self.active.len());
        let mut finished = Vec::new();
        for (mut a, t) in std::mem::take(&mut self.active).into_iter().zip(next) {
            match Self::push_token(&mut a, t, self.cfg.max_ctx, is_stop) {
                Some(stop) => finished.push((a, stop)),
                None => keep.push(a),
            }
        }
        self.active = keep;
        self.stats.steps += 1;
        for (a, stop) in finished {
            self.finish(a, stop);
        }
        Ok(true)
    }

    /// Runs until every submitted request has finished; results in completion order.
    pub fn run(&mut self, is_stop: &dyn Fn(u32) -> bool) -> Result<Vec<RequestResult>> {
        while self.step(is_stop)? {}
        Ok(std::mem::take(&mut self.done))
    }

    /// Results of requests finished so far (drained).
    pub fn take_finished(&mut self) -> Vec<RequestResult> {
        std::mem::take(&mut self.done)
    }
}
