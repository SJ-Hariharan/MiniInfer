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
//! (iteration-level scheduling). How prefill shares the GPU/CPU with decode is the
//! [`Schedule`]:
//!
//! * [`Schedule::Serial`] (the original policy): a joining request's whole prompt is prefilled
//!   alone, stalling every active sequence for its duration;
//! * [`Schedule::Chunked`]: admitted requests prefill at most `budget - active` prompt tokens per
//!   iteration (decode first), as a separate forward before the decode batch, so an active
//!   sequence waits for at most one bounded chunk per token;
//! * [`Schedule::Mixed`]: the same bounded chunk, but carried in the **same** forward as the
//!   decode rows ([`LlamaModel::forward_mixed`]), so projections and the MLP read each weight
//!   once for both.
//!
//! There is no preemption, and attention itself is not batched across sequences.
//!
//! Admission against a KVCacheX pool never lets a running sequence fail to allocate
//! mid-decode; requests that could never fit are rejected at submission. Two policies
//! ([`Admission`]):
//!
//! * [`Admission::Shared`] (default since 2026-12-12): a request is admitted when the blocks
//!   the pool's live sequences hold now (shared prefix blocks counted **once**), plus every
//!   admitted sequence's worst-case future growth, plus the new request's own new blocks (its
//!   prompt minus the full blocks already resident, then its decode growth) fit in the pool.
//!   Sequences that share a long prompt prefix therefore take only their unshared blocks.
//! * [`Admission::PerRequest`] (the original policy): each request reserves
//!   `ceil(min(prompt + max_new, max_ctx) / block)` blocks, shared prefix blocks counted once
//!   per request.

use std::collections::VecDeque;
use std::rc::Rc;
use std::time::Instant;

use candle_core::{DType, Device};

use crate::draft::{choose, Drafter, MAX_GUESSES};
use crate::error::{MiError, Result};
use crate::generate::StopReason;
use crate::kv_cache::{build_cache, CacheKind, KvCache, KvGeometry};
use crate::model::{dur_ms, LlamaModel, Logits, MixedSegment};
use crate::sampling::{Sampler, SamplingParams};

/// One generation request.
#[derive(Debug, Clone)]
pub struct Request {
    pub id: usize,
    pub prompt: Vec<u32>,
    /// Maximum generated tokens (including a final stop token), >= 1.
    pub max_new: usize,
    pub sampling: SamplingParams,
    /// With a KVCacheX pool, prefixes are shared only between requests of the same namespace. A number that no other request
    /// uses makes the engine compute the whole prompt.
    pub namespace: u64,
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
    /// Milliseconds from engine start at which each generated token was sampled.
    pub token_ms: Vec<f64>,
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
    /// Prefill tokens carried inside decode forwards (`Schedule::Mixed`).
    pub mixed_prefill_tokens: u64,
    /// Tokens guessed and checked together with the token before them ([`crate::draft`]), and how many were right.
    pub guessed_tokens: u64,
    pub right_guesses: u64,
}

/// How prompt prefill is scheduled against decode (see the module documentation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum Schedule {
    Serial,
    /// At most `budget` tokens per iteration: every active sequence's decode token first, the
    /// rest (at least `budget / 8`) prompt tokens, in a separate forward.
    Chunked {
        budget: usize,
    },
    /// As `Chunked`, with the prompt tokens in the decode forward.
    Mixed {
        budget: usize,
    },
}

impl Schedule {
    /// `serial`, `chunked:<budget>` or `mixed:<budget>`.
    pub fn parse(s: &str) -> Option<Self> {
        let (k, b) = s.split_once(':').unwrap_or((s, ""));
        let budget = || b.parse().ok().filter(|&x: &usize| x > 0);
        match k {
            "serial" => Some(Self::Serial),
            "chunked" => Some(Self::Chunked { budget: budget()? }),
            "mixed" => Some(Self::Mixed { budget: budget()? }),
            _ => None,
        }
    }

    pub fn label(&self) -> String {
        match self {
            Self::Serial => "serial".into(),
            Self::Chunked { budget } => format!("chunked:{budget}"),
            Self::Mixed { budget } => format!("mixed:{budget}"),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BatchConfig {
    /// Maximum concurrently active sequences.
    pub max_batch: usize,
    /// Per-sequence context limit.
    pub max_ctx: usize,
    pub prefill_chunk: usize,
    pub schedule: Schedule,
}

/// How a KVCacheX pool decides whether a request fits (see the module docs).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub enum Admission {
    /// Resident blocks counted once, plus worst-case growth of every admitted sequence.
    #[default]
    Shared,
    /// Worst case per request, shared prefix blocks counted for every request.
    PerRequest,
}

/// Engine options beyond [`BatchConfig`]; [`BatchEngine::new`] uses the defaults.
#[derive(Debug, Clone, Copy)]
pub struct BatchOptions {
    /// KV element type of the sequences' caches (native caches and the geometry checked
    /// against a KVCacheX pool). Default f32.
    pub kv_dtype: DType,
    pub admission: Admission,
}

impl Default for BatchOptions {
    fn default() -> Self {
        Self {
            kv_dtype: DType::F32,
            admission: Admission::default(),
        }
    }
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
    token_ms: Vec<f64>,
    drafter: Option<Box<dyn Drafter>>,
}

/// An admitted request whose prompt is not fully in its cache yet (chunked/mixed schedules).
struct Prefilling {
    req: Request,
    sampler: Sampler,
    cache: Box<dyn KvCache>,
    /// Prompt tokens already in the cache (prefix reuse included).
    done: usize,
    reserved: usize,
    reused: usize,
    admitted_step: u64,
    admitted_ms: f64,
}

pub struct BatchEngine<'m> {
    model: &'m LlamaModel,
    cfg: BatchConfig,
    source: CacheSource,
    geom: KvGeometry,
    queue: VecDeque<(Request, Sampler)>,
    prefilling: VecDeque<Prefilling>,
    active: Vec<Active>,
    done: Vec<RequestResult>,
    reserved_blocks: usize,
    admission: Admission,
    t0: Instant,
    stats: BatchStats,
    drafter: Option<Rc<NewDrafter>>,
}

/// Makes the [`Drafter`] of one request.
pub type NewDrafter = dyn Fn() -> Box<dyn Drafter>;

/// Leaves only the certain token of every step; `false` if there were no guesses.
fn drop_guesses(steps: &mut [Vec<u32>]) -> bool {
    let any = steps.iter().any(|s| s.len() > 1);
    steps.iter_mut().for_each(|s| s.truncate(1));
    any
}

impl<'m> BatchEngine<'m> {
    pub fn new(model: &'m LlamaModel, cfg: BatchConfig, source: CacheSource) -> Result<Self> {
        Self::with_options(model, cfg, source, BatchOptions::default())
    }

    pub fn with_options(
        model: &'m LlamaModel,
        cfg: BatchConfig,
        source: CacheSource,
        opts: BatchOptions,
    ) -> Result<Self> {
        if cfg.max_batch == 0
            || cfg.prefill_chunk == 0
            || matches!(
                cfg.schedule,
                Schedule::Chunked { budget: 0 } | Schedule::Mixed { budget: 0 }
            )
        {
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
        // int8 (`kv_cache::KV_INT8`) only in a KVCacheX pool: native batch caches hold f32/f16.
        #[cfg(feature = "kvcachex")]
        let int8_ok =
            matches!(&source, CacheSource::Kvx { .. }) && opts.kv_dtype == crate::kv_cache::KV_INT8;
        #[cfg(not(feature = "kvcachex"))]
        let int8_ok = false;
        if !matches!(opts.kv_dtype, DType::F32 | DType::F16) && !int8_ok {
            return Err(MiError::Unsupported(format!(
                "batch KV dtype {:?} (f32 or f16; int8 only with a KVCacheX pool)",
                opts.kv_dtype
            )));
        }
        let geom = model.kv_geometry(cfg.max_ctx, opts.kv_dtype);
        #[cfg(feature = "kvcachex")]
        if let CacheSource::Kvx { pool, gather_only } = &source {
            if pool.prefix_caching() {
                model.require_exact_reuse(&pool.sequence(*gather_only))?;
            }
            let pg = pool.sequence(false).geometry();
            if (pg.n_layer, pg.n_kv_head, pg.head_dim)
                != (geom.n_layer, geom.n_kv_head, geom.head_dim)
                || pg.max_ctx < cfg.max_ctx
                || pg.dtype != geom.dtype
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
            prefilling: VecDeque::new(),
            active: Vec::new(),
            done: Vec::new(),
            reserved_blocks: 0,
            admission: opts.admission,
            t0: Instant::now(),
            stats: BatchStats::default(),
            drafter: None,
        })
    }

    /// Guess tokens ahead and check them together with the next one ([`crate::draft`]), for requests submitted from now on. This
    /// changes the speed, never an answer. Returns `false`, and guesses nothing, where that is not so: on GPUs and with the
    /// baseline caches.
    pub fn set_drafter(&mut self, d: Option<Rc<NewDrafter>>) -> Result<bool> {
        let exact = self.model.guesses_are_exact(self.new_cache(0)?.as_ref());
        self.drafter = d.filter(|_| exact);
        Ok(exact)
    }

    /// Error if an answer could depend on the other requests, because attention over these caches depends on how prompts are
    /// cut into pieces ([`LlamaModel::require_exact_reuse`]).
    pub fn require_exact(&self) -> Result<()> {
        self.model.require_exact_reuse(self.new_cache(0)?.as_ref())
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
            CacheSource::Kvx { pool, .. } => pool.blocks_for(self.limit(r)),
        }
    }

    /// Positions a request may fill at most.
    #[cfg(feature = "kvcachex")]
    fn limit(&self, r: &Request) -> usize {
        r.prompt
            .len()
            .saturating_add(r.max_new)
            .min(self.cfg.max_ctx)
    }

    /// Shared admission: blocks the pool's live sequences hold now (shared blocks once) plus
    /// the blocks every admitted sequence may still allocate. A sequence holds the blocks of its whole prompt from its
    /// admission on, and only whole blocks are shared, so no block is ever copied.
    fn committed_blocks(&self) -> usize {
        #[cfg(feature = "kvcachex")]
        if let CacheSource::Kvx { pool, .. } = &self.source {
            let growth = |r: &Request, held: usize| {
                pool.blocks_for(self.limit(r))
                    .saturating_sub(pool.blocks_for(held))
            };
            let pre = self.prefilling.iter().map(|p| (&p.req, p.req.prompt.len()));
            let act = self.active.iter().map(|a| (&a.req, a.cache.len()));
            return pool.used_blocks() + pre.chain(act).map(|(r, n)| growth(r, n)).sum::<usize>();
        }
        0
    }

    /// Shared admission: blocks `r` would take from the free queue now (resident prefix
    /// blocks are shared), plus its decode growth.
    fn new_blocks(&self, r: &Request) -> usize {
        #[cfg(feature = "kvcachex")]
        if let CacheSource::Kvx { pool, .. } = &self.source {
            return pool.blocks_needed(r.namespace, &r.prompt) + pool.blocks_for(self.limit(r))
                - pool.blocks_for(r.prompt.len());
        }
        let _ = r;
        0
    }

    /// Queue a request. Invalid requests (empty prompt, prompt over `max_ctx`, `max_new == 0`,
    /// or more blocks than the whole pool) are rejected here, never admitted.
    pub fn submit(&mut self, r: Request) -> Result<()> {
        let sampler = Sampler::new(r.sampling);
        self.submit_with(r, sampler)
    }

    /// [`Self::submit`] with a sampler that has more to it than `r.sampling`, which is not used then.
    pub fn submit_with(&mut self, r: Request, sampler: Sampler) -> Result<()> {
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
        self.queue.push_back((r, sampler));
        Ok(())
    }

    /// Admitted requests still prefilling (chunked/mixed schedules).
    pub fn prefilling(&self) -> usize {
        self.prefilling.len()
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

    fn new_cache(&self, namespace: u64) -> Result<Box<dyn KvCache>> {
        match &self.source {
            CacheSource::Native { kind, device } => {
                let _ = namespace;
                build_cache(*kind, self.geom, device)
            }
            #[cfg(feature = "kvcachex")]
            CacheSource::Kvx { pool, gather_only } => Ok(Box::new(
                pool.sequence(*gather_only).in_namespace(namespace),
            )),
        }
    }

    fn now_ms(&self) -> f64 {
        dur_ms(self.t0.elapsed())
    }

    /// Takes the next queued request if capacity allows: reserves its blocks, creates its cache
    /// and applies prefix reuse. No model compute.
    fn admit_one(&mut self) -> Result<Option<Prefilling>> {
        let Some((r, _)) = self.queue.front() else {
            return Ok(None);
        };
        let need = self.reservation(r);
        if let Some(total) = self.total_blocks() {
            let fits = match self.admission {
                Admission::PerRequest => self.reserved_blocks + need <= total,
                Admission::Shared => self.committed_blocks() + self.new_blocks(r) <= total,
            };
            if !fits {
                return Ok(None);
            }
        }
        let Some((req, sampler)) = self.queue.pop_front() else {
            return Ok(None);
        };
        let admitted_ms = self.now_ms();
        let mut cache = self.new_cache(req.namespace)?;
        let keep = cache.start_request(&req.prompt)?.unwrap_or(0);
        self.reserved_blocks += need;
        Ok(Some(Prefilling {
            req,
            sampler,
            cache,
            done: keep,
            reserved: need,
            reused: keep,
            admitted_step: self.stats.steps,
            admitted_ms,
        }))
    }

    /// Samples a fully prefilled request's first token from `logits` and makes it active (or
    /// finishes it at once).
    fn activate(
        &mut self,
        p: Prefilling,
        logits: &candle_core::Tensor,
        is_stop: &dyn Fn(u32) -> bool,
    ) -> Result<()> {
        let mut sampler = p.sampler;
        let first = sampler.sample(logits)?;
        let now = self.now_ms();
        let mut a = Active {
            req: p.req,
            cache: p.cache,
            sampler,
            out: Vec::new(),
            reserved: p.reserved,
            reused: p.reused,
            admitted_step: p.admitted_step,
            admitted_ms: p.admitted_ms,
            first_token_ms: now,
            token_ms: Vec::new(),
            drafter: self.drafter.as_ref().map(|new| new()),
        };
        let cached = a.cache.len();
        if let Some(stop) = Self::push_token(&mut a, first, now, cached, self.cfg.max_ctx, is_stop)
        {
            self.finish(a, stop);
        } else {
            self.active.push(a);
        }
        Ok(())
    }

    /// Serial schedule: admit one request and prefill its whole prompt alone; returns `false`
    /// if it must wait for capacity.
    fn try_admit(&mut self, is_stop: &dyn Fn(u32) -> bool) -> Result<bool> {
        let Some(mut p) = self.admit_one()? else {
            return Ok(false);
        };
        let tp = Instant::now();
        let rest = p.req.prompt[p.done..].to_vec();
        let n_chunks = rest.len().div_ceil(self.cfg.prefill_chunk);
        let mut logits = None;
        for (i, chunk) in rest.chunks(self.cfg.prefill_chunk).enumerate() {
            let mode = if i + 1 == n_chunks {
                Logits::Last
            } else {
                Logits::None
            };
            logits = self.model.forward(chunk, p.cache.as_mut(), mode)?;
        }
        p.done = p.req.prompt.len();
        let logits = logits.ok_or_else(|| MiError::Config("prefill produced no logits".into()))?;
        self.stats.prefill_tokens += rest.len() as u64;
        self.activate(p, &logits, is_stop)?;
        // Sampling (a device sync) is part of the prefill time, as before.
        self.stats.prefill_ms += dur_ms(tp.elapsed());
        Ok(true)
    }

    /// Records a generated token, sampled when `cached` positions were in the cache; returns the stop reason if the sequence
    /// is finished.
    fn push_token(
        a: &mut Active,
        t: u32,
        now_ms: f64,
        cached: usize,
        max_ctx: usize,
        is_stop: &dyn Fn(u32) -> bool,
    ) -> Option<StopReason> {
        a.out.push(t);
        a.token_ms.push(now_ms);
        if is_stop(t) {
            Some(StopReason::Eos)
        } else if a.out.len() >= a.req.max_new {
            Some(StopReason::MaxTokens)
        } else if cached >= max_ctx {
            Some(StopReason::ContextFull)
        } else {
            None
        }
    }

    fn finish(&mut self, a: Active, stop: StopReason) {
        self.reserved_blocks -= a.reserved;
        let r = self.result(a, stop);
        self.done.push(r);
    }

    fn result(&self, a: Active, stop: StopReason) -> RequestResult {
        let finished_ms = self.now_ms();
        RequestResult {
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
            token_ms: a.token_ms,
        }
        // `a.cache` drops here: a KVCacheX sequence is released back to the pool.
    }

    /// The tokens so far of every request that is being answered, by request id. The last tokens of a finished request are in
    /// [`Self::take_finished`].
    pub fn outputs(&self) -> impl Iterator<Item = (usize, &[u32])> {
        self.active.iter().map(|a| (a.req.id, a.out.as_slice()))
    }

    /// Ends a request now, wherever it is: waiting, reading its prompt or being answered. Its blocks go back to the pool and
    /// the other requests do not notice. `None` if there is no such request; the tokens of a request that was not being
    /// answered yet are empty.
    pub fn cancel(&mut self, id: usize) -> Option<RequestResult> {
        let gone = if let Some(i) = self.active.iter().position(|a| a.req.id == id) {
            // Not swap_remove: the order of the others is the order of their rows.
            self.active.remove(i)
        } else {
            let p = if let Some(i) = self.prefilling.iter().position(|p| p.req.id == id) {
                self.prefilling.remove(i)?
            } else {
                let i = self.queue.iter().position(|(r, _)| r.id == id)?;
                let (req, _) = self.queue.remove(i)?;
                return Some(RequestResult {
                    id,
                    tokens: Vec::new(),
                    stop: StopReason::Cancelled,
                    prompt_tokens: req.prompt.len(),
                    reused_tokens: 0,
                    admitted_step: self.stats.steps,
                    finished_step: self.stats.steps,
                    admitted_ms: self.now_ms(),
                    first_token_ms: self.now_ms(),
                    finished_ms: self.now_ms(),
                    token_ms: Vec::new(),
                });
            };
            Active {
                sampler: p.sampler,
                req: p.req,
                cache: p.cache,
                out: Vec::new(),
                reserved: p.reserved,
                reused: p.reused,
                admitted_step: p.admitted_step,
                admitted_ms: p.admitted_ms,
                first_token_ms: self.now_ms(),
                token_ms: Vec::new(),
                drafter: None,
            }
        };
        self.reserved_blocks -= gone.reserved;
        Some(self.result(gone, StopReason::Cancelled))
    }

    /// Prompt tokens the chunked/mixed schedules may prefill this iteration.
    fn prefill_allowance(&self, budget: usize) -> usize {
        budget
            .saturating_sub(self.active.len())
            .max((budget / 8).max(1))
    }

    /// Prompt tokens still to prefill across the prefilling queue.
    fn prefill_backlog(&self) -> usize {
        self.prefilling
            .iter()
            .map(|p| p.req.prompt.len() - p.done)
            .sum()
    }

    /// The next prefill pieces under `allowance` tokens: (index into `prefilling`, token count),
    /// head of line first, each at most `prefill_chunk` tokens.
    fn plan_prefill(&self, mut allowance: usize) -> Vec<(usize, usize)> {
        let mut plan = Vec::new();
        for (i, p) in self.prefilling.iter().enumerate() {
            if allowance == 0 {
                break;
            }
            let n = (p.req.prompt.len() - p.done)
                .min(allowance)
                .min(self.cfg.prefill_chunk);
            if n > 0 {
                plan.push((i, n));
                allowance -= n;
            }
        }
        plan
    }

    /// Moves every fully prefilled request (whose logits are given) to the active set.
    fn complete_prefills(
        &mut self,
        finished: Vec<(usize, candle_core::Tensor)>,
        is_stop: &dyn Fn(u32) -> bool,
    ) -> Result<()> {
        // Remove from the back so earlier indices stay valid.
        let mut finished = finished;
        finished.sort_by_key(|(i, _)| std::cmp::Reverse(*i));
        let mut ready = Vec::new();
        for (i, logits) in finished {
            let p = self
                .prefilling
                .remove(i)
                .ok_or_else(|| MiError::Config("prefill index out of range".into()))?;
            ready.push((p, logits));
        }
        // Activate in admission order.
        for (p, logits) in ready.into_iter().rev() {
            self.activate(p, &logits, is_stop)?;
        }
        Ok(())
    }

    /// Chunked schedule: bounded prefill pieces, each its own forward, before the decode batch.
    fn prefill_chunks_alone(&mut self, budget: usize, is_stop: &dyn Fn(u32) -> bool) -> Result<()> {
        let plan = self.plan_prefill(self.prefill_allowance(budget));
        if plan.is_empty() {
            return Ok(());
        }
        let tp = Instant::now();
        let mut finished = Vec::new();
        for (i, n) in plan {
            let p = &mut self.prefilling[i];
            let chunk = p.req.prompt[p.done..p.done + n].to_vec();
            let last = p.done + n == p.req.prompt.len();
            let mode = if last { Logits::Last } else { Logits::None };
            let logits = self.model.forward(&chunk, p.cache.as_mut(), mode)?;
            p.done += n;
            self.stats.prefill_tokens += n as u64;
            if last {
                let l =
                    logits.ok_or_else(|| MiError::Config("prefill produced no logits".into()))?;
                finished.push((i, l));
            }
        }
        self.complete_prefills(finished, is_stop)?;
        self.stats.prefill_ms += dur_ms(tp.elapsed());
        Ok(())
    }

    /// Mixed schedule: one forward carrying every active sequence's decode token and bounded
    /// prefill pieces. Returns whether a forward ran.
    fn mixed_iteration(&mut self, budget: usize, is_stop: &dyn Fn(u32) -> bool) -> Result<bool> {
        let plan = self.plan_prefill(self.prefill_allowance(budget));
        if plan.is_empty() && self.active.is_empty() {
            return Ok(false);
        }
        let td = Instant::now();
        let mut steps = self.steps()?;
        let n_dec = steps.len();
        let chunks: Vec<(usize, Vec<u32>, bool)> = plan
            .iter()
            .map(|&(i, n)| {
                let p = &self.prefilling[i];
                (
                    i,
                    p.req.prompt[p.done..p.done + n].to_vec(),
                    p.done + n == p.req.prompt.len(),
                )
            })
            .collect();
        let mut outs = self.mixed_forward(&steps, &chunks);
        if outs.is_err() && drop_guesses(&mut steps) {
            outs = self.mixed_forward(&steps, &chunks);
        }
        let outs = outs?;
        let mut outs = outs.into_iter();
        let mut dec_logits: Vec<candle_core::Tensor> = outs
            .by_ref()
            .take(n_dec)
            .map(|o| o.ok_or_else(|| MiError::Config("decode row without logits".into())))
            .collect::<Result<_>>()?;
        if n_dec > 0 && !self.model.device.is_cpu() {
            // One transfer for all rows. There are no guesses on a GPU, so each is a vector.
            let all = candle_core::Tensor::stack(&dec_logits, 0)?.to_dtype(DType::F32)?;
            let all = all.to_device(&Device::Cpu)?;
            for (i, row) in dec_logits.iter_mut().enumerate() {
                *row = all.get(i)?;
            }
        }
        let mut finished = Vec::new();
        for ((i, toks, last), o) in chunks.iter().zip(outs) {
            self.prefilling[*i].done += toks.len();
            self.stats.prefill_tokens += toks.len() as u64;
            self.stats.mixed_prefill_tokens += toks.len() as u64;
            if *last {
                let l = o.ok_or_else(|| MiError::Config("prefill produced no logits".into()))?;
                finished.push((*i, l));
            }
        }
        // The whole mixed forward (its prefill rows included) counts as decode time.
        self.stats.decode_ms += dur_ms(td.elapsed());
        if n_dec > 0 {
            self.decode_rows(&steps, &dec_logits, is_stop)?;
        }
        self.complete_prefills(finished, is_stop)?;
        if n_dec > 0 {
            self.stats.decode_forwards += 1;
            self.stats.decode_rows += n_dec as u64;
        }
        Ok(true)
    }

    /// The tokens of every active sequence's next decode step: its last token, then guesses worth checking.
    fn steps(&mut self) -> Result<Vec<Vec<u32>>> {
        let max_ctx = self.cfg.max_ctx;
        let mut steps = Vec::with_capacity(self.active.len());
        let mut offers = Vec::with_capacity(self.active.len());
        for a in &mut self.active {
            // Invariant: a sequence becomes active only after its first token was sampled.
            let t = a.out.last().copied().ok_or_else(|| {
                MiError::Config(format!("request {} active without a token", a.req.id))
            })?;
            let mut step = vec![t];
            let mut chance = 0.0;
            if let Some(d) = &mut a.drafter {
                let text = [a.req.prompt.as_slice(), &a.out].concat();
                let room = (a.req.max_new - a.out.len()).min(max_ctx - a.cache.len()) - 1;
                let (guesses, p) = d.guess(&text, room.min(MAX_GUESSES));
                step.extend(guesses);
                chance = p;
            }
            offers.push((step.len() - 1, chance));
            steps.push(step);
        }
        if self.drafter.is_some() && !steps.is_empty() {
            let positions: usize = self.active.iter().map(|a| a.cache.len()).sum();
            let chosen = choose(&offers, positions / steps.len());
            for (step, n) in steps.iter_mut().zip(chosen) {
                step.truncate(1 + n);
            }
        }
        Ok(steps)
    }

    /// One forward with every active sequence's step and the given prefill pieces: (index into `prefilling`, tokens, whether
    /// they end the prompt).
    fn mixed_forward(
        &mut self,
        steps: &[Vec<u32>],
        chunks: &[(usize, Vec<u32>, bool)],
    ) -> Result<Vec<Option<candle_core::Tensor>>> {
        let mut segs: Vec<MixedSegment<'_>> = Vec::with_capacity(steps.len() + chunks.len());
        for (a, t) in self.active.iter_mut().zip(steps) {
            segs.push(MixedSegment {
                tokens: t,
                cache: a.cache.as_mut(),
                want_logits: true,
                guesses: t.len() > 1,
            });
        }
        // Disjoint mutable borrows of the prefilling entries named by the plan (indices
        // are strictly increasing).
        let mut rest: &mut [Prefilling] = self.prefilling.make_contiguous();
        let mut base = 0;
        for (i, toks, last) in chunks {
            let (_, tail) = std::mem::take(&mut rest).split_at_mut(i - base);
            let (one, tail) = tail.split_at_mut(1);
            rest = tail;
            base = i + 1;
            segs.push(MixedSegment {
                tokens: toks,
                cache: one[0].cache.as_mut(),
                want_logits: *last,
                guesses: false,
            });
        }
        self.model.forward_mixed(&mut segs)
    }

    /// Takes every active sequence's tokens from the logits of its step, and retires finished sequences. `rows[i]` holds the
    /// logits after each token of `steps[i]`, or only a vector if there is one.
    fn decode_rows(
        &mut self,
        steps: &[Vec<u32>],
        rows: &[candle_core::Tensor],
        is_stop: &dyn Fn(u32) -> bool,
    ) -> Result<()> {
        self.stats.max_active = self.stats.max_active.max(self.active.len());
        // Sample every row before changing any state, so an error leaves the batch intact.
        let mut next = Vec::with_capacity(self.active.len());
        for ((a, step), rows) in self.active.iter_mut().zip(steps).zip(rows) {
            if step.len() == 1 {
                next.push(vec![a.sampler.sample(rows)?]);
                continue;
            }
            let mut out = Vec::with_capacity(step.len());
            for i in 0..step.len() {
                let t = a.sampler.sample(&rows.get(i)?)?;
                out.push(t);
                // The next row counts only if its input was right, and if the answer goes on.
                if step.get(i + 1) != Some(&t) || is_stop(t) {
                    break;
                }
            }
            next.push(out);
        }
        let now = self.now_ms();
        let mut keep = Vec::with_capacity(self.active.len());
        let mut finished = Vec::new();
        let active = std::mem::take(&mut self.active).into_iter();
        for ((mut a, step), new) in active.zip(steps).zip(next) {
            let guesses = step.len() - 1;
            let mut cached = a.cache.len();
            if guesses > 0 {
                a.cache.commit_first(new.len())?;
                let right = new.len() - 1;
                self.stats.guessed_tokens += guesses as u64;
                self.stats.right_guesses += right as u64;
                if let Some(d) = &mut a.drafter {
                    let over = new.last().is_some_and(|&t| is_stop(t));
                    d.learn(if over { right } else { guesses }, right);
                }
            } else {
                cached -= 1;
            }
            let mut stop = None;
            for t in new {
                cached += 1;
                stop = Self::push_token(&mut a, t, now, cached, self.cfg.max_ctx, is_stop);
            }
            match stop {
                Some(stop) => finished.push((a, stop)),
                None => keep.push(a),
            }
        }
        self.active = keep;
        for (a, stop) in finished {
            self.finish(a, stop);
        }
        Ok(())
    }

    /// One scheduler iteration (admission, prefill per the [`Schedule`], one batched decode
    /// step). Returns `false` when there is nothing left to do.
    pub fn step(&mut self, is_stop: &dyn Fn(u32) -> bool) -> Result<bool> {
        if self.queue.is_empty() && self.active.is_empty() && self.prefilling.is_empty() {
            return Ok(false);
        }
        match self.cfg.schedule {
            Schedule::Serial => {
                while self.active.len() < self.cfg.max_batch && self.try_admit(is_stop)? {}
            }
            Schedule::Chunked { budget } | Schedule::Mixed { budget } => {
                // Admit (and look up the prefix cache) only while this iteration has prefill
                // capacity left over: a request admitted behind a long prompt would be looked
                // up before that prompt's blocks are computed and miss any shared prefix
                // (measured: 0 reused tokens for shared-prefix arrivals before this rule).
                let allowance = self.prefill_allowance(budget);
                while self.active.len() + self.prefilling.len() < self.cfg.max_batch
                    && self.prefill_backlog() < allowance
                {
                    match self.admit_one()? {
                        Some(p) => self.prefilling.push_back(p),
                        None => break,
                    }
                }
            }
        }
        if self.active.is_empty() && self.prefilling.is_empty() {
            if self.queue.is_empty() {
                return Ok(false);
            }
            // Nothing active and the head request does not fit: impossible after submit's
            // check unless the pool is used outside this engine.
            return Err(MiError::OutOfMemory(
                "no active sequence and the next request does not fit the KV pool".into(),
            ));
        }
        match self.cfg.schedule {
            Schedule::Mixed { budget } => {
                self.mixed_iteration(budget, is_stop)?;
                self.stats.steps += 1;
                return Ok(true);
            }
            Schedule::Chunked { budget } => self.prefill_chunks_alone(budget, is_stop)?,
            Schedule::Serial => {}
        }
        if self.active.is_empty() {
            self.stats.steps += 1;
            return Ok(true);
        }
        let td = Instant::now();
        let mut steps = self.steps()?;
        let guessed = steps.iter().any(|s| s.len() > 1);
        let rows: Vec<candle_core::Tensor> = match guessed.then(|| self.mixed_forward(&steps, &[]))
        {
            Some(Ok(rows)) => rows.into_iter().flatten().collect(),
            // A failure may be the fault of a wrong guess, and that step left nothing behind: the plain step decides.
            _ => {
                drop_guesses(&mut steps);
                let tokens: Vec<u32> = steps.iter().map(|s| s[0]).collect();
                let mut caches: Vec<&mut (dyn KvCache + 'static)> =
                    self.active.iter_mut().map(|a| a.cache.as_mut()).collect();
                let rows = self.model.forward_decode_batch(&tokens, &mut caches)?;
                let rows = rows.to_dtype(DType::F32)?.to_device(&Device::Cpu)?;
                (0..steps.len())
                    .map(|i| Ok(rows.get(i)?))
                    .collect::<Result<_>>()?
            }
        };
        // As before this change, decode time ends when the logits reach the host.
        self.stats.decode_ms += dur_ms(td.elapsed());
        self.decode_rows(&steps, &rows, is_stop)?;
        self.stats.decode_forwards += 1;
        self.stats.decode_rows += steps.len() as u64;
        self.stats.steps += 1;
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
