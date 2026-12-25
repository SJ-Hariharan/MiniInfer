//! KVCacheX as MiniInfer's paged KV cache (optional `kvcachex` feature).
//!
//! # Division of responsibility
//!
//! * **KVCacheX** (separate crate, used only through its public API) owns all cache *state*:
//!   block allocation and reclamation, per-sequence block tables, reference counts and
//!   copy-on-write, the exact token-level prefix index, and the K/V values themselves
//!   (`PagedKvCache<CpuKvStorage>` in host memory, or `PagedKvCache<CudaKvStorage>` in device
//!   memory with feature `kvcachex-cuda`). There is no second allocator, block table or copy of
//!   the cache in MiniInfer.
//! * **MiniInfer** computes K/V and attention. This module only translates between the two:
//!   [`KvxPool`] wraps one `PagedKvCache` shared by any number of sequences, and each
//!   [`KvxSeq`] is one sequence's handle implementing [`KvCache`].
//!
//! # Data movement per layer and step (CPU storage)
//!
//! * **write**: the new K/V `(kv_heads, s, d)` are laid out position-major `(s, kv_heads * d)`
//!   (one host copy of the new rows) and stored with `write_range`, which converts them to the
//!   pool's format (`f32`, `f16` or int8) once.
//! * **attention**, prefill and decode alike, reads every position's K/V **in place** through
//!   `PagedKvCache::read_runs` (borrowed slices of the block storage) with
//!   [`crate::paged_attention`]. The step's own positions are read back from storage too, so
//!   a later request that finds them in the cache computes with the same numbers.
//! * **[`CacheKind::KvcachexGather`](crate::kv_cache::CacheKind)** copies the sequence into dense
//!   tensors on every step and runs matmul attention: an ablation, and not exact under reuse.
//!
//! With `kvcachex-cuda` on a CUDA device, K/V are written device-to-device into a
//! `CudaKvStorage` on Candle's own stream and every step (prefill and decode) runs KVCacheX's
//! paged-attention kernel (`kvx-paged-attention`) over the block pool: see [`cuda`].
//!
//! # Lifecycle
//!
//! A [`KvxSeq`] opens its KVCacheX sequence in [`KvCache::start_request`] (matching the prompt
//! against the prefix index) or on its first forward step, reserves slots for each step in
//! [`KvCache::begin_step`], marks positions computed in [`KvCache::commit`] (which is what makes
//! full blocks visible to later prefix lookups), and releases the sequence on the next request,
//! on `truncate(0)` and on drop. Released blocks stay in KVCacheX's LRU as reusable prefix
//! blocks until evicted.

#[cfg(feature = "kvcachex-cuda")]
pub mod cuda;

use std::cell::RefCell;
use std::rc::Rc;

use candle_core::{DType, Device, Tensor};
use half::slice::HalfBitsSliceExt;
use kvcachex::offload::TierStats;
use kvcachex::{
    CacheConfig, CacheError, CacheStats, CpuKvStorage, KvStorage, ModelGeometry, PagedKvCache,
    SeqId, SlotsRef, StorageFormat,
};

use crate::error::{MiError, Result};
use crate::kv_cache::{all_finite, CacheOptions, KvAccess, KvCache, KvGeometry, KvView, KV_INT8};
use crate::paged_attention::{paged_attention_cpu, AttnShape, KvSpan, Rows};

/// A KVCacheX block run as a kernel span (borrowed; half codes are reinterpreted, not decoded).
fn kv_span<'a>(r: &kvcachex::KvRun<'a>) -> KvSpan<'a> {
    fn rows(x: SlotsRef<'_>) -> Rows<'_> {
        match x {
            SlotsRef::F32(v) => Rows::F32(v),
            SlotsRef::F16(v) => Rows::F16(v.reinterpret_cast()),
            SlotsRef::BF16(v) => Rows::BF16(v.reinterpret_cast()),
            SlotsRef::Int8 { q, scales } => Rows::Int8 { q, scales },
        }
    }
    KvSpan {
        len: r.len,
        k: rows(r.k),
        v: rows(r.v),
    }
}

/// Maps a KVCacheX error to a MiniInfer error, keeping allocation failure distinguishable.
pub fn kvx_err(e: CacheError) -> MiError {
    match e {
        CacheError::OutOfBlocks { needed, available } => MiError::OutOfMemory(format!(
            "kvcachex block pool exhausted: need {needed} blocks, {available} free"
        )),
        e => MiError::Cache(format!("kvcachex: {e}")),
    }
}

/// Adapter-side counters: how much K/V crossed the boundary, and which attention path ran.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct AdapterCounters {
    /// (layer, step) attentions computed in place over the paged blocks.
    pub paged_attention_calls: u64,
    /// (layer, step) attentions that first gathered the sequence into dense tensors.
    pub gather_calls: u64,
    /// K+V bytes copied out of the blocks by those gathers.
    pub gathered_bytes: u64,
    /// K+V bytes written into the blocks.
    pub written_bytes: u64,
    /// Wall time inside paged attention calls (slot lookup + kernel), nanoseconds.
    pub paged_attention_ns: u64,
    /// Wall time inside dense gathers (copy + re-layout), nanoseconds.
    pub gather_ns: u64,
    /// Part of `paged_attention_ns` spent looking up slot views (host storage).
    pub slot_lookup_ns: u64,
    /// Batched decode steps (one plan upload each) and layers served by them (Phase IV).
    pub batched_steps: u64,
    pub batched_layers: u64,
}

/// The `PagedKvCache` behind a pool: host or device storage. One value per pool, never moved
/// on a hot path, so the size difference between variants does not matter.
#[allow(clippy::large_enum_variant)]
enum Paged {
    Cpu(PagedKvCache<CpuKvStorage>),
    #[cfg(feature = "kvcachex-cuda")]
    Cuda(cuda::CudaPaged),
}

impl Paged {
    fn host(&self) -> Result<&PagedKvCache<CpuKvStorage>> {
        match self {
            Paged::Cpu(c) => Ok(c),
            #[cfg(feature = "kvcachex-cuda")]
            Paged::Cuda(_) => Err(MiError::Unsupported("guesses need host storage".into())),
        }
    }

    fn host_mut(&mut self) -> Result<&mut PagedKvCache<CpuKvStorage>> {
        match self {
            Paged::Cpu(c) => Ok(c),
            #[cfg(feature = "kvcachex-cuda")]
            Paged::Cuda(_) => Err(MiError::Unsupported("guesses need host storage".into())),
        }
    }
}

/// Calls the same `PagedKvCache` method whatever the storage.
macro_rules! with_cache {
    ($paged:expr, $c:ident => $body:expr) => {
        match $paged {
            Paged::Cpu($c) => $body,
            #[cfg(feature = "kvcachex-cuda")]
            Paged::Cuda(cu) => {
                let $c = &mut cu.cache;
                $body
            }
        }
    };
}

macro_rules! with_cache_ref {
    ($paged:expr, $c:ident => $body:expr) => {
        match $paged {
            Paged::Cpu($c) => $body,
            #[cfg(feature = "kvcachex-cuda")]
            Paged::Cuda(cu) => {
                let $c = &cu.cache;
                $body
            }
        }
    };
}

struct Pool {
    geom: KvGeometry,
    paged: Paged,
    block_size: usize,
    block_bytes: usize,
    total_bytes: usize,
    /// Host scratch for CPU gathers (`max_ctx * kv_heads * head_dim` each), reused.
    kbuf: Vec<f32>,
    vbuf: Vec<f32>,
    counters: AdapterCounters,
    /// Decode batches of this pool's sequences run through KVCacheX's batched kernels.
    batched: bool,
    /// The model whose K/V this pool holds, from its first step on.
    model: Option<u64>,
}

/// `MININFER_KVX_BATCH`: `on`/`1` = batched paged decode for decode batches (experimental),
/// `off`/`0`/unset = the per-sequence path (the oracle).
fn batched_from_env() -> Result<bool> {
    match std::env::var("MININFER_KVX_BATCH").as_deref() {
        Err(_) | Ok("") | Ok("off") | Ok("0") => Ok(false),
        Ok("on") | Ok("1") => Ok(true),
        Ok(v) => Err(MiError::Config(format!(
            "MININFER_KVX_BATCH={v}: expected on or off"
        ))),
    }
}

/// One KVCacheX block pool shared by any number of [`KvxSeq`] handles (single-threaded:
/// handles share it through `Rc<RefCell<..>>`).
#[derive(Clone)]
pub struct KvxPool {
    inner: Rc<RefCell<Pool>>,
}

fn kvx_geometry(geom: &KvGeometry) -> ModelGeometry {
    ModelGeometry {
        name: "mininfer".into(),
        num_layers: geom.n_layer as u32,
        // KVCacheX storage is sized by KV heads only; query heads matter for estimates only.
        num_query_heads: geom.n_kv_head as u32,
        num_kv_heads: geom.n_kv_head as u32,
        head_dim: geom.head_dim as u32,
        dtype: match geom.dtype {
            DType::F16 => kvcachex::DType::F16,
            KV_INT8 => kvcachex::DType::Int8,
            _ => kvcachex::DType::F32,
        },
    }
}

impl KvxPool {
    /// A pool of `num_blocks` blocks of `block_size` positions for models of geometry `geom`
    /// (`geom.max_ctx` bounds each sequence). Host storage on the CPU; device storage on a CUDA
    /// device with feature `kvcachex-cuda`. Any other device is rejected (no silent fallback).
    pub fn new(
        geom: KvGeometry,
        device: &Device,
        block_size: usize,
        num_blocks: usize,
        prefix_caching: bool,
    ) -> Result<Self> {
        let format = match geom.dtype {
            DType::F32 => StorageFormat::F32,
            DType::F16 => StorageFormat::F16,
            KV_INT8 => StorageFormat::Int8,
            other => {
                return Err(MiError::Unsupported(format!(
                    "KVCacheX storage cannot hold {other:?} K/V (f32, f16 or int8)"
                )))
            }
        };
        if block_size == 0 || num_blocks == 0 || geom.max_ctx == 0 {
            return Err(MiError::Config(format!(
                "kvcachex pool needs non-zero block_size, num_blocks and max_ctx \
                 (got {block_size}, {num_blocks}, {})",
                geom.max_ctx
            )));
        }
        let block_size_u32 = u32::try_from(block_size)
            .map_err(|_| MiError::Config(format!("block_size {block_size} too large")))?;
        let num_blocks_u32 = u32::try_from(num_blocks)
            .map_err(|_| MiError::Config(format!("num_blocks {num_blocks} too large")))?;
        let cfg = CacheConfig {
            block_size: block_size_u32,
            num_blocks: num_blocks_u32,
            enable_prefix_caching: prefix_caching,
        };
        let mg = kvx_geometry(&geom);
        let paged = if device.is_cpu() {
            let storage =
                CpuKvStorage::try_with_format(&mg, block_size_u32, num_blocks_u32, format)
                    .map_err(|e| MiError::OutOfMemory(format!("kvcachex host storage: {e}")))?;
            Paged::Cpu(PagedKvCache::with_storage(cfg, storage).map_err(kvx_err)?)
        } else {
            Self::device_paged(&mg, device, cfg, geom.dtype)?
        };
        let layout = *with_cache_ref!(&paged, c => kvcachex::KvStorage::layout(c.storage()));
        let block_bytes = layout.block_elems() / geom.head_dim * format.vector_bytes(geom.head_dim);
        let total_bytes = with_cache_ref!(&paged, c => c.storage().storage_bytes());
        let w = geom.n_kv_head * geom.head_dim;
        let scratch = if device.is_cpu() { geom.max_ctx * w } else { 0 };
        Ok(Self {
            inner: Rc::new(RefCell::new(Pool {
                geom,
                paged,
                block_size,
                block_bytes,
                total_bytes,
                kbuf: vec![0.0; scratch],
                vbuf: vec![0.0; scratch],
                counters: AdapterCounters::default(),
                batched: batched_from_env()?,
                model: None,
            })),
        })
    }

    #[cfg(feature = "kvcachex-cuda")]
    fn device_paged(
        mg: &ModelGeometry,
        device: &Device,
        cfg: CacheConfig,
        dtype: DType,
    ) -> Result<Paged> {
        if device.is_cuda() {
            return Ok(Paged::Cuda(cuda::CudaPaged::new(mg, device, cfg, dtype)?));
        }
        Err(MiError::Unsupported(format!(
            "the KVCacheX cache supports the CPU and CUDA backends, not {device:?}"
        )))
    }

    #[cfg(not(feature = "kvcachex-cuda"))]
    fn device_paged(_: &ModelGeometry, device: &Device, _: CacheConfig, _: DType) -> Result<Paged> {
        Err(MiError::Unsupported(format!(
            "the KVCacheX cache supports the CPU backend in this build (CUDA needs \
             `--features kvcachex-cuda`), not {device:?}"
        )))
    }

    /// The pool a single [`crate::generate::Session`] uses: `pool_contexts` full contexts of
    /// blocks, so released prompts stay cached for later requests.
    pub fn for_session(geom: KvGeometry, device: &Device, opts: CacheOptions) -> Result<Self> {
        let bs = opts.block_size.max(1);
        let num_blocks = geom.max_ctx.div_ceil(bs) * opts.pool_contexts.max(1);
        Self::new(geom, device, bs, num_blocks, opts.prefix_caching)
    }

    /// A new, empty sequence handle. Its KVCacheX sequence is opened by `start_request` or
    /// the first forward step. `gather_only` forces dense gathers on every step (ablation).
    pub fn sequence(&self, gather_only: bool) -> KvxSeq {
        let n_layer = self.inner.borrow().geom.n_layer;
        KvxSeq {
            pool: self.inner.clone(),
            seq: None,
            len: 0,
            computed_floor: 0,
            pending: vec![0; n_layer],
            gather_only,
            namespace: 0,
            guesses: None,
        }
    }

    /// A child sequence sharing all of `parent`'s blocks (KVCacheX `fork`: reference counts
    /// go up, nothing is copied; the first append into a shared partial block copies it).
    /// `parent` must have no uncommitted step.
    pub fn fork(&self, parent: &KvxSeq) -> Result<KvxSeq> {
        if !Rc::ptr_eq(&self.inner, &parent.pool) {
            return Err(MiError::Config(
                "fork: sequence belongs to another pool".into(),
            ));
        }
        let pseq = parent.seq()?;
        let child = {
            let mut p = self.inner.borrow_mut();
            with_cache!(&mut p.paged, c => c.fork(pseq)).map_err(kvx_err)?
        };
        let mut s = self.sequence(parent.gather_only);
        s.seq = Some(child);
        s.len = parent.len;
        s.computed_floor = parent.computed_floor;
        Ok(s)
    }

    /// Whether requests share cached prefixes.
    pub fn prefix_caching(&self) -> bool {
        with_cache_ref!(&self.inner.borrow().paged, c => c.manager().config().enable_prefix_caching)
    }

    pub fn block_size(&self) -> usize {
        self.inner.borrow().block_size
    }

    /// Turns the batched decode path on or off for this pool (overrides `MININFER_KVX_BATCH`).
    pub fn set_batched(&self, on: bool) {
        self.inner.borrow_mut().batched = on;
    }

    pub fn batched(&self) -> bool {
        self.inner.borrow().batched
    }

    /// `(plan uploads, decode launches, single-sequence table uploads)` on CUDA; zeros otherwise.
    pub fn launch_counters(&self) -> serde_json::Value {
        #[allow(clippy::infallible_destructuring_match)]
        match &self.inner.borrow().paged {
            #[cfg(feature = "kvcachex-cuda")]
            Paged::Cuda(cu) => {
                let b = cu.batch_counters();
                serde_json::json!({
                    "plan_uploads": b.plan_uploads, "plan_bytes": b.plan_bytes,
                    "batch_decode_launches": b.decode_launches, "batch_combine_launches": b.combine_launches,
                    "batch_write_launches": b.write_launches, "single_table_uploads": cu.table_uploads(),
                })
            }
            Paged::Cpu(_) => serde_json::Value::Null,
        }
    }

    /// KVCacheX's own statistics (block usage, prefix hits, evictions).
    pub fn stats(&self) -> CacheStats {
        with_cache_ref!(&self.inner.borrow().paged, c => c.manager().stats())
    }

    pub fn counters(&self) -> AdapterCounters {
        self.inner.borrow().counters
    }

    /// Prefill calls served by KVCacheX's paged flash kernel (E48; CUDA f16/int8 pools only).
    pub fn flash_prefill_calls(&self) -> usize {
        match &self.inner.borrow().paged {
            #[cfg(feature = "kvcachex-cuda")]
            Paged::Cuda(c) => c.flash_prefill_calls(),
            _ => 0,
        }
    }

    /// Number of live KVCacheX sequences.
    pub fn num_sequences(&self) -> usize {
        with_cache_ref!(&self.inner.borrow().paged, c => c.manager().num_sequences())
    }

    /// KVCacheX's structural invariant check (block ownership, reference counts, LRU, index).
    pub fn check_invariants(&self) -> Result<()> {
        with_cache_ref!(&self.inner.borrow().paged, c => c.manager().check_invariants())
            .map_err(|e| MiError::Cache(format!("kvcachex invariant violated: {e}")))
    }

    /// Blocks the pool would take from its free queue to admit `prompt` right now: full blocks
    /// already resident (held by a live sequence) are shared, so they are not counted; cached
    /// blocks with no owner are counted (reviving them takes them off the free queue).
    pub fn blocks_needed(&self, namespace: u64, prompt: &[u32]) -> usize {
        with_cache_ref!(&self.inner.borrow().paged, c => c.manager().blocks_needed(namespace, prompt))
            as usize
    }

    /// Prompt tokens the prefix cache would serve right now (whole blocks).
    pub fn cached_prefix_len(&self, namespace: u64, prompt: &[u32]) -> usize {
        with_cache_ref!(&self.inner.borrow().paged, c => c.manager().cached_prefix_len(namespace, prompt))
    }

    /// Blocks referenced by at least one live sequence (shared blocks counted once).
    pub fn used_blocks(&self) -> usize {
        with_cache_ref!(&self.inner.borrow().paged, c => c.manager().pool().num_used()) as usize
    }

    /// Blocks in the pool.
    pub fn total_blocks(&self) -> usize {
        with_cache_ref!(&self.inner.borrow().paged, c => c.manager().pool().num_blocks()) as usize
    }

    /// Blocks a sequence of `len` positions occupies.
    pub fn blocks_for(&self, len: usize) -> usize {
        len.div_ceil(self.block_size())
    }

    /// Total K+V bytes of the pool's storage.
    pub fn storage_bytes(&self) -> usize {
        self.inner.borrow().total_bytes
    }

    /// Keeps up to `blocks` evicted prefix blocks in host memory and restores them on a later prefix
    /// hit. Useful for device pools; over host storage it only serves tests.
    pub fn enable_host_tier(&self, blocks: usize) -> Result<()> {
        with_cache!(&mut self.inner.borrow_mut().paged, c => c.enable_host_tier(blocks))
            .map_err(kvx_err)
    }

    /// Counters of the host tier, if enabled.
    pub fn host_tier_stats(&self) -> Option<TierStats> {
        with_cache_ref!(&self.inner.borrow().paged, c => c.host_tier().map(|t| t.stats()))
    }

    /// The bits stored for `pos` in `layer`, K then V: `f32` bits of the values, or int8 codes
    /// followed by the bits of their scales (CPU storage only; diagnostics).
    pub fn stored_bits(&self, seq: &KvxSeq, pos: usize, layer: usize) -> Result<Vec<u32>> {
        let id = seq.seq()?;
        match &self.inner.borrow().paged {
            Paged::Cpu(c) => {
                let runs = c.read_runs(id, layer as u32, pos..pos + 1);
                let runs = runs.map_err(kvx_err)?;
                if let (SlotsRef::Int8 { q, scales }, SlotsRef::Int8 { q: q2, scales: s2 }) =
                    (runs[0].k, runs[0].v)
                {
                    let codes = |q: &[i8]| q.iter().map(|&q| q as u8 as u32).collect::<Vec<_>>();
                    let bits = |s: &[f32]| s.iter().map(|s| s.to_bits()).collect::<Vec<_>>();
                    return Ok([codes(q), bits(scales), codes(q2), bits(s2)].concat());
                }
            }
            #[cfg(feature = "kvcachex-cuda")]
            Paged::Cuda(_) => {}
        }
        let (k, v) = self.read_position(seq, pos, layer)?;
        Ok(k.iter().chain(&v).map(|x| x.to_bits()).collect())
    }

    /// K/V of `pos` in `layer` for sequence `seq` (CPU storage only; tests and diagnostics).
    pub fn read_position(
        &self,
        seq: &KvxSeq,
        pos: usize,
        layer: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let id = seq.seq()?;
        let p = self.inner.borrow();
        match &p.paged {
            Paged::Cpu(c) => {
                // Decoding copy: works for every host storage format.
                let w = p.geom.n_kv_head * p.geom.head_dim;
                let (mut k, mut v) = (vec![0f32; w], vec![0f32; w]);
                c.read_range_into(id, pos, layer as u32, &mut k, &mut v)
                    .map_err(kvx_err)?;
                Ok((k, v))
            }
            #[cfg(feature = "kvcachex-cuda")]
            Paged::Cuda(_) => Err(MiError::Unsupported(
                "read_position on device storage".into(),
            )),
        }
    }
}

impl std::fmt::Debug for KvxPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KvxPool")
            .field("stats", &self.stats())
            .finish()
    }
}

/// One sequence in a [`KvxPool`], usable as a MiniInfer [`KvCache`].
pub struct KvxSeq {
    pool: Rc<RefCell<Pool>>,
    seq: Option<SeqId>,
    /// Committed positions.
    len: usize,
    /// Positions below this are already stored and computed (prefix hit or fork).
    computed_floor: usize,
    /// Positions appended per layer in the in-flight step (commit validation).
    pending: Vec<usize>,
    gather_only: bool,
    namespace: u64,
    guesses: Option<Guesses>,
}

/// A step whose tokens are not certain yet. The pool must not see it: blocks are found by their tokens, and an appended token
/// cannot be taken back. So its K/V wait in a block of their own, in the pool's format (attention must read the bits that the
/// pool would hold), and the ones that turn out right are written to the pool as always.
struct Guesses {
    store: PagedKvCache<CpuKvStorage>,
    seq: Option<SeqId>,
    /// Empty: no such step is open.
    tokens: Vec<u32>,
    /// K and V per layer, position-major.
    rows: Vec<(Vec<f32>, Vec<f32>)>,
}

impl Guesses {
    fn new(geom: &KvGeometry, format: StorageFormat) -> Result<Self> {
        let cfg = CacheConfig {
            block_size: crate::draft::MAX_GUESSES as u32 + 1,
            num_blocks: 1,
            enable_prefix_caching: false,
        };
        let mg = kvx_geometry(geom);
        let storage = CpuKvStorage::try_with_format(&mg, cfg.block_size, cfg.num_blocks, format)
            .map_err(|e| MiError::OutOfMemory(format!("kvcachex host storage: {e}")))?;
        Ok(Self {
            store: PagedKvCache::with_storage(cfg, storage).map_err(kvx_err)?,
            seq: None,
            tokens: Vec::new(),
            rows: vec![Default::default(); geom.n_layer],
        })
    }

    fn begin(&mut self, tokens: &[u32]) -> Result<()> {
        self.tokens.clear();
        if let Some(old) = self.seq.take() {
            self.store.release(old).map_err(kvx_err)?;
        }
        let seq = self.store.create_sequence(0, tokens).map_err(kvx_err)?.seq;
        self.seq = Some(seq);
        self.tokens.extend_from_slice(tokens);
        Ok(())
    }

    fn seq(&self) -> Result<SeqId> {
        self.seq
            .ok_or_else(|| MiError::Cache("no guessed step is open".into()))
    }
}

/// `(kv_heads, s, head_dim)` as position-major values, from row `off` on. Infinite and NaN values are an error.
fn position_major(t: &Tensor, off: usize) -> Result<Vec<f32>> {
    let rows = t
        .narrow(1, off, t.dim(1)? - off)?
        .to_dtype(DType::F32)?
        .transpose(0, 1)?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<f32>()?;
    if !all_finite(&rows) {
        return Err(MiError::Cache("K/V holds an infinite or NaN value".into()));
    }
    Ok(rows)
}

impl KvxSeq {
    /// Prefixes are found only among sequences of the same namespace (0 unless set here).
    pub fn in_namespace(mut self, namespace: u64) -> Self {
        self.namespace = namespace;
        self
    }

    fn seq(&self) -> Result<SeqId> {
        self.seq
            .ok_or_else(|| MiError::Cache("kvcachex: no active sequence".into()))
    }

    /// The KVCacheX sequence id, if one is open.
    pub fn seq_id(&self) -> Option<SeqId> {
        self.seq
    }

    /// The sequence's block table as raw block indices (empty if no sequence is open).
    pub fn block_table(&self) -> Result<Vec<u32>> {
        let Some(id) = self.seq else {
            return Ok(Vec::new());
        };
        let p = self.pool.borrow();
        let t = with_cache_ref!(&p.paged, c => c.manager().block_table(id).map(|t| t.iter().map(|b| b.index()).collect()));
        t.map_err(kvx_err)
    }

    fn open(&mut self, tokens: &[u32]) -> Result<kvcachex::Admission> {
        let mut p = self.pool.borrow_mut();
        let adm = with_cache!(&mut p.paged, c => c.create_sequence(self.namespace, tokens))
            .map_err(kvx_err)?;
        self.seq = Some(adm.seq);
        Ok(adm)
    }

    /// `s` more positions are stored in every layer.
    fn commit_pending(&mut self, s: usize) -> Result<()> {
        let seq = self.seq()?;
        let new_len = self.len + s;
        if new_len > self.computed_floor {
            let mut p = self.pool.borrow_mut();
            with_cache!(&mut p.paged, c => c.mark_computed(seq, new_len)).map_err(kvx_err)?;
            self.computed_floor = new_len;
        }
        self.len = new_len;
        self.pending.iter_mut().for_each(|p| *p = 0);
        Ok(())
    }

    /// Releases the KVCacheX sequence (its blocks go back to the pool; full computed blocks
    /// stay findable by prefix until evicted).
    fn release(&mut self) -> Result<()> {
        if let Some(g) = &mut self.guesses {
            g.tokens.clear();
        }
        if let Some(seq) = self.seq.take() {
            let mut p = self.pool.borrow_mut();
            with_cache!(&mut p.paged, c => c.release(seq)).map_err(kvx_err)?;
        }
        self.len = 0;
        self.computed_floor = 0;
        self.pending.iter_mut().for_each(|p| *p = 0);
        Ok(())
    }

    /// Dense `(K, V)` views of positions `0..total` gathered from the blocks (CPU storage).
    fn gather_dense(&self, p: &mut Pool, seq: SeqId, layer: usize, total: usize) -> Result<KvView> {
        let (h, d) = (p.geom.n_kv_head, p.geom.head_dim);
        let w = h * d;
        let Pool {
            paged,
            kbuf,
            vbuf,
            counters,
            ..
        } = p;
        #[allow(clippy::infallible_destructuring_match)] // a second variant exists with CUDA
        let c = match paged {
            Paged::Cpu(c) => c,
            #[cfg(feature = "kvcachex-cuda")]
            Paged::Cuda(_) => {
                return Err(MiError::Unsupported(
                    "dense K/V gathers are implemented for host storage only".into(),
                ))
            }
        };
        let t0 = std::time::Instant::now();
        let (kb, vb) = (&mut kbuf[..total * w], &mut vbuf[..total * w]);
        c.read_range_into(seq, 0, layer as u32, kb, vb)
            .map_err(kvx_err)?;
        let kt = Tensor::from_slice(kb, (total, h, d), &Device::Cpu)?;
        let vt = Tensor::from_slice(vb, (total, h, d), &Device::Cpu)?;
        let view = KvView {
            // K pre-transposed (h, d, L): the layout the CPU matmul path is fastest with.
            k: kt.permute((1, 2, 0))?.contiguous()?,
            v: vt.transpose(0, 1)?.contiguous()?,
            k_transposed: true,
        };
        counters.gather_calls += 1;
        counters.gathered_bytes += (2 * total * w * 4) as u64;
        counters.gather_ns += t0.elapsed().as_nanos() as u64;
        Ok(view)
    }
}

impl Drop for KvxSeq {
    fn drop(&mut self) {
        // Release cannot fail for a live sequence of a healthy pool; a poisoned pool keeps
        // its blocks, which is the only safe thing to do with possibly corrupt storage.
        let _ = self.release();
    }
}

impl KvCache for KvxSeq {
    fn reuse_is_exact(&self) -> bool {
        !self.gather_only && matches!(self.pool.borrow().paged, Paged::Cpu(_))
    }

    fn geometry(&self) -> KvGeometry {
        self.pool.borrow().geom
    }

    fn len(&self) -> usize {
        self.len
    }

    fn start_request(&mut self, prompt: &[u32]) -> Result<Option<usize>> {
        let max_ctx = self.geometry().max_ctx;
        if prompt.len() > max_ctx {
            return Err(MiError::ContextFull {
                needed: prompt.len(),
                max_ctx,
            });
        }
        if prompt.is_empty() {
            return Err(MiError::Config("empty prompt".into()));
        }
        self.release()?;
        let adm = self.open(prompt)?;
        self.computed_floor = adm.cached_tokens;
        // Always recompute at least the last prompt token: its logits pick the first output.
        self.len = adm.cached_tokens.min(prompt.len() - 1);
        Ok(Some(self.len))
    }

    fn set_namespace(&mut self, namespace: u64) {
        self.namespace = namespace;
    }

    fn bind_model(&mut self, id: u64) -> Result<()> {
        if *self.pool.borrow_mut().model.get_or_insert(id) != id {
            return Err(MiError::Config(
                "this KVCacheX pool holds K/V of another model; use one pool per model".into(),
            ));
        }
        Ok(())
    }

    fn begin_step(&mut self, tokens: &[u32]) -> Result<()> {
        if let Some(g) = &mut self.guesses {
            // A guessed step that was never committed did not happen.
            g.tokens.clear();
        }
        let end = self.len + tokens.len();
        let max_ctx = self.geometry().max_ctx;
        if end > max_ctx {
            return Err(MiError::ContextFull {
                needed: end,
                max_ctx,
            });
        }
        let Some(seq) = self.seq else {
            // Direct forward calls without start_request: open a sequence for these tokens.
            // A prefix hit is fine: those positions hold the K/V of the same tokens at the
            // same positions and are simply not rewritten.
            let adm = self.open(tokens)?;
            self.computed_floor = adm.cached_tokens;
            self.len = 0;
            return Ok(());
        };
        let mut p = self.pool.borrow_mut();
        let have = with_cache_ref!(&p.paged, c => c.manager().len(seq)).map_err(kvx_err)?;
        if have < self.len {
            return Err(MiError::Cache(format!(
                "kvcachex sequence holds {have} slots but {} are committed",
                self.len
            )));
        }
        // Slots past `have` are new. Slots in `len..have` were reserved for their tokens by start_request (the
        // prompt) or by a step that failed before commit: the pool publishes their K/V under those tokens.
        let (again, new) = tokens.split_at(tokens.len().min(have - self.len));
        let reserved = with_cache_ref!(&p.paged, c => c.manager().tokens(seq)).map_err(kvx_err)?;
        if let Some(i) = (0..again.len()).find(|&i| again[i] != reserved[self.len + i]) {
            return Err(MiError::Cache(format!(
                "position {} is reserved for token {}, not {} (call start_request to change the prompt)",
                self.len + i,
                reserved[self.len + i],
                again[i]
            )));
        }
        if !new.is_empty() {
            with_cache!(&mut p.paged, c => c.append_tokens(seq, new)).map_err(kvx_err)?;
        }
        Ok(())
    }

    fn append(&mut self, layer: usize, k: &Tensor, v: &Tensor) -> Result<KvAccess> {
        let geom = self.geometry();
        let (h, s, d) = k.dims3()?;
        if layer >= geom.n_layer
            || (h, d) != (geom.n_kv_head, geom.head_dim)
            || v.dims3()? != (h, s, d)
        {
            return Err(MiError::Config(format!(
                "kv shape mismatch for layer {layer}: k {:?} v {:?}",
                k.dims(),
                v.dims()
            )));
        }
        let seq = self.seq()?;
        if let Some(g) = self.guesses.as_mut().filter(|g| !g.tokens.is_empty()) {
            let (kr, vr) = (position_major(k, 0)?, position_major(v, 0)?);
            let at = g.seq()?;
            g.store
                .write_range(at, 0, layer as u32, &kr, &vr)
                .map_err(kvx_err)?;
            g.rows[layer] = (kr, vr);
            self.pending[layer] = s;
            return Ok(KvAccess::Paged);
        }
        let total = self.len + s;
        let mut guard = self.pool.borrow_mut();
        let p = &mut *guard;
        let have = with_cache_ref!(&p.paged, c => c.manager().len(seq)).map_err(kvx_err)?;
        if total > have {
            return Err(MiError::Cache(format!(
                "append of {s} positions at {} without begin_step (sequence holds {have})",
                self.len
            )));
        }
        // Write the positions that are not already stored (prefix hit / fork).
        let start = self.len.max(self.computed_floor);
        if start < total {
            let off = start - self.len;
            match &mut p.paged {
                Paged::Cpu(c) => {
                    let (kr, vr) = (position_major(k, off)?, position_major(v, off)?);
                    c.write_range(seq, start, layer as u32, &kr, &vr)
                        .map_err(kvx_err)?;
                }
                #[cfg(feature = "kvcachex-cuda")]
                Paged::Cuda(cu) => cu.write(
                    seq,
                    start,
                    layer,
                    &k.narrow(1, off, total - start)?,
                    &v.narrow(1, off, total - start)?,
                )?,
            }
            p.counters.written_bytes += (2 * (total - start) * h * d * 4) as u64;
        }
        self.pending[layer] = s;
        if !self.gather_only {
            return Ok(KvAccess::Paged);
        }
        let view = self.gather_dense(p, seq, layer, total)?;
        Ok(KvAccess::Dense(view))
    }

    fn attend(&mut self, layer: usize, q: &Tensor, scale: f32) -> Result<Tensor> {
        let seq = self.seq()?;
        let (one, n_head, s, d) = q.dims4()?;
        let geom = self.geometry();
        if one != 1 || d != geom.head_dim || self.pending[layer] != s {
            return Err(MiError::Config(format!(
                "attend: q {:?} does not match the step appended for layer {layer}",
                q.dims()
            )));
        }
        let offset = self.len;
        let mut guard = self.pool.borrow_mut();
        let p = &mut *guard;
        p.counters.paged_attention_calls += 1;
        let t0 = std::time::Instant::now();
        let r = match &mut p.paged {
            Paged::Cpu(c) => {
                let guesses = self.guesses.as_ref().filter(|g| !g.tokens.is_empty());
                let l = if guesses.is_some() {
                    offset
                } else {
                    offset + s
                };
                let tl = std::time::Instant::now();
                // Borrowed views of the block storage, one per block run: no K/V copy and one
                // block-table walk per layer.
                let runs = c.read_runs(seq, layer as u32, 0..l).map_err(kvx_err)?;
                let ahead = match guesses {
                    Some(g) => g.store.read_runs(g.seq()?, layer as u32, 0..s),
                    None => Ok(Vec::new()),
                };
                let ahead = ahead.map_err(kvx_err)?;
                let spans: Vec<KvSpan> = runs.iter().chain(&ahead).map(kv_span).collect();
                p.counters.slot_lookup_ns += tl.elapsed().as_nanos() as u64;
                let qv = q.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                let shape = AttnShape {
                    n_head,
                    n_kv_head: geom.n_kv_head,
                    head_dim: d,
                    s,
                    offset,
                };
                let out = paged_attention_cpu(shape, &qv, &spans, scale)?;
                Ok(Tensor::from_vec(out, (1, n_head, s, d), &Device::Cpu)?
                    .transpose(1, 2)?
                    .reshape((1, s, n_head * d))?)
            }
            #[cfg(feature = "kvcachex-cuda")]
            Paged::Cuda(cu) => cu.attend(seq, layer, q, offset, scale),
        };
        p.counters.paged_attention_ns += t0.elapsed().as_nanos() as u64;
        r
    }

    fn commit(&mut self, s: usize) -> Result<()> {
        if self.pending.iter().any(|&p| p != s) {
            return Err(MiError::Config(format!(
                "commit({s}) but layers appended {:?}",
                self.pending
            )));
        }
        self.commit_pending(s)
    }

    fn takes_guesses(&self) -> bool {
        self.reuse_is_exact()
    }

    fn begin_guess(&mut self, tokens: &[u32]) -> Result<()> {
        let seq = self.seq()?;
        let geom = self.geometry();
        let end = self.len + tokens.len();
        if end > geom.max_ctx {
            return Err(MiError::ContextFull {
                needed: end,
                max_ctx: geom.max_ctx,
            });
        }
        let format = {
            let p = self.pool.borrow();
            let c = p.paged.host()?;
            let have = c.manager().len(seq).map_err(kvx_err)?;
            if have != self.len || self.len == 0 {
                return Err(MiError::Cache(format!(
                    "{have} positions are reserved and {} committed; guesses follow a finished step",
                    self.len
                )));
            }
            c.storage().format()
        };
        if self.guesses.is_none() {
            self.guesses = Some(Guesses::new(&geom, format)?);
        }
        self.pending.iter_mut().for_each(|p| *p = 0);
        match &mut self.guesses {
            Some(g) => g.begin(tokens),
            None => Ok(()),
        }
    }

    fn commit_first(&mut self, keep: usize) -> Result<()> {
        let seq = self.seq()?;
        let g = self.guesses.as_mut().filter(|g| !g.tokens.is_empty());
        let g = g.ok_or_else(|| MiError::Cache("no guessed step is open".into()))?;
        let s = g.tokens.len();
        if keep == 0 || keep > s || self.pending.iter().any(|&p| p != s) {
            return Err(MiError::Config(format!(
                "commit_first({keep}) of {s}, layers appended {:?}",
                self.pending
            )));
        }
        let tokens = std::mem::take(&mut g.tokens);
        {
            let mut p = self.pool.borrow_mut();
            let p = &mut *p;
            let c = p.paged.host_mut()?;
            c.append_tokens(seq, &tokens[..keep]).map_err(kvx_err)?;
            for (layer, (k, v)) in g.rows.iter().enumerate() {
                let n = k.len() / s * keep;
                c.write_range(seq, self.len, layer as u32, &k[..n], &v[..n])
                    .map_err(kvx_err)?;
                p.counters.written_bytes += 8 * n as u64;
            }
        }
        self.commit_pending(keep)
    }

    fn truncate(&mut self, len: usize) -> Result<()> {
        match len {
            // Also drops slots that a step reserved and did not commit.
            0 => self.release(),
            l if l == self.len => Ok(()),
            _ => Err(MiError::Unsupported(
                "kvcachex sequences cannot be truncated; use start_request".into(),
            )),
        }
    }

    fn allocated_bytes(&self) -> usize {
        self.pool.borrow().total_bytes
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }

    fn used_bytes(&self) -> usize {
        let blocks = self.block_table().map(|t| t.len()).unwrap_or(0);
        blocks * self.pool.borrow().block_bytes
    }

    fn name(&self) -> &'static str {
        if self.gather_only {
            "kvcachex-gather"
        } else {
            "kvcachex"
        }
    }

    fn stats_json(&self) -> serde_json::Value {
        let p = self.pool.borrow();
        let st = with_cache_ref!(&p.paged, c => c.manager().stats());
        let c = &st.counters;
        serde_json::json!({
            "block_size": st.block_size, "total_blocks": st.total_blocks, "used_blocks": st.used_blocks,
            "cached_free_blocks": st.cached_free_blocks, "evictions": c.evictions,
            "prefix_query_blocks": c.prefix_query_blocks, "prefix_hit_blocks": c.prefix_hit_blocks,
            "prefix_hit_tokens": c.prefix_hit_tokens, "prompt_tokens": c.prompt_tokens,
            "adapter": p.counters, "batched": p.batched,
        })
    }
}

/// One batched decode step over sequences of one CUDA pool (Phase IV, `MININFER_KVX_BATCH`):
/// one plan upload for the step, then per layer one batched write and one batched attention
/// launch for all sequences, instead of a write + attend (and a block-table upload each) per
/// sequence. The per-sequence path stays the oracle and the fallback: [`Self::try_begin`]
/// returns `None` whenever the batch is not eligible (pool not batched, mixed pools or cache
/// kinds, gather-only sequences, host storage, head_dim not compiled).
#[cfg(feature = "kvcachex-cuda")]
pub struct KvxBatch {
    pool: Rc<RefCell<Pool>>,
    n: usize,
    written_rows: usize,
}

#[cfg(feature = "kvcachex-cuda")]
impl KvxBatch {
    /// Call after every cache's `begin_step` (so copy-on-write has happened). On `Some`, every
    /// sequence's step is marked appended for all layers (commit validates it as usual).
    pub fn try_begin(caches: &mut [&mut (dyn KvCache + 'static)]) -> Result<Option<Self>> {
        let mut pool: Option<Rc<RefCell<Pool>>> = None;
        let mut seqs = Vec::with_capacity(caches.len());
        for c in caches.iter_mut() {
            let Some(s) = c.as_any_mut().and_then(|a| a.downcast_mut::<KvxSeq>()) else {
                return Ok(None);
            };
            match &pool {
                None => pool = Some(s.pool.clone()),
                Some(p) if Rc::ptr_eq(p, &s.pool) => {}
                Some(_) => return Ok(None),
            }
            let Some(id) = s.seq else { return Ok(None) };
            if s.gather_only {
                return Ok(None);
            }
            seqs.push((id, s.len, s.len >= s.computed_floor));
        }
        let Some(pool) = pool else { return Ok(None) };
        {
            let mut p = pool.borrow_mut();
            if !p.batched {
                return Ok(None);
            }
            match &mut p.paged {
                Paged::Cuda(cu) if cu.batch_supported() => cu.batch_begin(&seqs)?,
                _ => return Ok(None),
            }
            p.counters.batched_steps += 1;
        }
        for c in caches.iter_mut() {
            if let Some(s) = c.as_any_mut().and_then(|a| a.downcast_mut::<KvxSeq>()) {
                s.pending.iter_mut().for_each(|x| *x = 1);
            }
        }
        Ok(Some(Self {
            pool,
            n: seqs.len(),
            written_rows: seqs.iter().filter(|s| s.2).count(),
        }))
    }

    /// One layer: K/V `(1, kv_heads, B, d)`, Q `(1, n_head, B, d)` (RoPE applied). Returns
    /// `(1, B, n_head * d)`.
    pub fn layer(
        &mut self,
        layer: usize,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
    ) -> Result<Tensor> {
        let mut guard = self.pool.borrow_mut();
        let p = &mut *guard;
        let t0 = std::time::Instant::now();
        let w = p.geom.n_kv_head * p.geom.head_dim;
        let r = match &mut p.paged {
            Paged::Cuda(cu) => cu.batch_layer(layer, q, k, v, scale),
            Paged::Cpu(_) => Err(MiError::Unsupported(
                "batched decode needs CUDA storage".into(),
            )),
        };
        p.counters.batched_layers += 1;
        p.counters.paged_attention_calls += self.n as u64;
        p.counters.written_bytes += (2 * self.written_rows * w * 4) as u64;
        p.counters.paged_attention_ns += t0.elapsed().as_nanos() as u64;
        r
    }
}

#[cfg(test)]
mod tests;
