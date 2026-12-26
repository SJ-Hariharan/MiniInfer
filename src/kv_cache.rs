//! KV cache interface and the baseline implementations.
//!
//! Inputs per layer: K and V of shape `(n_kv_head, s, head_dim)`. Outputs are a [`KvView`]:
//! V as `(n_kv_head, L, head_dim)` and K either the same way or pre-transposed as
//! `(n_kv_head, head_dim, L)` (see [`KvView::k_transposed`]).
//!
//! Protocol for one forward step over `s` new positions:
//! 1. for every layer, `append(layer, k, v)` writes the new K/V at `len()..len()+s` and returns
//!    views over positions `0..len()+s` for attention;
//! 2. after all layers succeed, the caller calls `commit(s)`.
//!
//! If the forward pass fails before `commit`, `len()` is unchanged and the partially written
//! slots are simply overwritten by the next step, so the cache stays consistent.

use candle_core::{DType, Device, Tensor};

use crate::error::{MiError, Result};

/// Static geometry of a cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvGeometry {
    pub n_layer: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub max_ctx: usize,
    pub dtype: DType,
}

/// `KvGeometry::dtype` value that stands for KVCacheX's int8 KV format
/// (`int8-absmax-token-head`: one i8 per value plus one f32 scale per (position, kv head) vector).
/// Candle has no int8 dtype, so `U8` is the marker; only the KVCacheX cache accepts it.
pub const KV_INT8: DType = DType::U8;

impl KvGeometry {
    /// Bytes for K+V of one position across all layers.
    pub fn bytes_per_position(&self) -> usize {
        let per_vector = if self.dtype == KV_INT8 {
            self.head_dim + 4
        } else {
            self.head_dim * self.dtype.size_in_bytes()
        };
        2 * self.n_layer * self.n_kv_head * per_vector
    }
    /// Bytes for a full `max_ctx` cache.
    pub fn bytes_full(&self) -> usize {
        self.bytes_per_position() * self.max_ctx
    }
}

/// K/V for positions `0..L` of one layer, ready for attention.
#[derive(Debug, Clone)]
pub struct KvView {
    /// `(n_kv_head, head_dim, L)` if `k_transposed`, else `(n_kv_head, L, head_dim)`.
    pub k: Tensor,
    /// `(n_kv_head, L, head_dim)`.
    pub v: Tensor,
    pub k_transposed: bool,
}

impl KvView {
    /// Number of positions.
    pub fn len(&self) -> Result<usize> {
        Ok(self.v.dim(1)?)
    }
    pub fn is_empty(&self) -> Result<bool> {
        Ok(self.len()? == 0)
    }
    /// K as `(n_kv_head, head_dim, L)`, the right-hand side of `q @ K^T`.
    pub fn k_t(&self) -> Result<Tensor> {
        Ok(if self.k_transposed {
            self.k.clone()
        } else {
            self.k.t()?
        })
    }
    /// K as `(n_kv_head, L, head_dim)`, materialised contiguously (tests and adapters).
    pub fn k_rows(&self) -> Result<Tensor> {
        Ok(if self.k_transposed {
            self.k.t()?.contiguous()?
        } else {
            self.k.contiguous()?
        })
    }
}

/// How attention reads the K/V a [`KvCache::append`] call just extended.
#[derive(Debug, Clone)]
pub enum KvAccess {
    /// Dense views of positions `0..L`, read by MiniInfer's matmul or fused attention.
    Dense(KvView),
    /// K/V stay in the cache's own (paged) storage; attention runs through [`KvCache::attend`],
    /// which reads them in place.
    Paged,
}

impl KvAccess {
    /// The dense views, or an error for a paged cache (tests and adapters).
    pub fn dense(self) -> Result<KvView> {
        match self {
            KvAccess::Dense(v) => Ok(v),
            KvAccess::Paged => Err(MiError::Unsupported(
                "K/V are paged; no dense view was produced".into(),
            )),
        }
    }
}

/// Storage strategy for one request's KV state.
pub trait KvCache {
    fn geometry(&self) -> KvGeometry;
    /// The model calls this before each step, with a number that is unique to each loaded model. A cache whose
    /// sequences share K/V refuses a second model: its prompts would hit K/V that the first one computed.
    fn bind_model(&mut self, _id: u64) -> Result<()> {
        Ok(())
    }
    /// Committed positions.
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Write K/V for positions `len()..len()+s` of `layer` and say how attention reads
    /// positions `0..len()+s`: dense views, or [`KvAccess::Paged`] (call [`KvCache::attend`]).
    /// `k`/`v` have shape `(n_kv_head, s, head_dim)`.
    fn append(&mut self, layer: usize, k: &Tensor, v: &Tensor) -> Result<KvAccess>;

    /// Attention for queries `q` of shape `(1, n_head, s, head_dim)` (absolute positions
    /// `len()..len()+s`, RoPE applied) over this cache's positions `0..len()+s` of `layer`,
    /// with causal masking and grouped-query heads (`kv_head = head / (n_head / n_kv_head)`).
    /// Returns `(1, s, n_head * head_dim)`. Only caches whose `append` returns
    /// [`KvAccess::Paged`] implement it; it is called right after that `append`.
    fn attend(&mut self, _layer: usize, _q: &Tensor, _scale: f32) -> Result<Tensor> {
        Err(MiError::Unsupported(format!(
            "the {} cache serves dense K/V views, not paged attention",
            self.name()
        )))
    }
    /// Mark `s` appended positions as committed (all layers must have been appended).
    fn commit(&mut self, s: usize) -> Result<()>;
    /// Whether a step may carry guessed tokens ([`crate::draft`]): begun with [`Self::begin_guess`], ended with
    /// [`Self::commit_first`].
    fn takes_guesses(&self) -> bool {
        false
    }
    /// [`Self::begin_step`] for tokens of which only the first is certain.
    fn begin_guess(&mut self, _tokens: &[u32]) -> Result<()> {
        Err(MiError::Unsupported(format!(
            "the {} cache takes no guessed tokens",
            self.name()
        )))
    }
    /// Commits the first `keep` of the positions appended since [`Self::begin_guess`]; the others leave no trace.
    fn commit_first(&mut self, _keep: usize) -> Result<()> {
        Err(MiError::Unsupported(format!(
            "the {} cache takes no guessed tokens",
            self.name()
        )))
    }
    /// Drop positions `>= len` (used for in-session prefix reuse). `len` must be `<= len()`.
    fn truncate(&mut self, len: usize) -> Result<()>;
    /// Bytes currently reserved by this cache.
    fn allocated_bytes(&self) -> usize;
    /// Bytes holding committed positions.
    fn used_bytes(&self) -> usize {
        self.len() * self.geometry().bytes_per_position()
    }
    /// Short identifier used in reports.
    fn name(&self) -> &'static str;

    /// Whether attention over this cache gives a position the same bits however positions were grouped
    /// into steps, so that reusing stored K/V cannot change a result. The comparison baselines and the
    /// GPU caches make no such promise.
    fn reuse_is_exact(&self) -> bool {
        false
    }

    /// Called once per request before prefill. A cache with its own token-level prefix index
    /// (e.g. KVCacheX) matches `prompt` against it, positions itself after the reusable prefix
    /// (always leaving at least the last prompt token to compute) and returns `Some(kept)`.
    /// The default returns `None`: the session then applies its own longest-common-prefix
    /// reuse via [`KvCache::truncate`].
    fn start_request(&mut self, _prompt: &[u32]) -> Result<Option<usize>> {
        Ok(None)
    }

    /// Requests started from now on share K/V only with requests of the same namespace. Caches that share nothing ignore it.
    fn set_namespace(&mut self, _namespace: u64) {}

    /// Called by the model at the start of every forward with the tokens about to be
    /// appended (positions `len()..len()+tokens.len()`). Default: nothing to do.
    fn begin_step(&mut self, _tokens: &[u32]) -> Result<()> {
        Ok(())
    }

    /// Cache-specific counters for reports (hit rates etc.).
    fn stats_json(&self) -> serde_json::Value {
        serde_json::Value::Null
    }

    /// The concrete cache as `Any` (KVCacheX sequences use it to join a batched decode step over
    /// their shared pool). The default is `None`.
    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        None
    }

    /// The contiguous baseline cache behind this trait object, if it is one (used by the CUDA
    /// device-resident decode, which writes K/V into its buffers directly).
    fn as_contiguous_mut(&mut self) -> Option<&mut ContiguousKvCache> {
        None
    }

    /// The contiguous int8 CUDA cache behind this trait object, if it is one (E59: the CUDA
    /// device-resident decode writes and reads its buffers directly).
    #[cfg(feature = "cuda")]
    fn as_int8_mut(&mut self) -> Option<&mut crate::cuda_decode::int8::Int8KvCache> {
        None
    }
}

pub(crate) fn check_input(
    g: &KvGeometry,
    layer: usize,
    k: &Tensor,
    v: &Tensor,
    len: usize,
) -> Result<usize> {
    if layer >= g.n_layer {
        return Err(MiError::Config(format!(
            "layer {layer} out of range ({})",
            g.n_layer
        )));
    }
    let (h, s, d) = k.dims3()?;
    if (h, d) != (g.n_kv_head, g.head_dim) || v.dims3()? != (h, s, d) {
        return Err(MiError::Config(format!(
            "kv shape mismatch: k {:?} v {:?}, expected ({}, s, {})",
            k.dims(),
            v.dims(),
            g.n_kv_head,
            g.head_dim
        )));
    }
    if len + s > g.max_ctx {
        return Err(MiError::ContextFull {
            needed: len + s,
            max_ctx: g.max_ctx,
        });
    }
    Ok(s)
}

/// A zero tensor whose device buffer is exactly its size.
///
/// E42: Candle 0.11.1's Metal backend serves `Tensor::zeros` from a buffer pool whose buffers
/// are rounded up to the next power of two (`metal_backend::device::buf_size`). For a
/// long-lived KV cache that rounding can nearly double resident memory: Llama-3.2-1B with
/// `--max-ctx 16448` measured a 3.71 GB peak footprint on the M1 against 2.64 GB at 16384
/// (same prompt), and a 32K-token prompt ran out of GPU memory on an 8 GB M1. Buffers created
/// from host data (`new_buffer_with_data`) are allocated at their exact size, so on Metal the
/// zeros are built on the host and uploaded once (one transient host buffer the size of one
/// layer's K or V). Other devices allocate exactly already.
pub fn zeros_exact<S: Into<candle_core::Shape>>(
    shape: S,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    if device.is_metal() {
        Ok(Tensor::zeros(shape, dtype, &Device::Cpu)?.to_device(device)?)
    } else {
        Ok(Tensor::zeros(shape, dtype, device)?)
    }
}

/// Baseline: one preallocated contiguous buffer per layer for K and V, sized for `max_ctx`.
///
/// Appends are in-place copies of the new rows only (`slice_set`), so a decode step costs
/// O(new tokens) cache writes; attention reads a view without copying.
/// Memory is reserved up front, which makes peak usage predictable.
///
/// [`CacheKind::Contiguous`] stores K and V row-major. With `k_transposed`, which only the matmul
/// baseline uses, K is stored as `(n_kv_head, head_dim, max_ctx)`, so `q @ K^T` is a row-major
/// matmul over a prefix view.
pub struct ContiguousKvCache {
    geom: KvGeometry,
    k_transposed: bool,
    k: Vec<Tensor>,
    v: Vec<Tensor>,
    len: usize,
    /// Positions written for the in-flight step, per layer (for commit validation).
    pending: Vec<usize>,
    /// CPU only, row-major K: attention reads the buffers in place through
    /// [`crate::paged_attention::head_major_attention_cpu`] ([`KvAccess::Paged`]), whose results do
    /// not depend on chunking or batching. On for [`CacheKind::Contiguous`] on the CPU.
    in_place: bool,
}

impl ContiguousKvCache {
    pub fn new(geom: KvGeometry, device: &Device) -> Result<Self> {
        Self::with_layout(geom, device, true)
    }

    pub fn with_layout(geom: KvGeometry, device: &Device, k_transposed: bool) -> Result<Self> {
        let shape = (geom.n_kv_head, geom.max_ctx, geom.head_dim);
        let kshape = if k_transposed {
            (geom.n_kv_head, geom.head_dim, geom.max_ctx)
        } else {
            shape
        };
        let mut k = Vec::with_capacity(geom.n_layer);
        let mut v = Vec::with_capacity(geom.n_layer);
        for _ in 0..geom.n_layer {
            k.push(zeros_exact(kshape, geom.dtype, device)?);
            v.push(zeros_exact(shape, geom.dtype, device)?);
        }
        Ok(Self {
            geom,
            k_transposed,
            k,
            v,
            len: 0,
            pending: vec![0; geom.n_layer],
            in_place: false,
        })
    }

    /// Attend in place (CPU, row-major K, f32/f16/bf16; otherwise unchanged).
    pub fn with_in_place_attention(mut self, on: bool) -> Self {
        self.in_place = on
            && !self.k_transposed
            && self.k.first().is_none_or(|t| t.device().is_cpu())
            && matches!(self.geom.dtype, DType::F32 | DType::F16 | DType::BF16);
        self
    }
}

impl ContiguousKvCache {
    /// The whole preallocated K and V buffers of `layer` (K is `(n_kv_head, head_dim, max_ctx)`
    /// when [`Self::k_transposed`], else `(n_kv_head, max_ctx, head_dim)`; V is always the latter).
    pub fn layer_buffers(&self, layer: usize) -> Option<(&Tensor, &Tensor)> {
        Some((self.k.get(layer)?, self.v.get(layer)?))
    }

    pub fn k_transposed(&self) -> bool {
        self.k_transposed
    }

    /// Records `n` positions written directly into the buffers by a device-side step (all
    /// layers), as `append` + `commit` would.
    pub fn advance(&mut self, n: usize) -> Result<()> {
        if self.len + n > self.geom.max_ctx {
            return Err(MiError::ContextFull {
                needed: self.len + n,
                max_ctx: self.geom.max_ctx,
            });
        }
        self.len += n;
        Ok(())
    }

    /// Committed K and V of `layer`, both `(n_kv_head, len, head_dim)` (tests, diagnostics).
    pub fn committed(&self, layer: usize) -> Result<(Tensor, Tensor)> {
        if layer >= self.geom.n_layer {
            return Err(MiError::Config(format!("layer {layer} out of range")));
        }
        let k = if self.k_transposed {
            self.k[layer].narrow(2, 0, self.len)?.t()?.contiguous()?
        } else {
            self.k[layer].narrow(1, 0, self.len)?.contiguous()?
        };
        Ok((k, self.v[layer].narrow(1, 0, self.len)?.contiguous()?))
    }
}

/// Writes `x`, `(n_kv_head, s, head_dim)` f32, to positions `at..at + s` of an f16 buffer.
struct StoreF16<'a> {
    x: &'a Tensor,
    at: usize,
    geom: KvGeometry,
    /// Set to whether all of `x` was.
    finite: std::cell::Cell<bool>,
}

impl candle_core::InplaceOp1 for StoreF16<'_> {
    fn name(&self) -> &'static str {
        "store-f16"
    }
    fn cpu_fwd(
        &self,
        storage: &mut candle_core::CpuStorage,
        layout: &candle_core::Layout,
    ) -> candle_core::Result<()> {
        let (Some((a, b)), candle_core::CpuStorage::F16(buffer)) =
            (layout.contiguous_offsets(), storage)
        else {
            candle_core::bail!("expected a contiguous f16 buffer")
        };
        let head = self.geom.max_ctx * self.geom.head_dim;
        let at = self.at * self.geom.head_dim;
        let finite = crate::row_matmul::with_f32(self.x, |x| {
            let n = x.len() / self.geom.n_kv_head;
            (buffer[a..b].chunks_exact_mut(head))
                .zip(x.chunks_exact(n))
                .fold(true, |ok, (head, x)| {
                    ok & crate::widen::f32_to_f16(x, &mut head[at..at + n])
                })
        })?;
        self.finite.set(finite);
        Ok(())
    }
}

const NOT_FINITE: &str = "K/V holds an infinite or NaN value (the model overflowed, or the value does not fit the K/V format)";

/// Error if a K or V value is infinite or NaN: a model that overflows, or a value beyond the range of
/// `f16`. Hidden positions enter attention with weight 0, and `0 * inf` would reach earlier positions.
pub(crate) fn require_finite(t: &Tensor) -> Result<()> {
    let (storage, layout) = t.storage_and_layout();
    let candle_core::Storage::Cpu(data) = &*storage else {
        return Ok(());
    };
    let (a, b) = layout
        .contiguous_offsets()
        .ok_or_else(|| MiError::Cache("K/V rows are not contiguous".into()))?;
    // Folds without an early exit, so that the loops vectorize.
    let finite = match t.dtype() {
        DType::F32 => all_finite(&data.as_slice::<f32>()?[a..b]),
        DType::F16 => {
            (data.as_slice::<half::f16>()?[a..b].iter()).fold(true, |ok, x| ok & x.is_finite())
        }
        DType::BF16 => {
            (data.as_slice::<half::bf16>()?[a..b].iter()).fold(true, |ok, x| ok & x.is_finite())
        }
        _ => true,
    };
    if finite {
        return Ok(());
    }
    Err(MiError::Cache(NOT_FINITE.into()))
}

pub(crate) fn all_finite(x: &[f32]) -> bool {
    x.iter().fold(true, |ok, x| ok & x.is_finite())
}

impl KvCache for ContiguousKvCache {
    fn geometry(&self) -> KvGeometry {
        self.geom
    }
    fn reuse_is_exact(&self) -> bool {
        self.in_place
    }
    fn as_contiguous_mut(&mut self) -> Option<&mut ContiguousKvCache> {
        Some(self)
    }
    fn len(&self) -> usize {
        self.len
    }
    fn append(&mut self, layer: usize, k: &Tensor, v: &Tensor) -> Result<KvAccess> {
        let s = check_input(&self.geom, layer, k, v, self.len)?;
        if self.in_place && self.geom.dtype == DType::F16 && k.dtype() == DType::F32 {
            for (x, buffer) in [(k, &self.k[layer]), (v, &self.v[layer])] {
                let x = x.contiguous()?;
                let write = StoreF16 {
                    x: &x,
                    at: self.len,
                    geom: self.geom,
                    finite: true.into(),
                };
                buffer.inplace_op1(&write)?;
                if !write.finite.get() {
                    return Err(MiError::Cache(NOT_FINITE.into()));
                }
            }
            self.pending[layer] = s;
            return Ok(KvAccess::Paged);
        }
        let v = v.to_dtype(self.geom.dtype)?.contiguous()?;
        let total = self.len + s;
        let k = if self.k_transposed {
            let kt = k.to_dtype(self.geom.dtype)?.t()?.contiguous()?; // (h, d, s)
            self.k[layer].slice_set(&kt, 2, self.len)?;
            self.k[layer].narrow(2, 0, total)?
        } else {
            let k = k.to_dtype(self.geom.dtype)?.contiguous()?;
            if self.in_place {
                require_finite(&k)?;
                require_finite(&v)?;
            }
            self.k[layer].slice_set(&k, 1, self.len)?;
            self.k[layer].narrow(1, 0, total)?
        };
        self.v[layer].slice_set(&v, 1, self.len)?;
        self.pending[layer] = s;
        if self.in_place {
            return Ok(KvAccess::Paged);
        }
        Ok(KvAccess::Dense(KvView {
            k,
            v: self.v[layer].narrow(1, 0, total)?,
            k_transposed: self.k_transposed,
        }))
    }
    fn attend(&mut self, layer: usize, q: &Tensor, scale: f32) -> Result<Tensor> {
        use crate::paged_attention::{head_major_attention_cpu, AttnShape, HeadMajor, Rows};
        let (one, n_head, s, d) = q.dims4()?;
        if !self.in_place || one != 1 || d != self.geom.head_dim || self.pending[layer] != s {
            return Err(MiError::Config(format!(
                "attend: q {:?} does not match the step appended for layer {layer}",
                q.dims()
            )));
        }
        let (ks, kl) = self.k[layer].storage_and_layout();
        let (vs, vl) = self.v[layer].storage_and_layout();
        let (candle_core::Storage::Cpu(kc), candle_core::Storage::Cpu(vc)) = (&*ks, &*vs) else {
            return Err(MiError::Unsupported(
                "in-place attention needs CPU storage".into(),
            ));
        };
        let n = self.geom.n_kv_head * self.geom.max_ctx * d;
        let (ko, vo) = (kl.start_offset(), vl.start_offset());
        if !kl.is_contiguous() || !vl.is_contiguous() {
            return Err(MiError::Config(
                "in-place attention: cache buffers not contiguous".into(),
            ));
        }
        use candle_core::CpuStorage as C;
        let (k, v) = match (kc, vc) {
            (C::F32(k), C::F32(v)) => (Rows::F32(&k[ko..ko + n]), Rows::F32(&v[vo..vo + n])),
            (C::F16(k), C::F16(v)) => (Rows::F16(&k[ko..ko + n]), Rows::F16(&v[vo..vo + n])),
            (C::BF16(k), C::BF16(v)) => (Rows::BF16(&k[ko..ko + n]), Rows::BF16(&v[vo..vo + n])),
            _ => {
                return Err(MiError::Unsupported(
                    "in-place attention: unsupported KV dtype".into(),
                ))
            }
        };
        let q = q.to_dtype(DType::F32)?.contiguous()?;
        let shape = AttnShape {
            n_head,
            n_kv_head: self.geom.n_kv_head,
            head_dim: d,
            s,
            offset: self.len,
        };
        let kv = HeadMajor {
            k,
            v,
            max_ctx: self.geom.max_ctx,
        };
        let out =
            crate::row_matmul::with_f32(&q, |q| head_major_attention_cpu(shape, q, kv, scale))??;
        Ok(Tensor::from_vec(out, (1, s, n_head * d), &Device::Cpu)?)
    }
    fn commit(&mut self, s: usize) -> Result<()> {
        if self.pending.iter().any(|&p| p != s) {
            return Err(MiError::Config(format!(
                "commit({s}) but layers appended {:?}",
                self.pending
            )));
        }
        self.len += s;
        self.pending.iter_mut().for_each(|p| *p = 0);
        Ok(())
    }
    fn takes_guesses(&self) -> bool {
        self.in_place
    }
    fn begin_guess(&mut self, _tokens: &[u32]) -> Result<()> {
        if !self.in_place {
            return Err(MiError::Unsupported(
                "matmul attention takes no guessed tokens".into(),
            ));
        }
        // Positions past `len` are nobody's until they are committed.
        self.pending.iter_mut().for_each(|p| *p = 0);
        Ok(())
    }
    fn commit_first(&mut self, keep: usize) -> Result<()> {
        let s = self.pending.first().copied().unwrap_or(0);
        if keep == 0 || keep > s {
            return Err(MiError::Config(format!("commit_first({keep}) of {s}")));
        }
        self.commit(s)?;
        self.len -= s - keep;
        Ok(())
    }
    fn truncate(&mut self, len: usize) -> Result<()> {
        if len > self.len {
            return Err(MiError::Config(format!(
                "truncate({len}) beyond len {}",
                self.len
            )));
        }
        self.len = len;
        Ok(())
    }
    fn allocated_bytes(&self) -> usize {
        self.geom.bytes_full()
    }
    fn name(&self) -> &'static str {
        "contiguous"
    }
}

/// Comparison baseline mirroring Candle's `quantized_llama` cache: grow by `Tensor::cat`.
/// Each step copies the whole history, so decode cost grows with context. Kept only so the
/// benchmark can measure the difference against [`ContiguousKvCache`].
pub struct ConcatKvCache {
    geom: KvGeometry,
    kv: Vec<Option<(Tensor, Tensor)>>,
    staged: Vec<Option<(Tensor, Tensor)>>,
    len: usize,
}

impl ConcatKvCache {
    pub fn new(geom: KvGeometry) -> Self {
        Self {
            geom,
            kv: vec![None; geom.n_layer],
            staged: vec![None; geom.n_layer],
            len: 0,
        }
    }
}

impl KvCache for ConcatKvCache {
    fn geometry(&self) -> KvGeometry {
        self.geom
    }
    fn len(&self) -> usize {
        self.len
    }
    fn append(&mut self, layer: usize, k: &Tensor, v: &Tensor) -> Result<KvAccess> {
        check_input(&self.geom, layer, k, v, self.len)?;
        let k = k.to_dtype(self.geom.dtype)?.contiguous()?;
        let v = v.to_dtype(self.geom.dtype)?.contiguous()?;
        let (k, v) = match &self.kv[layer] {
            Some((pk, pv)) if self.len > 0 => (
                Tensor::cat(&[&pk.narrow(1, 0, self.len)?, &k], 1)?,
                Tensor::cat(&[&pv.narrow(1, 0, self.len)?, &v], 1)?,
            ),
            _ => (k, v),
        };
        self.staged[layer] = Some((k.clone(), v.clone()));
        Ok(KvAccess::Dense(KvView {
            k,
            v,
            k_transposed: false,
        }))
    }
    fn commit(&mut self, s: usize) -> Result<()> {
        for (slot, st) in self.kv.iter_mut().zip(self.staged.iter_mut()) {
            match st.take() {
                Some(t) if t.0.dim(1)? == self.len + s => *slot = Some(t),
                _ => return Err(MiError::Config(format!("commit({s}) without full append"))),
            }
        }
        self.len += s;
        Ok(())
    }
    fn truncate(&mut self, len: usize) -> Result<()> {
        if len > self.len {
            return Err(MiError::Config(format!(
                "truncate({len}) beyond len {}",
                self.len
            )));
        }
        self.len = len;
        Ok(())
    }
    fn allocated_bytes(&self) -> usize {
        self.kv
            .iter()
            .flatten()
            .map(|(k, v)| (k.elem_count() + v.elem_count()) * self.geom.dtype.size_in_bytes())
            .sum()
    }
    fn name(&self) -> &'static str {
        "concat"
    }
}

/// Which built-in cache to construct.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, serde::Serialize)]
pub enum CacheKind {
    /// Preallocated, row-major (default). On the CPU, attention reads it in place
    /// ([`crate::exact_attention`]).
    Contiguous,
    /// Preallocated, K stored row-major like V (ablation of the transposed layout).
    ContiguousRowK,
    /// Matmul attention over dense views with K stored transposed on the CPU (baseline: the CPU
    /// attention path before 2026-12-22 for prefill, and before 2026-12-08 for decode).
    ContiguousMatmul,
    /// Grow-by-concatenation, as in Candle's quantized_llama (comparison baseline).
    Concat,
    /// KVCacheX owns the KV blocks (allocation, block tables, exact prefix cache, release).
    /// Attention reads K/V in place from the blocks (optional `kvcachex` feature; see
    /// `kvx_adapter`).
    Kvcachex,
    /// KVCacheX blocks, but every step (prefill and decode) gathers all K/V into dense tensors
    /// for MiniInfer's matmul attention (ablation that measures the gather cost).
    KvcachexGather,
}

/// Options that only some caches use.
#[derive(Debug, Clone, Copy, Default)]
pub struct CacheOptions {
    /// Enable the cache's own prefix reuse (KVCacheX prefix caching).
    pub prefix_caching: bool,
    /// KVCacheX: token slots per block.
    pub block_size: usize,
    /// KVCacheX: pool size as a multiple of `max_ctx` (room to keep several prefixes).
    pub pool_contexts: usize,
}

pub fn build_cache(kind: CacheKind, geom: KvGeometry, device: &Device) -> Result<Box<dyn KvCache>> {
    build_cache_with(kind, geom, device, CacheOptions::default())
}

pub fn build_cache_with(
    kind: CacheKind,
    geom: KvGeometry,
    device: &Device,
    opts: CacheOptions,
) -> Result<Box<dyn KvCache>> {
    let _ = &opts; // only the KVCacheX caches read the options
    let kvx = matches!(kind, CacheKind::Kvcachex | CacheKind::KvcachexGather);
    if geom.dtype == KV_INT8 && !kvx {
        // E47: int8 on the contiguous cache is a CUDA-only cache of its own.
        #[cfg(feature = "cuda")]
        if device.is_cuda() && matches!(kind, CacheKind::Contiguous | CacheKind::ContiguousRowK) {
            return Ok(Box::new(crate::cuda_decode::int8::Int8KvCache::new(
                geom, device,
            )?));
        }
        return Err(MiError::Unsupported(format!(
            "int8 KV needs --cache kvcachex (CPU, CUDA) or the contiguous cache on CUDA, not {kind:?} on {device:?}"
        )));
    }
    Ok(match kind {
        // Candle 0.11.1's Metal matmul rejects the transposed prefix view of K
        // ("Invalid arguments" from the strided-rhs check), so Metal uses row-major K.
        CacheKind::Contiguous => Box::new(
            ContiguousKvCache::with_layout(geom, device, false)?.with_in_place_attention(true),
        ),
        CacheKind::ContiguousRowK => Box::new(ContiguousKvCache::with_layout(geom, device, false)?),
        CacheKind::ContiguousMatmul => Box::new(ContiguousKvCache::with_layout(
            geom,
            device,
            device.is_cpu(),
        )?),
        CacheKind::Concat => Box::new(ConcatKvCache::new(geom)),
        #[cfg(feature = "kvcachex")]
        CacheKind::Kvcachex | CacheKind::KvcachexGather => {
            let pool = crate::kvx_adapter::KvxPool::for_session(geom, device, opts)?;
            Box::new(pool.sequence(kind == CacheKind::KvcachexGather))
        }
        #[cfg(not(feature = "kvcachex"))]
        CacheKind::Kvcachex | CacheKind::KvcachexGather => {
            return Err(MiError::Config(
                "this build has no KVCacheX support; rebuild with `--features kvcachex`".into(),
            ))
        }
    })
}

/// KV element type when the user does not choose one.
///
/// f16 on CUDA: it halves KV memory and traffic, enables the tensor-core flash-attention prefill (E34, and E48 for KVCacheX
/// pools, which read long prompts several times faster with it), and is llama.cpp's default too. f32 everywhere else: it is the
/// reference the other formats are compared with. KVCacheX's reference kernel (`MININFER_KVX_ATTN=reference`) reads f32 only.
pub fn default_kv_dtype(backend: crate::device::Backend, cache: CacheKind) -> DType {
    let kvx = matches!(cache, CacheKind::Kvcachex | CacheKind::KvcachexGather);
    let kernel = std::env::var("MININFER_KVX_ATTN");
    let reference = matches!(kernel.as_deref(), Ok("reference" | "ref"));
    if backend == crate::device::Backend::Cuda && !(kvx && reference) {
        DType::F16
    } else {
        DType::F32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int8_kv_bytes_include_one_scale_per_vector_and_the_native_cpu_caches_refuse_it() {
        let g = |dtype| KvGeometry {
            n_layer: 28,
            n_kv_head: 8,
            head_dim: 128,
            max_ctx: 1,
            dtype,
        };
        // Llama-3.2-3B: f16 2*28*8*128*2 = 114688 B/position; int8 2*28*8*(128+4) = 59136.
        assert_eq!(g(DType::F16).bytes_per_position(), 114_688);
        assert_eq!(g(KV_INT8).bytes_per_position(), 59_136);
        for kind in [CacheKind::Contiguous, CacheKind::Concat] {
            let r = build_cache(kind, g(KV_INT8), &Device::Cpu);
            assert!(r.is_err(), "{kind:?} on the CPU must reject int8 K/V");
        }
    }

    #[test]
    fn default_kv_dtype_is_f16_only_on_cuda() {
        use crate::device::Backend;
        for cache in [
            CacheKind::Contiguous,
            CacheKind::ContiguousRowK,
            CacheKind::ContiguousMatmul,
            CacheKind::Concat,
            CacheKind::Kvcachex,
            CacheKind::KvcachexGather,
        ] {
            assert_eq!(
                default_kv_dtype(Backend::Cuda, cache),
                DType::F16,
                "{cache:?}"
            );
            assert_eq!(
                default_kv_dtype(Backend::Cpu, cache),
                DType::F32,
                "{cache:?}"
            );
            assert_eq!(
                default_kv_dtype(Backend::Metal, cache),
                DType::F32,
                "{cache:?}"
            );
        }
    }

    fn geom(max_ctx: usize) -> KvGeometry {
        KvGeometry {
            n_layer: 2,
            n_kv_head: 2,
            head_dim: 4,
            max_ctx,
            dtype: DType::F32,
        }
    }

    fn rows(start: usize, s: usize, tag: f32) -> Tensor {
        // value encodes (head, position, dim) so read-back can be checked exactly
        let mut data = Vec::new();
        for h in 0..2 {
            for p in start..start + s {
                for d in 0..4 {
                    data.push(tag + (h * 1000 + p * 10 + d) as f32);
                }
            }
        }
        Tensor::from_vec(data, (2, s, 4), &Device::Cpu).unwrap()
    }

    fn exercise(cache: &mut dyn KvCache) {
        let mut pos = 0;
        for &s in &[3usize, 1, 1, 4] {
            for layer in 0..2 {
                let tag = layer as f32 * 100_000.0;
                let view = cache
                    .append(layer, &rows(pos, s, tag), &rows(pos, s, tag + 0.5))
                    .unwrap()
                    .dense()
                    .unwrap();
                let (k, v) = (view.k_rows().unwrap(), view.v.clone());
                assert_eq!(k.dims3().unwrap(), (2, pos + s, 4));
                assert_eq!(view.k_t().unwrap().dims3().unwrap(), (2, 4, pos + s));
                let want_k = rows(0, pos + s, tag);
                let want_v = rows(0, pos + s, tag + 0.5);
                let dk = (k - want_k)
                    .unwrap()
                    .abs()
                    .unwrap()
                    .max_all()
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap();
                let dv = (v - want_v)
                    .unwrap()
                    .abs()
                    .unwrap()
                    .max_all()
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap();
                assert_eq!((dk, dv), (0.0, 0.0), "layer {layer} pos {pos}");
            }
            cache.commit(s).unwrap();
            pos += s;
            assert_eq!(cache.len(), pos);
        }
        assert_eq!(
            cache.used_bytes(),
            pos * cache.geometry().bytes_per_position()
        );
        // truncate + re-append overwrites the tail correctly
        cache.truncate(5).unwrap();
        for layer in 0..2 {
            let tag = layer as f32 * 100_000.0;
            let k = cache
                .append(layer, &rows(5, 2, tag), &rows(5, 2, tag + 0.5))
                .unwrap()
                .dense()
                .unwrap()
                .k_rows()
                .unwrap();
            let d = (k - rows(0, 7, tag))
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert_eq!(d, 0.0);
        }
        cache.commit(2).unwrap();
        assert_eq!(cache.len(), 7);
        assert!(cache.truncate(8).is_err());
    }

    #[test]
    fn contiguous_append_readback_truncate() {
        let mut c = ContiguousKvCache::new(geom(16), &Device::Cpu).unwrap();
        assert_eq!(c.allocated_bytes(), 16 * 2 * 2 * 2 * 4 * 4);
        exercise(&mut c);
    }

    #[test]
    fn contiguous_row_k_append_readback_truncate() {
        let mut c = ContiguousKvCache::with_layout(geom(16), &Device::Cpu, false).unwrap();
        exercise(&mut c);
    }

    #[test]
    fn concat_append_readback_truncate() {
        let mut c = ConcatKvCache::new(geom(16));
        exercise(&mut c);
    }

    #[test]
    fn context_limit_is_enforced() {
        let mut c = ContiguousKvCache::new(geom(4), &Device::Cpu).unwrap();
        for l in 0..2 {
            c.append(l, &rows(0, 3, 0.), &rows(0, 3, 0.)).unwrap();
        }
        c.commit(3).unwrap();
        let e = c.append(0, &rows(3, 2, 0.), &rows(3, 2, 0.)).unwrap_err();
        assert!(matches!(
            e,
            MiError::ContextFull {
                needed: 5,
                max_ctx: 4
            }
        ));
        assert_eq!(c.len(), 3);
    }

    #[test]
    fn commit_requires_all_layers() {
        let mut c = ContiguousKvCache::new(geom(8), &Device::Cpu).unwrap();
        c.append(0, &rows(0, 2, 0.), &rows(0, 2, 0.)).unwrap();
        assert!(c.commit(2).is_err());
        assert_eq!(c.len(), 0);
    }

    #[test]
    fn shape_mismatch_rejected() {
        let mut c = ContiguousKvCache::new(geom(8), &Device::Cpu).unwrap();
        let bad = Tensor::zeros((3, 1, 4), DType::F32, &Device::Cpu).unwrap();
        assert!(c.append(0, &bad, &bad).is_err());
        assert!(c.append(5, &rows(0, 1, 0.), &rows(0, 1, 0.)).is_err());
    }

    #[test]
    fn sessions_are_isolated() {
        let mut a = ContiguousKvCache::new(geom(8), &Device::Cpu).unwrap();
        let mut b = ContiguousKvCache::new(geom(8), &Device::Cpu).unwrap();
        for l in 0..2 {
            a.append(l, &rows(0, 2, 1.), &rows(0, 2, 1.)).unwrap();
            b.append(l, &rows(0, 2, 2.), &rows(0, 2, 2.)).unwrap();
        }
        a.commit(2).unwrap();
        b.commit(2).unwrap();
        let ka = a
            .append(0, &rows(2, 1, 1.), &rows(2, 1, 1.))
            .unwrap()
            .dense()
            .unwrap()
            .k_rows()
            .unwrap();
        let d = (ka - rows(0, 3, 1.))
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(d, 0.0);
    }
}
