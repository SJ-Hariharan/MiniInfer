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

impl KvGeometry {
    /// Bytes for K+V of one position across all layers.
    pub fn bytes_per_position(&self) -> usize {
        2 * self.n_layer * self.n_kv_head * self.head_dim * self.dtype.size_in_bytes()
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

/// Storage strategy for one request's KV state.
pub trait KvCache {
    fn geometry(&self) -> KvGeometry;
    /// Committed positions.
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Write K/V for positions `len()..len()+s` of `layer` and return views of `0..len()+s`.
    /// `k`/`v` have shape `(n_kv_head, s, head_dim)`.
    fn append(&mut self, layer: usize, k: &Tensor, v: &Tensor) -> Result<KvView>;
    /// Mark `s` appended positions as committed (all layers must have been appended).
    fn commit(&mut self, s: usize) -> Result<()>;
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

    /// Called once per request before prefill. A cache with its own token-level prefix index
    /// (e.g. KVCacheX) matches `prompt` against it, positions itself after the reusable prefix
    /// (always leaving at least the last prompt token to compute) and returns `Some(kept)`.
    /// The default returns `None`: the session then applies its own longest-common-prefix
    /// reuse via [`KvCache::truncate`].
    fn start_request(&mut self, _prompt: &[u32]) -> Result<Option<usize>> {
        Ok(None)
    }

    /// Called by the model at the start of every forward with the tokens about to be
    /// appended (positions `len()..len()+tokens.len()`). Default: nothing to do.
    fn begin_step(&mut self, _tokens: &[u32]) -> Result<()> {
        Ok(())
    }

    /// Cache-specific counters for reports (hit rates etc.).
    fn stats_json(&self) -> serde_json::Value {
        serde_json::Value::Null
    }
}

fn check_input(g: &KvGeometry, layer: usize, k: &Tensor, v: &Tensor, len: usize) -> Result<usize> {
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

/// Baseline: one preallocated contiguous buffer per layer for K and V, sized for `max_ctx`.
///
/// Appends are in-place copies of the new rows only (`slice_set`), so a decode step costs
/// O(new tokens) cache writes; attention reads a view without copying.
/// Memory is reserved up front, which makes peak usage predictable.
///
/// With `k_transposed` (the default) K is stored as `(n_kv_head, head_dim, max_ctx)`, so
/// `q @ K^T` is a row-major matmul over a prefix view instead of a transposed strided one;
/// measured 1.8x faster attention at L=2048 on M1 CPU (docs/benchmark-methodology.md).
pub struct ContiguousKvCache {
    geom: KvGeometry,
    k_transposed: bool,
    k: Vec<Tensor>,
    v: Vec<Tensor>,
    len: usize,
    /// Positions written for the in-flight step, per layer (for commit validation).
    pending: Vec<usize>,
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
            k.push(Tensor::zeros(kshape, geom.dtype, device)?);
            v.push(Tensor::zeros(shape, geom.dtype, device)?);
        }
        Ok(Self {
            geom,
            k_transposed,
            k,
            v,
            len: 0,
            pending: vec![0; geom.n_layer],
        })
    }
}

impl KvCache for ContiguousKvCache {
    fn geometry(&self) -> KvGeometry {
        self.geom
    }
    fn len(&self) -> usize {
        self.len
    }
    fn append(&mut self, layer: usize, k: &Tensor, v: &Tensor) -> Result<KvView> {
        let s = check_input(&self.geom, layer, k, v, self.len)?;
        let v = v.to_dtype(self.geom.dtype)?.contiguous()?;
        let total = self.len + s;
        let k = if self.k_transposed {
            let kt = k.to_dtype(self.geom.dtype)?.t()?.contiguous()?; // (h, d, s)
            self.k[layer].slice_set(&kt, 2, self.len)?;
            self.k[layer].narrow(2, 0, total)?
        } else {
            self.k[layer].slice_set(&k.to_dtype(self.geom.dtype)?.contiguous()?, 1, self.len)?;
            self.k[layer].narrow(1, 0, total)?
        };
        self.v[layer].slice_set(&v, 1, self.len)?;
        self.pending[layer] = s;
        Ok(KvView {
            k,
            v: self.v[layer].narrow(1, 0, total)?,
            k_transposed: self.k_transposed,
        })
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
    fn append(&mut self, layer: usize, k: &Tensor, v: &Tensor) -> Result<KvView> {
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
        Ok(KvView {
            k,
            v,
            k_transposed: false,
        })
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
    /// Preallocated; K stored transposed on CPU, row-major on Metal (default).
    Contiguous,
    /// Preallocated, K stored row-major like V (ablation of the transposed layout).
    ContiguousRowK,
    /// Grow-by-concatenation, as in Candle's quantized_llama (comparison baseline).
    Concat,
    /// KVCacheX paged blocks with its exact prefix cache, attention served from a dense
    /// mirror of the active sequence (optional `kvcachex` feature).
    Kvcachex,
    /// KVCacheX gathering all K/V from its blocks every step (ablation of the mirror).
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
    /// KVCacheX: serve attention from a dense mirror (default) instead of gathering per step.
    pub kvx_mirror: bool,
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
    let _ = &opts;
    Ok(match kind {
        // Candle 0.11.1's Metal matmul rejects the transposed prefix view of K
        // ("Invalid arguments" from the strided-rhs check), so Metal uses row-major K.
        CacheKind::Contiguous => Box::new(ContiguousKvCache::with_layout(
            geom,
            device,
            device.is_cpu(),
        )?),
        CacheKind::ContiguousRowK => Box::new(ContiguousKvCache::with_layout(geom, device, false)?),
        CacheKind::Concat => Box::new(ConcatKvCache::new(geom)),
        #[cfg(feature = "kvcachex")]
        CacheKind::Kvcachex => Box::new(crate::kvx_adapter::KvxCache::new(
            geom,
            device,
            CacheOptions {
                kvx_mirror: true,
                ..opts
            },
        )?),
        #[cfg(feature = "kvcachex")]
        CacheKind::KvcachexGather => Box::new(crate::kvx_adapter::KvxCache::new(
            geom,
            device,
            CacheOptions {
                kvx_mirror: false,
                ..opts
            },
        )?),
        #[cfg(not(feature = "kvcachex"))]
        CacheKind::Kvcachex | CacheKind::KvcachexGather => {
            return Err(MiError::Config(
                "this build has no KVCacheX support; rebuild with `--features kvcachex`".into(),
            ))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
