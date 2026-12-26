//! KVCacheX on CUDA (feature `kvcachex-cuda`).
//!
//! * K/V live in a KVCacheX [`CudaKvStorage`]: one device allocation in KVCacheX's block layout,
//!   allocated **on Candle's own CUDA stream** (`CudaKvStorage::on_stream`), so every KVCacheX
//!   copy is ordered with Candle's kernels by stream order, with no extra synchronization and no
//!   second stream.
//! * Writes: the new K/V rows (already on the device) are copied device-to-device into the
//!   sequence's blocks with `PagedKvCache::write_range_device` (one copy per block run).
//! * Attention (prefill and decode): KVCacheX's `kvx-paged-attention` kernel reads K/V **in
//!   place** from the pool through the sequence's block table (uploaded only when it changes),
//!   one launch per layer and step, on Candle's stream. The output is returned as a new Candle
//!   tensor. No K/V crosses PCIe and no dense copy of the cache is made.
//!
//! Formats: f16 (the command line's default), f32 and int8 (`int8-absmax-token-head`). f32 rows are written with
//! device copies; f16/int8 rows are converted/quantized by KVCacheX's write kernel straight into
//! the blocks (one launch per layer and step), and split-K attention dequantizes them in registers.
//! f16/int8 need the split-K algorithm (the default). The reference kernel (f32 only) is limited
//! to `kvx_paged_attention::MAX_CONTEXT` attended positions per call.
//!
//! This module has **no** `unsafe` code: the one kernel launch is inside `kvx-paged-attention`,
//! behind its validating safe API. Validated only on Tesla T4s, on Kaggle and Colab (see
//! GPU_VALIDATION.md); it cannot be built on a machine without the CUDA toolkit.

use std::cell::RefCell;
use std::sync::Arc;

use candle_core::{
    CpuStorage, CudaStorage, CustomOp1, DType, Device, Layout, Shape, Storage, Tensor,
};
use kvcachex::cudarc::driver::{CudaStream, CudaView};
use kvcachex::{
    CacheConfig, CudaKvFormat, CudaKvStorage, DevicePool, DevicePoolMut, ModelGeometry,
    PagedKvCache, SeqId,
};
use kvx_paged_attention::batch::{BatchCounters, BatchDecoder, BatchSeq, BATCH_HEAD_DIMS};
use kvx_paged_attention::{KvPool, KvPoolMut, PagedAttention, PoolLayout, Query, MAX_CONTEXT};

use super::kvx_err;
use crate::error::{MiError, Result};

fn cerr(msg: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::Msg(msg.to_string())
}

/// Candle's CUDA stream for `device`.
pub fn stream_of(device: &Device) -> Result<Arc<CudaStream>> {
    match device {
        Device::Cuda(d) => Ok(d.cuda_stream()),
        other => Err(MiError::Device(format!(
            "expected a CUDA device, got {other:?}"
        ))),
    }
}

/// `(name, (major, minor))` of the CUDA device behind `device`.
pub fn device_name(device: &Device) -> Result<(String, (i32, i32))> {
    let ctx = stream_of(device)?.context().clone();
    let name = ctx
        .name()
        .map_err(|e| MiError::Device(format!("cuDeviceGetName: {e}")))?;
    let cc = ctx
        .compute_capability()
        .map_err(|e| MiError::Device(format!("compute capability: {e}")))?;
    Ok((name, cc))
}

/// `(used, total)` device memory in bytes from the driver (`cuMemGetInfo`).
pub fn device_memory(device: &Device) -> Result<(usize, usize)> {
    let (free, total) = stream_of(device)?
        .context()
        .mem_get_info()
        .map_err(|e| MiError::Device(format!("cuMemGetInfo: {e}")))?;
    Ok((total - free, total))
}

/// The device-resident `PagedKvCache` plus the compiled paged-attention kernel.
pub struct CudaPaged {
    pub(super) cache: PagedKvCache<CudaKvStorage>,
    kernel: PagedAttention,
    device: Device,
    format: CudaKvFormat,
    head_dim: usize,
    /// Batched decode (Phase IV C1-C4), created on first use.
    batch: Option<BatchDecoder>,
    /// Generation of the plan the current batched step was built with.
    batch_gen: u64,
    /// `(seq, pos)` the current batched step writes (checked again by KVCacheX every layer).
    batch_writes: Vec<(SeqId, usize)>,
}

impl CudaPaged {
    pub(super) fn new(
        mg: &ModelGeometry,
        device: &Device,
        cfg: CacheConfig,
        dtype: DType,
    ) -> Result<Self> {
        let stream = stream_of(device)?;
        let format = match dtype {
            DType::F32 => CudaKvFormat::F32,
            DType::F16 => CudaKvFormat::F16,
            d if d == crate::kv_cache::KV_INT8 => CudaKvFormat::Int8,
            other => {
                return Err(MiError::Unsupported(format!(
                    "KVCacheX CUDA storage holds f32, f16 or int8 K/V, not {other:?}"
                )))
            }
        };
        let storage = CudaKvStorage::on_stream_with_format(
            stream.clone(),
            mg,
            cfg.block_size,
            cfg.num_blocks,
            format,
        )
        .map_err(|e| MiError::OutOfMemory(format!("kvcachex device pool: {e}")))?;
        let cache = PagedKvCache::with_storage(cfg, storage).map_err(kvx_err)?;
        // NVRTC compile (once per process and architecture) happens here, not in a forward.
        // KVCacheX's split-K kernel is the default: on a T4 (2026-12-09) it passed every kernel
        // GPU test and decoded SmolLM2 1.83x faster than the reference kernel at 1024 tokens
        // (kernel alone 2.1-8.1x at 2k-12k positions), with no 12,160-position ceiling.
        // `MININFER_KVX_ATTN=reference` selects the reference kernel.
        let algo = match std::env::var("MININFER_KVX_ATTN").as_deref() {
            Err(_) | Ok("") | Ok("splitk") => kvx_paged_attention::Algorithm::SplitK,
            Ok(v) => kvx_paged_attention::Algorithm::parse(v).ok_or_else(|| {
                MiError::Config(format!(
                    "MININFER_KVX_ATTN={v}: expected reference or splitk"
                ))
            })?,
        };
        if format != CudaKvFormat::F32 && algo != kvx_paged_attention::Algorithm::SplitK {
            return Err(MiError::Config(format!(
                "{format:?} KVCacheX storage needs the split-K kernel (MININFER_KVX_ATTN=splitk)"
            )));
        }
        let mut kernel = PagedAttention::with_algorithm(stream, algo)
            .map_err(|e| MiError::Device(format!("loading the paged-attention kernel: {e}")))?;
        // E48: prefill (more than one query row) through KVCacheX's paged flash kernel (tensor
        // cores, K/V converted to f16 in shared memory) on sm_75+ for head_dim 64/128, for f16
        // and int8 pools only. An f32 pool keeps exact f32 split-K attention, as the contiguous
        // f32 cache does (s22: flash over an f32 pool rounds K/V to f16 and moved prefix-reuse
        // logits by 4.9e-3, against the f32 same-device bound of 1e-3).
        // `MININFER_KVX_PREFILL=splitk` keeps every format on the split-K kernel.
        let flash = match std::env::var("MININFER_KVX_PREFILL").as_deref() {
            Err(_) | Ok("") | Ok("flash") => true,
            Ok("splitk") => false,
            Ok(v) => {
                return Err(MiError::Config(format!(
                    "MININFER_KVX_PREFILL={v}: expected flash or splitk"
                )))
            }
        };
        let (major, minor) = kernel
            .stream()
            .context()
            .compute_capability()
            .map_err(|e| MiError::Device(format!("compute capability: {e}")))?;
        if flash
            && format != CudaKvFormat::F32
            && (major, minor) >= (7, 5)
            && kvx_paged_attention::FLASH_HEAD_DIMS.contains(&(mg.head_dim as usize))
        {
            kernel
                .set_flash_prefill(true)
                .map_err(|e| MiError::Device(format!("loading the paged flash prefill: {e}")))?;
        }
        Ok(Self {
            cache,
            kernel,
            device: device.clone(),
            format,
            head_dim: mg.head_dim as usize,
            batch: None,
            batch_gen: 0,
            batch_writes: Vec::new(),
        })
    }

    /// Whether the batched decode kernels cover this pool (head_dim compiled).
    pub fn batch_supported(&self) -> bool {
        BATCH_HEAD_DIMS.contains(&self.head_dim)
    }

    /// Counters of the batched decoder (zero if it was never used).
    pub fn batch_counters(&self) -> BatchCounters {
        self.batch
            .as_ref()
            .map(|b| b.counters())
            .unwrap_or_default()
    }

    /// Block-table uploads of the single-sequence kernel object so far.
    pub fn table_uploads(&self) -> usize {
        self.kernel.table_uploads()
    }

    /// Starts one batched decode step: for every sequence `(seq, pos, write)` (`pos` = the new
    /// row's position, `write` = whether it must be stored), takes copy-on-write of the block that
    /// will hold `pos` FIRST (so no page changes during the step's layers), then uploads one plan
    /// for all sequences. Every layer of the step reuses it ([`Self::batch_layer`]).
    pub(super) fn batch_begin(&mut self, seqs: &[(SeqId, usize, bool)]) -> Result<()> {
        if self.batch.is_none() {
            let stream = self.kernel.stream().clone();
            self.batch = Some(BatchDecoder::new(stream).map_err(|e| {
                MiError::Device(format!("loading the batched decode kernels: {e}"))
            })?);
        }
        let mut tables = Vec::with_capacity(seqs.len());
        for &(seq, pos, write) in seqs {
            let t: Vec<u32> = if write {
                self.cache
                    .device_write_target(seq, pos, 1)
                    .map_err(kvx_err)?
                    .0
            } else {
                self.cache
                    .manager()
                    .block_table(seq)
                    .map_err(kvx_err)?
                    .iter()
                    .map(|b| b.index())
                    .collect()
            };
            tables.push(t);
        }
        let plan: Vec<BatchSeq> = seqs
            .iter()
            .zip(&tables)
            .map(|(&(_, pos, write), t)| BatchSeq {
                pages: t,
                len: pos + 1,
                write_pos: write.then_some(pos),
            })
            .collect();
        let layout = self.pool_layout()?;
        let bd = self
            .batch
            .as_mut()
            .ok_or_else(|| MiError::Device("batch decoder missing".into()))?;
        self.batch_gen = bd
            .set_plan(&layout, &plan)
            .map_err(|e| MiError::Device(e.to_string()))?;
        self.batch_writes = seqs.iter().filter(|s| s.2).map(|s| (s.0, s.1)).collect();
        Ok(())
    }

    /// One layer of a batched decode step: writes `k`/`v` (`(1, kv_heads, B, d)`) rows and
    /// attends `q` (`(1, n_head, B, d)`, RoPE applied) through the step's plan. Returns
    /// `(1, B, n_head * d)`.
    pub(super) fn batch_layer(
        &mut self,
        layer: usize,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
    ) -> Result<Tensor> {
        let (_, n_head, b, d) = q.dims4()?;
        let layout = self.pool_layout()?;
        let bd = self
            .batch
            .as_mut()
            .ok_or_else(|| MiError::Device("batch decoder missing".into()))?;
        // The plan must be the one this step uploaded (nothing re-planned mid-step).
        if bd.plan_generation() != self.batch_gen || bd.plan_len() != b || layout.head_dim != d {
            return Err(MiError::Cache(format!(
                "batched decode: stale plan (generation {} vs {}, {} vs {b} sequences)",
                bd.plan_generation(),
                self.batch_gen,
                bd.plan_len()
            )));
        }
        // Rows position-major: (B, kv_heads * d) and (B, n_head, d), f32 contiguous.
        let rows = |t: &Tensor| -> Result<Tensor> {
            Ok(t.squeeze(0)?
                .transpose(0, 1)?
                .to_dtype(DType::F32)?
                .contiguous()?)
        };
        let (kr, vr) = (rows(k)?, rows(v)?);
        let storage = self
            .cache
            .device_batch_write_target(&self.batch_writes)
            .map_err(kvx_err)?;
        with_view(&kr, |kv| {
            with_view(&vr, |vv| {
                let pool = match storage.device_pool_mut() {
                    DevicePoolMut::F32(p) => KvPoolMut::F32(p),
                    DevicePoolMut::F16(p) => KvPoolMut::F16(p),
                    DevicePoolMut::Int8 { q, scales } => KvPoolMut::Int8 { q, scales },
                };
                bd.write(pool, &layout, layer, kv, vv).map_err(cerr)
            })
        })?;
        let qn = rows(q)?; // (B, H, d)
        let pool = match self.cache.storage().device_pool() {
            DevicePool::F32(p) => KvPool::F32(p),
            DevicePool::F16(p) => KvPool::F16(p),
            DevicePool::Int8 { q, scales } => KvPool::Int8 { q, scales },
        };
        let y = qn.apply_op1_no_bwd(&BatchAttend {
            dec: RefCell::new(bd),
            pool,
            layout,
            layer,
            n_heads: n_head,
            scale,
        })?;
        Ok(y.reshape((1, b, n_head * d))?)
    }

    /// The pool layout as the kernels see it.
    fn pool_layout(&self) -> Result<PoolLayout> {
        let bl = *kvcachex::KvStorage::layout(self.cache.storage());
        let d = self.head_dim;
        if d == 0 || !bl.width.is_multiple_of(d) {
            return Err(MiError::Config(format!(
                "K/V width {} is not a multiple of head_dim {d}",
                bl.width
            )));
        }
        Ok(PoolLayout {
            num_blocks: bl.num_blocks,
            layers: bl.layers,
            block_size: bl.block_size,
            kv_heads: bl.width / d,
            head_dim: d,
        })
    }

    /// Prefill calls served by KVCacheX's paged flash kernel.
    pub fn flash_prefill_calls(&self) -> usize {
        self.kernel.flash_calls()
    }

    /// Device storage format of the pool.
    pub fn format(&self) -> CudaKvFormat {
        self.format
    }

    /// NVRTC architecture the kernel was compiled for (e.g. `compute_75`).
    pub fn ptx_arch(&self) -> &str {
        self.kernel.ptx_arch()
    }

    /// Writes K/V `(kv_heads, n, d)` (device tensors) for positions `start..start + n`.
    pub(super) fn write(
        &mut self,
        seq: SeqId,
        start: usize,
        layer: usize,
        k: &Tensor,
        v: &Tensor,
    ) -> Result<()> {
        // KVCacheX rows are position-major: (n, kv_heads * d).
        let rows = |t: &Tensor| -> Result<Tensor> {
            Ok(t.to_dtype(DType::F32)?.transpose(0, 1)?.contiguous()?)
        };
        let (kr, vr) = (rows(k)?, rows(v)?);
        if self.format == CudaKvFormat::F32 {
            let cache = &mut self.cache;
            with_view(&kr, |kv| {
                with_view(&vr, |vv| {
                    cache
                        .write_range_device(seq, start, layer as u32, kv, vv)
                        .map_err(|e| cerr(kvx_err(e)))
                })
            })?;
            return Ok(());
        }
        // f16 / int8: KVCacheX makes the blocks writable (copy-on-write of shared prefix
        // blocks), then its write kernel converts/quantizes the rows into them in one launch.
        let layout = self.pool_layout()?;
        let n = kr.dim(0)?;
        let (table, storage) = self
            .cache
            .device_write_target(seq, start, n)
            .map_err(kvx_err)?;
        let kernel = &mut self.kernel;
        with_view(&kr, |kv| {
            with_view(&vr, |vv| {
                let pool = match storage.device_pool_mut() {
                    DevicePoolMut::F16(b) => KvPoolMut::F16(b),
                    DevicePoolMut::Int8 { q, scales } => KvPoolMut::Int8 { q, scales },
                    DevicePoolMut::F32(_) => return Err(cerr("f32 pool on the f16/int8 path")),
                };
                kernel
                    .write_kv(pool, &layout, layer, start, &table, kv, vv)
                    .map_err(cerr)
            })
        })?;
        Ok(())
    }

    /// Paged attention for `q` `(1, n_head, s, d)` at positions `offset..offset + s`.
    pub(super) fn attend(
        &mut self,
        seq: SeqId,
        layer: usize,
        q: &Tensor,
        offset: usize,
        scale: f32,
    ) -> Result<Tensor> {
        let (_, n_head, s, d) = q.dims4()?;
        if self.kernel.algorithm() == kvx_paged_attention::Algorithm::Reference
            && offset + s > MAX_CONTEXT
        {
            return Err(MiError::Unsupported(format!(
                "paged attention kernel supports at most {MAX_CONTEXT} positions, got {}",
                offset + s
            )));
        }
        let layout = self.pool_layout()?;
        if layout.head_dim != d {
            return Err(MiError::Config(format!(
                "query head_dim {d} differs from the pool's {}",
                layout.head_dim
            )));
        }
        let table: Vec<u32> = self
            .cache
            .manager()
            .block_table(seq)
            .map_err(kvx_err)?
            .iter()
            .map(|b| b.index())
            .collect();
        // The kernel takes queries as [n, n_heads, head_dim].
        let qn = q.to_dtype(DType::F32)?.transpose(1, 2)?.contiguous()?; // (1, s, H, d)
        let pool = match self.cache.storage().device_pool() {
            DevicePool::F32(b) => KvPool::F32(b),
            DevicePool::F16(b) => KvPool::F16(b),
            DevicePool::Int8 { q, scales } => KvPool::Int8 { q, scales },
        };
        let y = qn.apply_op1_no_bwd(&PagedAttend {
            kernel: RefCell::new(&mut self.kernel),
            pool,
            layout,
            table,
            layer,
            n_heads: n_head,
            index_pos: offset,
            scale,
        })?;
        debug_assert!(y.device().same_device(&self.device));
        Ok(y.reshape((1, s, n_head * d))?)
    }
}

/// Borrows the f32 device buffer behind a contiguous CUDA tensor.
fn with_view<T>(
    t: &Tensor,
    f: impl FnOnce(&CudaView<'_, f32>) -> candle_core::Result<T>,
) -> candle_core::Result<T> {
    if t.dtype() != DType::F32 || !t.is_contiguous() {
        return Err(cerr("expected a contiguous f32 tensor"));
    }
    let (storage, layout) = t.storage_and_layout();
    let Storage::Cuda(cs) = &*storage else {
        return Err(cerr("expected a CUDA tensor"));
    };
    let slice = cs.as_cuda_slice::<f32>()?;
    let start = layout.start_offset();
    let view = slice
        .try_slice(start..start + t.elem_count())
        .ok_or_else(|| cerr("tensor view out of range"))?;
    f(&view)
}

/// Runs the paged-attention kernel on a query tensor; the output is new device storage.
struct PagedAttend<'a> {
    kernel: RefCell<&'a mut PagedAttention>,
    pool: KvPool<'a>,
    layout: PoolLayout,
    table: Vec<u32>,
    layer: usize,
    n_heads: usize,
    index_pos: usize,
    scale: f32,
}

impl CustomOp1 for PagedAttend<'_> {
    fn name(&self) -> &'static str {
        "mininfer-kvcachex-paged-attention"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> candle_core::Result<(CpuStorage, Shape)> {
        Err(cerr("kvcachex paged attention runs on CUDA only"))
    }

    fn cuda_fwd(
        &self,
        q: &CudaStorage,
        layout: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        if !layout.is_contiguous() {
            return Err(cerr("paged attention needs a contiguous query"));
        }
        let elems = layout.shape().elem_count();
        let start = layout.start_offset();
        let qs = q.as_cuda_slice::<f32>()?;
        let qv = qs
            .try_slice(start..start + elems)
            .ok_or_else(|| cerr("query view out of range"))?;
        let stream = self.kernel.borrow().stream().clone();
        let mut out = stream
            .alloc_zeros::<f32>(elems)
            .map_err(|e| cerr(format!("allocating attention output: {e}")))?;
        let query = Query {
            layer: self.layer,
            n_heads: self.n_heads,
            index_pos: self.index_pos,
            block_table: &self.table,
            scale: self.scale,
        };
        self.kernel
            .borrow_mut()
            .forward_pool(self.pool, &self.layout, &query, &qv, &mut out.as_view_mut())
            .map_err(cerr)?;
        Ok((
            CudaStorage::wrap_cuda_slice(out, q.device.clone()),
            layout.shape().clone(),
        ))
    }
}

/// Runs the batched decode kernel on `(B, H, d)` queries; the output is new device storage.
struct BatchAttend<'a> {
    dec: RefCell<&'a mut BatchDecoder>,
    pool: KvPool<'a>,
    layout: PoolLayout,
    layer: usize,
    n_heads: usize,
    scale: f32,
}

impl CustomOp1 for BatchAttend<'_> {
    fn name(&self) -> &'static str {
        "mininfer-kvcachex-batched-decode"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> candle_core::Result<(CpuStorage, Shape)> {
        Err(cerr("kvcachex batched decode runs on CUDA only"))
    }

    fn cuda_fwd(
        &self,
        q: &CudaStorage,
        layout: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        if !layout.is_contiguous() {
            return Err(cerr("batched decode needs a contiguous query"));
        }
        let elems = layout.shape().elem_count();
        let start = layout.start_offset();
        let qs = q.as_cuda_slice::<f32>()?;
        let qv = qs
            .try_slice(start..start + elems)
            .ok_or_else(|| cerr("query view out of range"))?;
        let stream = self.dec.borrow().stream().clone();
        let mut out = stream
            .alloc_zeros::<f32>(elems)
            .map_err(|e| cerr(format!("allocating attention output: {e}")))?;
        self.dec
            .borrow_mut()
            .decode(
                self.pool,
                &self.layout,
                self.layer,
                self.n_heads,
                self.scale,
                &qv,
                &mut out.as_view_mut(),
            )
            .map_err(cerr)?;
        Ok((
            CudaStorage::wrap_cuda_slice(out, q.device.clone()),
            layout.shape().clone(),
        ))
    }
}
