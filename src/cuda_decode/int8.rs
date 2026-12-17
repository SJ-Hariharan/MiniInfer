//! E47: int8 K/V for the contiguous CUDA cache (`--kv-dtype int8` with the default cache).
//!
//! Format: KVCacheX's `int8-absmax-token-head` (see `int8_kv.cu`): per (layer, K or V, kv head,
//! position) vector, `head_dim` int8 values and one f32 scale; 2·L·Hkv·(d+4) bytes per position,
//! 0.52x f16 at d = 128. The cache answers [`KvAccess::Paged`] and runs its own attention:
//! prefill (s > 1) through E34's tensor-core kernel with dequantizing tile loads, decode (s == 1)
//! through a split-K kernel over the exact decoded values. Head dims 64 and 128, at most 8 query
//! heads per KV head, compute capability 7.5+ (checked when the cache is built).
//!
//! E58: the first [`sink_positions`] positions (default 4) are also kept in f16 and the attention
//! kernels read them from there (attention-sink protection; see `int8_kv.cu`).
//!
//! The kernels are an NVRTC module of their own, compiled when the first int8 cache is built, so
//! the f32/f16 kernels and their module are untouched by this path.

use std::sync::Arc;

use candle_core::cuda_backend::cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use candle_core::cuda_backend::cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use candle_core::{DType, Device, Tensor};

use super::{cerr, guard, sl, FLASH_BQ, FLASH_HEAD_DIMS, FLASH_THREADS, MAX_GROUP};
use crate::error::{MiError, Result};
use crate::kv_cache::{KvAccess, KvCache, KvGeometry, KV_INT8};

const SRC: &str = concat!(
    include_str!("kernels.cu"),
    include_str!("flash_prefill.cu"),
    include_str!("int8_kv.cu")
);
/// Positions per decode partition (`MI_PART` in kernels.cu).
const PART: usize = 64;
/// `MI_THREADS` in kernels.cu.
const THREADS: u32 = 128;
/// `MI_I8_WR_THREADS` in int8_kv.cu.
pub(crate) const WR_THREADS: u32 = 128;
/// `MI_I8_SINK_MAX` in int8_kv.cu.
pub const SINK_MAX: usize = 16;
/// E58 default: positions kept exact (f16) at the start of the int8 cache.
pub const SINK_DEFAULT: usize = 4;

/// Process-wide override of [`sink_positions`] (`usize::MAX` = none).
static SINK_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Overrides `MININFER_INT8_SINK` for caches built afterwards (`None` restores the env/default).
pub fn set_sink_override(n: Option<usize>) {
    SINK_OVERRIDE.store(
        n.map_or(usize::MAX, |n| n.min(SINK_MAX)),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// E58: how many leading positions an int8 cache built now keeps exact in f16: the override, else
/// `MININFER_INT8_SINK` (0..=16; 0 = the E47 format exactly), else [`SINK_DEFAULT`].
pub fn sink_positions() -> usize {
    let o = SINK_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
    if o != usize::MAX {
        return o;
    }
    std::env::var("MININFER_INT8_SINK")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(SINK_DEFAULT, |n| n.min(SINK_MAX))
}

pub(crate) struct I8Kernels {
    stream: Arc<CudaStream>,
    write: CudaFunction,
    flash: [CudaFunction; 2],
    /// E60: `mi_flash2_prefill_i8_d{64,128}` (the int8 copy of E50's v2 prefill).
    flash2: [CudaFunction; 2],
    part: [CudaFunction; 4],
    combine: CudaFunction,
    /// E59 device-step kernels: `mi_i8_kv_write_dev`, `mi_attn_part_vec_i8_d{64,128}_g{4,8}` (in
    /// that order) and this module's copy of kernels.cu's `mi_attn_combine`.
    pub(crate) write_dev: CudaFunction,
    pub(crate) part_vec: [CudaFunction; 4],
    pub(crate) combine_dev: CudaFunction,
}

static COMPILED: std::sync::Mutex<Vec<(usize, Arc<I8Kernels>)>> = std::sync::Mutex::new(Vec::new());

impl I8Kernels {
    pub(crate) fn shared(device: &Device) -> Result<Arc<Self>> {
        let Device::Cuda(d) = device else {
            return Err(cerr("int8 KV: not a CUDA device"));
        };
        let stream = d.cuda_stream();
        let key = Arc::as_ptr(&stream) as usize;
        let mut c = COMPILED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, k)) = c.iter().find(|(k, _)| *k == key) {
            return Ok(k.clone());
        }
        let ctx = stream.context().clone();
        let (major, minor) = ctx.compute_capability().map_err(cerr)?;
        let opts = CompileOptions {
            options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
            ..Default::default()
        };
        let ptx = compile_ptx_with_opts(SRC, opts)
            .map_err(|e| cerr(format!("int8 KV kernels: {e:?}")))?;
        let m = ctx.load_module(ptx).map_err(cerr)?;
        let f = |n: &str| m.load_function(n).map_err(cerr);
        let k = Arc::new(Self {
            write: f("mi_i8_kv_write")?,
            flash: [
                f("mi_flash_prefill_i8_d64")?,
                f("mi_flash_prefill_i8_d128")?,
            ],
            flash2: [
                f("mi_flash2_prefill_i8_d64")?,
                f("mi_flash2_prefill_i8_d128")?,
            ],
            part: [
                f("mi_attn_part_i8_d64_g4")?,
                f("mi_attn_part_i8_d64_g8")?,
                f("mi_attn_part_i8_d128_g4")?,
                f("mi_attn_part_i8_d128_g8")?,
            ],
            combine: f("mi_attn_combine_i8")?,
            write_dev: f("mi_i8_kv_write_dev")?,
            part_vec: [
                f("mi_attn_part_vec_i8_d64_g4")?,
                f("mi_attn_part_vec_i8_d64_g8")?,
                f("mi_attn_part_vec_i8_d128_g4")?,
                f("mi_attn_part_vec_i8_d128_g8")?,
            ],
            combine_dev: f("mi_attn_combine")?,
            stream,
        });
        c.push((key, k.clone()));
        Ok(k)
    }
}

/// Whether [`Int8KvCache`] supports this device and head dim (the query-head grouping, at most
/// 8 query heads per KV head, is checked at the first attention call).
pub fn int8_supported(device: &Device, head_dim: usize) -> bool {
    device.is_cuda()
        && FLASH_HEAD_DIMS.contains(&head_dim)
        && super::Kernels::shared(device)
            .map(|k| k.cc >= (7, 5))
            .unwrap_or(false)
}

/// One layer's int8 cache buffers ([`Int8KvCache::layer_buffers`]).
pub struct I8LayerBuffers<'a> {
    pub kq: &'a Tensor,
    pub vq: &'a Tensor,
    pub ks: &'a Tensor,
    pub vs: &'a Tensor,
    pub ksk: &'a Tensor,
    pub vsk: &'a Tensor,
    pub sink: usize,
}

/// Contiguous int8 K/V cache on one CUDA device (module docs).
pub struct Int8KvCache {
    geom: KvGeometry,
    device: Device,
    kernels: Arc<I8Kernels>,
    /// Per layer: K and V int8 payloads `(kvh, max_ctx, d)` (U8 storage, read as i8), K and V
    /// scales `(kvh, max_ctx)` f32.
    kq: Vec<Tensor>,
    vq: Vec<Tensor>,
    ks: Vec<Tensor>,
    vs: Vec<Tensor>,
    /// E58: per layer, f16 copies of K and V at positions `< sink`, `(kvh, max(sink, 1), d)` (the
    /// kernels take them as u16 bit patterns; one row when `sink == 0`, never read then).
    ksk: Vec<Tensor>,
    vsk: Vec<Tensor>,
    sink: usize,
    /// Decode workspace, sized for max_ctx at the first decode: partial sums `(n_head, n_part, d)`
    /// and (max, sum) per partition.
    part: Option<(CudaSlice<f32>, CudaSlice<f32>)>,
    /// Query heads, fixed by the first attention call.
    n_head: Option<usize>,
    len: usize,
    pending: Vec<usize>,
}

impl Int8KvCache {
    pub fn new(geom: KvGeometry, device: &Device) -> Result<Self> {
        if geom.dtype != KV_INT8 {
            return Err(MiError::Config(
                "Int8KvCache needs the int8 KV dtype".into(),
            ));
        }
        if !int8_supported(device, geom.head_dim) {
            return Err(MiError::Unsupported(format!(
                "int8 KV on the contiguous cache needs CUDA sm_75+ and head_dim 64 or 128 (got {})",
                geom.head_dim
            )));
        }
        let (kvh, ctx, d) = (geom.n_kv_head, geom.max_ctx, geom.head_dim);
        if [kvh, ctx, d]
            .iter()
            .any(|&x| x == 0 || x > u32::MAX as usize / 2)
        {
            return Err(MiError::Config(
                "int8 KV: dimensions must be non-zero and fit u32".into(),
            ));
        }
        let kernels = I8Kernels::shared(device)?;
        let alloc = |shape: (usize, usize, usize), dt| Tensor::zeros(shape, dt, device);
        let sink = sink_positions();
        let mut kq = Vec::with_capacity(geom.n_layer);
        let (mut vq, mut ks, mut vs) = (Vec::new(), Vec::new(), Vec::new());
        let (mut ksk, mut vsk) = (Vec::new(), Vec::new());
        for _ in 0..geom.n_layer {
            kq.push(alloc((kvh, ctx, d), DType::U8)?);
            vq.push(alloc((kvh, ctx, d), DType::U8)?);
            ks.push(Tensor::zeros((kvh, ctx), DType::F32, device)?);
            vs.push(Tensor::zeros((kvh, ctx), DType::F32, device)?);
            ksk.push(alloc((kvh, sink.max(1), d), DType::F16)?);
            vsk.push(alloc((kvh, sink.max(1), d), DType::F16)?);
        }
        Ok(Self {
            pending: vec![0; geom.n_layer],
            geom,
            device: device.clone(),
            kernels,
            kq,
            vq,
            ks,
            vs,
            ksk,
            vsk,
            sink,
            part: None,
            n_head: None,
            len: 0,
        })
    }

    fn workspace_bytes(&self) -> usize {
        self.part
            .as_ref()
            .map_or(0, |(a, m)| (a.len() + m.len()) * 4)
    }

    /// Bytes of the E58 f16 sink copies.
    fn sink_bytes(&self) -> usize {
        2 * self.geom.n_layer * self.geom.n_kv_head * self.sink.max(1) * self.geom.head_dim * 2
    }

    /// Positions kept exact in f16 (E58).
    pub fn sink(&self) -> usize {
        self.sink
    }

    /// E59: the whole buffers of `layer` for the device-resident decode step, which writes and
    /// reads them directly: `(kq, vq, ks, vs, ksk, vsk)` (payloads `(kvh, max_ctx, d)` U8, scales
    /// `(kvh, max_ctx)` f32, sink copies `(kvh, max(sink, 1), d)` f16).
    pub fn layer_buffers(&self, layer: usize) -> Option<I8LayerBuffers<'_>> {
        Some(I8LayerBuffers {
            kq: self.kq.get(layer)?,
            vq: self.vq.get(layer)?,
            ks: self.ks.get(layer)?,
            vs: self.vs.get(layer)?,
            ksk: self.ksk.get(layer)?,
            vsk: self.vsk.get(layer)?,
            sink: self.sink,
        })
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

    fn prefill(&self, layer: usize, q: &Tensor, h: usize, s: usize, scale: f32) -> Result<Tensor> {
        let (d, kvh) = (self.geom.head_dim, self.geom.n_kv_head);
        let out = Tensor::zeros((1, s, h * d), DType::F32, &self.device)?;
        {
            let (qg, og) = (guard(q)?, guard(&out)?);
            let (kqg, vqg, ksg, vsg) = (
                guard(&self.kq[layer])?,
                guard(&self.vq[layer])?,
                guard(&self.ks[layer])?,
                guard(&self.vs[layer])?,
            );
            let (qs, os) = (sl::<f32>(&qg)?, sl::<f32>(&og)?);
            let (kqs, vqs) = (sl::<u8>(&kqg)?, sl::<u8>(&vqg)?);
            let (kss, vss) = (sl::<f32>(&ksg)?, sl::<f32>(&vsg)?);
            let (kkg, vkg) = (guard(&self.ksk[layer])?, guard(&self.vsk[layer])?);
            let (kks, vks) = (sl::<half::f16>(&kkg)?, sl::<half::f16>(&vkg)?);
            let sink_u = self.sink as u32;
            let (h_u, kvh_u, s_u, off_u, ctx_u) = (
                h as u32,
                kvh as u32,
                s as u32,
                self.len as u32,
                self.geom.max_ctx as u32,
            );
            let scale_log2 = scale * std::f32::consts::LOG2_E;
            let g = h / kvh;
            if super::FlashKernel::from_env() == super::FlashKernel::V2 && g <= 8 {
                // E60: same launch shape as the f16 v2 kernel (mod.rs flash_prefill).
                let wph = if g >= 4 { 1 } else { 4 / g };
                let wph_u = wph as u32;
                let func = &self.kernels.flash2[usize::from(d == 128)];
                let cfg = LaunchConfig {
                    grid_dim: (s.div_ceil(16 * wph) as u32, kvh_u, 1),
                    block_dim: ((g * wph * 32) as u32, 1, 1),
                    shared_mem_bytes: 0,
                };
                // SAFETY: arguments mirror mi_flash2_prefill_i8_d{64,128}. q holds h * s * d f32 and
                // out s * h * d (shapes checked by `attend`); the payloads hold kvh * max_ctx * d bytes
                // and the scales kvh * max_ctx f32 (allocated so); a block has g * wph <= 8 warps, each
                // handling query head blockIdx.y * g + warp / wph < h and rows < s; the kernel reads
                // positions < offset + s <= max_ctx (append checked it) of KV heads < kvh, and the
                // sink copies (kvh * max(sink, 1) * d f16) only at positions < sink. sm_75+ was
                // checked at construction.
                #[allow(unsafe_code)]
                unsafe {
                    let mut b = self.kernels.stream.launch_builder(func);
                    b.arg(&qs)
                        .arg(&kqs)
                        .arg(&vqs)
                        .arg(&kss)
                        .arg(&vss)
                        .arg(&kks)
                        .arg(&vks)
                        .arg(&sink_u)
                        .arg(&os)
                        .arg(&h_u)
                        .arg(&kvh_u)
                        .arg(&s_u)
                        .arg(&off_u)
                        .arg(&ctx_u)
                        .arg(&scale_log2)
                        .arg(&wph_u);
                    b.launch(cfg).map_err(cerr)?;
                }
                super::note_flash2_call();
            } else {
                let func = &self.kernels.flash[usize::from(d == 128)];
                let cfg = LaunchConfig {
                    grid_dim: (s.div_ceil(FLASH_BQ) as u32, h_u, 1),
                    block_dim: (FLASH_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                };
                // SAFETY: arguments mirror mi_flash_prefill_i8_d{64,128}. q holds h * s * d f32 and out
                // s * h * d (shapes checked by `attend`); the payloads hold kvh * max_ctx * d bytes and the
                // scales kvh * max_ctx f32 (allocated so); the kernel reads positions < offset + s <= max_ctx
                // (append checked it) of KV heads < kvh. Device is sm_75+ (checked at construction). The sink
                // copies hold kvh * max(sink, 1) * d f16 and are read only at positions < sink.
                #[allow(unsafe_code)]
                unsafe {
                    let mut b = self.kernels.stream.launch_builder(func);
                    b.arg(&qs)
                        .arg(&kqs)
                        .arg(&vqs)
                        .arg(&kss)
                        .arg(&vss)
                        .arg(&kks)
                        .arg(&vks)
                        .arg(&sink_u)
                        .arg(&os)
                        .arg(&h_u)
                        .arg(&kvh_u)
                        .arg(&s_u)
                        .arg(&off_u)
                        .arg(&ctx_u)
                        .arg(&scale_log2);
                    b.launch(cfg).map_err(cerr)?;
                }
            }
        }
        Ok(out)
    }

    fn decode(&mut self, layer: usize, q: &Tensor, h: usize, scale: f32) -> Result<Tensor> {
        let (d, kvh) = (self.geom.head_dim, self.geom.n_kv_head);
        if self.part.is_none() {
            let n_part = self.geom.max_ctx.div_ceil(PART);
            let st = &self.kernels.stream;
            let oom = |e| MiError::OutOfMemory(format!("int8 KV decode workspace: {e}"));
            self.part = Some((
                st.alloc_zeros::<f32>(h * n_part * d).map_err(oom)?,
                st.alloc_zeros::<f32>(h * n_part * 2).map_err(oom)?,
            ));
        }
        let Some((part_acc, part_ml)) = self.part.as_mut() else {
            return Err(cerr("int8 KV decode workspace missing"));
        };
        let len = self.len + 1;
        let n_part = len.div_ceil(PART);
        let gm8 = h / kvh > 4;
        let func = &self.kernels.part[2 * usize::from(d == 128) + usize::from(gm8)];
        let out = Tensor::zeros((1, 1, h * d), DType::F32, &self.device)?;
        {
            let (qg, og) = (guard(q)?, guard(&out)?);
            let (kqg, vqg, ksg, vsg) = (
                guard(&self.kq[layer])?,
                guard(&self.vq[layer])?,
                guard(&self.ks[layer])?,
                guard(&self.vs[layer])?,
            );
            let (qs, os) = (sl::<f32>(&qg)?, sl::<f32>(&og)?);
            let (kqs, vqs) = (sl::<u8>(&kqg)?, sl::<u8>(&vqg)?);
            let (kss, vss) = (sl::<f32>(&ksg)?, sl::<f32>(&vsg)?);
            let (kkg, vkg) = (guard(&self.ksk[layer])?, guard(&self.vsk[layer])?);
            let (kks, vks) = (sl::<half::f16>(&kkg)?, sl::<half::f16>(&vkg)?);
            let sink_u = self.sink as u32;
            let (h_u, kvh_u, ctx_u, len_u, d_u, np_u) = (
                h as u32,
                kvh as u32,
                self.geom.max_ctx as u32,
                len as u32,
                d as u32,
                n_part as u32,
            );
            let cfg = LaunchConfig {
                grid_dim: (kvh_u, np_u, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: arguments mirror mi_attn_part_i8_d{64,128}_g{4,8}. Every launched partition
            // y < n_part = ceil(len / 64) holds positions y * 64 .. min(len, (y + 1) * 64) < max_ctx;
            // part_acc / part_ml were sized for ceil(max_ctx / 64) >= n_part partitions of h heads
            // (h is fixed after the first call, so the sizes stay valid); q
            // holds h * d f32 (checked in attend); the GQA group fits the GM template (attend checked
            // h / kvh <= 8; GM = 4 or 8 chosen above). The sink copies hold kvh * max(sink, 1) * d f16
            // and are read only at positions < sink.
            #[allow(unsafe_code)]
            unsafe {
                let mut b = self.kernels.stream.launch_builder(func);
                b.arg(&qs)
                    .arg(&kqs)
                    .arg(&vqs)
                    .arg(&kss)
                    .arg(&vss)
                    .arg(&kks)
                    .arg(&vks)
                    .arg(&sink_u)
                    .arg(&mut *part_acc)
                    .arg(&mut *part_ml)
                    .arg(&h_u)
                    .arg(&kvh_u)
                    .arg(&ctx_u)
                    .arg(&len_u)
                    .arg(&scale);
                b.launch(cfg).map_err(cerr)?;
            }
            let cfg = LaunchConfig {
                grid_dim: (h_u, 1, 1),
                block_dim: (THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: mi_attn_combine_i8 reads n_part partitions of each of the h heads (all
            // written by the launch above, same stream) and writes h * d f32 into out.
            #[allow(unsafe_code)]
            unsafe {
                let mut b = self.kernels.stream.launch_builder(&self.kernels.combine);
                b.arg(&*part_acc)
                    .arg(&*part_ml)
                    .arg(&os)
                    .arg(&d_u)
                    .arg(&np_u);
                b.launch(cfg).map_err(cerr)?;
            }
        }
        Ok(out)
    }
}

impl KvCache for Int8KvCache {
    fn geometry(&self) -> KvGeometry {
        self.geom
    }
    fn len(&self) -> usize {
        self.len
    }
    fn append(&mut self, layer: usize, k: &Tensor, v: &Tensor) -> Result<KvAccess> {
        let s = crate::kv_cache::check_input(&self.geom, layer, k, v, self.len)?;
        let (kvh, d) = (self.geom.n_kv_head, self.geom.head_dim);
        let k = k.to_dtype(DType::F32)?.contiguous()?;
        let v = v.to_dtype(DType::F32)?.contiguous()?;
        {
            let (kg, vg) = (guard(&k)?, guard(&v)?);
            let (kqg, vqg, ksg, vsg) = (
                guard(&self.kq[layer])?,
                guard(&self.vq[layer])?,
                guard(&self.ks[layer])?,
                guard(&self.vs[layer])?,
            );
            let (kv, vv) = (sl::<f32>(&kg)?, sl::<f32>(&vg)?);
            let (kqs, vqs) = (sl::<u8>(&kqg)?, sl::<u8>(&vqg)?);
            let (kss, vss) = (sl::<f32>(&ksg)?, sl::<f32>(&vsg)?);
            let (kkg, vkg) = (guard(&self.ksk[layer])?, guard(&self.vsk[layer])?);
            let (kks, vks) = (sl::<half::f16>(&kkg)?, sl::<half::f16>(&vkg)?);
            let sink_u = self.sink as u32;
            let warps = s * kvh * 2;
            let blocks = (warps * 32).div_ceil(WR_THREADS as usize).clamp(1, 4096) as u32;
            let (s_u, kvh_u, d_u, ctx_u, pos_u) = (
                s as u32,
                kvh as u32,
                d as u32,
                self.geom.max_ctx as u32,
                self.len as u32,
            );
            let cfg = LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (WR_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: arguments mirror mi_i8_kv_write. k/v are (kvh, s, d) f32 contiguous
            // (check_input + contiguous); each warp writes one vector at cache row
            // h * max_ctx + len + r with len + s <= max_ctx (check_input), d bytes of payload and one
            // scale, inside the (kvh, max_ctx, d) / (kvh, max_ctx) buffers. d is 64 or 128 (a multiple
            // of 32, as the warp loop needs). Grid-stride loop: any grid size covers every warp. Rows at
            // positions < sink (<= SINK_MAX) also go to the sink copies, (kvh, max(sink, 1), d) f16.
            #[allow(unsafe_code)]
            unsafe {
                let mut b = self.kernels.stream.launch_builder(&self.kernels.write);
                b.arg(&kv)
                    .arg(&vv)
                    .arg(&kqs)
                    .arg(&vqs)
                    .arg(&kss)
                    .arg(&vss)
                    .arg(&kks)
                    .arg(&vks)
                    .arg(&sink_u)
                    .arg(&s_u)
                    .arg(&kvh_u)
                    .arg(&d_u)
                    .arg(&ctx_u)
                    .arg(&pos_u);
                b.launch(cfg).map_err(cerr)?;
            }
        }
        self.pending[layer] = s;
        Ok(KvAccess::Paged)
    }
    fn attend(&mut self, layer: usize, q: &Tensor, scale: f32) -> Result<Tensor> {
        let (one, n_head, s, d) = q.dims4()?;
        let kvh = self.geom.n_kv_head;
        if !n_head.is_multiple_of(kvh) || n_head / kvh > MAX_GROUP.min(8) {
            return Err(MiError::Unsupported(format!(
                "int8 KV: {n_head} query heads over {kvh} KV heads (at most 8 per KV head)"
            )));
        }
        if *self.n_head.get_or_insert(n_head) != n_head {
            return Err(MiError::Config("int8 KV: query head count changed".into()));
        }
        if one != 1
            || d != self.geom.head_dim
            || layer >= self.geom.n_layer
            || self.pending[layer] != s
            || s == 0
        {
            return Err(MiError::Config(format!(
                "int8 attend: q {:?} does not match the step appended for layer {layer}",
                q.dims()
            )));
        }
        let q = q.to_dtype(DType::F32)?.contiguous()?;
        if s == 1 {
            self.decode(layer, &q, n_head, scale)
        } else {
            self.prefill(layer, &q, n_head, s, scale)
        }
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
        self.geom.bytes_full() + self.workspace_bytes() + self.sink_bytes()
    }
    fn name(&self) -> &'static str {
        "contiguous-int8"
    }
    fn as_int8_mut(&mut self) -> Option<&mut Int8KvCache> {
        Some(self)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn kernel_source_names_match() {
        for n in [
            "mi_i8_kv_write",
            "mi_flash_prefill_i8_d##DV",
            "mi_flash2_prefill_i8_d##DV",
            "mi_attn_part_i8_d##D##_g##GM",
            "mi_attn_combine_i8",
            "mi_i8_kv_write_dev",
            "mi_attn_part_vec_i8_d##D##_g##GM",
            "MI_ATTN_PART_VEC_I8(128, 8)",
            "MI_FA_I8_ENTRY(64)",
            "MI_FA_I8_ENTRY(128)",
            "MI_ATTN_PART_I8(128, 8)",
        ] {
            assert!(super::SRC.contains(n), "{n}");
        }
        assert!(super::SRC.contains("#define MI_I8_WR_THREADS 128"));
        assert!(super::SRC.contains(&format!("#define MI_I8_SINK_MAX {}", super::SINK_MAX)));
        assert!(super::SRC.contains("#define MI_PART 64"));
        assert!(super::SRC.contains("#define MI_THREADS 128"));
    }
}
