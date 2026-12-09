//! Device-resident single-sequence decode for the CUDA backend (experiment E31).
//!
//! MiniInfer's ordinary decode step builds ~50 Candle operations per layer whose arguments (the
//! cache offset, the RoPE row, the attention length) change every token, and each operation is
//! launched from the host. On CUDA that host-side dispatch, not the GPU, bounds decode (measured
//! flat ~90 tok/s at every context length on an RTX 4070 laptop, E23). This module keeps every
//! per-token quantity in device memory instead:
//!
//! * `tok` / `pos` (u32 device scalars): the token being fed and its position;
//! * RoPE rows selected with `index_select(pos)`;
//! * K/V written into the session's contiguous cache at `pos` by a kernel;
//! * attention by a fixed-grid split-K kernel pair that reads the length from `pos`;
//! * greedy argmax written back into `tok`, then `pos += 1`.
//!
//! The step therefore has the same launches with the same arguments every time, so it can be
//! captured once as a CUDA graph and replayed ([`DecodeMode::Graph`]); Candle 0.11.1 supports
//! capture through its H2D parameter cache (`CudaDevice::enable_cuda_graph_htod_cache`).
//! [`DecodeMode::Eager`] runs the same step without a graph (fewer launches than the ordinary
//! path: one K/V write and two attention kernels per layer instead of ~14 operations).
//!
//! Scope: one sequence, greedy sampling, the contiguous cache in f32 or f16. Everything else uses
//! the ordinary decode path.

use std::sync::Arc;

use candle_core::cuda_backend::cudarc::driver::{
    sys, CudaFunction, CudaGraph, CudaSlice, CudaStream, CudaView, LaunchConfig, PushKernelArg,
};
use candle_core::cuda_backend::cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use candle_core::{DType, Device, Storage, Tensor};

use crate::error::{MiError, Result};

/// CUDA source of the decode kernels (compiled with NVRTC on first use).
pub const KERNELS_SRC: &str = include_str!("kernels.cu");
/// Positions per attention partition (`MI_PART` in the kernel source).
pub const PART: usize = 64;
const THREADS: u32 = 128;
/// Largest head dimension the kernels accept (`MI_MAX_D`).
pub const MAX_HEAD_DIM: usize = 256;
/// Largest query-head group per KV head (`MI_MAX_G`): one attention block serves a whole group.
pub const MAX_GROUP: usize = 8;

fn cerr(e: impl std::fmt::Display) -> MiError {
    MiError::Config(format!("cuda decode: {e}"))
}

/// How [`crate::generate::Session`] runs greedy single-sequence decode on CUDA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeMode {
    /// The ordinary Candle forward (host-side arguments, one launch per op).
    Off,
    /// The device-resident step, launched op by op.
    Eager,
    /// The device-resident step captured once as a CUDA graph and replayed.
    Graph,
}

/// Process-wide override of [`DecodeMode::from_env`] (0 = none, 1 = off, 2 = eager, 3 = graph).
static MODE_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

impl DecodeMode {
    /// Overrides the environment for this process (`None` restores it). For tests and A/Bs.
    pub fn set_override(m: Option<Self>) {
        let v = match m {
            None => 0,
            Some(Self::Off) => 1,
            Some(Self::Eager) => 2,
            Some(Self::Graph) => 3,
        };
        MODE_OVERRIDE.store(v, std::sync::atomic::Ordering::Relaxed);
    }

    /// The override if set, else `MININFER_CUDA_DECODE=off|eager|graph`; default `graph`
    /// (validated on a T4 2026-12-09: tokens match the ordinary path, SmolLM2 decode 1.45x /
    /// 1.36x at 128 / 1024 tokens with f16 KV, Llama-3.2-1B 1.03x / 1.04x).
    pub fn from_env() -> Self {
        match MODE_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
            1 => return Self::Off,
            2 => return Self::Eager,
            3 => return Self::Graph,
            _ => {}
        }
        match std::env::var("MININFER_CUDA_DECODE").as_deref() {
            Ok("off") => Self::Off,
            Ok("eager") => Self::Eager,
            _ => Self::Graph,
        }
    }
}

/// Compiled kernels for one CUDA context.
pub struct Kernels {
    stream: Arc<CudaStream>,
    kv_write_f32: CudaFunction,
    kv_write_f16: CudaFunction,
    part_f32: CudaFunction,
    part_f16: CudaFunction,
    combine: CudaFunction,
    pos_inc: CudaFunction,
    rmsnorm: CudaFunction,
    add_rmsnorm: CudaFunction,
    silu_mul: CudaFunction,
}

/// Compiled kernels per CUDA stream (NVRTC takes ~100 ms: once per process, not per request).
static COMPILED: std::sync::Mutex<Vec<(usize, Arc<Kernels>)>> = std::sync::Mutex::new(Vec::new());

impl Kernels {
    pub fn new(device: &Device) -> Result<Self> {
        let Device::Cuda(d) = device else {
            return Err(cerr("not a CUDA device"));
        };
        let stream = d.cuda_stream();
        let ctx = stream.context().clone();
        let (major, minor) = ctx.compute_capability().map_err(cerr)?;
        let opts = CompileOptions {
            options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
            ..Default::default()
        };
        let ptx = compile_ptx_with_opts(KERNELS_SRC, opts).map_err(|e| cerr(format!("{e:?}")))?;
        let m = ctx.load_module(ptx).map_err(cerr)?;
        let f = |n: &str| m.load_function(n).map_err(cerr);
        Ok(Self {
            kv_write_f32: f("mi_kv_write_f32")?,
            kv_write_f16: f("mi_kv_write_f16")?,
            part_f32: f("mi_attn_part_f32")?,
            part_f16: f("mi_attn_part_f16")?,
            combine: f("mi_attn_combine")?,
            pos_inc: f("mi_pos_inc")?,
            rmsnorm: f("mi_rmsnorm_f32")?,
            add_rmsnorm: f("mi_add_rmsnorm_f32")?,
            silu_mul: f("mi_silu_mul_f32")?,
            stream,
        })
    }

    /// The kernels for `device`, compiled on first use and shared afterwards.
    pub fn shared(device: &Device) -> Result<Arc<Self>> {
        let Device::Cuda(d) = device else {
            return Err(cerr("not a CUDA device"));
        };
        let key = Arc::as_ptr(&d.cuda_stream()) as usize;
        let mut c = COMPILED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, k)) = c.iter().find(|(k, _)| *k == key) {
            return Ok(k.clone());
        }
        let k = Arc::new(Self::new(device)?);
        c.push((key, k.clone()));
        Ok(k)
    }
}

/// Geometry the kernels need, checked once.
#[derive(Debug, Clone, Copy)]
pub struct Dims {
    pub n_head: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub max_ctx: usize,
    pub k_transposed: bool,
    pub kv_dtype: DType,
}

impl Dims {
    fn check(&self) -> Result<()> {
        if self.head_dim == 0 || self.head_dim > MAX_HEAD_DIM {
            return Err(cerr(format!(
                "head_dim {} not in 1..={MAX_HEAD_DIM}",
                self.head_dim
            )));
        }
        if self.n_kv_head == 0 || !self.n_head.is_multiple_of(self.n_kv_head) {
            return Err(cerr("n_head must be a multiple of n_kv_head"));
        }
        if self.n_head / self.n_kv_head > MAX_GROUP {
            return Err(cerr(format!(
                "{} query heads per KV head (at most {MAX_GROUP})",
                self.n_head / self.n_kv_head
            )));
        }
        if self.max_ctx == 0 || self.max_ctx > u32::MAX as usize / 2 {
            return Err(cerr("bad max_ctx"));
        }
        if !matches!(self.kv_dtype, DType::F32 | DType::F16) {
            return Err(cerr(format!("KV dtype {:?} (f32/f16 only)", self.kv_dtype)));
        }
        Ok(())
    }
    pub fn n_part(&self) -> usize {
        self.max_ctx.div_ceil(PART)
    }
}

/// Per-session device state of the device-resident step.
pub struct DeviceStep {
    pub kernels: Arc<Kernels>,
    /// Use `mi_rmsnorm_f32` (default) instead of Candle's rms_norm;
    /// `MININFER_CUDA_DECODE_NORM=candle` selects Candle's for A/Bs.
    pub own_norm: bool,
    pub dims: Dims,
    /// Token being fed (u32, shape (1,)); the step overwrites it with the greedy next token.
    pub tok: Tensor,
    /// Position of `tok` (u32, shape (1,)); the step increments it.
    pub pos: Tensor,
    part_acc: CudaSlice<f32>,
    part_ml: CudaSlice<f32>,
    graph: Option<CudaGraph>,
    pub steps: usize,
}

/// Read guard on a contiguous tensor's storage, with the element range the tensor covers.
/// Views (e.g. `narrow` of a fused projection) keep their offset instead of being copied.
struct Guarded<'a> {
    g: candle_core::StorageRef<'a>,
    off: usize,
    len: usize,
}

fn guard(t: &Tensor) -> Result<Guarded<'_>> {
    let (g, l) = t.storage_and_layout();
    if !l.is_contiguous() {
        return Err(cerr("tensor must be contiguous"));
    }
    Ok(Guarded {
        g,
        off: l.start_offset(),
        len: t.elem_count(),
    })
}

/// The tensor's elements on the device, borrowed (`CudaSlice::clone` would copy): the kernels
/// index from the start of this view.
fn sl<'a, T: candle_core::cuda_backend::CudaDType>(g: &'a Guarded<'_>) -> Result<CudaView<'a, T>> {
    match &*g.g {
        Storage::Cuda(cs) => {
            let s = cs.as_cuda_slice::<T>().map_err(cerr)?;
            if g.off + g.len > s.len() {
                return Err(cerr("tensor view exceeds its storage"));
            }
            Ok(s.slice(g.off..g.off + g.len))
        }
        _ => Err(cerr("tensor is not on CUDA")),
    }
}

impl DeviceStep {
    pub fn new(device: &Device, dims: Dims) -> Result<Self> {
        dims.check()?;
        let kernels = Kernels::shared(device)?;
        let np = dims.n_part();
        let s = &kernels.stream;
        let part_acc = s
            .alloc_zeros::<f32>(dims.n_head * np * dims.head_dim)
            .map_err(cerr)?;
        let part_ml = s.alloc_zeros::<f32>(dims.n_head * np * 2).map_err(cerr)?;
        Ok(Self {
            tok: Tensor::zeros(1, DType::U32, device)?,
            pos: Tensor::zeros(1, DType::U32, device)?,
            kernels,
            own_norm: std::env::var("MININFER_CUDA_DECODE_NORM").as_deref() != Ok("candle"),
            dims,
            part_acc,
            part_ml,
            graph: None,
            steps: 0,
        })
    }

    /// Sets the token to feed and its position (host -> device, outside any graph).
    pub fn set(&mut self, token: u32, position: usize) -> Result<()> {
        if position >= self.dims.max_ctx {
            return Err(MiError::ContextFull {
                needed: position + 1,
                max_ctx: self.dims.max_ctx,
            });
        }
        let dev = self.tok.device().clone();
        self.tok.slice_set(&Tensor::new(&[token], &dev)?, 0, 0)?;
        self.pos
            .slice_set(&Tensor::new(&[position as u32], &dev)?, 0, 0)?;
        Ok(())
    }

    /// The token the last step produced (device -> host; synchronises).
    pub fn token(&self) -> Result<u32> {
        Ok(self.tok.to_vec1::<u32>()?[0])
    }

    /// Writes this step's K/V rows (`k`, `v`: f32, `(n_kv_head, head_dim)` contiguous; `k` before
    /// RoPE) into the layer's cache buffers `(kc, vc)` at `pos`, then attends with `q` (f32,
    /// `(n_head, head_dim)`, before RoPE). Interleaved RoPE uses `(cos, sin)`, the f32 rows of the
    /// token's position (`head_dim / 2` each), inside both kernels.
    /// Returns the attention output, `(1, 1, n_head * head_dim)` f32.
    pub fn write_and_attend(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        (kc, vc): (&Tensor, &Tensor),
        (cos, sin): (&Tensor, &Tensor),
        scale: f32,
    ) -> Result<Tensor> {
        let d = self.dims;
        let (h, kvh, hd) = (d.n_head, d.n_kv_head, d.head_dim);
        if q.elem_count() != h * hd || k.elem_count() != kvh * hd || v.elem_count() != kvh * hd {
            return Err(cerr("q/k/v sizes do not match the geometry"));
        }
        let cache_elems = kvh * hd * d.max_ctx;
        if kc.elem_count() != cache_elems || vc.elem_count() != cache_elems {
            return Err(cerr("cache buffers do not match the geometry"));
        }
        if kc.dtype() != d.kv_dtype || vc.dtype() != d.kv_dtype {
            return Err(cerr("cache dtype mismatch"));
        }
        if cos.elem_count() != hd / 2
            || sin.elem_count() != hd / 2
            || cos.dtype() != DType::F32
            || sin.dtype() != DType::F32
            || hd % 2 != 0
        {
            return Err(cerr(
                "cos/sin must be f32 rows of head_dim / 2 (interleaved RoPE)",
            ));
        }
        let (q, k, v) = (q.contiguous()?, k.contiguous()?, v.contiguous()?);
        let (cos, sin) = (cos.contiguous()?, sin.contiguous()?);
        let out = Tensor::zeros((1, 1, h * hd), DType::F32, q.device())?;
        {
            let (qg, kg, vg, pg, og) = (
                guard(&q)?,
                guard(&k)?,
                guard(&v)?,
                guard(&self.pos)?,
                guard(&out)?,
            );
            let (kcg, vcg) = (guard(kc)?, guard(vc)?);
            let (rcg, rsg) = (guard(&cos)?, guard(&sin)?);
            let (rcs, rss) = (sl::<f32>(&rcg)?, sl::<f32>(&rsg)?);
            let (qs, ks, vs) = (sl::<f32>(&qg)?, sl::<f32>(&kg)?, sl::<f32>(&vg)?);
            let (pos, os) = (sl::<u32>(&pg)?, sl::<f32>(&og)?);
            let np = d.n_part();
            let (hd_u, mc_u, kt) = (hd as u32, d.max_ctx as u32, d.k_transposed as i32);
            let (h_u, kvh_u, np_u) = (h as u32, kvh as u32, np as u32);
            let s = &self.kernels.stream;
            let blk = (THREADS, 1, 1);
            // SAFETY (all three launches): argument lists mirror the kernel signatures in
            // kernels.cu one to one. Bounds: q/k/v/out sizes and both cache sizes were checked above
            // against (n_head, n_kv_head, head_dim, max_ctx); `pos` < max_ctx is enforced by `set`
            // and by the caller stopping before the context is full; part buffers were allocated
            // for (n_head, n_part); head_dim <= MI_MAX_D and n_head / kvh <= MI_MAX_G (Dims::check);
            // grids are (kvh), (kvh, np), (h).
            #[allow(unsafe_code)]
            unsafe {
                macro_rules! launch_typed {
                    ($t:ty, $write:expr, $part:expr) => {{
                        let kcs = sl::<$t>(&kcg)?;
                        let vcs = sl::<$t>(&vcg)?;
                        let mut b = s.launch_builder($write);
                        b.arg(&ks)
                            .arg(&vs)
                            .arg(&kcs)
                            .arg(&vcs)
                            .arg(&pos)
                            .arg(&rcs)
                            .arg(&rss)
                            .arg(&hd_u)
                            .arg(&mc_u)
                            .arg(&kt);
                        b.launch(LaunchConfig {
                            grid_dim: (kvh_u, 1, 1),
                            block_dim: blk,
                            shared_mem_bytes: 0,
                        })
                        .map_err(cerr)?;
                        let scale = scale;
                        let mut b = s.launch_builder($part);
                        b.arg(&qs)
                            .arg(&kcs)
                            .arg(&vcs)
                            .arg(&pos)
                            .arg(&rcs)
                            .arg(&rss)
                            .arg(&self.part_acc)
                            .arg(&self.part_ml)
                            .arg(&h_u)
                            .arg(&kvh_u)
                            .arg(&hd_u)
                            .arg(&mc_u)
                            .arg(&kt)
                            .arg(&scale);
                        b.launch(LaunchConfig {
                            grid_dim: (kvh_u, np_u, 1),
                            block_dim: blk,
                            shared_mem_bytes: 0,
                        })
                        .map_err(cerr)?;
                    }};
                }
                if d.kv_dtype == DType::F16 {
                    launch_typed!(
                        half::f16,
                        &self.kernels.kv_write_f16,
                        &self.kernels.part_f16
                    );
                } else {
                    launch_typed!(f32, &self.kernels.kv_write_f32, &self.kernels.part_f32);
                }
                let mut b = s.launch_builder(&self.kernels.combine);
                b.arg(&self.part_acc)
                    .arg(&self.part_ml)
                    .arg(&pos)
                    .arg(&os)
                    .arg(&hd_u)
                    .arg(&np_u);
                b.launch(LaunchConfig {
                    grid_dim: (h_u, 1, 1),
                    block_dim: blk,
                    shared_mem_bytes: 0,
                })
                .map_err(cerr)?;
            }
        }
        Ok(out)
    }

    /// RMS norm over the last dimension of `x` (f32) with weight `w` (f32, that length):
    /// `mi_rmsnorm_f32`, one block per row, or Candle's when `own_norm` is off.
    pub fn rms_norm(&self, x: &Tensor, w: &Tensor, eps: f32) -> Result<Tensor> {
        if !self.own_norm {
            return Ok(candle_nn::ops::rms_norm(x, w, eps)?);
        }
        let n = x.dim(candle_core::D::Minus1)?;
        if x.dtype() != DType::F32 || w.dtype() != DType::F32 || w.elem_count() != n || n == 0 {
            return Err(cerr("rms_norm: f32 x and a matching f32 weight required"));
        }
        let x = x.contiguous()?;
        let rows = x.elem_count() / n;
        let out = Tensor::zeros(x.shape(), DType::F32, x.device())?;
        {
            let (xg, wg, og) = (guard(&x)?, guard(w)?, guard(&out)?);
            let (xs, ws, os) = (sl::<f32>(&xg)?, sl::<f32>(&wg)?, sl::<f32>(&og)?);
            let n_u = n as u32;
            // SAFETY: arguments mirror mi_rmsnorm_f32; x and out hold rows * n f32 and w holds
            // n (checked above); the grid is one block per row.
            #[allow(unsafe_code)]
            unsafe {
                let mut b = self.kernels.stream.launch_builder(&self.kernels.rmsnorm);
                b.arg(&xs).arg(&ws).arg(&os).arg(&n_u).arg(&eps);
                b.launch(LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(cerr)?;
            }
        }
        Ok(out)
    }

    /// The residual add and the norm after it: returns `(x + dx, rms_norm(x + dx) * w)`, one
    /// `mi_add_rmsnorm_f32` launch, or Candle's add and rms_norm when `own_norm` is off.
    pub fn add_rms_norm(
        &self,
        x: &Tensor,
        dx: &Tensor,
        w: &Tensor,
        eps: f32,
    ) -> Result<(Tensor, Tensor)> {
        if !self.own_norm {
            let xo = (x + dx)?;
            let y = candle_nn::ops::rms_norm(&xo, w, eps)?;
            return Ok((xo, y));
        }
        let n = x.dim(candle_core::D::Minus1)?;
        if x.dtype() != DType::F32
            || dx.dtype() != DType::F32
            || w.dtype() != DType::F32
            || x.shape() != dx.shape()
            || w.elem_count() != n
            || n == 0
        {
            return Err(cerr(
                "add_rms_norm: f32 x and dx of one shape and a matching f32 weight required",
            ));
        }
        let (x, dx) = (x.contiguous()?, dx.contiguous()?);
        let rows = x.elem_count() / n;
        let xo = Tensor::zeros(x.shape(), DType::F32, x.device())?;
        let y = Tensor::zeros(x.shape(), DType::F32, x.device())?;
        {
            let (xg, dg, wg) = (guard(&x)?, guard(&dx)?, guard(w)?);
            let (og, yg) = (guard(&xo)?, guard(&y)?);
            let (xs, ds, ws) = (sl::<f32>(&xg)?, sl::<f32>(&dg)?, sl::<f32>(&wg)?);
            let (os, ys) = (sl::<f32>(&og)?, sl::<f32>(&yg)?);
            let n_u = n as u32;
            // SAFETY: arguments mirror mi_add_rmsnorm_f32; x, dx, xo and y hold rows * n f32 and w
            // holds n (checked above); the grid is one block per row.
            #[allow(unsafe_code)]
            unsafe {
                let mut b = self
                    .kernels
                    .stream
                    .launch_builder(&self.kernels.add_rmsnorm);
                b.arg(&xs)
                    .arg(&ds)
                    .arg(&ws)
                    .arg(&os)
                    .arg(&ys)
                    .arg(&n_u)
                    .arg(&eps);
                b.launch(LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(cerr)?;
            }
        }
        Ok((xo, y))
    }

    /// SwiGLU gate `silu(g) * u` (f32, same shape): `mi_silu_mul_f32`, or Candle's silu and mul
    /// when `own_norm` is off (the same switch turns off every fused elementwise kernel).
    pub fn silu_mul(&self, g: &Tensor, u: &Tensor) -> Result<Tensor> {
        if !self.own_norm {
            return Ok((g.silu()? * u)?);
        }
        if g.dtype() != DType::F32 || u.dtype() != DType::F32 || g.shape() != u.shape() {
            return Err(cerr("silu_mul: f32 tensors of one shape required"));
        }
        let (g, u) = (g.contiguous()?, u.contiguous()?);
        let n = g.elem_count();
        let y = Tensor::zeros(g.shape(), DType::F32, g.device())?;
        {
            let (gg, ug, yg) = (guard(&g)?, guard(&u)?, guard(&y)?);
            let (gs, us, ys) = (sl::<f32>(&gg)?, sl::<f32>(&ug)?, sl::<f32>(&yg)?);
            let n_u = n as u32;
            // SAFETY: arguments mirror mi_silu_mul_f32; all three views hold n f32 and the kernel
            // guards i < n.
            #[allow(unsafe_code)]
            unsafe {
                let mut b = self.kernels.stream.launch_builder(&self.kernels.silu_mul);
                b.arg(&gs).arg(&us).arg(&ys).arg(&n_u);
                b.launch(LaunchConfig {
                    grid_dim: (n_u.div_ceil(THREADS), 1, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(cerr)?;
            }
        }
        Ok(y)
    }

    /// `pos += 1` on the device (the last operation of a step).
    pub fn advance(&self) -> Result<()> {
        let pg = guard(&self.pos)?;
        let pos = sl::<u32>(&pg)?;
        // SAFETY: one thread increments the single u32 `pos` holds.
        #[allow(unsafe_code)]
        unsafe {
            let mut b = self.kernels.stream.launch_builder(&self.kernels.pos_inc);
            b.arg(&pos);
            b.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            })
            .map_err(cerr)?;
        }
        Ok(())
    }

    /// Runs one step: replays the captured graph if there is one; otherwise runs `step` eagerly,
    /// or (with `capture`) records it into a graph and replays that. `step` must not touch the
    /// host: every per-token quantity is in `tok` / `pos`.
    pub fn run(&mut self, capture: bool, step: impl FnOnce(&Self) -> Result<()>) -> Result<()> {
        if let Some(g) = &self.graph {
            g.launch().map_err(cerr)?;
        } else if capture {
            let Device::Cuda(dev) = self.tok.device().clone() else {
                return Err(cerr("not a CUDA device"));
            };
            let _cache = dev.enable_cuda_graph_htod_cache();
            let s = self.kernels.stream.clone();
            s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
                .map_err(cerr)?;
            let r = step(self);
            let g = s.end_capture(
                sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            );
            r?;
            let g = g.map_err(cerr)?.ok_or_else(|| cerr("empty graph"))?;
            g.upload().map_err(cerr)?;
            g.launch().map_err(cerr)?;
            self.graph = Some(g);
        } else {
            let Device::Cuda(dev) = self.tok.device().clone() else {
                return Err(cerr("not a CUDA device"));
            };
            // Eager steps run under the same parameter cache so a later capture finds every
            // H2D parameter vector already uploaded.
            let _cache = dev.enable_cuda_graph_htod_cache();
            step(self)?;
        }
        self.steps += 1;
        Ok(())
    }

    pub fn has_graph(&self) -> bool {
        self.graph.is_some()
    }
}
