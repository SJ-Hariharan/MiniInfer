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
//!
//! E32 ([`GemvMode`]): the projections can run on this module's own Q8_0 GEMV kernels instead of
//! Candle's `quantize_q8_1` + `mmvq`. The kernels that produce a projection's input (norms,
//! attention combine, SwiGLU) then also write it quantized to q8 blocks, exactly as Candle's
//! `quantize_q8_1` would, so no separate quantize launch remains.
//!
//! E57 ([`GemvK`], off by default): the same for Q4_K / Q6_K projections (Q4_K_M models), with
//! Candle's `mmvq` arithmetic and 1, 2 or 4 warps per row.

use std::sync::Arc;

use candle_core::cuda_backend::cudarc::driver::{
    sys, CudaFunction, CudaGraph, CudaSlice, CudaStream, CudaView, LaunchConfig, PushKernelArg,
};
use candle_core::cuda_backend::cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{DType, Device, Storage, Tensor};

use crate::error::{MiError, Result};

/// CUDA source of the decode kernels and the E34 flash prefill kernel (compiled with NVRTC on
/// first use).
pub mod int8;

pub const KERNELS_SRC: &str = concat!(
    include_str!("kernels.cu"),
    include_str!("flash_prefill.cu"),
    include_str!("flash_prefill2.cu")
);
/// The products over several rows at once, a module of their own ([`RowKernels`]).
pub const ROWS_SRC: &str = concat!(include_str!("kernels.cu"), include_str!("gemv_rows.cu"));
/// Positions per attention partition (`MI_PART` in the kernel source).
pub const PART: usize = 64;
const THREADS: u32 = 128;
/// Block size of the E54 norm kernels (`MI_NORM_THREADS`).
const NORM_THREADS: u32 = 1024;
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

/// Which kernels run the Q8_0 projections of the device-resident step (E32).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemvMode {
    /// Candle's `QMatMul::forward` (`quantize_q8_1` then `mmvq`) on the f32 input.
    Candle,
    /// `mi_gemv_q8_0` over Candle's Q8_0 blocks in place (no extra memory).
    Q8,
    /// `mi_gemv_q8r` over a repacked copy of the weights (int8 rows + f16 scales, 16-byte loads);
    /// a second copy of every Q8_0 projection in GPU memory.
    Q8Repacked,
    /// `Q8Repacked` when the copy fits in spare device memory ([`repack_fits`]), else `Q8`.
    /// Resolved once per model by `LlamaModel::resolve_gemv`; never reaches a kernel.
    Auto,
}

/// The `Auto` rule: make the repacked copy only if, after it, at least half of the device's
/// memory is still free. The copy buys 2-6% decode on a T4 (E32: q8r vs in-place q8, Llama-3.2-1B
/// 0.94x without it, SmolLM2-360M 0.98x) and costs as much memory as the Q8_0 weights themselves,
/// so it must never decide whether a model fits.
pub fn repack_fits(free: usize, total: usize, copy: usize) -> bool {
    free >= copy && free - copy >= total / 2
}

/// `(free, total)` bytes of the CUDA device behind `device`.
pub fn device_mem_info(device: &candle_core::Device) -> Result<(usize, usize)> {
    let d = device.as_cuda_device()?;
    d.cuda_stream().context().mem_get_info().map_err(cerr)
}

/// Process-wide override of [`GemvMode::from_env`] (0 = none, 1 = candle, 2 = q8, 3 = q8r).
static GEMV_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

impl GemvMode {
    /// Overrides the environment for this process (`None` restores it). For tests and A/Bs.
    pub fn set_override(m: Option<Self>) {
        let v = match m {
            None => 0,
            Some(Self::Candle) => 1,
            Some(Self::Q8) => 2,
            Some(Self::Q8Repacked) => 3,
            Some(Self::Auto) => 4,
        };
        GEMV_OVERRIDE.store(v, std::sync::atomic::Ordering::Relaxed);
    }

    /// The override if set, else `MININFER_CUDA_GEMV=candle|q8|q8r|auto`. Default `auto`
    /// (2026-12-12; before, `q8r`): the repacked copy only when it fits in spare memory
    /// ([`repack_fits`]). `q8r` forces the copy (E32: Llama-3.2-1B decode 1.04-1.10x over
    /// Candle's `mmvq`, 1.06x over in-place `q8`), `q8` never makes it, `candle` restores Candle's
    /// `mmvq` path.
    pub fn from_env() -> Self {
        match GEMV_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
            1 => return Self::Candle,
            2 => return Self::Q8,
            3 => return Self::Q8Repacked,
            4 => return Self::Auto,
            _ => {}
        }
        match std::env::var("MININFER_CUDA_GEMV").as_deref() {
            Ok("candle") | Ok("off") => Self::Candle,
            Ok("q8") => Self::Q8,
            Ok("q8r") => Self::Q8Repacked,
            _ => Self::Auto,
        }
    }
}

/// E57: whether the device step runs Q4_K / Q6_K projections on this module's own GEMV
/// (`mi_gemv_q4k_nw*` / `mi_gemv_q6k_nw*`: Candle's `mmvq` arithmetic over the E32 q8 input, so
/// the separate `quantize_q8_1` launch goes away) and with how many warps per row. `Candle`
/// changes nothing: such models keep Candle's `quantize_q8_1` + `mmvq` for every projection.
/// Default ([`GemvK::for_device`]): `Nw1` on compute capability 7.5 (T4: +2.3% to +5.5% decode
/// over `Candle` on Llama-3.1-8B / 3.2-3B Q4_K_M at 4K and 32K, identical greedy tokens, s26),
/// `Candle` on every other architecture (not measured there). Otherwise, for a model with at least one Q4_K / Q6_K layer projection, every layer
/// projection must be Q4_K, Q6_K or Q8_0 (k-quants with k % 256 == 0) or the whole model stays on
/// Candle's matmuls (logged once); Q8_0 parts use the E32 kernels ([`GemvMode`] picks their
/// layout; with `MININFER_CUDA_GEMV=candle` they run in place). The output head joins when it is
/// one of those types too. Models without k-quant projections are unaffected.
/// `MININFER_CUDA_GEMV_K=candle|nw1|nw2|nw4`, read when the step is built.
/// Candle's template uses 4 warps per row at batch 1; llama.cpp moved Turing/Volta k-quant MMVQ
/// to 2 (register pressure).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemvK {
    Candle,
    Nw1,
    Nw2,
    Nw4,
}

static GEMV_K_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

impl GemvK {
    /// Overrides the environment for this process (`None` restores it). For tests and A/Bs.
    pub fn set_override(m: Option<Self>) {
        GEMV_K_OVERRIDE.store(
            match m {
                None => 0,
                Some(Self::Candle) => 1,
                Some(Self::Nw1) => 2,
                Some(Self::Nw2) => 3,
                Some(Self::Nw4) => 4,
            },
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    pub fn from_env() -> Self {
        match GEMV_K_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
            1 => return Self::Candle,
            2 => return Self::Nw1,
            3 => return Self::Nw2,
            4 => return Self::Nw4,
            _ => {}
        }
        match std::env::var("MININFER_CUDA_GEMV_K").as_deref() {
            Ok("nw1") => Self::Nw1,
            Ok("nw2") => Self::Nw2,
            Ok("nw4") => Self::Nw4,
            _ => Self::Candle,
        }
    }

    /// The selection for `device`: the override or `MININFER_CUDA_GEMV_K` when set, else `Nw1`
    /// on compute capability 7.5, the one architecture where it was measured faster (s26), and
    /// `Candle` elsewhere and off CUDA.
    pub fn for_device(device: &candle_core::Device) -> Self {
        let explicit = GEMV_K_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) != 0
            || std::env::var("MININFER_CUDA_GEMV_K")
                .is_ok_and(|v| matches!(v.as_str(), "candle" | "nw1" | "nw2" | "nw4"));
        if explicit {
            return Self::from_env();
        }
        match device {
            candle_core::Device::Cuda(d) => match d.cuda_stream().context().compute_capability() {
                Ok((7, 5)) => Self::Nw1,
                _ => Self::Candle,
            },
            _ => Self::Candle,
        }
    }

    /// Warps per row, `None` for `Candle`.
    pub fn warps(self) -> Option<u32> {
        match self {
            Self::Candle => None,
            Self::Nw1 => Some(1),
            Self::Nw2 => Some(2),
            Self::Nw4 => Some(4),
        }
    }
}

/// Which kernel computes the device decode step's attention partitions (E36). `Vec` (default)
/// runs `mi_attn_part_vec_*` when it applies (f16 cache with row-major K, head dim 64 or 128, at
/// most 8 query heads per KV head, 16-byte-aligned cache views) and `mi_attn_part_f16` otherwise;
/// `MININFER_CUDA_DECODE_ATTN=scalar` always runs `mi_attn_part_*`. Read when a [`DeviceStep`] is
/// created.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeAttnMode {
    Scalar,
    Vec,
}

static DECODE_ATTN_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

impl DecodeAttnMode {
    /// Overrides the environment for this process (`None` restores it). For tests and A/Bs.
    pub fn set_override(m: Option<Self>) {
        DECODE_ATTN_OVERRIDE.store(
            match m {
                None => 0,
                Some(Self::Scalar) => 1,
                Some(Self::Vec) => 2,
            },
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    pub fn from_env() -> Self {
        match DECODE_ATTN_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
            1 => return Self::Scalar,
            2 => return Self::Vec,
            _ => {}
        }
        match std::env::var("MININFER_CUDA_DECODE_ATTN").as_deref() {
            Ok("scalar") | Ok("off") => Self::Scalar,
            _ => Self::Vec,
        }
    }
}

/// E53: attention partitions per KV head for the device decode step's vectorized kernel
/// (`mi_attn_part_vec_*`). `Auto` (default since s24): two waves of resident blocks (SM count x
/// the kernel's occupancy / KV heads; 50 for Llama-3 8B/3B on a T4). `Tiles`: one per [`PART`]
/// positions of `max_ctx`, the E36 grid. s24 same-session A/B on a T4 (8B / 3B Q4_K_M, f16 KV):
/// `auto` decoded 1.01/1.04/1.11/1.17x (8B) and 1.02/1.07/1.12/1.18x (3B) the tile grid's
/// tokens/s at 4K/16K/32K/64K, identical greedy output (single transcribed runs; the 3B 4K figure
/// is recomputed from the record's own tok/s, whose printed ratio was inconsistent).
/// `Fixed(n)`: n, at most the tile count. With fewer partitions than tiles each partition merges
/// a run of tiles in-block (online softmax), which shrinks the partial-result traffic and the
/// combine's serial loop at long contexts. `MININFER_CUDA_DECODE_SPLITS=tiles|auto|<n>`, read
/// when a [`DeviceStep`] is created. The scalar kernels always use the E36 grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeSplits {
    Tiles,
    Auto,
    Fixed(usize),
}

static DECODE_SPLITS_OVERRIDE: std::sync::Mutex<Option<DecodeSplits>> = std::sync::Mutex::new(None);

impl DecodeSplits {
    /// Parses `auto` (or unset/empty), `tiles` or a positive count.
    pub fn parse(v: Option<&str>) -> Result<Self> {
        match v {
            None | Some("") | Some("auto") => Ok(Self::Auto),
            Some("tiles") => Ok(Self::Tiles),
            Some(n) => match n.parse::<usize>() {
                Ok(k) if k > 0 => Ok(Self::Fixed(k)),
                _ => Err(cerr(format!(
                    "MININFER_CUDA_DECODE_SPLITS={n}: expected tiles, auto or a positive count"
                ))),
            },
        }
    }

    /// Overrides the environment for this process (`None` restores it). For tests and A/Bs.
    pub fn set_override(v: Option<Self>) {
        *DECODE_SPLITS_OVERRIDE
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = v;
    }

    pub fn from_env() -> Result<Self> {
        if let Some(v) = *DECODE_SPLITS_OVERRIDE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
        {
            return Ok(v);
        }
        Self::parse(std::env::var("MININFER_CUDA_DECODE_SPLITS").ok().as_deref())
    }

    /// The value as `MININFER_CUDA_DECODE_SPLITS` spells it.
    pub fn label(self) -> String {
        match self {
            Self::Tiles => "tiles".into(),
            Self::Auto => "auto".into(),
            Self::Fixed(n) => n.to_string(),
        }
    }
}

/// E55: how `mi_attn_part_vec_*` loads K/V rows. `Prefetch` (default since s25): all of a tile's
/// K rows for a lane are loaded before the scores, and its V rows before the softmax; same
/// arithmetic in the same order, so the same values. `Stream`: one 16-byte row load per lane at a
/// time, each used before the next is issued (E36). s25 same-session A/B on a T4 (8B Q4_K_M, f16
/// KV, `auto` grid): +0.8% at 32K and +1.6% at 64K with no range overlap, identical output. On a
/// fixed 32-partition grid prefetch was 1.2% slower at 32K (flat at 64K), so the gain depends on
/// the grid.
/// `MININFER_CUDA_DECODE_LOADS=prefetch|stream`, read when a [`DeviceStep`] is created.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeLoads {
    Stream,
    Prefetch,
}

static DECODE_LOADS_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

impl DecodeLoads {
    /// Overrides the environment for this process (`None` restores it). For tests and A/Bs.
    pub fn set_override(v: Option<Self>) {
        DECODE_LOADS_OVERRIDE.store(
            match v {
                None => 0,
                Some(Self::Stream) => 1,
                Some(Self::Prefetch) => 2,
            },
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    pub fn from_env() -> Self {
        match DECODE_LOADS_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
            1 => return Self::Stream,
            2 => return Self::Prefetch,
            _ => {}
        }
        match std::env::var("MININFER_CUDA_DECODE_LOADS").as_deref() {
            Ok("stream") => Self::Stream,
            _ => Self::Prefetch,
        }
    }
}

/// Which softmax runs for CUDA prefill attention (E33). `Fused` (default since s12) scales, masks
/// and normalises the scores in one kernel; on the T4 it made prefill 1.32-1.72x faster on
/// SmolLM2-360M and 1.16-1.51x on Llama-3.2-1B at 512-2048 tokens (1.03-1.04x at 128).
/// `MININFER_CUDA_PREFILL_SOFTMAX=candle` restores Candle's scale, mask-add and softmax ops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillSoftmaxMode {
    Candle,
    Fused,
}

static PREFILL_SOFTMAX_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

impl PrefillSoftmaxMode {
    pub fn set_override(m: Option<Self>) {
        PREFILL_SOFTMAX_OVERRIDE.store(
            match m {
                None => 0,
                Some(Self::Candle) => 1,
                Some(Self::Fused) => 2,
            },
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    pub fn from_env() -> Self {
        match PREFILL_SOFTMAX_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
            1 => return Self::Candle,
            2 => return Self::Fused,
            _ => {}
        }
        match std::env::var("MININFER_CUDA_PREFILL_SOFTMAX").as_deref() {
            Ok("candle") | Ok("off") => Self::Candle,
            _ => Self::Fused,
        }
    }
}

/// How CUDA prefill attention runs with an f16 KV cache (E34). `Flash` runs
/// `mi_flash_prefill_f16_d{64,128}`: one tensor-core kernel per layer with online softmax, so the
/// `(heads, s, L)` score tensor, its f16/f32 casts and both GEMMs are gone. It needs compute
/// capability 7.5 or newer, head_dim 64 or 128 and f16 K/V; anything else keeps the matmul path.
/// `MININFER_CUDA_PREFILL_ATTN=matmul` forces the E33 matmul + fused-softmax path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillAttnMode {
    Matmul,
    Flash,
}

static PREFILL_ATTN_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

impl PrefillAttnMode {
    pub fn set_override(m: Option<Self>) {
        PREFILL_ATTN_OVERRIDE.store(
            match m {
                None => 0,
                Some(Self::Matmul) => 1,
                Some(Self::Flash) => 2,
            },
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    pub fn from_env() -> Self {
        match PREFILL_ATTN_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
            1 => return Self::Matmul,
            2 => return Self::Flash,
            _ => {}
        }
        match std::env::var("MININFER_CUDA_PREFILL_ATTN").as_deref() {
            Ok("matmul") | Ok("off") => Self::Matmul,
            _ => Self::Flash,
        }
    }
}

/// Which flash prefill kernel [`flash_prefill`] runs (E50). `V1` is E34's
/// `mi_flash_prefill_f16_d*`: one query head per block, 64-key tiles. `V2` is
/// `mi_flash2_prefill_f16_d*`, which differs in three ways:
/// - every query head of a KV head shares one block (K/V tiles read once per GQA group);
/// - K and transposed-V fragments are 32-bit shared loads;
/// - 32-key tiles at head_dim 128 (about 19 KB of shared memory, so 3 blocks per T4 SM, not 1).
///
/// V2 needs key-major K and at most 8 query heads per KV head; otherwise V1 runs.
/// V2 is the default since 2026-12-16 (E51): in the same-session T4 A/B (s22, ABBA, 2 rounds)
/// it raised prefill throughput 1.07-1.23x on Llama-3.2-1B, 1.10-1.43x on 3B and 1.11-1.59x on
/// Llama-3.1-8B at 4K-32K tokens. `MININFER_CUDA_FLASH=v1` selects E34's kernel. The int8 cache
/// follows the same switch (E60: `mi_flash2_prefill_i8`, else E47's v1 port).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlashKernel {
    V1,
    V2,
}

static FLASH_KERNEL_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static FLASH2_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl FlashKernel {
    pub fn set_override(m: Option<Self>) {
        FLASH_KERNEL_OVERRIDE.store(
            match m {
                None => 0,
                Some(Self::V1) => 1,
                Some(Self::V2) => 2,
            },
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    pub fn from_env() -> Self {
        match FLASH_KERNEL_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
            1 => return Self::V1,
            2 => return Self::V2,
            _ => {}
        }
        match std::env::var("MININFER_CUDA_FLASH").as_deref() {
            Ok("v1") => Self::V1,
            _ => Self::V2,
        }
    }

    /// Process-wide number of prefill launches that ran the V2 kernel (for tests).
    pub fn v2_calls() -> usize {
        FLASH2_CALLS.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Counts one V2 prefill launch (f16 or, E60, int8 cache) for [`FlashKernel::v2_calls`].
pub(crate) fn note_flash2_call() {
    FLASH2_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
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
    /// E36 `mi_attn_part_vec_d{64,128}_g{4,8}`, in that order.
    part_vec: [CudaFunction; 4],
    /// E55 `mi_attn_part_vec_d{64,128}_g{4,8}_pf`, in that order.
    part_vec_pf: [CudaFunction; 4],
    combine: CudaFunction,
    pos_inc: CudaFunction,
    rmsnorm: CudaFunction,
    add_rmsnorm: CudaFunction,
    silu_mul: CudaFunction,
    gemv_q8_0: CudaFunction,
    gemv_q8r: CudaFunction,
    /// E57 `mi_gemv_q4k_nw{1,2,4}` and `mi_gemv_q6k_nw{1,2,4}`, in that order.
    gemv_k: [CudaFunction; 6],
    q8_repack: CudaFunction,
    causal_softmax: CudaFunction,
    flash_d64: CudaFunction,
    flash_d128: CudaFunction,
    /// E50 `mi_flash2_prefill_f16_d{64,128}`.
    flash2: [CudaFunction; 2],
    /// Compute capability (major, minor) of the context's device.
    cc: (i32, i32),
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
            part_vec: [
                f("mi_attn_part_vec_d64_g4")?,
                f("mi_attn_part_vec_d64_g8")?,
                f("mi_attn_part_vec_d128_g4")?,
                f("mi_attn_part_vec_d128_g8")?,
            ],
            part_vec_pf: [
                f("mi_attn_part_vec_d64_g4_pf")?,
                f("mi_attn_part_vec_d64_g8_pf")?,
                f("mi_attn_part_vec_d128_g4_pf")?,
                f("mi_attn_part_vec_d128_g8_pf")?,
            ],
            combine: f("mi_attn_combine")?,
            pos_inc: f("mi_pos_inc")?,
            rmsnorm: f("mi_rmsnorm_f32")?,
            add_rmsnorm: f("mi_add_rmsnorm_f32")?,
            silu_mul: f("mi_silu_mul_f32")?,
            gemv_q8_0: f("mi_gemv_q8_0")?,
            gemv_q8r: f("mi_gemv_q8r")?,
            gemv_k: [
                f("mi_gemv_q4k_nw1")?,
                f("mi_gemv_q4k_nw2")?,
                f("mi_gemv_q4k_nw4")?,
                f("mi_gemv_q6k_nw1")?,
                f("mi_gemv_q6k_nw2")?,
                f("mi_gemv_q6k_nw4")?,
            ],
            q8_repack: f("mi_q8_0_repack")?,
            causal_softmax: f("mi_causal_softmax_f32")?,
            flash_d64: f("mi_flash_prefill_f16_d64")?,
            flash_d128: f("mi_flash_prefill_f16_d128")?,
            flash2: [
                f("mi_flash2_prefill_f16_d64")?,
                f("mi_flash2_prefill_f16_d128")?,
            ],
            cc: (major, minor),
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

/// The matrix products of a step over several rows (`gemv_rows.cu`): the token that was chosen and guesses after it. Each row gets
/// the bits of a step of its own.
struct RowKernels {
    q8_0: CudaFunction,
    q8r: CudaFunction,
    /// As [`Kernels::gemv_k`].
    k: [CudaFunction; 6],
}

type ByStreamAndRows = Vec<((usize, usize), Arc<RowKernels>)>;

/// Compiled [`RowKernels`].
static COMPILED_ROWS: std::sync::Mutex<ByStreamAndRows> = std::sync::Mutex::new(Vec::new());

impl RowKernels {
    fn shared(kernels: &Kernels, rows: usize) -> Result<Arc<Self>> {
        let key = (Arc::as_ptr(&kernels.stream) as usize, rows);
        let mut c = COMPILED_ROWS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, k)) = c.iter().find(|(k, _)| *k == key) {
            return Ok(k.clone());
        }
        let (major, minor) = kernels.cc;
        let opts = CompileOptions {
            options: vec![
                format!("--gpu-architecture=compute_{major}{minor}"),
                format!("-DMI_ROWS={rows}"),
            ],
            ..Default::default()
        };
        let ptx = compile_ptx_with_opts(ROWS_SRC, opts).map_err(|e| cerr(format!("{e:?}")))?;
        let m = kernels.stream.context().load_module(ptx).map_err(cerr)?;
        let f = |n: &str| m.load_function(n).map_err(cerr);
        let k = Arc::new(Self {
            q8_0: f("mi_gemv_q8_0_rows")?,
            q8r: f("mi_gemv_q8r_rows")?,
            k: [
                f("mi_gemv_q4k_nw1_rows")?,
                f("mi_gemv_q4k_nw2_rows")?,
                f("mi_gemv_q4k_nw4_rows")?,
                f("mi_gemv_q6k_nw1_rows")?,
                f("mi_gemv_q6k_nw2_rows")?,
                f("mi_gemv_q6k_nw4_rows")?,
            ],
        });
        c.push((key, k.clone()));
        Ok(k)
    }
}

/// Scales, causally masks and normalizes CUDA f32 scores `(..., s, offset + s)` (E33).
///
/// `att` is overwritten when it is contiguous, so it must not share storage with any tensor that
/// is read afterwards (the attention path passes the fresh output of its score matmul). A
/// non-contiguous input is copied first.
pub fn causal_softmax_inplace(att: Tensor, s: usize, offset: usize, scale: f32) -> Result<Tensor> {
    let dims = att.dims();
    if !att.device().is_cuda()
        || att.dtype() != DType::F32
        || dims.len() < 2
        || dims[dims.len() - 2] != s
        || dims[dims.len() - 1] != offset + s
        || s == 0
    {
        return Err(cerr("causal softmax expects CUDA f32 (..., s, offset+s)"));
    }
    let out = if att.is_contiguous() {
        att
    } else {
        att.contiguous()?.copy()?
    };
    let n_rows = out.elem_count() / (offset + s);
    if n_rows > u32::MAX as usize || offset + s > u32::MAX as usize {
        return Err(cerr("causal softmax dimensions exceed u32"));
    }
    let kernels = Kernels::shared(out.device())?;
    {
        let g = guard(&out)?;
        let os = sl::<f32>(&g)?;
        let (nr, su, lu, ou) = (n_rows as u32, s as u32, (offset + s) as u32, offset as u32);
        let cfg = LaunchConfig {
            grid_dim: (nr, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: output is a fresh contiguous f32 CUDA copy with nr * L elements; each block owns a row.
        #[allow(unsafe_code)]
        unsafe {
            let mut b = kernels.stream.launch_builder(&kernels.causal_softmax);
            b.arg(&os).arg(&nr).arg(&su).arg(&lu).arg(&ou).arg(&scale);
            b.launch(cfg).map_err(cerr)?;
        }
    }
    Ok(out)
}

/// Head dimensions `mi_flash_prefill_f16_d*` is instantiated for.
pub const FLASH_HEAD_DIMS: [usize; 2] = [64, 128];
/// Query rows per block of the flash prefill kernel (`MI_FA_BQ`) and its block size.
const FLASH_BQ: usize = 64;
const FLASH_THREADS: u32 = 128;

/// Whether [`flash_prefill`] can run on `device` for this head dimension and KV dtype (the
/// tensor-core instruction needs sm_75 or newer).
pub fn flash_prefill_supported(device: &Device, head_dim: usize, kv_dtype: DType) -> bool {
    device.is_cuda()
        && kv_dtype == DType::F16
        && FLASH_HEAD_DIMS.contains(&head_dim)
        && Kernels::shared(device)
            .map(|k| k.cc >= (7, 5))
            .unwrap_or(false)
}

/// Element offset, strides and the borrowed device memory from that offset to the end of the
/// storage of a possibly non-contiguous rank-3 f16 view (a narrowed cache buffer).
struct Strided<'a> {
    g: candle_core::StorageRef<'a>,
    off: usize,
    st: [usize; 3],
    dims: [usize; 3],
}

fn strided(t: &Tensor) -> Result<Strided<'_>> {
    let (g, l) = t.storage_and_layout();
    let (st, dims) = (l.stride(), l.dims());
    if st.len() != 3 || dims.len() != 3 {
        return Err(cerr("flash prefill: K/V views must be rank 3"));
    }
    Ok(Strided {
        g,
        off: l.start_offset(),
        st: [st[0], st[1], st[2]],
        dims: [dims[0], dims[1], dims[2]],
    })
}

impl Strided<'_> {
    /// The view's f16 elements from its first one to the end of the storage, after checking
    /// that its largest index lies inside the storage.
    fn view(&self) -> Result<CudaView<'_, half::f16>> {
        match &*self.g {
            Storage::Cuda(cs) => {
                let s = cs.as_cuda_slice::<half::f16>().map_err(cerr)?;
                let last = self.off
                    + (0..3)
                        .map(|i| (self.dims[i].saturating_sub(1)) * self.st[i])
                        .sum::<usize>();
                if self.dims.contains(&0) || last >= s.len() {
                    return Err(cerr("flash prefill: view exceeds its storage"));
                }
                Ok(s.slice(self.off..s.len()))
            }
            _ => Err(cerr("flash prefill: tensor is not on CUDA")),
        }
    }
}

/// Causal attention of `s` query rows at positions `offset..offset + s` over the cache positions
/// `0..offset + s` (E34). `q`: `(1, n_head, s, head_dim)` f32 after RoPE; `k`: the layer's f16 K
/// view, `(n_kv_head, head_dim, L)` when `k_transposed` else `(n_kv_head, L, head_dim)`; `v`:
/// `(n_kv_head, L, head_dim)` f16 with contiguous rows; `L == offset + s`. The views are read in
/// place (no copy). Returns `(1, s, n_head * head_dim)` f32. Query head `h` uses KV head
/// `h / (n_head / n_kv_head)`.
pub fn flash_prefill(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    k_transposed: bool,
    offset: usize,
    scale: f32,
) -> Result<Tensor> {
    let (batch, n_head, s, d) = q.dims4()?;
    let kvh = v.dim(0)?;
    if batch != 1 {
        return Err(cerr("flash prefill: q must hold one sequence (1, H, s, d)"));
    }
    let l = offset + s;
    if !q.device().is_cuda()
        || q.dtype() != DType::F32
        || k.dtype() != DType::F16
        || v.dtype() != DType::F16
        || !FLASH_HEAD_DIMS.contains(&d)
        || s == 0
        || kvh == 0
        || !n_head.is_multiple_of(kvh)
        || v.dims() != [kvh, l, d]
        || k.dims()
            != if k_transposed {
                [kvh, d, l]
            } else {
                [kvh, l, d]
            }
    {
        return Err(cerr(
            "flash prefill: q (1, H, s, d) f32 with d in {64, 128}; f16 K/V of offset + s positions",
        ));
    }
    if [n_head, kvh, s, offset, l]
        .iter()
        .any(|&x| x > u32::MAX as usize / 2)
    {
        return Err(cerr("flash prefill: dimensions exceed u32"));
    }
    let kernels = Kernels::shared(q.device())?;
    if kernels.cc < (7, 5) {
        return Err(cerr("flash prefill needs compute capability 7.5 or newer"));
    }
    let q = q.contiguous()?;
    let out = Tensor::zeros((1, s, n_head * d), DType::F32, q.device())?;
    {
        let (qg, og) = (guard(&q)?, guard(&out)?);
        let (qs, os) = (sl::<f32>(&qg)?, sl::<f32>(&og)?);
        let (kst, vst) = (strided(k)?, strided(v)?);
        // (h, p, d) element strides: K^T views are (kvh, d, L), the others (kvh, L, d).
        let (ksh, ksp, ksd) = if k_transposed {
            (kst.st[0], kst.st[2], kst.st[1])
        } else {
            (kst.st[0], kst.st[1], kst.st[2])
        };
        let (vsh, vsp) = (vst.st[0], vst.st[1]);
        // The kernel picks its K tile layout from ksp == 1 and reads V rows as contiguous halves.
        if vst.st[2] != 1 || !(ksp == 1 || ksd == 1) {
            return Err(cerr(
                "flash prefill: V rows must be contiguous and K strided along p or d",
            ));
        }
        let (kv, vv) = (kst.view()?, vst.view()?);
        let g = n_head / kvh;
        if FlashKernel::from_env() == FlashKernel::V2 && ksd == 1 && g <= 8 {
            // Warps per query head: 4 / G (at least 1), so a block has G * wph warps (3 to 8)
            // and covers 16 * wph query rows of every head of one KV head.
            let wph = if g >= 4 { 1 } else { 4 / g };
            let (h_u, kvh_u, s_u, off_u, wph_u) = (
                n_head as u32,
                kvh as u32,
                s as u32,
                offset as u32,
                wph as u32,
            );
            let (ksh, ksp, vsh, vsp) = (ksh as u64, ksp as u64, vsh as u64, vsp as u64);
            let scale_log2 = scale * std::f32::consts::LOG2_E;
            let cfg = LaunchConfig {
                grid_dim: (s.div_ceil(16 * wph) as u32, kvh_u, 1),
                block_dim: ((g * wph * 32) as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let func = &kernels.flash2[usize::from(d == 128)];
            // SAFETY: the argument list mirrors mi_flash2_prefill_f16_d{64,128}. Shapes and the
            // K/V views were checked as for V1 above; K is key-major (ksd == 1, the only layout V2
            // reads); a block has g * wph <= 8 warps, each handling query head
            // blockIdx.y * g + warp / wph < n_head and rows < s; positions read are < offset + s.
            // sm_75+ was checked.
            #[allow(unsafe_code)]
            unsafe {
                let mut b = kernels.stream.launch_builder(func);
                b.arg(&qs)
                    .arg(&kv)
                    .arg(&vv)
                    .arg(&os)
                    .arg(&h_u)
                    .arg(&kvh_u)
                    .arg(&s_u)
                    .arg(&off_u)
                    .arg(&ksh)
                    .arg(&ksp)
                    .arg(&vsh)
                    .arg(&vsp)
                    .arg(&scale_log2)
                    .arg(&wph_u);
                b.launch(cfg).map_err(cerr)?;
            }
            FLASH2_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        } else {
            let func = if d == 64 {
                &kernels.flash_d64
            } else {
                &kernels.flash_d128
            };
            let (h_u, kvh_u, s_u, off_u) = (n_head as u32, kvh as u32, s as u32, offset as u32);
            let (ksh, ksp, ksd, vsh, vsp) =
                (ksh as u64, ksp as u64, ksd as u64, vsh as u64, vsp as u64);
            let scale_log2 = scale * std::f32::consts::LOG2_E;
            let cfg = LaunchConfig {
                grid_dim: (s.div_ceil(FLASH_BQ) as u32, h_u, 1),
                block_dim: (FLASH_THREADS, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: the argument list mirrors mi_flash_prefill_f16_d{64,128}. q holds n_head * s * d
            // f32 (contiguous, checked shape); out holds s * n_head * d; the K/V views were checked to
            // have (kvh, offset + s, d) positions inside their storage (Strided::view), and the kernel
            // reads only positions < offset + s of KV heads < kvh through the passed strides. The
            // device is sm_75+ (checked), which the kernel's mma.sync instruction needs.
            #[allow(unsafe_code)]
            unsafe {
                let mut b = kernels.stream.launch_builder(func);
                b.arg(&qs)
                    .arg(&kv)
                    .arg(&vv)
                    .arg(&os)
                    .arg(&h_u)
                    .arg(&kvh_u)
                    .arg(&s_u)
                    .arg(&off_u)
                    .arg(&ksh)
                    .arg(&ksp)
                    .arg(&ksd)
                    .arg(&vsh)
                    .arg(&vsp)
                    .arg(&scale_log2);
                b.launch(cfg).map_err(cerr)?;
            }
        }
    }
    Ok(out)
}

/// The cache a device-resident decode step writes into (E31 contiguous f32/f16, E59 int8).
pub enum DevKv<'a> {
    Contiguous(&'a crate::kv_cache::ContiguousKvCache),
    Int8(&'a int8::Int8KvCache),
}

/// Rows per block of the GEMV kernels (one warp per row).
const GEMV_ROWS_PER_BLOCK: u32 = 4;

/// Weight format of a [`Q8Matrix`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemvWeights {
    /// Candle's Q8_0 blocks (34 bytes per 32), `mi_gemv_q8_0` / `mi_gemv_q8r` (E32).
    Q8_0,
    /// ggml's block_q4_K (144 bytes per 256), `mi_gemv_q4k_nw*` (E57).
    Q4K,
    /// ggml's block_q6_K (210 bytes per 256), `mi_gemv_q6k_nw*` (E57).
    Q6K,
}

/// A projection prepared for this module's GEMV kernels: `rows` outputs over `k` inputs, read
/// against the q8 copy of the input that the step's producers write. Q8_0 weights (E32), and
/// with E57's k-quant switch ([`GemvK`]) also Q4_K / Q6_K, always read in place.
pub struct Q8Matrix {
    pub rows: usize,
    pub k: usize,
    pub weights: GemvWeights,
    /// Keeps the blocks that `ptr` points into alive.
    _src: Arc<QTensor>,
    /// Device address of the blocks (row-major, whole blocks per row).
    ptr: u64,
    /// `(quants, f16 scales)` for [`GemvMode::Q8Repacked`] (Q8_0 only).
    repacked: Option<(CudaSlice<i8>, CudaSlice<u16>)>,
}

impl Q8Matrix {
    /// `None` unless `q` is a 2-D Q8_0 tensor on this CUDA device. With `repack`, also builds the
    /// repacked copy (`mi_q8_0_repack`, once).
    pub fn new(kernels: &Kernels, q: &Arc<QTensor>, repack: bool) -> Result<Option<Self>> {
        Self::new_with(kernels, q, repack, false)
    }

    /// Why `q` cannot run on these kernels (`None`: it can). `kquants` admits Q4_K / Q6_K.
    pub fn unsupported(q: &QTensor, kquants: bool) -> Option<String> {
        let dims = q.shape().dims();
        if q.rank() != 2 || !q.device().is_cuda() {
            return Some(format!(
                "{:?} tensor of shape {dims:?} not 2-D on CUDA",
                q.dtype()
            ));
        }
        let (rows, k) = (dims[0], dims[1]);
        let block = match q.dtype() {
            GgmlDType::Q8_0 => 32,
            GgmlDType::Q4K | GgmlDType::Q6K if kquants => 256,
            t => return Some(format!("dtype {t:?} (shape {dims:?})")),
        };
        if rows == 0
            || k == 0
            || !k.is_multiple_of(block)
            || rows > u32::MAX as usize
            || k > u32::MAX as usize
        {
            return Some(format!(
                "{:?} shape {dims:?} (needs k % {block} == 0)",
                q.dtype()
            ));
        }
        None
    }

    /// [`Self::new`], admitting Q4_K / Q6_K (k % 256 == 0) when `kquants` (E57). `repack` applies
    /// to Q8_0 only; k-quant blocks are always read in place.
    pub fn new_with(
        kernels: &Kernels,
        q: &Arc<QTensor>,
        repack: bool,
        kquants: bool,
    ) -> Result<Option<Self>> {
        if Self::unsupported(q, kquants).is_some() {
            return Ok(None);
        }
        let weights = match q.dtype() {
            GgmlDType::Q4K => GemvWeights::Q4K,
            GgmlDType::Q6K => GemvWeights::Q6K,
            _ => GemvWeights::Q8_0,
        };
        let (rows, k) = (q.shape().dims()[0], q.shape().dims()[1]);
        let ptr = q.device_ptr()? as u64;
        let repacked = if repack && weights == GemvWeights::Q8_0 {
            let s = &kernels.stream;
            let n_blocks = (rows * k / 32) as u64;
            let wq = s.alloc_zeros::<i8>(rows * k).map_err(cerr)?;
            let wd = s.alloc_zeros::<u16>(rows * k / 32).map_err(cerr)?;
            // SAFETY: arguments mirror mi_q8_0_repack; `ptr` holds rows * k / 32 Q8_0 blocks
            // (the tensor's shape and dtype were checked above), wq holds 32 bytes and wd one
            // scale per block; the kernel guards b < n_blocks.
            #[allow(unsafe_code)]
            unsafe {
                let mut b = s.launch_builder(&kernels.q8_repack);
                b.arg(&ptr).arg(&wq).arg(&wd).arg(&n_blocks);
                b.launch(LaunchConfig {
                    grid_dim: (n_blocks.div_ceil(THREADS as u64) as u32, 1, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(cerr)?;
            }
            Some((wq, wd))
        } else {
            None
        };
        Ok(Some(Self {
            rows,
            k,
            weights,
            _src: q.clone(),
            ptr,
            repacked,
        }))
    }

    /// Bytes of GPU memory the repacked copy takes (0 without one).
    pub fn extra_bytes(&self) -> usize {
        self.repacked
            .as_ref()
            .map_or(0, |_| self.rows * self.k * 17 / 16)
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
    /// Longest projection input (q8 buffer length) when the step runs the E32 GEMV; 0 = Candle.
    pub q8_in: usize,
    /// Which E32 weight layout the step uses (ignored when `q8_in == 0`).
    pub gemv: GemvMode,
    /// E57: kernels for Q4_K / Q6_K projections (ignored when `q8_in == 0`).
    pub gemv_k: GemvK,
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
        if !matches!(
            self.kv_dtype,
            DType::F32 | DType::F16 | crate::kv_cache::KV_INT8
        ) {
            return Err(cerr(format!(
                "KV dtype {:?} (f32/f16/int8 only)",
                self.kv_dtype
            )));
        }
        if self.kv_dtype == crate::kv_cache::KV_INT8
            && (!matches!(self.head_dim, 64 | 128) || self.k_transposed)
        {
            return Err(cerr(
                "int8 device decode needs head_dim 64/128, row-major K",
            ));
        }
        if self.q8_in != 0 && (!self.q8_in.is_multiple_of(32) || !self.head_dim.is_multiple_of(32))
        {
            return Err(cerr(
                "q8 GEMV needs head_dim and every projection input % 32 == 0",
            ));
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
    /// E36 decode attention kernel choice ([`DecodeAttnMode`]), fixed at creation.
    pub attn: DecodeAttnMode,
    pub dims: Dims,
    /// Rows of the step: 1, or the token that was chosen and guesses after it.
    pub rows: usize,
    row_kernels: Option<Arc<RowKernels>>,
    /// Tokens being fed (u32, shape (rows,)); the step overwrites each with the greedy token after it.
    pub tok: Tensor,
    /// Positions of `tok` (u32, shape (rows,)); a step of one row increments it.
    pub pos: Tensor,
    /// E53: partitions per KV head of the vectorized attention kernel ([`DecodeSplits`]); the
    /// E36 tile count (`dims.n_part()`) when the scalar kernels run.
    pub vec_parts: usize,
    /// E55 load mode of the vectorized attention kernel ([`DecodeLoads`]).
    pub loads: DecodeLoads,
    part_acc: CudaSlice<f32>,
    part_ml: CudaSlice<f32>,
    /// q8 copy of the current projection input `(quants, scales)` (E32), when `dims.q8_in > 0`.
    q8x: Option<(CudaSlice<i8>, CudaSlice<f32>)>,
    /// E59: the int8 cache's kernels when `dims.kv_dtype` is int8.
    i8k: Option<Arc<int8::I8Kernels>>,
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

/// Null device pointer for an absent optional kernel argument.
const NULL: u64 = 0;

impl DeviceStep {
    /// Whether producers write the q8 copy of their output (E32 GEMV active).
    pub fn q8_active(&self) -> bool {
        self.q8x.is_some()
    }

    /// The q8 buffers from element `from` (a multiple of 32, see `q8_check`) on.
    fn q8_row(&self, from: usize) -> Option<(CudaView<'_, i8>, CudaView<'_, f32>)> {
        let (q, d) = self.q8x.as_ref()?;
        Some((q.slice(from..), d.slice(from / 32..)))
    }

    /// Checks that a producer of `n` elements fits the q8 buffer and keeps its warps whole.
    fn q8_check(&self, n: usize) -> Result<()> {
        if let Some((q, _)) = &self.q8x {
            if n > q.len() || !n.is_multiple_of(32) {
                return Err(cerr(format!(
                    "q8 output of {n} elements (buffer {})",
                    q.len()
                )));
            }
        }
        Ok(())
    }

    /// `y = W x` (`(1, self.rows, rows)` f32) with the E32 / E57 kernels, `x` being the q8 copy the last
    /// producer wrote. Q8_0: `mi_gemv_q8r` when `m` was repacked, else `mi_gemv_q8_0`. Q4_K /
    /// Q6_K: `mi_gemv_q{4,6}k_nw{n}` with the step's [`GemvK`] warps per row.
    pub fn gemv(&self, m: &Q8Matrix) -> Result<Tensor> {
        let Some((xq, xd)) = &self.q8x else {
            return Err(cerr("gemv without a q8 input buffer"));
        };
        if m.k * self.rows > xq.len() {
            return Err(cerr(format!(
                "gemv k {} x {} rows > q8 buffer {}",
                m.k,
                self.rows,
                xq.len()
            )));
        }
        let (q8_0, q8r, by_k) = match &self.row_kernels {
            Some(r) => (&r.q8_0, &r.q8r, &r.k),
            None => {
                let k = &self.kernels;
                (&k.gemv_q8_0, &k.gemv_q8r, &k.gemv_k)
            }
        };
        let out = Tensor::zeros((1, self.rows, m.rows), DType::F32, self.tok.device())?;
        {
            let og = guard(&out)?;
            let os = sl::<f32>(&og)?;
            let (rows_u, k_u) = (m.rows as u32, m.k as u32);
            let cfg = LaunchConfig {
                grid_dim: (rows_u.div_ceil(GEMV_ROWS_PER_BLOCK), 1, 1),
                block_dim: (32 * GEMV_ROWS_PER_BLOCK, 1, 1),
                shared_mem_bytes: 0,
            };
            let s = &self.kernels.stream;
            // SAFETY: arguments mirror mi_gemv_q8_0 / mi_gemv_q8r / mi_gemv_q{4,6}k_nw*. The
            // weights hold rows x k in the format `m.weights` names (Q8Matrix::new_with checked
            // shape, dtype and k % block; the repacked buffers were sized from them), xq / xd hold
            // at least k quants / k / 32 scales (checked above; xq is a whole allocation, so
            // 4-byte aligned), out holds rows f32; with several rows (`row_kernels`, compiled for
            // `self.rows` vectors) the inputs and out hold that many times as much. The Q8_0 kernels guard row < rows; the k-quant
            // grid has exactly rows blocks of 32 * warps threads, as they require.
            #[allow(unsafe_code)]
            unsafe {
                match (m.weights, &m.repacked) {
                    (GemvWeights::Q8_0, Some((wq, wd))) => {
                        let mut b = s.launch_builder(q8r);
                        b.arg(wq)
                            .arg(wd)
                            .arg(xq)
                            .arg(xd)
                            .arg(&os)
                            .arg(&rows_u)
                            .arg(&k_u);
                        b.launch(cfg).map_err(cerr)?;
                    }
                    (GemvWeights::Q8_0, None) => {
                        let mut b = s.launch_builder(q8_0);
                        b.arg(&m.ptr)
                            .arg(xq)
                            .arg(xd)
                            .arg(&os)
                            .arg(&rows_u)
                            .arg(&k_u);
                        b.launch(cfg).map_err(cerr)?;
                    }
                    (w @ (GemvWeights::Q4K | GemvWeights::Q6K), _) => {
                        let nw =
                            self.dims.gemv_k.warps().ok_or_else(|| {
                                cerr("k-quant gemv with MININFER_CUDA_GEMV_K=candle")
                            })?;
                        let i =
                            usize::from(w == GemvWeights::Q6K) * 3 + nw.trailing_zeros() as usize;
                        let mut b = s.launch_builder(&by_k[i]);
                        b.arg(&m.ptr)
                            .arg(xq)
                            .arg(xd)
                            .arg(&os)
                            .arg(&rows_u)
                            .arg(&k_u);
                        b.launch(LaunchConfig {
                            grid_dim: (rows_u, 1, 1),
                            block_dim: (32 * nw, 1, 1),
                            shared_mem_bytes: 0,
                        })
                        .map_err(cerr)?;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Whether the E36 vectorized attention kernel runs for this step's geometry (it also needs
    /// cache views that start 16-byte aligned, which whole cache buffers do).
    pub fn vec_attention(&self) -> bool {
        Self::vec_applies(self.attn, &self.dims)
    }

    fn vec_applies(attn: DecodeAttnMode, dims: &Dims) -> bool {
        attn == DecodeAttnMode::Vec
            && dims.kv_dtype == DType::F16
            && !dims.k_transposed
            && matches!(dims.head_dim, 64 | 128)
    }

    /// The `mi_attn_part_vec_*` instantiation for this geometry (head dim 64/128, group <= 4/8)
    /// and load mode (E55).
    fn vec_kernel<'k>(
        kernels: &'k Kernels,
        dims: &Dims,
        loads: DecodeLoads,
    ) -> Option<&'k CudaFunction> {
        let gm8 = dims.n_head / dims.n_kv_head > 4;
        let set = match loads {
            DecodeLoads::Stream => &kernels.part_vec,
            DecodeLoads::Prefetch => &kernels.part_vec_pf,
        };
        match dims.head_dim {
            64 => Some(&set[gm8 as usize]),
            128 => Some(&set[2 + gm8 as usize]),
            _ => None,
        }
    }

    pub fn new(device: &Device, dims: Dims) -> Result<Self> {
        Self::with_rows(device, dims, 1)
    }

    /// A step over `rows` tokens at successive positions, which gives each the bits of a step of its own. More than one row needs
    /// the q8 products for every matrix (`dims.q8_in`) and an f32 or f16 cache.
    pub fn with_rows(device: &Device, dims: Dims, rows: usize) -> Result<Self> {
        dims.check()?;
        let kernels = Kernels::shared(device)?;
        let row_kernels = match rows {
            0 => return Err(cerr("a step needs a row")),
            1 => None,
            _ => Some(RowKernels::shared(&kernels, rows)?),
        };
        let np = dims.n_part();
        let s = &kernels.stream;
        let part_acc = s
            .alloc_zeros::<f32>(dims.n_head * np * dims.head_dim)
            .map_err(cerr)?;
        let part_ml = s.alloc_zeros::<f32>(dims.n_head * np * 2).map_err(cerr)?;
        let attn = DecodeAttnMode::from_env();
        let loads = DecodeLoads::from_env();
        let i8k = if dims.kv_dtype == crate::kv_cache::KV_INT8 {
            Some(int8::I8Kernels::shared(device)?)
        } else {
            None
        };
        let vec_on = Self::vec_applies(attn, &dims) || i8k.is_some();
        let vec_parts = match (vec_on, DecodeSplits::from_env()?) {
            (false, _) | (true, DecodeSplits::Tiles) => np,
            (true, DecodeSplits::Fixed(n)) => n.min(np),
            (true, DecodeSplits::Auto) => {
                use candle_core::cuda_backend::cudarc::driver::sys::CUdevice_attribute;
                let f = match &i8k {
                    Some(k) => Some(&k.part_vec[Self::vec_index(&dims)]),
                    None => Self::vec_kernel(&kernels, &dims, loads),
                }
                .ok_or_else(|| cerr("no vectorized attention kernel for this head dim"))?;
                let sms = s
                    .context()
                    .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
                    .map_err(cerr)? as usize;
                let occ = f
                    .occupancy_max_active_blocks_per_multiprocessor(THREADS, 0, None)
                    .map_err(cerr)? as usize;
                let n = (2 * sms * occ.max(1)).div_ceil(dims.n_kv_head).clamp(1, np);
                static LOGGED: std::sync::Once = std::sync::Once::new();
                LOGGED.call_once(|| {
                    eprintln!(
                        "decode splits auto: 2 x {sms} SMs x {occ} blocks/SM / {} KV heads = {n} partitions per KV head (tile grid {np})",
                        dims.n_kv_head
                    )
                });
                n
            }
        };
        let own_norm = std::env::var("MININFER_CUDA_DECODE_NORM").as_deref() != Ok("candle");
        // The q8 copies come from this module's producer kernels, so Candle's norms
        // (`MININFER_CUDA_DECODE_NORM=candle`) turn the E32 GEMV off.
        // E57: with the k-quant switch on, the q8 copies serve k-quant (and Q8_0) projections
        // even when `MININFER_CUDA_GEMV=candle`; q8_in is 0 whenever no GEMV weights were built.
        let q8x = if dims.q8_in > 0
            && (dims.gemv != GemvMode::Candle || dims.gemv_k != GemvK::Candle)
            && own_norm
        {
            Some((
                s.alloc_zeros::<i8>(dims.q8_in * rows).map_err(cerr)?,
                s.alloc_zeros::<f32>(dims.q8_in * rows / 32).map_err(cerr)?,
            ))
        } else {
            None
        };
        if rows > 1 && (q8x.is_none() || i8k.is_some()) {
            return Err(cerr(
                "several rows need the q8 products and an f32 or f16 cache",
            ));
        }
        Ok(Self {
            rows,
            row_kernels,
            tok: Tensor::zeros(rows, DType::U32, device)?,
            pos: Tensor::zeros(rows, DType::U32, device)?,
            kernels,
            own_norm,
            attn,
            dims,
            vec_parts,
            loads,
            part_acc,
            part_ml,
            q8x,
            i8k,
            graph: None,
            steps: 0,
        })
    }

    /// Index of the `_d{64,128}_g{4,8}` instantiation for this geometry (callers checked the
    /// head dim is 64 or 128).
    fn vec_index(dims: &Dims) -> usize {
        2 * usize::from(dims.head_dim == 128) + usize::from(dims.n_head / dims.n_kv_head > 4)
    }

    /// E59: [`Self::write_and_attend`] for the contiguous int8 cache: `mi_i8_kv_write_dev` (K after
    /// RoPE, quantized, at `pos`; sink copy), `mi_attn_part_vec_i8` on the E53 grid (`vec_parts`)
    /// and `mi_attn_combine` (writing the q8 copy for the E32 GEMV when active). Same inputs and
    /// output as `write_and_attend`.
    pub fn write_and_attend_i8(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        b: &int8::I8LayerBuffers<'_>,
        (cos, sin): (&Tensor, &Tensor),
        scale: f32,
    ) -> Result<Tensor> {
        let Some(ik) = &self.i8k else {
            return Err(cerr(
                "write_and_attend_i8 on a step built for another KV dtype",
            ));
        };
        let d = self.dims;
        let (h, kvh, hd) = (d.n_head, d.n_kv_head, d.head_dim);
        if q.elem_count() != h * hd || k.elem_count() != kvh * hd || v.elem_count() != kvh * hd {
            return Err(cerr("q/k/v sizes do not match the geometry"));
        }
        let rows = kvh * d.max_ctx;
        if b.kq.elem_count() != rows * hd
            || b.vq.elem_count() != rows * hd
            || b.ks.elem_count() != rows
            || b.vs.elem_count() != rows
            || b.ksk.elem_count() != kvh * b.sink.max(1) * hd
            || b.vsk.elem_count() != kvh * b.sink.max(1) * hd
            || b.sink > int8::SINK_MAX
        {
            return Err(cerr("int8 cache buffers do not match the geometry"));
        }
        if cos.elem_count() != hd / 2 || sin.elem_count() != hd / 2 {
            return Err(cerr("cos/sin must be f32 rows of head_dim / 2"));
        }
        self.q8_check(h * hd)?;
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
            let (kqg, vqg, ksg, vsg, kkg, vkg) = (
                guard(b.kq)?,
                guard(b.vq)?,
                guard(b.ks)?,
                guard(b.vs)?,
                guard(b.ksk)?,
                guard(b.vsk)?,
            );
            let (rcg, rsg) = (guard(&cos)?, guard(&sin)?);
            let (rcs, rss) = (sl::<f32>(&rcg)?, sl::<f32>(&rsg)?);
            let (qs, ks, vs) = (sl::<f32>(&qg)?, sl::<f32>(&kg)?, sl::<f32>(&vg)?);
            let (pos, os) = (sl::<u32>(&pg)?, sl::<f32>(&og)?);
            let (kqs, vqs) = (sl::<u8>(&kqg)?, sl::<u8>(&vqg)?);
            let (kss, vss) = (sl::<f32>(&ksg)?, sl::<f32>(&vsg)?);
            let (kks, vks) = (sl::<half::f16>(&kkg)?, sl::<half::f16>(&vkg)?);
            let (hd_u, mc_u, sink_u) = (hd as u32, d.max_ctx as u32, b.sink as u32);
            let (h_u, kvh_u, np_c) = (h as u32, kvh as u32, self.vec_parts as u32);
            // The step's stream (the one a graph capture records); the int8 module was loaded
            // in the same context.
            let s = &self.kernels.stream;
            let blk = (THREADS, 1, 1);
            // SAFETY (three launches): argument lists mirror mi_i8_kv_write_dev,
            // mi_attn_part_vec_i8_d{64,128}_g{4,8} and mi_attn_combine one to one. q/k/v/out and
            // every cache buffer were checked above against (n_head, n_kv_head, head_dim, max_ctx,
            // sink <= MI_I8_SINK_MAX); pos < max_ctx is enforced by `set` and by the caller
            // stopping before the context is full; head_dim is 64 or 128 and n_head / kvh <= 8
            // (Dims::check), matching the instantiation; the part buffers hold the tile grid
            // (n_part >= vec_parts) of n_head heads; the q8 buffers, if any, hold n_head * head_dim
            // with head_dim % 32 == 0 (q8_check). Grids: (kvh), (kvh, vec_parts), (n_head).
            #[allow(unsafe_code)]
            unsafe {
                let mut lb = s.launch_builder(&ik.write_dev);
                lb.arg(&ks)
                    .arg(&vs)
                    .arg(&kqs)
                    .arg(&vqs)
                    .arg(&kss)
                    .arg(&vss)
                    .arg(&kks)
                    .arg(&vks)
                    .arg(&sink_u)
                    .arg(&pos)
                    .arg(&rcs)
                    .arg(&rss)
                    .arg(&hd_u)
                    .arg(&mc_u);
                lb.launch(LaunchConfig {
                    grid_dim: (kvh_u, 1, 1),
                    block_dim: (int8::WR_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(cerr)?;
                let mut lb = s.launch_builder(&ik.part_vec[Self::vec_index(&d)]);
                lb.arg(&qs)
                    .arg(&kqs)
                    .arg(&vqs)
                    .arg(&kss)
                    .arg(&vss)
                    .arg(&kks)
                    .arg(&vks)
                    .arg(&sink_u)
                    .arg(&pos)
                    .arg(&rcs)
                    .arg(&rss)
                    .arg(&self.part_acc)
                    .arg(&self.part_ml)
                    .arg(&h_u)
                    .arg(&kvh_u)
                    .arg(&mc_u)
                    .arg(&scale);
                lb.launch(LaunchConfig {
                    grid_dim: (kvh_u, np_c, 1),
                    block_dim: blk,
                    shared_mem_bytes: 0,
                })
                .map_err(cerr)?;
                let mut lb = s.launch_builder(&ik.combine_dev);
                lb.arg(&self.part_acc)
                    .arg(&self.part_ml)
                    .arg(&pos)
                    .arg(&os)
                    .arg(&hd_u)
                    .arg(&np_c);
                match &self.q8x {
                    Some((xq, xd)) => lb.arg(xq).arg(xd),
                    None => lb.arg(&NULL).arg(&NULL),
                };
                lb.launch(LaunchConfig {
                    grid_dim: (h_u, 1, 1),
                    block_dim: blk,
                    shared_mem_bytes: 0,
                })
                .map_err(cerr)?;
            }
        }
        Ok(out)
    }

    /// Sets the token to feed and its position (host -> device, outside any graph).
    pub fn set(&mut self, token: u32, position: usize) -> Result<()> {
        self.set_rows(&[token], position)
    }

    /// Sets the tokens to feed, one per row, and the position of the first.
    pub fn set_rows(&mut self, tokens: &[u32], position: usize) -> Result<()> {
        if tokens.len() != self.rows {
            return Err(cerr("a step needs one token per row"));
        }
        if position + tokens.len() > self.dims.max_ctx {
            return Err(MiError::ContextFull {
                needed: position + tokens.len(),
                max_ctx: self.dims.max_ctx,
            });
        }
        let dev = self.tok.device().clone();
        self.tok.slice_set(&Tensor::new(tokens, &dev)?, 0, 0)?;
        let at: Vec<u32> = (0..tokens.len()).map(|r| (position + r) as u32).collect();
        self.pos.slice_set(&Tensor::new(at, &dev)?, 0, 0)?;
        Ok(())
    }

    /// The token the last step produced (device -> host; synchronises).
    pub fn token(&self) -> Result<u32> {
        Ok(self.tok.to_vec1::<u32>()?[0])
    }

    /// The token after each row (device -> host; synchronises).
    pub fn tokens(&self) -> Result<Vec<u32>> {
        Ok(self.tok.to_vec1::<u32>()?)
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
        cache: (&Tensor, &Tensor),
        rope: (&Tensor, &Tensor),
        scale: f32,
    ) -> Result<Tensor> {
        let n = self.dims.n_head * self.dims.head_dim;
        let out = Tensor::zeros((1, 1, n), DType::F32, q.device())?;
        self.write_and_attend_row(0, (q, k, v), cache, rope, scale, &out)?;
        Ok(out)
    }

    /// [`Self::write_and_attend`] for one row of the step, into `out` (its `n_head * head_dim` values). The rows must come in
    /// order: each reads the K/V of those before it.
    pub fn write_and_attend_row(
        &self,
        row: usize,
        (q, k, v): (&Tensor, &Tensor, &Tensor),
        (kc, vc): (&Tensor, &Tensor),
        (cos, sin): (&Tensor, &Tensor),
        scale: f32,
        out: &Tensor,
    ) -> Result<()> {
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
        if row >= self.rows || out.elem_count() != h * hd || out.dtype() != DType::F32 {
            return Err(cerr("no such row, or no room for its output"));
        }
        self.q8_check((row + 1) * h * hd)?;
        let (q, k, v) = (q.contiguous()?, k.contiguous()?, v.contiguous()?);
        let (cos, sin) = (cos.contiguous()?, sin.contiguous()?);
        let q8x = self.q8_row(row * h * hd);
        let at = self.pos.narrow(0, row, 1)?;
        {
            let (qg, kg, vg, pg, og) =
                (guard(&q)?, guard(&k)?, guard(&v)?, guard(&at)?, guard(out)?);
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
            // E36: the vectorized kernel needs 16-byte-aligned rows: head dim 64/128 and cache views
            // starting at a multiple of 8 halves (allocations are 256-byte aligned).
            let vec_part = if self.vec_attention() && kcg.off % 8 == 0 && vcg.off % 8 == 0 {
                Self::vec_kernel(&self.kernels, &d, self.loads)
            } else {
                None
            };
            // E53: the vectorized kernel's grid (and so the combine's partition count) may be
            // smaller than the tile grid; the part buffers hold the tile grid's worth.
            let np_c = if vec_part.is_some() {
                self.vec_parts as u32
            } else {
                np_u
            };
            // SAFETY (all three launches): argument lists mirror the kernel signatures in
            // kernels.cu one to one. Bounds: q/k/v/out sizes and both cache sizes were checked above
            // against (n_head, n_kv_head, head_dim, max_ctx); `pos` < max_ctx is enforced by `set`
            // and by the caller stopping before the context is full; part buffers were allocated
            // for (n_head, n_part); head_dim <= MI_MAX_D and n_head / kvh <= MI_MAX_G (Dims::check);
            // the q8 buffers, if any, hold n_head * head_dim with head_dim % 32 == 0 (q8_check,
            // Dims::check); grids are (kvh), (kvh, np), (h).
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
                        if let Some(f) = vec_part {
                            // Same buffers as below; no head_dim / k_transposed arguments (head
                            // dim is the instantiation's, K is row-major; checked above).
                            let mut b = s.launch_builder(f);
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
                                .arg(&mc_u)
                                .arg(&scale);
                            b.launch(LaunchConfig {
                                grid_dim: (kvh_u, np_c, 1),
                                block_dim: blk,
                                shared_mem_bytes: 0,
                            })
                            .map_err(cerr)?;
                        } else {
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
                        }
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
                    .arg(&np_c);
                match &q8x {
                    Some((xq, xd)) => b.arg(xq).arg(xd),
                    None => b.arg(&NULL).arg(&NULL),
                };
                b.launch(LaunchConfig {
                    grid_dim: (h_u, 1, 1),
                    block_dim: blk,
                    shared_mem_bytes: 0,
                })
                .map_err(cerr)?;
            }
        }
        Ok(())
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
        self.q8_check(rows * n)?;
        let out = Tensor::zeros(x.shape(), DType::F32, x.device())?;
        {
            let (xg, wg, og) = (guard(&x)?, guard(w)?, guard(&out)?);
            let (xs, ws, os) = (sl::<f32>(&xg)?, sl::<f32>(&wg)?, sl::<f32>(&og)?);
            let n_u = n as u32;
            // SAFETY: arguments mirror mi_rmsnorm_f32; x and out hold rows * n f32 and w holds
            // n (checked above); the q8 buffers, if any, hold rows * n (q8_check); the grid is one
            // block per row.
            #[allow(unsafe_code)]
            unsafe {
                let mut b = self.kernels.stream.launch_builder(&self.kernels.rmsnorm);
                b.arg(&xs).arg(&ws).arg(&os).arg(&n_u).arg(&eps);
                match &self.q8x {
                    Some((xq, xd)) => b.arg(xq).arg(xd),
                    None => b.arg(&NULL).arg(&NULL),
                };
                b.launch(LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (NORM_THREADS, 1, 1),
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
        self.q8_check(rows * n)?;
        let xo = Tensor::zeros(x.shape(), DType::F32, x.device())?;
        let y = Tensor::zeros(x.shape(), DType::F32, x.device())?;
        {
            let (xg, dg, wg) = (guard(&x)?, guard(&dx)?, guard(w)?);
            let (og, yg) = (guard(&xo)?, guard(&y)?);
            let (xs, ds, ws) = (sl::<f32>(&xg)?, sl::<f32>(&dg)?, sl::<f32>(&wg)?);
            let (os, ys) = (sl::<f32>(&og)?, sl::<f32>(&yg)?);
            let n_u = n as u32;
            // SAFETY: arguments mirror mi_add_rmsnorm_f32; x, dx, xo and y hold rows * n f32 and w
            // holds n (checked above); the q8 buffers, if any, hold rows * n (q8_check); the grid
            // is one block per row.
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
                match &self.q8x {
                    Some((xq, xd)) => b.arg(xq).arg(xd),
                    None => b.arg(&NULL).arg(&NULL),
                };
                b.launch(LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (NORM_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(cerr)?;
            }
        }
        Ok((xo, y))
    }

    /// SwiGLU gate `silu(g) * u` (f32, `(1, rows, n)`): `mi_silu_mul_f32` for every row (parts of a fused projection are not
    /// contiguous across rows), or Candle's silu and mul when `own_norm` is off (the same switch turns off every fused
    /// elementwise kernel).
    pub fn silu_mul(&self, g: &Tensor, u: &Tensor) -> Result<Tensor> {
        if !self.own_norm {
            return Ok((g.silu()? * u)?);
        }
        if g.dtype() != DType::F32 || u.dtype() != DType::F32 || g.shape() != u.shape() {
            return Err(cerr("silu_mul: f32 tensors of one shape required"));
        }
        let (_, rows, n) = g.dims3()?;
        self.q8_check(rows * n)?;
        if self.q8x.is_some() && !n.is_multiple_of(32) {
            return Err(cerr("silu_mul: the q8 copy needs rows of whole blocks"));
        }
        let y = Tensor::zeros(g.shape(), DType::F32, g.device())?;
        for row in 0..rows {
            let of = |t: &Tensor| t.narrow(1, row, 1);
            let (g, u, y) = (of(g)?.contiguous()?, of(u)?.contiguous()?, of(&y)?);
            let q8x = self.q8_row(row * n);
            let (gg, ug, yg) = (guard(&g)?, guard(&u)?, guard(&y)?);
            let (gs, us, ys) = (sl::<f32>(&gg)?, sl::<f32>(&ug)?, sl::<f32>(&yg)?);
            let n_u = n as u32;
            // SAFETY: arguments mirror mi_silu_mul_f32; all three views hold n f32 and the kernel
            // guards i < n; the q8 buffers, if any, hold n from this row on with n % 32 == 0
            // (checked above).
            #[allow(unsafe_code)]
            unsafe {
                let mut b = self.kernels.stream.launch_builder(&self.kernels.silu_mul);
                b.arg(&gs).arg(&us).arg(&ys).arg(&n_u);
                match &q8x {
                    Some((xq, xd)) => b.arg(xq).arg(xd),
                    None => b.arg(&NULL).arg(&NULL),
                };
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
