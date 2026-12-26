//! Dense Llama-family decoder over GGUF quantized weights.
//!
//! Candle supplies tensors, quantized matmul kernels, RMSNorm, RoPE and softmax. The forward
//! pass, GQA attention without K/V replication, the KV cache protocol, masking and logits
//! selection are MiniInfer's own.

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use candle_core::quantized::{gguf_file, GgmlDType, QMatMul, QTensor};

use crate::packed::Packed;
use crate::rope::split_heads;
use crate::row_matmul::{matmul, matmul_all, Weight};
use candle_core::{DType, Device, Tensor, D};

use crate::config::LlamaConfig;
use crate::error::{MiError, Result};
use crate::kv_cache::{KvAccess, KvCache, KvGeometry};

/// Which positions to project to vocabulary logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Logits {
    /// No logits (intermediate prefill chunk).
    None,
    /// Only the last position: shape `(vocab,)`.
    Last,
    /// Every position: shape `(s, vocab)`. Used by tests.
    All,
    /// Every position's final hidden state before the output norm, `(s, n_embd)`; pass it to
    /// [`LlamaModel::project`] for logits. Lets tests compare states that logits can mask.
    Hidden,
}

struct Layer {
    attn_norm: Tensor,
    qkv: Qkv,
    /// Biases of Q, K and V (qwen2).
    qkv_bias: Option<[Tensor; 3]>,
    qk_norm: Option<QkNorm>,
    wo: Weight,
    ffn_norm: Tensor,
    gate_up: GateUp,
    w_down: Weight,
}

/// RMSNorm of every head of Q and of K (qwen3).
struct QkNorm {
    q: Tensor,
    k: Tensor,
    eps: f32,
}

impl QkNorm {
    /// `x` is `(.., heads * head_dim)`, `w` has `head_dim` elements.
    fn apply(&self, x: &Tensor, w: &Tensor) -> Result<Tensor> {
        let mut heads = x.dims().to_vec();
        let width = heads.pop().unwrap_or(0);
        heads.extend([width / w.elem_count(), w.elem_count()]);
        let y = candle_nn::ops::rms_norm(&x.reshape(heads)?, w, self.eps)?;
        Ok(y.reshape(x.shape())?)
    }
}

/// Q, K and V projections: one matmul over the row-concatenated weights when the three GGUF
/// tensors share a dtype (each output element is the same dot product either way), else three.
enum Qkv {
    Fused {
        w: Weight,
        q_dim: usize,
        kv_dim: usize,
    },
    Split {
        wq: Weight,
        wk: Weight,
        wv: Weight,
    },
}

/// Gate and up projections of the SwiGLU MLP, fused the same way.
enum GateUp {
    Fused { w: Weight, ff: usize },
    Split { gate: Weight, up: Weight },
}

impl Layer {
    /// `(q, k, v)`, each `(.., s, width)`, ready for RoPE.
    fn qkv(&self, h: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        self.finish_qkv(self.project_qkv(h)?)
    }

    /// [`Self::qkv`] of the normalized `x`, `(1, s, e)`.
    fn normed_qkv(&self, x: &Tensor, eps: f32) -> Result<(Tensor, Tensor, Tensor)> {
        let ws: Vec<Option<&Packed>> = match &self.qkv {
            Qkv::Fused { w, .. } => vec![w.packed()],
            Qkv::Split { wq, wk, wv } => vec![wq.packed(), wk.packed(), wv.packed()],
        };
        let Some(ws) = ws.into_iter().collect::<Option<Vec<_>>>() else {
            return self.qkv(&candle_nn::ops::rms_norm(x, &self.attn_norm, eps)?);
        };
        let (_, s, _) = x.dims3()?;
        let mut ys = crate::cpu_layer::norm_products(x, &self.attn_norm, eps, &ws)?
            .into_iter()
            .zip(&ws)
            .map(|(y, w)| Tensor::from_vec(y, (1, s, w.dims().0), x.device()));
        let mut next = || ys.next().expect("one output per weight");
        let qkv = match &self.qkv {
            Qkv::Fused { q_dim, kv_dim, .. } => {
                let y = next()?;
                (
                    y.narrow(2, 0, *q_dim)?,
                    y.narrow(2, *q_dim, *kv_dim)?,
                    y.narrow(2, q_dim + kv_dim, *kv_dim)?,
                )
            }
            Qkv::Split { .. } => (next()?, next()?, next()?),
        };
        self.finish_qkv(qkv)
    }

    /// `x + y * wo^T`. Takes the only copy of `x`: on the CPU its values are changed in place.
    fn add_attention(&self, x: Tensor, y: &Tensor) -> Result<Tensor> {
        if let Some(wo) = self.wo.packed() {
            crate::cpu_layer::add_product(&x, y, wo)?;
            return Ok(x);
        }
        Ok((x + matmul(&self.wo, y)?)?)
    }

    /// `x` plus the MLP of the normalized `x`. Takes the only copy of `x`, like [`Self::add_attention`].
    fn add_mlp(&self, x: Tensor, eps: f32) -> Result<Tensor> {
        let gate_up: Vec<Option<&Packed>> = match &self.gate_up {
            GateUp::Fused { w, .. } => vec![w.packed()],
            GateUp::Split { gate, up } => vec![gate.packed(), up.packed()],
        };
        let gate_up: Option<Vec<_>> = gate_up.into_iter().collect();
        if let (Some(gate_up), Some(down)) = (gate_up, self.w_down.packed()) {
            crate::cpu_layer::add_mlp(&x, &self.ffn_norm, eps, &gate_up, down)?;
            return Ok(x);
        }
        let h = candle_nn::ops::rms_norm(&x, &self.ffn_norm, eps)?;
        Ok((x + matmul(&self.w_down, &self.swiglu(&h)?)?)?)
    }

    /// Adds the biases (qwen2) and normalizes the heads (qwen3).
    fn finish_qkv(
        &self,
        (mut q, mut k, mut v): (Tensor, Tensor, Tensor),
    ) -> Result<(Tensor, Tensor, Tensor)> {
        if let Some([bq, bk, bv]) = &self.qkv_bias {
            q = q.broadcast_add(bq)?;
            k = k.broadcast_add(bk)?;
            v = v.broadcast_add(bv)?;
        }
        if let Some(n) = &self.qk_norm {
            q = n.apply(&q, &n.q)?;
            k = n.apply(&k, &n.k)?;
        }
        Ok((q, k, v))
    }

    /// The three matmuls. Fused outputs are narrowed views of one result.
    fn project_qkv(&self, h: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        Ok(match &self.qkv {
            Qkv::Fused { w, q_dim, kv_dim } => {
                let y = matmul(w, h)?;
                let last = y.rank() - 1;
                (
                    y.narrow(last, 0, *q_dim)?,
                    y.narrow(last, *q_dim, *kv_dim)?,
                    y.narrow(last, q_dim + kv_dim, *kv_dim)?,
                )
            }
            Qkv::Split { wq, wk, wv } => matmul_all([wq, wk, wv], h)?.into(),
        })
    }

    /// `(gate, up)` projections, each `(.., s, ff)`.
    fn gate_up(&self, h: &Tensor) -> Result<(Tensor, Tensor)> {
        Ok(match &self.gate_up {
            GateUp::Fused { w, ff } => {
                let y = matmul(w, h)?;
                let last = y.rank() - 1;
                (y.narrow(last, 0, *ff)?, y.narrow(last, *ff, *ff)?)
            }
            GateUp::Split { gate, up } => matmul_all([gate, up], h)?.into(),
        })
    }

    /// [`Self::qkv`] through the E32 GEMV (`ql` built from this layer by
    /// [`LlamaModel::q8_weights`]); the input is the q8 copy the step's last producer wrote.
    #[cfg(feature = "cuda")]
    fn qkv_q8(
        &self,
        step: &crate::cuda_decode::DeviceStep,
        ql: &Q8Layer,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        Ok(match (&self.qkv, ql.qkv.as_slice()) {
            (Qkv::Fused { q_dim, kv_dim, .. }, [w]) => {
                let y = step.gemv(w)?;
                (
                    y.narrow(2, 0, *q_dim)?,
                    y.narrow(2, *q_dim, *kv_dim)?,
                    y.narrow(2, q_dim + kv_dim, *kv_dim)?,
                )
            }
            (Qkv::Split { .. }, [wq, wk, wv]) => (step.gemv(wq)?, step.gemv(wk)?, step.gemv(wv)?),
            _ => return Err(MiError::Config("q8 weights do not match the layer".into())),
        })
    }

    /// [`Self::gate_up`] through the E32 GEMV.
    #[cfg(feature = "cuda")]
    fn gate_up_q8(
        &self,
        step: &crate::cuda_decode::DeviceStep,
        ql: &Q8Layer,
    ) -> Result<(Tensor, Tensor)> {
        Ok(match (&self.gate_up, ql.gate_up.as_slice()) {
            (GateUp::Fused { ff, .. }, [w]) => {
                let y = step.gemv(w)?;
                (y.narrow(2, 0, *ff)?, y.narrow(2, *ff, *ff)?)
            }
            (GateUp::Split { .. }, [g, u]) => (step.gemv(g)?, step.gemv(u)?),
            _ => return Err(MiError::Config("q8 weights do not match the layer".into())),
        })
    }

    /// SwiGLU MLP input to `w_down`: `silu(gate) * up`.
    fn swiglu(&self, h: &Tensor) -> Result<Tensor> {
        let (g, u) = self.gate_up(h)?;
        if h.device().is_cpu() {
            return Ok(crate::cpu_layer::silu_mul_tensors(&g, &u)?);
        }
        Ok((g.silu()? * u)?)
    }
}

/// One layer's projections prepared for the E32 GEMV (CUDA; Q8_0 weights, and with the E57
/// k-quant switch also Q4_K / Q6_K).
#[cfg(feature = "cuda")]
struct Q8Layer {
    /// One matrix when Q/K/V are fused, else three.
    qkv: Vec<crate::cuda_decode::Q8Matrix>,
    wo: crate::cuda_decode::Q8Matrix,
    /// One matrix when gate/up are fused, else two.
    gate_up: Vec<crate::cuda_decode::Q8Matrix>,
    down: crate::cuda_decode::Q8Matrix,
}

/// Every layer's projections for the E32 / E57 GEMV; the output head only if its type is
/// supported too.
#[cfg(feature = "cuda")]
struct Q8Weights {
    layers: Vec<Q8Layer>,
    lm_head: Option<crate::cuda_decode::Q8Matrix>,
    /// Longest projection input.
    max_in: usize,
}

/// Options of [`LlamaModel::load_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadOptions {
    /// Run Q/K/V and gate/up as one matmul each where the weights share a dtype.
    pub fuse_projections: bool,
    /// Dequantize every matmul weight to f32 at load (what `CANDLE_DEQUANTIZE_ALL=1` does, but
    /// per model, so one process can hold a quantized and an exact-weight model).
    pub exact_weights: bool,
}

impl Default for LoadOptions {
    /// Fusion off unless `MININFER_FUSED_PROJ=1` (device-independent; [`LlamaModel::load`] uses
    /// [`LoadOptions::for_device`]).
    fn default() -> Self {
        Self {
            fuse_projections: std::env::var("MININFER_FUSED_PROJ").is_ok_and(|v| v == "1"),
            exact_weights: false,
        }
    }
}

impl LoadOptions {
    /// The defaults for `device`: fused projections on CUDA, unfused elsewhere;
    /// `MININFER_FUSED_PROJ=1` / `=0` forces either. Measured: on the M1 (E28) fusion is neutral
    /// on CPU and costs Metal prefill 0.77-0.80x. On a T4 (2026-12-09, session 7, graph decode,
    /// f32 KV, 128 / 1024 tokens): SmolLM2-360M decode 1.15x / 1.14x, prefill 1.17x / 1.03x;
    /// Llama-3.2-1B decode 1.02x / 1.03x, prefill 1.02x / 0.96x. With f16 KV the prefill cost
    /// at 1024 tokens is 0.94x on both models.
    pub fn for_device(device: &Device) -> Self {
        let fuse_projections = match std::env::var("MININFER_FUSED_PROJ").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            _ => device.is_cuda(),
        };
        Self {
            fuse_projections,
            exact_weights: false,
        }
    }
}

/// Concatenates 2-D quantized weights by rows (output features) into one tensor on `device`,
/// if they share a dtype and input width. GGUF blocks never cross a row, so the raw bytes of
/// row-major tensors concatenate directly. `None` when they cannot be fused.
fn concat_rows(parts: &[&QTensor], device: &Device) -> Result<Option<QTensor>> {
    let dtype = parts[0].dtype();
    let cols = parts[0].shape().dims().get(1).copied();
    if parts.iter().any(|p| {
        p.dtype() != dtype || p.shape().rank() != 2 || p.shape().dims().get(1).copied() != cols
    }) {
        return Ok(None);
    }
    let cols = cols.unwrap_or(0);
    let rows: usize = parts.iter().map(|p| p.shape().dims()[0]).sum();
    let mut bytes = Vec::new();
    for p in parts {
        bytes.extend_from_slice(&p.data()?);
    }
    Ok(Some(candle_core::quantized::ggml_file::qtensor_from_ggml(
        dtype,
        &bytes,
        vec![rows, cols],
        device,
    )?))
}

/// Where element `i` of a head comes from when its RoPE pairs `(j, j + d / 2)` become `(2j, 2j + 1)`.
fn pair_source(i: usize, d: usize) -> usize {
    i / 2 + (i % 2) * (d / 2)
}

/// Reorders the rows (or elements) of `t`, `d` per head, for RoPE on neighbouring pairs. The same order in Q and K leaves
/// every attention score as it was, up to rounding, so one RoPE serves all architectures on every path.
fn pair_rope_rows(t: &QTensor, d: usize) -> Result<QTensor> {
    let dims = t.shape().dims().to_vec();
    let bytes = t.data()?;
    let row = bytes.len() / dims[0];
    let mut out = Vec::with_capacity(bytes.len());
    for i in 0..dims[0] {
        let from = i / d * d + pair_source(i % d, d);
        out.extend_from_slice(&bytes[from * row..(from + 1) * row]);
    }
    Ok(candle_core::quantized::ggml_file::qtensor_from_ggml(
        t.dtype(),
        &out,
        dims,
        &Device::Cpu,
    )?)
}

/// One sequence's part of a [`LlamaModel::forward_mixed`] call.
pub struct MixedSegment<'a> {
    pub tokens: &'a [u32],
    pub cache: &'a mut (dyn KvCache + 'static),
    pub want_logits: bool,
    /// The tokens after the first are guesses ([`crate::draft`]): the logits of every row are returned, `(s, vocab)`, and the
    /// caller ends the step with [`KvCache::commit_first`].
    pub guesses: bool,
}

/// Summary of what was loaded.
#[derive(Debug, Clone, serde::Serialize)]
pub struct LoadReport {
    pub path: PathBuf,
    pub file_bytes: u64,
    pub weight_bytes: usize,
    pub n_tensors: usize,
    /// Tensor count per GGML dtype, e.g. `[("Q8_0", 193), ("F32", 65)]`.
    pub dtypes: Vec<(String, usize)>,
    pub tied_embeddings: bool,
    /// Layers whose Q/K/V and gate/up projections each run as one matmul (see `Qkv`).
    pub fused_projection_layers: usize,
    /// Matrices held only in [`crate::packed`] form (K-quants on a CPU with a kernel for them).
    pub packed_matrices: usize,
    /// CPU only: weight formats whose products depended on the number of rows in a check at load
    /// time. Empty means reused K/V give the same bits as recomputed ones (see [`crate::reuse`]).
    pub batch_dependent_formats: Vec<String>,
    pub load_time_ms: f64,
    /// One-time first-use cost (CPU weight repacking, Metal pipeline compilation), if
    /// [`LlamaModel::warmup`] was called.
    pub warmup_ms: Option<f64>,
}

/// How single-token (decode) attention is computed. Prefill (s > 1) is selected separately by
/// [`PrefillAttention`]; every CPU step uses the matmul path. The per-device default is [`DecodeAttention::default_for`]:
/// `MetalSdpa` on Metal (paired A/B, docs/experiment-log.md E13b), `Matmul` elsewhere.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum DecodeAttention {
    /// Grouped matmul + softmax + matmul: the reference path, and the default off Metal.
    #[default]
    Matmul = 0,
    /// Candle 0.11.1's fused Metal SDPA vector kernel (`candle_nn::ops::sdpa`) for s == 1 on
    /// Metal, when the K/V views have the layout the kernel assumes; otherwise falls back to
    /// [`DecodeAttention::Matmul`] for that step. Default on Metal (E13, E13b).
    MetalSdpa = 1,
}

impl DecodeAttention {
    /// Default for a device: the fused kernel on Metal, matmul everywhere else.
    pub fn default_for(device: &Device) -> Self {
        if device.is_metal() {
            Self::MetalSdpa
        } else {
            Self::Matmul
        }
    }
}

/// How multi-token (prefill, s > 1) attention is computed on Metal. CPU prefill always uses the
/// matmul path. Default: [`PrefillAttention::default_for`]: `MetalSdpa` on Metal (paired A/B,
/// docs/experiment-log.md E14), `Matmul` elsewhere.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum PrefillAttention {
    /// Grouped matmul + additive causal mask + softmax + matmul: the reference path, and the
    /// default off Metal.
    #[default]
    Matmul = 0,
    /// Default on Metal (E14). Candle 0.11.1's fused Metal `sdpa_full` (steel attention) kernel for s > 1, with the
    /// kernel's in-kernel causal masking (bottom-right aligned, i.e. query i at absolute
    /// position `offset + i` sees keys `0..=offset + i`, the same meaning as [`causal_mask`]).
    /// Falls back to [`PrefillAttention::Matmul`] for any step the kernel cannot take.
    MetalSdpa = 1,
}

impl PrefillAttention {
    /// Default for a device: the fused kernel on Metal, matmul everywhere else.
    pub fn default_for(device: &Device) -> Self {
        if device.is_metal() {
            Self::MetalSdpa
        } else {
            Self::Matmul
        }
    }
}

/// Head dims Candle 0.11.1's Metal SDPA kernels are instantiated for (both vector and full).
const SDPA_HEAD_DIMS: &[usize] = &[32, 64, 72, 80, 96, 128, 256, 512];

/// Models loaded so far in this process.
static LOADED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub struct LlamaModel {
    /// Different for every loaded model ([`KvCache::bind_model`]).
    id: u64,
    pub cfg: LlamaConfig,
    pub device: Device,
    /// Stored as an atomic so a benchmark can switch arms on a shared `&LlamaModel` between
    /// requests (0 = Matmul, 1 = MetalSdpa). Never changed during a forward pass.
    decode_attention: std::sync::atomic::AtomicU8,
    /// Layer-steps that actually ran the fused kernel (proves the path executed).
    fused_decode_calls: std::sync::atomic::AtomicUsize,
    /// Multi-token attention mode (0 = Matmul, 1 = MetalSdpa); same switching rules as above.
    prefill_attention: std::sync::atomic::AtomicU8,
    /// E37: byte budget of one CPU prefill attention score tile (0 = untiled), see
    /// [`cpu_prefill_tile_rows`].
    cpu_prefill_tile_bytes: std::sync::atomic::AtomicUsize,
    /// Layer-steps (s > 1) that actually ran the fused full-attention kernel.
    fused_prefill_calls: std::sync::atomic::AtomicUsize,
    /// Layer-steps (s > 1) that ran the E34 CUDA flash prefill kernel.
    flash_prefill_calls: std::sync::atomic::AtomicUsize,
    /// Token embeddings; `None` when tied to `lm_head`.
    embed: Option<QTensor>,
    layers: Vec<Layer>,
    norm: Tensor,
    lm_head: Weight,
    cos: Tensor,
    sin: Tensor,
    pub report: LoadReport,
    /// Accept prefix reuse that [`Self::require_exact_reuse`] would refuse.
    pub allow_inexact_reuse: bool,
    /// E32 GEMV weights, built on first use: `[in place, repacked]`, then the same two with the
    /// E57 k-quant kernels admitted ([`Self::gemv_cell`]); `None` inside when some layer
    /// projection is not of a supported type on CUDA.
    #[cfg(feature = "cuda")]
    q8: [std::sync::OnceLock<Option<Q8Weights>>; 4],
    /// The resolution of `GemvMode::Auto` for this model (see `resolve_gemv`).
    #[cfg(feature = "cuda")]
    gemv_auto: std::sync::OnceLock<crate::cuda_decode::GemvMode>,
}

/// Causal masks built lazily for one forward step of one sequence (shared by its layers).
#[derive(Default)]
struct Masks {
    /// `(s, offset + s)` additive mask, built on first use: a step whose every layer takes the
    /// fused prefill path never needs it.
    mask: Option<Tensor>,
    /// Expanded `(1, H, s, offset + s)` mask for the fused kernel, in the K/V dtype.
    mask4: Option<Tensor>,
}

/// Tensors a dense llama GGUF may contain that MiniInfer intentionally ignores (none: every
/// recognised tensor is used, and anything else is rejected by `validate_tensors`).
const IGNORABLE: &[&str] = &[];

/// Per-frequency RoPE divisors written by llama.cpp for Llama-3.1/3.2-style ("llama3") RoPE
/// scaling, `(head_dim / 2,)` f32. Those files do not set `llama.rope.scaling.type`; ignoring
/// this tensor would rotate the low-frequency dimensions up to `factor`x too fast.
const ROPE_FREQS: &str = "rope_freqs.weight";

fn layer_names(i: usize) -> [String; 9] {
    [
        format!("blk.{i}.attn_norm.weight"),
        format!("blk.{i}.attn_q.weight"),
        format!("blk.{i}.attn_k.weight"),
        format!("blk.{i}.attn_v.weight"),
        format!("blk.{i}.attn_output.weight"),
        format!("blk.{i}.ffn_norm.weight"),
        format!("blk.{i}.ffn_gate.weight"),
        format!("blk.{i}.ffn_up.weight"),
        format!("blk.{i}.ffn_down.weight"),
    ]
}

fn bias_names(i: usize) -> [String; 3] {
    ["q", "k", "v"].map(|p| format!("blk.{i}.attn_{p}.bias"))
}

fn qk_norm_names(i: usize) -> [String; 2] {
    ["q", "k"].map(|p| format!("blk.{i}.attn_{p}_norm.weight"))
}

/// Expected (rows, cols) for each named tensor; `cols` is the input dimension.
fn expected_shapes(c: &LlamaConfig) -> Vec<(String, Vec<usize>)> {
    let mut v = vec![
        (
            "token_embd.weight".to_string(),
            vec![c.vocab_size, c.n_embd],
        ),
        ("output_norm.weight".to_string(), vec![c.n_embd]),
    ];
    for i in 0..c.n_layer {
        let n = layer_names(i);
        let shapes = [
            vec![c.n_embd],
            vec![c.n_head * c.head_dim, c.n_embd],
            vec![c.kv_dim(), c.n_embd],
            vec![c.kv_dim(), c.n_embd],
            vec![c.n_embd, c.n_head * c.head_dim],
            vec![c.n_embd],
            vec![c.n_ff, c.n_embd],
            vec![c.n_ff, c.n_embd],
            vec![c.n_embd, c.n_ff],
        ];
        v.extend(n.into_iter().zip(shapes));
        if c.qkv_bias() {
            let widths = [c.n_head * c.head_dim, c.kv_dim(), c.kv_dim()];
            v.extend(bias_names(i).into_iter().zip(widths.map(|w| vec![w])));
        }
        if c.qk_norm() {
            v.extend(qk_norm_names(i).map(|n| (n, vec![c.head_dim])));
        }
    }
    v
}

/// Check the tensor inventory against the config: every required tensor present with the right
/// shape, no unknown tensors (which would mean an architecture variant we would silently mis-run).
pub fn validate_tensors(ct: &gguf_file::Content, c: &LlamaConfig) -> Result<bool> {
    let mut known: std::collections::HashSet<&str> = IGNORABLE.iter().copied().collect();
    let expected = expected_shapes(c);
    for (name, shape) in &expected {
        let info = ct
            .tensor_infos
            .get(name)
            .ok_or_else(|| MiError::Weights(format!("missing tensor '{name}'")))?;
        if info.shape.dims() != shape.as_slice() {
            return Err(MiError::Weights(format!(
                "tensor '{name}' has shape {:?}, expected {shape:?}",
                info.shape.dims()
            )));
        }
        known.insert(name.as_str());
    }
    if let Some(info) = ct.tensor_infos.get(ROPE_FREQS) {
        if info.shape.dims() != [c.head_dim / 2] {
            return Err(MiError::Weights(format!(
                "{ROPE_FREQS} has shape {:?}, expected [{}]",
                info.shape.dims(),
                c.head_dim / 2
            )));
        }
        known.insert(ROPE_FREQS);
    }
    let tied = match ct.tensor_infos.get("output.weight") {
        Some(info) => {
            if info.shape.dims() != [c.vocab_size, c.n_embd] {
                return Err(MiError::Weights(format!(
                    "output.weight has shape {:?}",
                    info.shape.dims()
                )));
            }
            known.insert("output.weight");
            false
        }
        None => true,
    };
    let mut unknown: Vec<&String> = ct
        .tensor_infos
        .keys()
        .filter(|k| !known.contains(k.as_str()))
        .collect();
    if !unknown.is_empty() {
        unknown.sort();
        return Err(MiError::Unsupported(format!(
            "unexpected tensors (architecture variant not implemented): {unknown:?}"
        )));
    }
    for (name, info) in &ct.tensor_infos {
        if !is_supported_dtype(info.ggml_dtype) {
            return Err(MiError::Unsupported(format!(
                "tensor '{name}' has dtype {:?}",
                info.ggml_dtype
            )));
        }
    }
    Ok(tied)
}

fn is_supported_dtype(t: GgmlDType) -> bool {
    use GgmlDType::*;
    matches!(
        t,
        F32 | F16 | BF16 | Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q2K | Q3K | Q4K | Q5K | Q6K | Q8K
    )
}

/// Read only the GGUF header (metadata + tensor infos), without loading weights.
pub fn read_gguf_header(path: &Path) -> Result<gguf_file::Content> {
    let mut f = BufReader::new(File::open(path).map_err(|e| {
        MiError::Io(std::io::Error::new(
            e.kind(),
            format!("{}: {e}", path.display()),
        ))
    })?);
    Ok(gguf_file::Content::read(&mut f)?)
}

/// Total bytes of all tensors described in a GGUF header.
pub fn weight_bytes(ct: &gguf_file::Content) -> usize {
    ct.tensor_infos
        .values()
        .map(|t| t.shape.elem_count() / t.ggml_dtype.block_size() * t.ggml_dtype.type_size())
        .sum()
}

/// Bytes the CPU backend holds beyond the GGUF size of the matrices, for the pre-flight budget check:
/// * [`crate::packed`] replaces Q8_0 / Q4_K / Q5_K / Q6_K blocks by its own form, 1.06 / 1.06 / 1.59 /
///   1.31 times their size;
/// * without a kernel for them, or for Q4_0 on aarch64, Candle 0.11.1 keeps a repacked copy next to
///   the original (`QTensor::repacked_qs`), of the same size on aarch64;
/// * an untied `token_embd.weight` is only used for embedding lookups and is never repacked.
pub fn cpu_repack_bytes(ct: &gguf_file::Content) -> usize {
    use GgmlDType::*;
    let untied = ct.tensor_infos.contains_key("output.weight");
    ct.tensor_infos
        .iter()
        .filter(|(name, t)| t.shape.rank() == 2 && !(untied && *name == "token_embd.weight"))
        .map(|(_, t)| {
            let bytes = t.shape.elem_count() / t.ggml_dtype.block_size() * t.ggml_dtype.type_size();
            let packed = crate::packed::Packed::available();
            let factor = match t.ggml_dtype {
                Q8_0 | Q4K if packed => 0.06,
                Q5K if packed => 0.59,
                Q6K if packed => 0.32,
                Q4_0 | Q8_0 | Q4K | Q5K | Q6K if cfg!(target_arch = "aarch64") => 1.0,
                _ => 0.0,
            };
            (bytes as f64 * factor) as usize
        })
        .sum()
}

/// Bytes of the Q8_0 matrices the decode GEMVs read (the tied embedding counts as the LM head):
/// the size of the CUDA E32 `q8r` repacked copy, which has the same 34 bytes per 32 weights.
pub fn q8_0_matrix_bytes(ct: &gguf_file::Content) -> usize {
    let untied = ct.tensor_infos.contains_key("output.weight");
    ct.tensor_infos
        .iter()
        .filter(|(name, t)| {
            t.shape.rank() == 2
                && t.ggml_dtype == GgmlDType::Q8_0
                && !(untied && *name == "token_embd.weight")
        })
        .map(|(_, t)| t.shape.elem_count() / 32 * 34)
        .sum()
}

/// cos/sin tables for interleaved RoPE: angle(p, i) = p * theta^(-2i/d) / freq_factor[i]
/// (llama.cpp `ggml_rope_ext` with `freq_factors`; no factors means all ones).
fn rope_tables(
    c: &LlamaConfig,
    freq_factors: Option<&[f32]>,
    n_pos: usize,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let half = c.head_dim / 2;
    if let Some(f) = freq_factors {
        if f.len() != half || f.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
            return Err(MiError::Weights(format!(
                "{ROPE_FREQS}: expected {half} positive finite factors"
            )));
        }
    }
    let inv: Vec<f32> = (0..half)
        .map(|i| {
            let base = 1f32 / c.rope_theta.powf((2 * i) as f32 / c.head_dim as f32);
            base / freq_factors.map_or(1.0, |f| f[i])
        })
        .collect();
    let mut cos = Vec::with_capacity(n_pos * half);
    let mut sin = Vec::with_capacity(n_pos * half);
    for p in 0..n_pos {
        for f in &inv {
            let a = p as f32 * f;
            cos.push(a.cos());
            sin.push(a.sin());
        }
    }
    Ok((
        Tensor::from_vec(cos, (n_pos, half), device)?,
        Tensor::from_vec(sin, (n_pos, half), device)?,
    ))
}

/// Whether Candle 0.11.1's fused Metal prefill kernel takes this head dim and KV dtype (the
/// static part of `fused_prefill_ok`; the memory pre-flight uses it before loading).
pub fn metal_sdpa_prefill_supported(head_dim: usize, kv_dtype: DType) -> bool {
    SDPA_HEAD_DIMS.contains(&head_dim)
        && matches!(kv_dtype, DType::F32 | DType::F16 | DType::BF16)
        && !(head_dim == 512 && kv_dtype == DType::F32)
}

impl LlamaModel {
    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        Self::load_with(path, device, LoadOptions::for_device(device))
    }

    pub fn load_with(path: &Path, device: &Device, opts: LoadOptions) -> Result<Self> {
        let t0 = Instant::now();
        let file_bytes = std::fs::metadata(path)?.len();
        let mut reader = BufReader::new(File::open(path)?);
        let ct = gguf_file::Content::read(&mut reader)?;
        let cfg = LlamaConfig::from_gguf_metadata(&ct.metadata)?;
        let tied = validate_tensors(&ct, &cfg)?;

        let mut dtypes = std::collections::BTreeMap::<String, usize>::new();
        for info in ct.tensor_infos.values() {
            *dtypes.entry(format!("{:?}", info.ggml_dtype)).or_default() += 1;
        }

        // Read on the CPU: only used to build the cos/sin tables.
        let freq_factors: Option<Vec<f32>> = if ct.tensor_infos.contains_key(ROPE_FREQS) {
            Some(
                ct.tensor(&mut reader, ROPE_FREQS, &Device::Cpu)?
                    .dequantize(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .to_vec1()?,
            )
        } else {
            None
        };
        let fuse = opts.fuse_projections;
        let packed = std::cell::Cell::new(0usize);
        let qmm = |t: QTensor| -> Result<Weight> {
            let all =
                std::env::var("CANDLE_DEQUANTIZE_ALL").is_ok_and(|v| !v.is_empty() && v != "0");
            if opts.exact_weights {
                Ok(Weight::Candle(QMatMul::Tensor(t.dequantize(&t.device())?)))
            } else if all {
                Ok(Weight::Candle(QMatMul::from_qtensor(t)?))
            } else {
                let w = Weight::new(t)?;
                packed.set(packed.get() + usize::from(matches!(w, Weight::Packed(_))));
                Ok(w)
            }
        };
        let mut load_on = |name: &str, dev: &Device| -> Result<QTensor> {
            Ok(ct.tensor(&mut reader, name, dev)?)
        };
        // Projections that may be fused are read on the CPU (raw bytes), then uploaded once.
        let half_split = cfg.half_split_rope();
        let proj_dev = if fuse || half_split {
            Device::Cpu
        } else {
            device.clone()
        };
        let head_dim = cfg.head_dim;
        let paired = |t: QTensor| match half_split {
            true => pair_rope_rows(&t, head_dim),
            false => Ok(t),
        };
        let norm_f32 =
            |q: QTensor| -> Result<Tensor> { Ok(q.dequantize(device)?.to_dtype(DType::F32)?) };

        // The embedding stays quantized and is shared with the tied output projection,
        // instead of being dequantized to a vocab x n_embd f32 matrix.
        let embed = load_on("token_embd.weight", device)?;
        let (embed, lm_head) = if tied {
            (None, qmm(embed)?)
        } else {
            (Some(embed), qmm(load_on("output.weight", device)?)?)
        };
        let norm = norm_f32(load_on("output_norm.weight", device)?)?;
        // Moves a CPU-read projection to the model device when it is not fused.
        let to_dev = |t: QTensor| -> Result<Weight> {
            if proj_dev.same_device(device) {
                return qmm(t);
            }
            let dims = t.shape().dims().to_vec();
            qmm(candle_core::quantized::ggml_file::qtensor_from_ggml(
                t.dtype(),
                &t.data()?,
                dims,
                device,
            )?)
        };
        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut fused_layers = 0usize;
        for i in 0..cfg.n_layer {
            let n = layer_names(i);
            let attn_norm = norm_f32(load_on(&n[0], device)?)?;
            let (wq, wk, wv) = (
                paired(load_on(&n[1], &proj_dev)?)?,
                paired(load_on(&n[2], &proj_dev)?)?,
                load_on(&n[3], &proj_dev)?,
            );
            let qkv_bias = if cfg.qkv_bias() {
                let [q, k, v] = bias_names(i);
                Some([
                    norm_f32(paired(load_on(&q, &Device::Cpu)?)?)?,
                    norm_f32(paired(load_on(&k, &Device::Cpu)?)?)?,
                    norm_f32(load_on(&v, &Device::Cpu)?)?,
                ])
            } else {
                None
            };
            let qk_norm = if cfg.qk_norm() {
                let [q, k] = qk_norm_names(i);
                Some(QkNorm {
                    q: norm_f32(paired(load_on(&q, &Device::Cpu)?)?)?,
                    k: norm_f32(paired(load_on(&k, &Device::Cpu)?)?)?,
                    eps: cfg.rms_eps as f32,
                })
            } else {
                None
            };
            let (q_dim, kv_dim) = (wq.shape().dims()[0], wk.shape().dims()[0]);
            let fused_qkv = if fuse {
                concat_rows(&[&wq, &wk, &wv], device)?
            } else {
                None
            };
            let qkv = match fused_qkv {
                Some(w) => Qkv::Fused {
                    w: qmm(w)?,
                    q_dim,
                    kv_dim,
                },
                None => Qkv::Split {
                    wq: to_dev(wq)?,
                    wk: to_dev(wk)?,
                    wv: to_dev(wv)?,
                },
            };
            let wo = qmm(load_on(&n[4], device)?)?;
            let ffn_norm = norm_f32(load_on(&n[5], device)?)?;
            let (g, u) = (load_on(&n[6], &proj_dev)?, load_on(&n[7], &proj_dev)?);
            let ff = g.shape().dims()[0];
            let fused_gu = if fuse {
                concat_rows(&[&g, &u], device)?
            } else {
                None
            };
            let gate_up = match fused_gu {
                Some(w) => GateUp::Fused { w: qmm(w)?, ff },
                None => GateUp::Split {
                    gate: to_dev(g)?,
                    up: to_dev(u)?,
                },
            };
            if matches!(qkv, Qkv::Fused { .. }) && matches!(gate_up, GateUp::Fused { .. }) {
                fused_layers += 1;
            }
            layers.push(Layer {
                attn_norm,
                qkv,
                qkv_bias,
                qk_norm,
                wo,
                ffn_norm,
                gate_up,
                w_down: qmm(load_on(&n[8], device)?)?,
            });
        }
        let (cos, sin) = rope_tables(&cfg, freq_factors.as_deref(), cfg.train_ctx, device)?;
        let report = LoadReport {
            path: path.to_path_buf(),
            file_bytes,
            weight_bytes: weight_bytes(&ct),
            n_tensors: ct.tensor_infos.len(),
            dtypes: dtypes.into_iter().collect(),
            tied_embeddings: tied,
            fused_projection_layers: fused_layers,
            packed_matrices: packed.get(),
            batch_dependent_formats: Vec::new(),
            load_time_ms: 0.0,
            warmup_ms: None,
        };
        let mut m = Self {
            id: LOADED.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            cfg,
            device: device.clone(),
            decode_attention: std::sync::atomic::AtomicU8::new(
                DecodeAttention::default_for(device) as u8,
            ),
            fused_decode_calls: std::sync::atomic::AtomicUsize::new(0),
            prefill_attention: std::sync::atomic::AtomicU8::new(PrefillAttention::default_for(
                device,
            ) as u8),
            fused_prefill_calls: std::sync::atomic::AtomicUsize::new(0),
            flash_prefill_calls: std::sync::atomic::AtomicUsize::new(0),
            cpu_prefill_tile_bytes: std::sync::atomic::AtomicUsize::new(
                cpu_prefill_tile_bytes_from_env(),
            ),
            embed,
            layers,
            norm,
            lm_head,
            cos,
            sin,
            report,
            allow_inexact_reuse: false,
            #[cfg(feature = "cuda")]
            q8: Default::default(),
            #[cfg(feature = "cuda")]
            gemv_auto: Default::default(),
        };
        if device.is_cpu() {
            m.report.batch_dependent_formats = m.check_row_invariance()?;
        }
        m.device.synchronize()?;
        m.report.load_time_ms = dur_ms(t0.elapsed());
        Ok(m)
    }

    /// Pay one-time first-use costs now instead of inside the first request: a 4-token prefill
    /// and a 1-token decode on a throwaway cache (exercises both matmul paths).
    pub fn warmup(&mut self) -> Result<()> {
        let t0 = Instant::now();
        let geom = self.kv_geometry(8, DType::F32);
        let mut cache = crate::kv_cache::build_cache(
            crate::kv_cache::CacheKind::Contiguous,
            geom,
            &self.device,
        )?;
        self.forward(&[1, 2, 3, 4], cache.as_mut(), Logits::Last)?;
        let l = self.forward(&[5], cache.as_mut(), Logits::Last)?;
        if let Some(l) = l {
            l.to_device(&Device::Cpu)?; // synchronise
        }
        if self.decode_attention() == DecodeAttention::MetalSdpa {
            // Candle switches to a two-pass kernel at >= 1024 keys; compile that pipeline too,
            // so the first long-context request does not pay for it.
            let c = &self.cfg;
            let q = Tensor::zeros((1, c.n_head, 1, c.head_dim), DType::F32, &self.device)?;
            let kv = Tensor::zeros((1, c.n_kv_head, 1024, c.head_dim), DType::F32, &self.device)?;
            candle_nn::ops::sdpa(&q, &kv, &kv, None, false, 1.0, 1.0)?.to_device(&Device::Cpu)?;
        }
        if self.prefill_attention() == PrefillAttention::MetalSdpa && self.device.is_metal() {
            // The full kernel's pipeline is specialised on (dtype, q/k block alignment, mask
            // kind); compile the f32 variants a chunked prefill uses, choosing in-kernel
            // causality or an explicit mask exactly as `forward` does. (Warming up an unsafe
            // shape with in-kernel causality would read K/V past the end of the buffer.)
            let c = &self.cfg;
            for (s, l) in [(32usize, 64usize), (4, 9)] {
                let q = Tensor::zeros((1, c.n_head, s, c.head_dim), DType::F32, &self.device)?;
                let kv = Tensor::zeros((1, c.n_kv_head, l, c.head_dim), DType::F32, &self.device)?;
                let mask = if in_kernel_causal_is_safe(s, l, c.head_dim) {
                    None
                } else {
                    Some(
                        causal_mask(s, l - s, &self.device)?
                            .reshape((1, 1, s, l))?
                            .broadcast_as((1, c.n_head, s, l))?,
                    )
                };
                candle_nn::ops::sdpa(&q, &kv, &kv, mask.as_ref(), mask.is_none(), 1.0, 1.0)?
                    .to_device(&Device::Cpu)?;
            }
        }
        self.report.warmup_ms = Some(dur_ms(t0.elapsed()));
        Ok(())
    }

    /// Select the decode attention implementation. `MetalSdpa` on a non-Metal device is an
    /// error rather than a silent no-op.
    pub fn set_decode_attention(&self, a: DecodeAttention) -> Result<()> {
        if a == DecodeAttention::MetalSdpa && !self.device.is_metal() {
            return Err(MiError::Device(
                "--decode-attention metal-sdpa requires the Metal backend".into(),
            ));
        }
        self.decode_attention
            .store(a as u8, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    pub fn decode_attention(&self) -> DecodeAttention {
        match self
            .decode_attention
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            1 => DecodeAttention::MetalSdpa,
            _ => DecodeAttention::Matmul,
        }
    }

    /// Select the prefill (s > 1) attention implementation. `MetalSdpa` off Metal is an error.
    pub fn set_prefill_attention(&self, a: PrefillAttention) -> Result<()> {
        if a == PrefillAttention::MetalSdpa && !self.device.is_metal() {
            return Err(MiError::Device(
                "--prefill-attention metal-sdpa requires the Metal backend".into(),
            ));
        }
        self.prefill_attention
            .store(a as u8, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }

    pub fn prefill_attention(&self) -> PrefillAttention {
        match self
            .prefill_attention
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            1 => PrefillAttention::MetalSdpa,
            _ => PrefillAttention::Matmul,
        }
    }

    /// E37: set the CPU prefill attention score-tile budget in bytes (0 = one tile per step,
    /// the behaviour before E37). The load-time value comes from `MININFER_CPU_PREFILL_TILE_MB`.
    pub fn set_cpu_prefill_tile_bytes(&self, bytes: usize) {
        self.cpu_prefill_tile_bytes
            .store(bytes, std::sync::atomic::Ordering::Relaxed);
    }

    /// Number of (layer, step) multi-token attentions that ran the fused full kernel so far.
    pub fn fused_prefill_calls(&self) -> usize {
        self.fused_prefill_calls
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Number of (layer, step) multi-token attentions that ran the E34 CUDA flash kernel so far.
    pub fn flash_prefill_calls(&self) -> usize {
        self.flash_prefill_calls
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Number of (layer, step) attentions that ran the fused Metal kernel so far.
    pub fn fused_decode_calls(&self) -> usize {
        self.fused_decode_calls
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Fused path preconditions: Metal, one query position, row-major K, and K/V prefix views
    /// whose position stride is `head_dim` with a unit last stride (what `sdpa_vector` indexes:
    /// `head * stride[1] + pos * D + i`), with matching dtypes.
    fn fused_decode_ok(&self, s: usize, q: &Tensor, kv: &crate::kv_cache::KvView) -> bool {
        if self.decode_attention() != DecodeAttention::MetalSdpa
            || s != 1
            || !self.device.is_metal()
            || kv.k_transposed
        {
            return false;
        }
        let d = self.cfg.head_dim;
        let good = |t: &Tensor| {
            let st = t.layout().stride();
            t.rank() == 3 && st.len() == 3 && st[2] == 1 && st[1] == d && t.dtype() == kv.v.dtype()
        };
        good(&kv.k) && good(&kv.v) && matches!(q.dtype(), DType::F32 | DType::F16 | DType::BF16)
    }

    /// Fused prefill preconditions: Metal, s > 1, a head dim the kernel is instantiated for,
    /// row-major K, and K/V prefix views with a unit last stride (the steel kernel takes the
    /// batch/head/sequence strides and assumes contiguous rows), with matching dtypes.
    fn fused_prefill_ok(&self, s: usize, kv: &crate::kv_cache::KvView) -> bool {
        if self.prefill_attention() != PrefillAttention::MetalSdpa
            || s < 2
            || !self.device.is_metal()
            || kv.k_transposed
            || !SDPA_HEAD_DIMS.contains(&self.cfg.head_dim)
        {
            return false;
        }
        let d = self.cfg.head_dim;
        let good = |t: &Tensor| {
            let st = t.layout().stride();
            t.rank() == 3 && st.len() == 3 && st[2] == 1 && st[1] == d && t.dtype() == kv.v.dtype()
        };
        good(&kv.k)
            && good(&kv.v)
            && matches!(kv.v.dtype(), DType::F32 | DType::F16 | DType::BF16)
            // f32 at head_dim 512 exceeds threadgroup memory in this Candle version
            && !(d == 512 && kv.v.dtype() == DType::F32)
    }

    /// Whether CUDA prefill attention for `s` rows runs the E34 flash kernel
    /// ([`crate::cuda_decode::PrefillAttnMode`]): CUDA, `s > 1`, f16 K/V, head_dim 64 or 128,
    /// sm_75 or newer, and the mode not forced to `matmul`.
    #[allow(unused_variables)]
    fn flash_prefill_ok(&self, s: usize, kv: &crate::kv_cache::KvView) -> bool {
        #[cfg(feature = "cuda")]
        {
            s > 1
                && self.device.is_cuda()
                && crate::cuda_decode::PrefillAttnMode::from_env()
                    == crate::cuda_decode::PrefillAttnMode::Flash
                && kv.v.dtype() == DType::F16
                && kv.k.dtype() == DType::F16
                && crate::cuda_decode::flash_prefill_supported(
                    &self.device,
                    self.cfg.head_dim,
                    DType::F16,
                )
        }
        #[cfg(not(feature = "cuda"))]
        false
    }

    /// Maximum positions this model supports (RoPE table size = training context).
    pub fn max_positions(&self) -> usize {
        self.cfg.train_ctx
    }

    pub fn kv_geometry(&self, max_ctx: usize, dtype: DType) -> KvGeometry {
        KvGeometry {
            n_layer: self.cfg.n_layer,
            n_kv_head: self.cfg.n_kv_head,
            head_dim: self.cfg.head_dim,
            max_ctx,
            dtype,
        }
    }

    /// Run `tokens` (positions `cache.len()..`) through the model, appending to `cache`.
    pub fn forward(
        &self,
        tokens: &[u32],
        cache: &mut dyn KvCache,
        logits: Logits,
    ) -> Result<Option<Tensor>> {
        let s = tokens.len();
        if s == 0 {
            return Err(MiError::Config("forward called with no tokens".into()));
        }
        self.check_tokens(tokens)?;
        let offset = cache.len();
        if offset + s > self.max_positions() {
            return Err(MiError::ContextFull {
                needed: offset + s,
                max_ctx: self.max_positions(),
            });
        }
        cache.bind_model(self.id)?;
        cache.begin_step(tokens)?;
        let c = &self.cfg;
        let ids = Tensor::new(tokens, &self.device)?;
        let mut x = self.embedding(&ids)?.unsqueeze(0)?; // (1, s, e)
        let cos = self.cos.narrow(0, offset, s)?;
        let sin = self.sin.narrow(0, offset, s)?;
        let mut masks = Masks::default();

        for (li, l) in self.layers.iter().enumerate() {
            let (q, k, v) = l.normed_qkv(&x, c.rms_eps as f32)?;
            // (1, s, H*d) -> (1, H, s, d), with RoPE
            let q = split_heads(&q, c.n_head, c.head_dim, Some((&cos, &sin)))?;
            let k = split_heads(&k, c.n_kv_head, c.head_dim, Some((&cos, &sin)))?;
            let v = split_heads(&v, c.n_kv_head, c.head_dim, None)?;
            let y = self.attention(
                li,
                &q,
                &k.squeeze(0)?,
                &v.squeeze(0)?,
                cache,
                offset,
                &mut masks,
            )?;
            x = l.add_mlp(l.add_attention(x, &y)?, c.rms_eps as f32)?;
        }
        let x = x.squeeze(0)?;
        let out = match logits {
            Logits::None => None,
            Logits::Last => Some(self.project(&x.narrow(0, s - 1, 1)?)?.squeeze(0)?),
            Logits::All => Some(self.project(&x)?),
            Logits::Hidden => Some(x),
        };
        // Last, so that a step that fails leaves the cache as it was.
        cache.commit(s)?;
        Ok(out)
    }

    /// Runs [`crate::row_matmul::is_row_invariant`] on one matrix (the smallest) of each weight format
    /// and output width modulo 16: tiled kernels choose their code by both.
    fn check_row_invariance(&self) -> Result<Vec<String>> {
        let mut smallest = std::collections::BTreeMap::<(String, usize), &Weight>::new();
        for l in &self.layers {
            let mut ws = vec![&l.wo, &l.w_down];
            match &l.qkv {
                Qkv::Fused { w, .. } => ws.push(w),
                Qkv::Split { wq, wk, wv } => ws.extend([wq, wk, wv]),
            }
            match &l.gate_up {
                GateUp::Fused { w, .. } => ws.push(w),
                GateUp::Split { gate, up } => ws.extend([gate, up]),
            }
            for w in ws.into_iter().chain([&self.lm_head]) {
                let e = smallest.entry((w.format(), w.outputs() % 16)).or_insert(w);
                if w.elements() < e.elements() {
                    *e = w;
                }
            }
        }
        let mut bad = Vec::new();
        for ((format, _), w) in smallest {
            if !bad.contains(&format) && !crate::row_matmul::is_row_invariant(w)? {
                bad.push(format);
            }
        }
        Ok(bad)
    }

    /// Error if reusing K/V held in `cache` on the CPU would not give the bits of recomputing it, unless
    /// [`Self::allow_inexact_reuse`] is set. That is so when a weight format failed the check at load, or
    /// for the baseline caches ([`KvCache::reuse_is_exact`]). GPU backends make no such promise and are
    /// not refused. [`crate::generate::Session`] and [`crate::batch::BatchEngine`] call this. **Nothing else does:** a program that
    /// drives a cache itself (`truncate`, `start_request`, `KvxPool::fork`) must call it before it reuses K/V.
    pub fn require_exact_reuse(&self, cache: &dyn KvCache) -> Result<()> {
        if self.allow_inexact_reuse || !self.device.is_cpu() {
            return Ok(());
        }
        let formats = &self.report.batch_dependent_formats;
        let why = if !formats.is_empty() {
            format!(
                "products with {} weights depend on the batch on this CPU",
                formats.join(", ")
            )
        } else if !cache.reuse_is_exact() {
            format!(
                "attention over the {} cache depends on the chunk size",
                cache.name()
            )
        } else {
            return Ok(());
        };
        Err(MiError::Unsupported(format!(
            "prefix reuse: {why}, so reused K/V would not match recomputed K/V \
             (--allow-inexact-reuse accepts that)"
        )))
    }

    /// Whether checking guessed tokens ([`crate::draft`]) over `cache` gives the bits of plain decoding.
    pub fn guesses_are_exact(&self, cache: &dyn KvCache) -> bool {
        self.device.is_cpu()
            && self.report.batch_dependent_formats.is_empty()
            && cache.reuse_is_exact()
            && cache.takes_guesses()
    }

    /// Token embeddings `(ids, n_embd)`.
    fn embedding(&self, ids: &Tensor) -> Result<Tensor> {
        Ok(match &self.embed {
            Some(e) => e.embedding(ids)?,
            None => self.lm_head.embedding(ids)?,
        })
    }

    /// Logits `(s, vocab)` of final hidden states `(s, n_embd)` ([`Logits::Hidden`]): the output
    /// norm and the output head.
    pub fn project(&self, hidden: &Tensor) -> Result<Tensor> {
        // The products of quantized weights pass over NaN: a model that overflowed would give logits of zero.
        if hidden.device().is_cpu()
            && !crate::row_matmul::with_f32(&hidden.contiguous()?, crate::kv_cache::all_finite)?
        {
            return Err(MiError::Numerical(
                "the hidden state holds an infinite or NaN value (the model overflowed)".into(),
            ));
        }
        let h =
            candle_nn::ops::rms_norm(&hidden.unsqueeze(0)?, &self.norm, self.cfg.rms_eps as f32)?;
        Ok(matmul(&self.lm_head, &h)?.squeeze(0)?)
    }

    /// Builds (once) the E32 GEMV weights for `mode` (and the E57 k-quant selection,
    /// [`crate::cuda_decode::GemvK::for_device`]) and returns the q8 input length the device step
    /// needs: the longest projection input, or 0 when the GEMV is off or some layer projection
    /// has an unsupported type (the step then uses Candle's matmuls). Call it before a CUDA graph
    /// capture: the first call allocates and, for the repacked layout, launches kernels.
    #[cfg(feature = "cuda")]
    pub fn q8_input_len(&self, mode: crate::cuda_decode::GemvMode) -> Result<usize> {
        use crate::cuda_decode::{GemvK, GemvMode};
        let resolved = self.resolve_gemv(mode)?;
        let gk = GemvK::for_device(&self.device);
        let kq = self.kquant_gemv(gk);
        let repack = match resolved {
            GemvMode::Candle if !kq => return Ok(0),
            GemvMode::Candle | GemvMode::Q8 | GemvMode::Auto => false,
            GemvMode::Q8Repacked => true,
        };
        if !self.cfg.head_dim.is_multiple_of(32) {
            return Ok(0);
        }
        let cell = self.gemv_cell(repack, gk);
        if cell.get().is_none() {
            let w = self.build_q8(repack, kq)?;
            let _ = cell.set(w);
        }
        Ok(cell.get().and_then(|w| w.as_ref()).map_or(0, |w| w.max_in))
    }

    /// E57: whether the k-quant switch `gk` applies to this model: it is on and at least one
    /// layer projection is Q4_K or Q6_K. Models without k-quant projections ignore it.
    #[cfg(feature = "cuda")]
    fn kquant_gemv(&self, gk: crate::cuda_decode::GemvK) -> bool {
        let kq = |w: &Weight| matches!(w.qtensor(), Some(q) if matches!(q.dtype(), GgmlDType::Q4K | GgmlDType::Q6K));
        gk != crate::cuda_decode::GemvK::Candle
            && self.layers.iter().any(|l| {
                kq(&l.wo)
                    || kq(&l.w_down)
                    || match &l.qkv {
                        Qkv::Fused { w, .. } => kq(w),
                        Qkv::Split { wq, wk, wv } => kq(wq) || kq(wk) || kq(wv),
                    }
                    || match &l.gate_up {
                        GateUp::Fused { w, .. } => kq(w),
                        GateUp::Split { gate, up } => kq(gate) || kq(up),
                    }
            })
    }

    /// The GEMV weight cell for a layout and k-quant switch (see `q8`).
    #[cfg(feature = "cuda")]
    fn gemv_cell(
        &self,
        repack: bool,
        gk: crate::cuda_decode::GemvK,
    ) -> &std::sync::OnceLock<Option<Q8Weights>> {
        &self.q8[repack as usize + 2 * self.kquant_gemv(gk) as usize]
    }

    /// `mode`, with [`GemvMode::Auto`] resolved for this model: `Q8Repacked` when a repacked copy
    /// already exists or [`crate::cuda_decode::repack_fits`] says the copy fits in the device's
    /// free memory now, else `Q8`. The first resolution of `Auto` is kept for the model's
    /// lifetime, so every session of one model uses the same weights.
    #[cfg(feature = "cuda")]
    pub fn resolve_gemv(
        &self,
        mode: crate::cuda_decode::GemvMode,
    ) -> Result<crate::cuda_decode::GemvMode> {
        use crate::cuda_decode::GemvMode;
        if mode != GemvMode::Auto {
            return Ok(mode);
        }
        if let Some(m) = self.gemv_auto.get() {
            return Ok(*m);
        }
        let built = |i: usize| matches!(self.q8[i].get(), Some(Some(_)));
        let m = if built(1) || built(3) {
            GemvMode::Q8Repacked
        } else if built(0) || built(2) || !self.device.is_cuda() {
            GemvMode::Q8
        } else {
            let (free, total) = crate::cuda_decode::device_mem_info(&self.device)?;
            if crate::cuda_decode::repack_fits(free, total, self.q8_0_projection_bytes()) {
                GemvMode::Q8Repacked
            } else {
                GemvMode::Q8
            }
        };
        let _ = self.gemv_auto.set(m);
        Ok(*self.gemv_auto.get().unwrap_or(&m))
    }

    /// Bytes of the Q8_0 matrices a repacked copy would duplicate: every layer projection and
    /// the output head (matrices of other types are never copied and count 0).
    #[cfg(feature = "cuda")]
    fn q8_0_projection_bytes(&self) -> usize {
        let b = |w: &Weight| match w.qtensor() {
            Some(q) if q.dtype() == GgmlDType::Q8_0 => q.storage_size_in_bytes(),
            _ => 0,
        };
        let mut n = b(&self.lm_head);
        for l in &self.layers {
            n += match &l.qkv {
                Qkv::Fused { w, .. } => b(w),
                Qkv::Split { wq, wk, wv } => b(wq) + b(wk) + b(wv),
            };
            n += match &l.gate_up {
                GateUp::Fused { w, .. } => b(w),
                GateUp::Split { gate, up } => b(gate) + b(up),
            };
            n += b(&l.wo) + b(&l.w_down);
        }
        n
    }

    /// Extra GPU bytes held by repacked E32 weights (0 if never built).
    #[cfg(feature = "cuda")]
    pub fn q8_extra_bytes(&self) -> usize {
        [&self.q8[1], &self.q8[3]]
            .into_iter()
            .filter_map(|c| c.get().and_then(|w| w.as_ref()))
            .flat_map(|w| {
                w.layers
                    .iter()
                    .flat_map(|l| l.qkv.iter().chain(&l.gate_up).chain([&l.wo, &l.down]))
                    .chain(w.lm_head.as_ref())
            })
            .map(|m| m.extra_bytes())
            .sum()
    }

    /// `kq` (E57) also admits Q4_K / Q6_K; then a rejected layer projection is logged once.
    #[cfg(feature = "cuda")]
    fn build_q8(&self, repack: bool, kq: bool) -> Result<Option<Q8Weights>> {
        use crate::cuda_decode::{Kernels, Q8Matrix};
        let k = Kernels::shared(&self.device)?;
        let m = |w: &Weight| -> Result<Option<Q8Matrix>> {
            match w.qtensor() {
                Some(q) => Q8Matrix::new_with(&k, q, repack, kq),
                _ => Ok(None),
            }
        };
        if kq {
            let why = |w: &Weight| match w.qtensor() {
                Some(q) => Q8Matrix::unsupported(q, true),
                _ => Some("a dequantized (non-quantized) matrix".to_string()),
            };
            for (i, l) in self.layers.iter().enumerate() {
                let mut ws: Vec<(&str, &Weight)> = match &l.qkv {
                    Qkv::Fused { w, .. } => vec![("qkv", w)],
                    Qkv::Split { wq, wk, wv } => vec![("q", wq), ("k", wk), ("v", wv)],
                };
                match &l.gate_up {
                    GateUp::Fused { w, .. } => ws.push(("gate_up", w)),
                    GateUp::Split { gate, up } => ws.extend([("gate", gate), ("up", up)]),
                }
                ws.extend([("o", &l.wo), ("down", &l.w_down)]);
                if let Some((name, r)) = ws.iter().find_map(|(n, w)| why(w).map(|r| (n, r))) {
                    static LOGGED: std::sync::Once = std::sync::Once::new();
                    LOGGED.call_once(|| {
                        eprintln!(
                            "MININFER_CUDA_GEMV_K: layer {i} {name} projection is {r}; every projection stays on Candle's matmuls"
                        )
                    });
                    return Ok(None);
                }
            }
        }
        let mut layers = Vec::with_capacity(self.layers.len());
        let mut max_in = 0usize;
        for l in &self.layers {
            let qkv: Option<Vec<Q8Matrix>> = match &l.qkv {
                Qkv::Fused { w, .. } => m(w)?.map(|x| vec![x]),
                Qkv::Split { wq, wk, wv } => match (m(wq)?, m(wk)?, m(wv)?) {
                    (Some(a), Some(b), Some(c)) => Some(vec![a, b, c]),
                    _ => None,
                },
            };
            let gate_up: Option<Vec<Q8Matrix>> = match &l.gate_up {
                GateUp::Fused { w, .. } => m(w)?.map(|x| vec![x]),
                GateUp::Split { gate, up } => match (m(gate)?, m(up)?) {
                    (Some(a), Some(b)) => Some(vec![a, b]),
                    _ => None,
                },
            };
            let (Some(qkv), Some(wo), Some(gate_up), Some(down)) =
                (qkv, m(&l.wo)?, gate_up, m(&l.w_down)?)
            else {
                return Ok(None);
            };
            for x in qkv.iter().chain(&gate_up).chain([&wo, &down]) {
                max_in = max_in.max(x.k);
            }
            layers.push(Q8Layer {
                qkv,
                wo,
                gate_up,
                down,
            });
        }
        let lm_head = m(&self.lm_head)?;
        if let Some(h) = &lm_head {
            max_in = max_in.max(h.k);
        }
        self.device.synchronize()?;
        Ok(Some(Q8Weights {
            layers,
            lm_head,
            max_in,
        }))
    }

    /// One greedy decode step entirely on the device (E31, CUDA): feeds `step.tok` at position
    /// `step.pos`, writes its K/V into `cache`'s buffers, leaves the greedy next token in
    /// `step.tok` and increments `step.pos`. It reads nothing from the host, so the same
    /// launches with the same arguments serve every step and can be captured as a CUDA graph.
    /// The cache's `len` is not advanced here (the caller does it after the step ran).
    /// Differs from [`Self::forward`] only in the attention kernel (split-K over the cache, see
    /// `cuda_decode`) and in argmax ties (device order); no NaN check on the logits.
    #[cfg(feature = "cuda")]
    pub fn decode_step_device(
        &self,
        step: &crate::cuda_decode::DeviceStep,
        cache: crate::cuda_decode::DevKv<'_>,
    ) -> Result<()> {
        let logits = self.decode_logits_device(step, cache)?;
        for row in 0..step.rows {
            let logits = logits.narrow(1, row, 1)?;
            let next = logits.flatten_all()?.argmax_keepdim(0)?; // (1,) u32
            step.tok.slice_set(&next, 0, row)?;
        }
        match step.rows {
            1 => step.advance(),
            _ => Ok(()), // the host sets the positions of the next step
        }
    }

    /// Whether a device step over several rows ([`crate::cuda_decode::DeviceStep::with_rows`]) can run: every matrix, the output
    /// head included, has the q8 products (call [`Self::q8_input_len`] first).
    #[cfg(feature = "cuda")]
    pub fn rows_on_device(&self, dims: &crate::cuda_decode::Dims) -> bool {
        let repack = dims.gemv == crate::cuda_decode::GemvMode::Q8Repacked;
        dims.q8_in > 0
            && dims.kv_dtype != crate::kv_cache::KV_INT8
            && (self.gemv_cell(repack, dims.gemv_k).get())
                .is_some_and(|w| w.as_ref().is_some_and(|w| w.lm_head.is_some()))
    }

    /// The logits `(1, rows, vocab)` of [`Self::decode_step_device`] for `step.tok` at `step.pos`,
    /// without the argmax and without advancing `pos` (K/V are written). For tests that compare
    /// the device step's logits, teacher-forced.
    #[cfg(feature = "cuda")]
    pub fn decode_logits_device(
        &self,
        step: &crate::cuda_decode::DeviceStep,
        cache: crate::cuda_decode::DevKv<'_>,
    ) -> Result<Tensor> {
        let c = &self.cfg;
        let scale = (1.0 / (c.head_dim as f64).sqrt()) as f32;
        let x = self.embedding(&step.tok)?.unsqueeze(0)?; // (1, rows, e)
        let cos = self.cos.index_select(&step.pos, 0)?; // (rows, d/2)
        let sin = self.sin.index_select(&step.pos, 0)?;
        let eps = c.rms_eps as f32;
        // Each residual add is fused with the norm that follows it (`add_rms_norm`).
        let first = self.layers.first().map_or(&self.norm, |l| &l.attn_norm);
        // E32 / E57: with the step's q8 buffer active and the weights built (`q8_input_len`,
        // before any capture), every projection runs `step.gemv` on the q8 copy its producer
        // wrote (Q8_0, and Q4_K / Q6_K with the k-quant switch on).
        let q8 = if step.q8_active() {
            let repack = step.dims.gemv == crate::cuda_decode::GemvMode::Q8Repacked;
            self.gemv_cell(repack, step.dims.gemv_k)
                .get()
                .and_then(|w| w.as_ref())
        } else {
            None
        };
        let mut h = step.rms_norm(&x, first, eps)?;
        let mut x = x;
        for (li, l) in self.layers.iter().enumerate() {
            let ql = q8.map(|w| &w.layers[li]);
            // q (n_head * head_dim) and k, v (n_kv_head * head_dim) are already head-major rows;
            // RoPE is applied inside the kernels (K on write, q on load).
            let (q, k, v) = match ql {
                Some(ql) => l.qkv_q8(step, ql)?,
                None => l.qkv(&h)?,
            };
            let no_layer = || MiError::Config(format!("cache has no layer {li}"));
            let y = match &cache {
                crate::cuda_decode::DevKv::Contiguous(cache) => {
                    let (kc, vc) = cache.layer_buffers(li).ok_or_else(no_layer)?;
                    let y = Tensor::zeros(
                        (1, step.rows, c.n_head * c.head_dim),
                        DType::F32,
                        q.device(),
                    )?;
                    for row in 0..step.rows {
                        // Row by row, with the operations of a step of one row, so that the bits are the same.
                        let of = |t: &Tensor| t.narrow(1, row, 1);
                        let (mut q, mut k, mut v) = (of(&q)?, of(&k)?, of(&v)?);
                        if ql.is_some() {
                            (q, k, v) = l.finish_qkv((q, k, v))?;
                        }
                        let rope = (cos.narrow(0, row, 1)?, sin.narrow(0, row, 1)?);
                        step.write_and_attend_row(
                            row,
                            (&q, &k, &v),
                            (kc, vc),
                            (&rope.0, &rope.1),
                            scale,
                            &of(&y)?,
                        )?;
                    }
                    y
                }
                crate::cuda_decode::DevKv::Int8(c) => {
                    let (q, k, v) = match ql {
                        Some(_) => l.finish_qkv((q, k, v))?,
                        None => (q, k, v),
                    };
                    let b = c.layer_buffers(li).ok_or_else(no_layer)?;
                    step.write_and_attend_i8(&q, &k, &v, &b, (&cos, &sin), scale)?
                }
            };
            let attn_out = match ql {
                Some(ql) => step.gemv(&ql.wo)?,
                None => matmul(&l.wo, &y)?,
            };
            let (x1, h1) = step.add_rms_norm(&x, &attn_out, &l.ffn_norm, eps)?;
            let (gate, up) = match ql {
                Some(ql) => l.gate_up_q8(step, ql)?,
                None => l.gate_up(&h1)?,
            };
            let act = step.silu_mul(&gate, &up)?;
            let down = match ql {
                Some(ql) => step.gemv(&ql.down)?,
                None => matmul(&l.w_down, &act)?,
            };
            let next_norm = match self.layers.get(li + 1) {
                Some(n) => &n.attn_norm,
                None => &self.norm,
            };
            (x, h) = step.add_rms_norm(&x1, &down, next_norm, eps)?;
        }
        let out = h;
        Ok(match q8.and_then(|w| w.lm_head.as_ref()) {
            Some(m) => step.gemv(m)?,
            None => matmul(&self.lm_head, &out)?, // (1, 1, vocab)
        })
    }

    /// Rejects token ids outside the vocabulary before they reach the embedding lookup.
    fn check_tokens(&self, tokens: &[u32]) -> Result<()> {
        match tokens.iter().find(|&&t| t as usize >= self.cfg.vocab_size) {
            Some(t) => Err(MiError::Config(format!(
                "token id {t} out of range (vocabulary size {})",
                self.cfg.vocab_size
            ))),
            None => Ok(()),
        }
    }

    /// One decode step for several independent sequences at once: `tokens[b]` is appended to
    /// `caches[b]` at that cache's own position. The projections, MLPs and the output head run
    /// as one batched matmul over the `B` rows; attention runs per sequence against its own
    /// cache (dense or paged). Returns logits `(B, vocab)`.
    ///
    /// Every cache is validated (context room, token range) before anything runs. If any
    /// layer fails, no cache is committed, so all sequences stay at their previous length.
    pub fn forward_decode_batch(
        &self,
        tokens: &[u32],
        caches: &mut [&mut (dyn KvCache + 'static)],
    ) -> Result<Tensor> {
        let b = tokens.len();
        if b == 0 || caches.len() != b {
            return Err(MiError::Config(format!(
                "batched decode needs one cache per token (got {b} tokens, {} caches)",
                caches.len()
            )));
        }
        self.check_tokens(tokens)?;
        let mut offsets = Vec::with_capacity(b);
        for c in caches.iter() {
            let off = c.len();
            if off + 1 > self.max_positions() || off + 1 > c.geometry().max_ctx {
                return Err(MiError::ContextFull {
                    needed: off + 1,
                    max_ctx: self.max_positions().min(c.geometry().max_ctx),
                });
            }
            offsets.push(off);
        }
        for (c, &t) in caches.iter_mut().zip(tokens) {
            c.bind_model(self.id)?;
            c.begin_step(&[t])?;
        }
        // Phase IV: one batched paged-attention step over a shared KVCacheX CUDA pool when
        // eligible (`MININFER_KVX_BATCH=on`); otherwise the per-sequence loop below.
        #[cfg(feature = "kvcachex-cuda")]
        let mut kvx_batch = crate::kvx_adapter::KvxBatch::try_begin(caches)?;
        let c = &self.cfg;
        let (h_n, kvh, d) = (c.n_head, c.n_kv_head, c.head_dim);
        let ids = Tensor::new(tokens, &self.device)?;
        let mut x = self.embedding(&ids)?.unsqueeze(0)?; // (1, B, e)
                                                         // RoPE rows at each sequence's own position. The batch is laid out along the
                                                         // "sequence" axis of `rope_i` (row r rotated by cos/sin row r).
        let pos: Vec<u32> = offsets.iter().map(|&o| o as u32).collect();
        let pos = Tensor::new(pos.as_slice(), &self.device)?;
        let cos = self.cos.index_select(&pos, 0)?.contiguous()?;
        let sin = self.sin.index_select(&pos, 0)?.contiguous()?;
        for (li, l) in self.layers.iter().enumerate() {
            // (1, B, H*d) -> (1, H, B, d)
            let (q, k, v) = l.normed_qkv(&x, c.rms_eps as f32)?;
            let q = split_heads(&q, h_n, d, Some((&cos, &sin)))?;
            let k = split_heads(&k, kvh, d, Some((&cos, &sin)))?;
            let v = split_heads(&v, kvh, d, None)?.contiguous()?;
            #[cfg(feature = "kvcachex-cuda")]
            if let Some(kb) = kvx_batch.as_mut() {
                let scale = (1.0 / (d as f64).sqrt()) as f32;
                let y = kb.layer(li, &q, &k, &v, scale)?;
                x = l.add_mlp(l.add_attention(x, &y)?, c.rms_eps as f32)?;
                continue;
            }
            let mut ys = Vec::with_capacity(b);
            for (i, cache) in caches.iter_mut().enumerate() {
                let qi = q.narrow(2, i, 1)?.contiguous()?;
                let ki = k.narrow(2, i, 1)?.squeeze(0)?.contiguous()?;
                let vi = v.narrow(2, i, 1)?.squeeze(0)?.contiguous()?;
                let mut masks = Masks::default();
                ys.push(self.attention(li, &qi, &ki, &vi, &mut **cache, offsets[i], &mut masks)?);
            }
            let y = Tensor::cat(&ys, 1)?; // (1, B, H*d)
            x = l.add_mlp(l.add_attention(x, &y)?, c.rms_eps as f32)?;
        }
        // Before the commits, so that a step that fails leaves the caches as they were.
        let logits = self.project(&x.squeeze(0)?)?;
        for cache in caches.iter_mut() {
            cache.commit(1)?;
        }
        Ok(logits)
    }

    /// One forward over several sequences at once: segment `i` appends `segs[i].tokens` (one
    /// token for a decoding sequence, a prompt chunk for a prefilling one) to its own cache at
    /// its own position. Projections, MLP and the output head run once over all rows (the rows
    /// of a decode batch and a prefill chunk share every weight read); attention runs per
    /// segment against that segment's cache. Returns, per segment, the logits of its last
    /// token if `want_logits` is set (`vocab` values), else `None`. A segment with guesses gets all rows and stays uncommitted.
    pub fn forward_mixed(&self, segs: &mut [MixedSegment<'_>]) -> Result<Vec<Option<Tensor>>> {
        if segs.is_empty() || segs.iter().any(|g| g.tokens.is_empty()) {
            return Err(MiError::Config(
                "forward_mixed needs non-empty segments".into(),
            ));
        }
        let mut offsets = Vec::with_capacity(segs.len());
        let mut all = Vec::new();
        let mut pos = Vec::new();
        for g in segs.iter() {
            self.check_tokens(g.tokens)?;
            let off = g.cache.len();
            let need = off + g.tokens.len();
            if need > self.max_positions() || need > g.cache.geometry().max_ctx {
                return Err(MiError::ContextFull {
                    needed: need,
                    max_ctx: self.max_positions().min(g.cache.geometry().max_ctx),
                });
            }
            offsets.push(off);
            all.extend_from_slice(g.tokens);
            pos.extend((off..need).map(|p| p as u32));
        }
        for g in segs.iter_mut() {
            g.cache.bind_model(self.id)?;
            match g.guesses {
                true => g.cache.begin_guess(g.tokens)?,
                false => g.cache.begin_step(g.tokens)?,
            }
        }
        let c = &self.cfg;
        let (h_n, kvh, d) = (c.n_head, c.n_kv_head, c.head_dim);
        let ids = Tensor::new(all.as_slice(), &self.device)?;
        let mut x = self.embedding(&ids)?.unsqueeze(0)?; // (1, R, e)
        let pos = Tensor::new(pos.as_slice(), &self.device)?;
        let cos = self.cos.index_select(&pos, 0)?.contiguous()?;
        let sin = self.sin.index_select(&pos, 0)?.contiguous()?;
        let mut masks: Vec<Masks> = segs.iter().map(|_| Masks::default()).collect();
        for (li, l) in self.layers.iter().enumerate() {
            let (q, k, v) = l.normed_qkv(&x, c.rms_eps as f32)?;
            let q = split_heads(&q, h_n, d, Some((&cos, &sin)))?;
            let k = split_heads(&k, kvh, d, Some((&cos, &sin)))?;
            let v = split_heads(&v, kvh, d, None)?;
            let mut ys = Vec::with_capacity(segs.len());
            let mut start = 0;
            for (i, g) in segs.iter_mut().enumerate() {
                let si = g.tokens.len();
                let qi = q.narrow(2, start, si)?.contiguous()?;
                let ki = k.narrow(2, start, si)?.squeeze(0)?.contiguous()?;
                let vi = v.narrow(2, start, si)?.squeeze(0)?;
                ys.push(self.attention(
                    li,
                    &qi,
                    &ki,
                    &vi,
                    &mut *g.cache,
                    offsets[i],
                    &mut masks[i],
                )?);
                start += si;
            }
            let y = if ys.len() == 1 {
                ys.pop()
                    .ok_or_else(|| MiError::Config("no segment output".into()))?
            } else {
                Tensor::cat(&ys, 1)? // (1, R, H*d)
            };
            x = l.add_mlp(l.add_attention(x, &y)?, c.rms_eps as f32)?;
        }
        // Output head only on the rows whose logits are wanted.
        let mut rows = Vec::new();
        let mut end = 0usize;
        for g in segs.iter() {
            end += g.tokens.len();
            if g.guesses {
                rows.extend((end - g.tokens.len()) as u32..end as u32);
            } else if g.want_logits {
                rows.push((end - 1) as u32);
            }
        }
        let logits = match rows.is_empty() {
            true => None,
            false => {
                let idx = Tensor::new(rows.as_slice(), &self.device)?;
                Some(self.project(&x.squeeze(0)?.index_select(&idx, 0)?)?) // (k, vocab)
            }
        };
        // After the logits: if they fail, the caller runs the step again without guesses.
        for g in segs.iter_mut().filter(|g| !g.guesses) {
            g.cache.commit(g.tokens.len())?;
        }
        let mut out = Vec::with_capacity(segs.len());
        let Some(logits) = logits else {
            out.resize(segs.len(), None);
            return Ok(out);
        };
        let mut j = 0;
        for g in segs.iter() {
            if g.guesses {
                out.push(Some(logits.narrow(0, j, g.tokens.len())?));
                j += g.tokens.len();
            } else if g.want_logits {
                out.push(Some(logits.get(j)?));
                j += 1;
            } else {
                out.push(None);
            }
        }
        Ok(out)
    }

    /// One layer's attention for `s` query positions `offset..offset + s` of one sequence.
    /// `q`: `(1, n_head, s, head_dim)` after RoPE; `k`, `v`: `(n_kv_head, s, head_dim)` (the new
    /// positions, appended to `cache` here). Returns `(1, s, n_head * head_dim)`.
    /// Grouped matmul attention (the reference path) for query rows `r0..r0 + t` of a step of
    /// `s` rows at `offset`: `q` holds those rows, `(1, H, t, d)`; K is `(kvh, d, L)`, V
    /// `(kvh, L, d)`. Returns `(1, t, H * d)`.
    #[allow(clippy::too_many_arguments)]
    fn matmul_attention(
        &self,
        q: &Tensor,
        k_t: &Tensor,
        v_all: &Tensor,
        s: usize,
        offset: usize,
        r0: usize,
        masks: &mut Masks,
    ) -> Result<Tensor> {
        let c = &self.cfg;
        let t = q.dim(2)?;
        let kv_len = v_all.dim(1)?;
        let scale = 1.0 / (c.head_dim as f64).sqrt();
        let g = c.gqa_groups();
        // GQA without replicating K/V: query head h uses kv head h / g, so
        // (H, t, d) -> (kvh, g*t, d) groups each kv head's queries into one matmul.
        let qg = q.reshape((c.n_kv_head, g * t, c.head_dim))?;
        let kdt = v_all.dtype();
        let mut candle_att = || -> Result<Tensor> {
            let att = (qg.to_dtype(kdt)?.matmul(k_t)?.to_dtype(DType::F32)? * scale)?;
            let att = if s > 1 {
                if masks.mask.is_none() {
                    masks.mask = Some(causal_mask(s, offset, &self.device)?);
                }
                let m = masks
                    .mask
                    .as_ref()
                    .ok_or_else(|| MiError::Config("causal mask missing".into()))?;
                let m = if t == s {
                    m.clone()
                } else {
                    m.narrow(0, r0, t)?
                };
                att.reshape((c.n_kv_head, g, t, kv_len))?
                    .broadcast_add(&m)?
            } else {
                att
            };
            Ok(candle_nn::ops::softmax_last_dim(&att)?)
        };
        #[cfg(feature = "cuda")]
        let att = if s > 1
            && t == s
            && self.device.is_cuda()
            && crate::cuda_decode::PrefillSoftmaxMode::from_env()
                == crate::cuda_decode::PrefillSoftmaxMode::Fused
        {
            let att = qg.to_dtype(kdt)?.matmul(k_t)?.to_dtype(DType::F32)?;
            // The score tensor is fresh here, so the kernel may overwrite it in place.
            crate::cuda_decode::causal_softmax_inplace(
                att.reshape((c.n_kv_head, g, s, kv_len))?,
                s,
                offset,
                scale as f32,
            )?
        } else {
            candle_att()?
        };
        #[cfg(not(feature = "cuda"))]
        let att = candle_att()?;
        let y = att
            .reshape((c.n_kv_head, g * t, kv_len))?
            .to_dtype(kdt)?
            .matmul(v_all)?;
        Ok(y.to_dtype(DType::F32)?
            .reshape((1, c.n_head, t, c.head_dim))?
            .transpose(1, 2)?
            .reshape((1, t, c.n_head * c.head_dim))?)
    }

    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        li: usize,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        cache: &mut dyn KvCache,
        offset: usize,
        masks: &mut Masks,
    ) -> Result<Tensor> {
        let c = &self.cfg;
        let s = q.dim(2)?;
        let scale = 1.0 / (c.head_dim as f64).sqrt();
        let kv = match cache.append(li, k, v)? {
            KvAccess::Dense(kv) => kv,
            KvAccess::Paged => return cache.attend(li, q, scale as f32),
        };
        let y = if self.fused_prefill_ok(s, &kv) {
            // Fused prefill: q (1, H, s, d), K/V prefix views (1, kvh, offset + s, d) in
            // place; native GQA (head h -> kv head h / g). Causality is either the
            // kernel's own (bottom-right aligned: qL_off = kL - qL = offset, the meaning of
            // `causal_mask(s, offset)`, and it skips fully masked key blocks) or, for the
            // shapes where Candle 0.11.1's in-kernel causal masking is wrong (see
            // [`in_kernel_causal_is_safe`]), the same `causal_mask(s, offset)` broadcast to
            // (1, H, s, L) as an explicit additive mask.
            let kdt = kv.v.dtype();
            let kv_len = offset + s;
            let m4 = if in_kernel_causal_is_safe(s, kv_len, c.head_dim) {
                None
            } else {
                if masks.mask4.is_none() {
                    if masks.mask.is_none() {
                        masks.mask = Some(causal_mask(s, offset, &self.device)?);
                    }
                    let m = masks
                        .mask
                        .as_ref()
                        .ok_or_else(|| MiError::Config("causal mask missing".into()))?;
                    masks.mask4 = Some(
                        m.to_dtype(kdt)?
                            .reshape((1, 1, s, kv_len))?
                            .broadcast_as((1, c.n_head, s, kv_len))?,
                    );
                }
                masks.mask4.as_ref()
            };
            let y = candle_nn::ops::sdpa(
                &q.to_dtype(kdt)?,
                &kv.k.unsqueeze(0)?,
                &kv.v.unsqueeze(0)?,
                m4,
                m4.is_none(),
                scale as f32,
                1.0,
            )?;
            self.fused_prefill_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            y.to_dtype(DType::F32)?
                .transpose(1, 2)?
                .reshape((1, s, c.n_head * c.head_dim))?
        } else if self.fused_decode_ok(s, q, &kv) {
            // Fused decode: q (1, H, 1, d), K/V prefix views (1, kvh, L, d) used in place
            // (no copy, no K/V replication: the kernel maps head h -> kv head h / g).
            let kdt = kv.v.dtype();
            let y = candle_nn::ops::sdpa(
                &q.to_dtype(kdt)?,
                &kv.k.unsqueeze(0)?,
                &kv.v.unsqueeze(0)?,
                None,
                false,
                scale as f32,
                1.0,
            )?;
            self.fused_decode_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            y.to_dtype(DType::F32)?
                .reshape((1, 1, c.n_head * c.head_dim))?
        } else if self.flash_prefill_ok(s, &kv) {
            // E34: one tensor-core kernel per layer over the cache views in place.
            #[cfg(feature = "cuda")]
            {
                self.flash_prefill_calls
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::cuda_decode::flash_prefill(
                    q,
                    &kv.k,
                    &kv.v,
                    kv.k_transposed,
                    offset,
                    scale as f32,
                )?
            }
            #[cfg(not(feature = "cuda"))]
            unreachable!("flash_prefill_ok is false without the cuda feature")
        } else {
            let kv_len = kv.len()?;
            let (k_t, v_all) = (kv.k_t()?, kv.v); // (kvh, d, L), (kvh, L, d)
                                                  // E37: on the CPU, split the step's queries into row tiles so the (H, rows, L) f32
                                                  // score tensor and its softmax stay within a fixed budget. Each query row's attention
                                                  // is independent of the others, so tiling changes memory, not the computation.
            let rows = if s > 1 && self.device.is_cpu() {
                cpu_prefill_tile_rows(
                    self.cpu_prefill_tile_bytes
                        .load(std::sync::atomic::Ordering::Relaxed),
                    c.n_head,
                    kv_len,
                    s,
                )
            } else {
                s
            };
            if rows >= s {
                self.matmul_attention(q, &k_t, &v_all, s, offset, 0, masks)?
            } else {
                let mut parts = Vec::with_capacity(s.div_ceil(rows));
                let mut r0 = 0;
                while r0 < s {
                    let t = rows.min(s - r0);
                    let qt = q.narrow(2, r0, t)?.contiguous()?;
                    parts.push(self.matmul_attention(&qt, &k_t, &v_all, s, offset, r0, masks)?);
                    r0 += t;
                }
                Tensor::cat(&parts, 1)?
            }
        };
        Ok(y)
    }

    /// Reference path: full-sequence forward with no KV cache, explicit K/V replication and an
    /// explicitly built mask. Deliberately written differently from [`Self::forward`] so the
    /// two can validate each other. Returns logits for every position, shape `(s, vocab)`.
    pub fn forward_uncached(&self, tokens: &[u32]) -> Result<Tensor> {
        let c = &self.cfg;
        let s = tokens.len();
        let ids = Tensor::new(tokens, &self.device)?;
        let mut x = self.embedding(&ids)?; // (s, e)
        let cos = self.cos.narrow(0, 0, s)?;
        let sin = self.sin.narrow(0, 0, s)?;
        let mut mask = vec![0f32; s * s];
        for i in 0..s {
            for j in i + 1..s {
                mask[i * s + j] = f32::NEG_INFINITY;
            }
        }
        let mask = Tensor::from_vec(mask, (s, s), &self.device)?;
        let g = c.gqa_groups();
        for l in &self.layers {
            let h = rms_norm_ref(&x, &l.attn_norm, c.rms_eps)?;
            let (q, k, v) = l.qkv(&h)?;
            let q = q
                .reshape((s, c.n_head, c.head_dim))?
                .transpose(0, 1)?
                .contiguous()?;
            let k = k
                .reshape((s, c.n_kv_head, c.head_dim))?
                .transpose(0, 1)?
                .contiguous()?;
            let v = v
                .reshape((s, c.n_kv_head, c.head_dim))?
                .transpose(0, 1)?
                .contiguous()?;
            let q = rope_interleaved_ref(&q, &cos, &sin)?;
            let k = rope_interleaved_ref(&k, &cos, &sin)?;
            // replicate kv heads: head h -> kv head h / g
            let rep = |t: &Tensor| -> Result<Tensor> {
                let idx: Vec<u32> = (0..c.n_head).map(|h| (h / g) as u32).collect();
                Ok(t.index_select(&Tensor::new(idx.as_slice(), &self.device)?, 0)?)
            };
            let (k, v) = (rep(&k)?, rep(&v)?);
            let att = (q.matmul(&k.t()?.contiguous()?)? / (c.head_dim as f64).sqrt())?;
            let att = att.broadcast_add(&mask)?;
            let att = softmax_ref(&att)?;
            let y = att
                .matmul(&v)?
                .transpose(0, 1)?
                .reshape((s, c.n_head * c.head_dim))?;
            x = (x + matmul(&l.wo, &y)?)?;
            let h = rms_norm_ref(&x, &l.ffn_norm, c.rms_eps)?;
            let (gate, up) = l.gate_up(&h)?;
            let silu = (&gate * candle_nn::ops::sigmoid(&gate)?)?;
            x = (x + matmul(&l.w_down, &(silu * up)?)?)?;
        }
        let x = rms_norm_ref(&x, &self.norm, c.rms_eps)?;
        Ok(matmul(&self.lm_head, &x)?)
    }
}

/// Whether Candle 0.11.1's in-kernel causal masking (`sdpa(.., do_causal = true)` on the full
/// kernel) is correct for `s` queries over `kv_len` keys at this head dim.
///
/// The steel attention kernel (`scaled_dot_product_attention.metal`, `attention<>` around
/// lines 2063-2135 in candle-metal-kernels 0.11.1) computes, per query tile,
/// `kb_lim = ceil(((tile + 1) * BQ + qL_off) / BK)` with `qL_off = kL - qL`, and applies the
/// element-wise causal predicate only to key blocks `kb >= kb_lim - (BQ + BK - 1) / BK -
/// !align_K` (integer division). Two problems follow:
/// 1. `kb_lim` is not clamped to the number of key blocks `NK` (MLX upstream clamps it). In a
///    padded last query tile `kb_lim` can be `NK + 1`, the masking window then covers only
///    the nonexistent block `NK`, and the diagonal block is left unmasked; K/V are also read
///    past `kL` (`load_unsafe`).
/// 2. When `qL_off % BK != 0` a BQ-row tile overlaps more key blocks than the window covers,
///    so the clamp alone is not a complete fix.
///
/// Simulating the kernel's index logic for s in 2..100 and offsets 0..80 at every tile config
/// gives: future keys leak iff `kL % BK == 0` and `qL % BK` is not 0 or 1 (measured on M1:
/// s = 100 at offset 700 gave max |dlogit| 0.53 against the uncached reference). This check is
/// deliberately conservative: it accepts a shape only when `kb_lim <= NK` for the last tile,
/// which excludes every leaking and every out-of-bounds shape (the explicit mask is used
/// instead). Tile sizes mirror `candle_metal_kernels::call_sdpa_full`.
pub fn in_kernel_causal_is_safe(s: usize, kv_len: usize, head_dim: usize) -> bool {
    let (bq, bk) = if head_dim == 512 {
        (8, 8)
    } else {
        (32, if head_dim < 128 { 32 } else { 16 })
    };
    let q_max_last = s.div_ceil(bq) * bq + (kv_len - s);
    q_max_last.div_ceil(bk) <= kv_len.div_ceil(bk)
}

/// E37 default budget of one CPU prefill attention score tile, in MiB.
pub const CPU_PREFILL_TILE_MB_DEFAULT: usize = 16;

/// The CPU prefill score-tile budget in bytes from `MININFER_CPU_PREFILL_TILE_MB` (MiB; `0`
/// turns tiling off), else [`CPU_PREFILL_TILE_MB_DEFAULT`].
pub fn cpu_prefill_tile_bytes_from_env() -> usize {
    std::env::var("MININFER_CPU_PREFILL_TILE_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(CPU_PREFILL_TILE_MB_DEFAULT)
        << 20
}

/// E37: query rows per CPU prefill attention tile, so that one `(n_head, rows, kv_len)` f32
/// score tensor fits in `budget` bytes (at least 1 row, at most `s`). `budget == 0` means one
/// tile of all `s` rows.
pub fn cpu_prefill_tile_rows(budget: usize, n_head: usize, kv_len: usize, s: usize) -> usize {
    if budget == 0 {
        return s;
    }
    (budget / (n_head * kv_len * 4).max(1)).clamp(1, s.max(1))
}

/// Additive causal mask of shape `(s, offset + s)`: query `i` (absolute position `offset + i`)
/// may attend to keys `0..=offset + i`.
pub fn causal_mask(s: usize, offset: usize, device: &Device) -> Result<Tensor> {
    let l = offset + s;
    let mut m = vec![0f32; s * l];
    for i in 0..s {
        for j in offset + i + 1..l {
            m[i * l + j] = f32::NEG_INFINITY;
        }
    }
    Ok(Tensor::from_vec(m, (s, l), device)?)
}

/// Unfused RMSNorm: `x / sqrt(mean(x^2) + eps) * w` over the last dim.
pub fn rms_norm_ref(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    let ms = x.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(x.broadcast_div(&(ms + eps)?.sqrt()?)?.broadcast_mul(w)?)
}

/// Unfused softmax over the last dim.
pub fn softmax_ref(x: &Tensor) -> Result<Tensor> {
    let m = x.max_keepdim(D::Minus1)?;
    let e = x.broadcast_sub(&m)?.exp()?;
    Ok(e.broadcast_div(&e.sum_keepdim(D::Minus1)?)?)
}

/// Unfused interleaved RoPE (GGUF llama convention: rotate pairs `(2i, 2i+1)`).
/// `x`: `(h, s, d)`, `cos`/`sin`: `(s, d/2)`.
pub fn rope_interleaved_ref(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (h, s, d) = x.dims3()?;
    let x = x.reshape((h, s, d / 2, 2))?;
    let a = x.narrow(3, 0, 1)?.squeeze(3)?;
    let b = x.narrow(3, 1, 1)?.squeeze(3)?;
    let ra = (a.broadcast_mul(cos)? - b.broadcast_mul(sin)?)?;
    let rb = (a.broadcast_mul(sin)? + b.broadcast_mul(cos)?)?;
    Ok(Tensor::stack(&[ra, rb], 3)?.reshape((h, s, d))?)
}

pub fn dur_ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

#[cfg(test)]
mod tests {
    use super::*;

    fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    fn randn(shape: &[usize], seed: u64) -> Tensor {
        let mut st = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n)
            .map(|_| {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                ((st >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect();
        Tensor::from_vec(v, shape, &Device::Cpu).unwrap()
    }

    #[test]
    fn rms_norm_fused_matches_reference() {
        let x = randn(&[1, 5, 64], 1);
        let w = randn(&[64], 2);
        let a = candle_nn::ops::rms_norm(&x, &w, 1e-5).unwrap();
        let b = rms_norm_ref(&x, &w, 1e-5).unwrap();
        assert!(max_diff(&a, &b) < 1e-5);
        // hand check of one row
        let row: Vec<f32> = x.get(0).unwrap().get(0).unwrap().to_vec1().unwrap();
        let wv: Vec<f32> = w.to_vec1().unwrap();
        let r = (row.iter().map(|v| v * v).sum::<f32>() / 64.0 + 1e-5).sqrt();
        let got: Vec<f32> = b.get(0).unwrap().get(0).unwrap().to_vec1().unwrap();
        for i in 0..64 {
            assert!((got[i] - row[i] / r * wv[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn rope_fused_matches_reference_and_preserves_norm() {
        let cfg = LlamaConfig {
            architecture: "llama".into(),
            model_name: None,
            n_layer: 1,
            n_embd: 32,
            n_head: 2,
            n_kv_head: 1,
            head_dim: 16,
            n_ff: 8,
            vocab_size: 4,
            train_ctx: 64,
            rms_eps: 1e-5,
            rope_theta: 10_000.0,
            rope_dim: 16,
            file_type: None,
            bos_token_id: None,
            eos_token_id: None,
        };
        let (cos, sin) = rope_tables(&cfg, None, 64, &Device::Cpu).unwrap();
        // llama3-style frequency factors divide the angle per frequency
        let ff: Vec<f32> = (0..8).map(|i| 1.0 + i as f32).collect();
        let (c2, s2) = rope_tables(&cfg, Some(&ff), 64, &Device::Cpu).unwrap();
        let (a2, b2) = (c2.to_vec2::<f32>().unwrap(), s2.to_vec2::<f32>().unwrap());
        for (p, i) in [(5usize, 0usize), (37, 3), (63, 7)] {
            let expect = (p as f64 * (1.0 / 10_000f64.powf(2.0 * i as f64 / 16.0))) / ff[i] as f64;
            let got = (b2[p][i] as f64).atan2(a2[p][i] as f64);
            let want = expect.sin().atan2(expect.cos());
            assert!((got - want).abs() < 1e-4, "p {p} i {i}: {got} vs {want}");
        }
        assert!(rope_tables(&cfg, Some(&[1.0; 3]), 4, &Device::Cpu).is_err());
        let x = randn(&[2, 7, 16], 3);
        for off in [0usize, 10] {
            let c = cos.narrow(0, off, 7).unwrap();
            let s = sin.narrow(0, off, 7).unwrap();
            let a = candle_nn::rotary_emb::rope_i(&x.unsqueeze(0).unwrap(), &c, &s)
                .unwrap()
                .squeeze(0)
                .unwrap();
            let b = rope_interleaved_ref(&x, &c, &s).unwrap();
            assert!(max_diff(&a, &b) < 1e-5);
            let n0 = x
                .sqr()
                .unwrap()
                .sum_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            let n1 = b
                .sqr()
                .unwrap()
                .sum_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!((n0 - n1).abs() / n0 < 1e-5, "rotation preserves norm");
        }
        // position 0 is the identity
        let id = rope_interleaved_ref(
            &x,
            &cos.narrow(0, 0, 1)
                .unwrap()
                .broadcast_as((7, 8))
                .unwrap()
                .contiguous()
                .unwrap(),
            &sin.narrow(0, 0, 1)
                .unwrap()
                .broadcast_as((7, 8))
                .unwrap()
                .contiguous()
                .unwrap(),
        )
        .unwrap();
        assert!(max_diff(&id, &x) < 1e-6);
    }

    #[test]
    fn softmax_fused_matches_reference_with_masking() {
        let x = randn(&[3, 4, 6], 4);
        let m = causal_mask(4, 2, &Device::Cpu).unwrap();
        let x = x.broadcast_add(&m).unwrap();
        let a = candle_nn::ops::softmax_last_dim(&x).unwrap();
        let b = softmax_ref(&x).unwrap();
        assert!(max_diff(&a, &b) < 1e-6);
        // masked entries are exactly zero, rows sum to 1
        let v: Vec<Vec<f32>> = a.get(0).unwrap().to_vec2().unwrap();
        for (i, row) in v.iter().enumerate() {
            for (j, p) in row.iter().enumerate() {
                if j > 2 + i {
                    assert_eq!(*p, 0.0);
                }
            }
            assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn causal_mask_shapes_and_values() {
        let m: Vec<Vec<f32>> = causal_mask(3, 2, &Device::Cpu).unwrap().to_vec2().unwrap();
        assert_eq!(m.len(), 3);
        assert_eq!(m[0], vec![0., 0., 0., f32::NEG_INFINITY, f32::NEG_INFINITY]);
        assert_eq!(m[2], vec![0.; 5]);
    }

    #[test]
    fn grouped_attention_equals_replicated() {
        // (kvh=2, g=3) grouped matmul must equal explicit repeat_kv attention.
        let (kvh, g, s, d, l) = (2, 3, 4, 8, 6);
        let q = randn(&[kvh * g, s, d], 5);
        let k = randn(&[kvh, l, d], 6);
        let v = randn(&[kvh, l, d], 7);
        let mask = causal_mask(s, l - s, &Device::Cpu).unwrap();
        let qg = q.reshape((kvh, g * s, d)).unwrap();
        let att = qg
            .matmul(&k.t().unwrap())
            .unwrap()
            .reshape((kvh, g, s, l))
            .unwrap()
            .broadcast_add(&mask)
            .unwrap();
        let att = candle_nn::ops::softmax_last_dim(&att)
            .unwrap()
            .reshape((kvh, g * s, l))
            .unwrap();
        let y1 = att.matmul(&v).unwrap().reshape((kvh * g, s, d)).unwrap();
        let idx = Tensor::new(&[0u32, 0, 0, 1, 1, 1], &Device::Cpu).unwrap();
        let kr = k.index_select(&idx, 0).unwrap();
        let vr = v.index_select(&idx, 0).unwrap();
        let att2 = q
            .matmul(&kr.t().unwrap())
            .unwrap()
            .broadcast_add(&mask)
            .unwrap();
        let y2 = softmax_ref(&att2).unwrap().matmul(&vr).unwrap();
        assert!(max_diff(&y1, &y2) < 1e-5);
    }
}
