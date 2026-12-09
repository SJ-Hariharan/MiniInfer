# Changelog

Short form. Evidence for every performance claim: [BENCHMARKS.md](BENCHMARKS.md),
[ENGINEERING_LOG.md](ENGINEERING_LOG.md) (experiments E1–E33) and `results/raw/`.

## 0.2.0 (release candidate, 2026-12-09; not yet tagged)

Requires KVCacheX 0.2.0 (pinned by git revision `93099f3` in `Cargo.toml`).

### Added
- **KVCacheX integration.** A shared paged block pool (`--cache kvcachex`) with prefix reuse, CPU paged
  decode attention over KVCacheX block runs, and the KVCacheX CUDA paged-attention kernels.
- **Batching.** Batched multi-sequence decode (`BatchEngine`, `mininfer batch`). Chunked and mixed
  prefill/decode scheduling (`--schedule`, opt-in).
- **CUDA graph decode (E31).** Device-resident, graph-captured greedy decode with its own NVRTC kernels
  (RoPE inside the K/V write, grouped split-K attention, fused norms and SwiGLU).
- **Models.** Llama-3.2-1B support: llama3 RoPE frequencies and llama.cpp BOS defaults.
- **Native Windows.** Windows support (CPU and CUDA) with PowerShell scripts and CI.
- **Tooling.**
  - `scripts/fair_bench.py`: like-for-like llama.cpp comparison.
  - `scripts/kaggle/gpu_session.sh`: one-command GPU session.
  - nsys breakdown scripts.

### Changed (defaults)
- **CUDA:**
  - Graph decode is on; `MININFER_CUDA_DECODE=off` turns it off.
  - Fused QKV / gate-up projections are on; `MININFER_FUSED_PROJ=0` turns them off.
  - E32: the graph decode step runs its Q8_0 GEMVs with MiniInfer's own dp4a kernel over a repacked
    weight copy; activations are quantized inside the kernels that produce them.
    `MININFER_CUDA_GEMV=candle` restores Candle's kernels and frees the copy (as large as the Q8_0
    matrices).
  - KVCacheX split-K attention is used on the paged path; `MININFER_KVX_ATTN=reference` restores the
    old kernel.
  - E33: prefill attention scales, masks and normalises its scores in one kernel
    (`mi_causal_softmax_f32`) instead of three Candle ops. T4 prefill: 1.32–1.72× faster on SmolLM2-360M
    and 1.16–1.51× on Llama-3.2-1B at 512–2048 tokens. `MININFER_CUDA_PREFILL_SOFTMAX=candle` restores
    Candle's ops.
- **CPU:**
  - Native decode reads K/V in place through a split-K kernel (E27).
  - Paged decode runs on Candle's thread pool (E24).
- **Metal:** unchanged.

### Fixed
- Non-finite logits are rejected instead of sampled.
- llama3 RoPE scaling was ignored before (`rope_freqs`).
- CRLF checkouts changed perplexity inputs; `.gitattributes` now pins LF.
- CUDA tests now run serialised.
- Chunked and mixed admission no longer defeats prefix reuse.

### Removed / reverted
- E30 f16-GEMM prefill: slower on Metal and CUDA.

### Known limitations
- CUDA is experimental. It has been measured on one Kaggle Tesla T4 and, before these defaults, on one
  RTX 4070 laptop.
- llama.cpp b12918 is faster on the T4 (s13, after E32 and E33):
  - decode: 1.11–1.28× on SmolLM2-360M and 1.10–1.15× on Llama-3.2-1B;
  - prefill: 1.8–3.3× at 1024–2048 tokens.
  - MiniInfer prefills faster at 128 tokens, and at 512 tokens on SmolLM2.
- Peak VRAM on CUDA is 2.9–3.6× llama.cpp's at 128 tokens (1161 vs 397 MiB on SmolLM2-360M, 2953 vs 821 MiB on
  Llama-3.2-1B). Part of this is the q8r weight copy, which `MININFER_CUDA_GEMV=candle` removes.
- KVCacheX CUDA storage is f32 only.
- The graph decode is greedy-only.

## 0.1.0
- Single-sequence Llama-family GGUF inference on CPU, Metal and CUDA (Candle 0.11.1), with a
  numerical-agreement test suite against llama.cpp.
