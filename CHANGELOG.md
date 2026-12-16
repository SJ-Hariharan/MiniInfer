# Changelog

Short form. Evidence for every performance claim: [BENCHMARKS.md](BENCHMARKS.md),
[ENGINEERING_LOG.md](ENGINEERING_LOG.md) (experiments E1–E41) and `results/raw/`.

## Unreleased (branch `eng/v0.4-longctx`)

### Added
- **Decode attention grid (E53, default since s24).** Each decode-attention partition merges a run
  of 64-position tiles with an online softmax. The partition count defaults to `auto`: two waves of
  resident blocks, 50 per KV head for Llama-3 8B/3B on a T4. Same-session T4 A/B (s24): decode
  1.01/1.04/1.11/1.17x faster on 8B and 1.04/1.07/1.12/1.18x on 3B at 4K/16K/32K/64K, with
  identical greedy output. `MININFER_CUDA_DECODE_SPLITS=tiles` restores the E36 grid (one tile per
  partition, bit-identical to before); `=<n>` sets a count. Partitions past the context no longer
  write zeros. `bench --scenario decode-split-ab` compares grids from one cache.
- **Norms (E54).** `mi_rmsnorm_f32` / `mi_add_rmsnorm_f32` use 1,024 threads per row with the row
  held in registers. The 128-thread version took 43 µs per call, 2.7 ms per 8B token.
- **Prefetching decode attention loads (E55, default since s25).** Decode attention issues all of
  a tile's K loads before computing and the V loads before the softmax. Same values; on a T4 (8B,
  f16 KV) +0.6% at 32K and +1.5% at 64K. `MININFER_CUDA_DECODE_LOADS=stream` restores E36's loads.
- **Repeated-context replay (E52).** `bench --scenario replay` and `scripts/eng/repeated_context.py`
  replay the same token workloads through MiniInfer cache arms and llama-server with prompt caching.

### Changed (defaults)
- **CUDA flash prefill v2 (E50/E51).** `mi_flash2_prefill_f16_d{64,128}` is the default prefill
  attention for f16 KV with key-major K and at most 8 query heads per KV head. It serves one GQA
  group per block and uses 32-bit fragment loads (3 blocks per T4 SM at d128). Same-session T4 A/B:
  prefill 1.07–1.59x faster at 4K–32K on Llama-3.2-1B/3B and Llama-3.1-8B. `MININFER_CUDA_FLASH=v1`
  restores E34's kernel.

### Fixed
- **KVCacheX f32 pools (E51).** KVCacheX's paged flash prefill (E48) now runs only for f16 and int8
  pools. Over f32 pools it rounded K/V to f16, unlike MiniInfer's f32 contiguous cache (s22: prefix
  reuse moved logits by 4.9e-3 against the 1e-3 same-device bound).
- **nsys decode breakdown (E51).** Decode steps are found by the per-token `mi_pos_inc` kernel. The
  old idle-gap rule counted long-prompt prefill as decode.
- **GPU session runner (E51).** Stages have time limits and the session a budget, so a hung stage
  cannot consume a 12 h Kaggle run and its output. Failed stages print a failure digest.

## Unreleased (branch `eng/v0.3`)

### Fixed
- **Benchmark harness (E38).** On a two-GPU VM, `llama-bench` split the model over both GPUs while
  MiniInfer used one, and the VRAM sampler read only GPU 0, so the s13–s18 llama.cpp comparisons were
  not single-GPU and the "peak VRAM 2.7–3.5× llama.cpp" figure is withdrawn. `fair_bench.py
  --cuda-device` (default 0) now pins every engine to one GPU and records per-device and per-process
  VRAM; `gpu_session.sh` exports `CUDA_VISIBLE_DEVICES=0` by default; llama.cpp TTFT is labelled
  derived; MiniInfer bench reports record the CUDA kernel selections.
  Re-measured single-GPU in s19: decode level, llama.cpp 1.27–1.29× faster prefill at 1024–2048
  tokens (s18 said 1.2–2.0×), MiniInfer faster at ≤ 512.

### Changed (defaults)
- **CUDA GEMV `auto` (E39).** The E32 repacked Q8_0 weight copy is made only when at least half of
  the device stays free afterwards; otherwise the in-place q8 kernel runs. `MININFER_CUDA_GEMV=q8r`
  forces the copy (the 0.2.0 default), `q8` never makes it, `candle` uses Candle's kernels.
- **Batch admission (E40).** With KVCacheX, `mininfer batch` now admits requests by the blocks they
  would add, counting resident shared prefix blocks once (`--admission shared`, default);
  `--admission per-request` is the 0.2.0 policy. `--kv-dtype f16` is accepted by the batch engine.
- **x86 CPU prefill (E41).** On x86 CPUs with AVX2+FMA and without AVX-VNNI / AVX512-VNNI, multi-row
  Q8_0 projections run through MiniInfer's register-tiled AVX2 kernel instead of Candle's
  per-element fallback. `MININFER_CPU_Q8_GEMM=off` restores Candle; `all` also uses it for decode.
  Measured on a Kaggle Xeon (c2b): prefill 1.43–1.66× faster than Candle's fallback, tokens identical;
  bench records now carry `settings.cpu_q8_gemm` (mode and whether prefill / decode use the kernel).

## 0.2.0 (release candidate, 2026-12-11; not yet tagged)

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
  - E34: with f16 K/V and head size 64 or 128 on sm_75+, prefill attention runs as one
    flash-attention kernel with tensor-core MMA (`mi_flash_prefill_f16_d{64,128}`). T4 (s15, same
    session): prefill 1.05–1.97× faster at 128–4096 tokens, peak VRAM −290 / −578 MiB.
    `MININFER_CUDA_PREFILL_ATTN=matmul` restores E33.
  - The KV cache defaults to f16 on CUDA with the native cache, so E34 runs without a flag; CPU,
    Metal and the KVCacheX cache keep f32. `--kv-dtype f32` restores the old default.
  - E36: with f16 K/V and head size 64 or 128, graph decode attention reads K/V rows with 16-byte
    loads. T4 (s17, same session, 3 rounds): decode 1.03–1.04× faster at 128 tokens up to 1.23–1.25×
    at 4096 on Llama-3.2-1B, and 1.12× up to 1.44–1.48× on SmolLM2-360M; peak RAM/VRAM unchanged.
    `MININFER_CUDA_DECODE_ATTN=scalar` restores the scalar kernel.
- **CPU:**
  - Native decode reads K/V in place through a split-K kernel (E27).
  - Paged decode runs on Candle's thread pool (E24).
  - E37: prefill attention runs in query-row tiles so one score tensor stays under 16 MiB. M1 (3
    rounds): peak memory footprint 0.79–0.90× at 2048–4096 tokens, tokens identical, speed within
    noise. `MININFER_CPU_PREFILL_TILE_MB=0` restores the single-tile path.
- **Metal:** unchanged.

### Fixed
- Non-finite logits are rejected instead of sampled.
- llama3 RoPE scaling was ignored before (`rope_freqs`).
- CRLF checkouts changed perplexity inputs; `.gitattributes` now pins LF.
- CUDA tests now run serialised.
- Chunked and mixed admission no longer defeats prefix reuse.

### Removed / reverted
- E30 f16-GEMM prefill: slower on Metal and CUDA.
- E35 block-parallel decode combine: neutral on the T4.

### Known limitations
- CUDA is experimental. It has been measured on one Kaggle Tesla T4 and, before these defaults, on one
  RTX 4070 laptop.
- Against llama.cpp b12918 on the T4 (formal record s18, release head):
  - decode: level on SmolLM2-360M (MiniInfer 1–2% ahead), llama.cpp 1.05× faster on Llama-3.2-1B;
  - prefill: llama.cpp 1.2–2.0× faster at 1024–2048 tokens; MiniInfer faster at 128–512 tokens.
- Peak VRAM on CUDA is 2.7–3.5× llama.cpp's (1063 vs 397 MiB on SmolLM2-360M, 2887 vs 821 MiB on
  Llama-3.2-1B). Part of this is the q8r weight copy, which `MININFER_CUDA_GEMV=candle` removes.
- KVCacheX CUDA storage is f32 only.
- On a 4-vCPU Kaggle CPU (record c1, release head), llama.cpp is 4.7–4.8× faster at prefill and
  1.9–2.2× faster at decode on SmolLM2-360M. The same record confirms E37 on Linux: the tiled default
  uses 0.71× the untiled peak RSS at 4096 tokens on both models, with identical tokens.
- The graph decode is greedy-only.

## 0.1.0
- Single-sequence Llama-family GGUF inference on CPU, Metal and CUDA (Candle 0.11.1), with a
  numerical-agreement test suite against llama.cpp.
