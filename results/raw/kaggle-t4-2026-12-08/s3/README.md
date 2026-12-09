# Kaggle T4 session 3 (2026-12-08, from 18:12 UTC), partial

**Provenance.** These numbers are transcribed from screenshots of the notebook output, as in `../s1`.
The session ended during its llama.cpp stage. The notebook's 40-minute inactivity prompt went
unanswered while the controlling Mac slept, and Kaggle stopped the session, so the VM files
(`/kaggle/working/s3`) are lost. Some probe rows had scrolled out of view before they could be read
and are marked "not read". Hardware: Tesla T4, driver 580.178.04, CUDA 13.0.

| item | value |
|---|---|
| MiniInfer commit | `dc43d98` (E31: own rmsnorm and fused add+norm; 64-position attention partitions; not yet SwiGLU, RoPE fusion or offset views) |
| command | `NSYS_ENV="MININFER_CUDA_DECODE=graph" bash scripts/kaggle/gpu_session.sh --stages build,test,probe,nsys,llamacpp,kvx --out /kaggle/working/s3` |
| stages | test 0 (88 s), probe 0 (185 s), nsys 0 (10 s); llamacpp configured (the libcuda fix worked) and was building when the session stopped; kvx not reached |

## test

- `tests/cuda.rs`: **10 passed, 0 failed** in both quantized and exact modes. This includes
  `cuda_device_decode_matches_ordinary_decode`, which runs off, eager and graph with f32 and f16
  KV, 128 prompt tokens and 48 generated. This is the first GPU evidence that the device path
  produces the ordinary path's tokens.
- KVCacheX subset with split-K: 3 passed.

## probe

Decode tok/s, with fwd % and prefill tok/s, median of 3 runs, 64 generated tokens.

### SmolLM2-360M Q8_0

| arm | KV | ctx 128 | ctx 1024 |
|---|---|---|---|
| contig | f16 | 145.5 / 94% / 6482 | 147.0 / 94% / 5596 |
| contig_f32kv (CLI default) | f32 | 174.0 / 93% / 6472 | 173.1 / 89% / 5594 |
| contig_fused | f16 | 168.0 / 93% / 7396 | 166.7 / 93% / 5326 |
| contig_f32w | f16 | 106.3 / 77% / 4767 | 98.0 / 72% / 3543 |
| contig_eager (E31) | f16 | 219.3 / 90% / 6345 | 175.9 / 73% / 5429 |
| contig_graph (E31) | f16 | 220.0 / 17% / 6214 | 175.7 / 14% / 5417 |
| contig_graph_f32kv (E31) | f32 | **219.9** / 17% / 6160 | **172.2** / 14% / 5396 |
| contig_graph_cnorm (E31, Candle elementwise ops) | f16 | 202.6 / 13% / 6309 | 164.4 / 11% / 5387 |
| paged (KVCacheX gather) | f32 | 192.0 / 83% / 4504 | 97.8 / 42% / 1379 |
| paged_splitk (KVCacheX split-K) | f32 | 198.0 / 86% / 5647 | 185.8 / 81% / 2957 |

`contig_graph_fused` is missing again. Fused projections return offset views, which this commit
rejected; fixed in `4e7615d`.

### Llama-3.2-1B Q8_0

| arm | KV | ctx 128 | ctx 1024 |
|---|---|---|---|
| contig_graph (E31) | f16 | not read | 113.6 / 4% / 3657 |
| contig_graph_f32kv (E31) | f32 | 132.9 / 4% / 4332 | 111.1 / 4% / 3613 |
| paged (KVCacheX gather) | f32 | 132.7 / 30% / 3233 | 94.0 / 22% / 1175 |

The rows for contig, contig_f32kv and contig_eager were not read. Session 2 gives contig_f32kv
134.8 at 128 tokens and 121.6 at 1024.

## nsys: graph mode, SmolLM2, prompt 512

| metric | session 2 (`a8340ab`) | session 3 (`dc43d98`) |
|---|---:|---:|
| kernels per token | 793.3 | 731.3 |
| GPU busy per token | 6.469 ms | 5.575 ms |
| wall per token under nsys | 7.187 ms | 6.474 ms |
| idle fraction | 0.100 | 0.139 |

| kernel (µs per token) | session 2 | session 3 |
|---|---:|---:|
| mmvq_gguf_q8_0_f32_plain_cuda1 | 2257.1 | 2181.0 |
| mi_attn_part_f32 | 1967.5 | 1249.2 |
| mi_rmsnorm_f32 + badd_f32 | 390.1 + 293.0 | → mi_add_rmsnorm_f32 497.4 (badd 118.4, 0.8 launches) |
| mmvq_gguf_quantize_q8_1_f32 | 502.6 | 482.7 |
| rope_i_f32 | 168.3 | 162.2 |
| mi_attn_combine | 111.5 | 121.8 |
| bmul_f32 + usilu_f32 | 118.9 + 96.9 | 114.3 + 93.5 |
| mi_kv_write_f32 | 76.2 | 74.3 |

## Reading

- **At the CLI-default f32 KV, the device path decodes SmolLM2 1.26× faster at 128 tokens**
  (174.0 → 219.9 tok/s). It is level at 1024 tokens (173.1 → 172.2). With f16 KV it is 1.51× and
  1.20×.
- **Attention is still the long-context cost.** The 64-position partitions cut `mi_attn_part` from
  63 to 40 µs per call. That is still latency-bound: each thread issued its d loads one at a time
  on half the block. Commit `902c0e8` splits each dot product over two threads, unrolls the loads
  and uses shuffle reductions.
- **The fused add+norm worked.** One `mi_add_rmsnorm_f32` launch replaces a norm and a `badd`.
- **Llama-3.2-1B gains nothing from the device path yet** (132.9 vs 134.8 at 128 tokens, f32 KV).
  Its 32 heads make the attention cost larger.
