# Kaggle T4 session s16 (2026-12-10 ~04:54 UTC): tests, E35 A/B, nsys decode, llama.cpp fair bench

Same VM as s15 (Kaggle "GPU T4 x2", one Tesla T4 used, CUDA 13.0 image). **Transcribed from the
notebook output; the VM files (`/kaggle/working/s16*/`) were not downloaded.** Transcribed, not formal.

- MiniInfer `8b88026` (`eng/e34-flash-prefill`: E34 flash prefill default with f16 KV, E35 opt-in).
- Commands:
  - `gpu_session.sh --stages "build test combineab" --out /kaggle/working/s16`
  - `NSYS_PROMPT=2048 NSYS_ARGS="--kv-dtype f16" gpu_session.sh --stages "nsys llamacpp" --out /kaggle/working/s16b`
- Stage status (exit, seconds): build 0 480, test 0 96, combineab 0 232, nsys 0 11, llamacpp 0 2222
  (includes building llama.cpp).

## Tests

Both `CANDLE_DEQUANTIZE_ALL` modes: `tests/cuda.rs` **16 passed, 0 failed** (48.85 s, 35.70 s), including
`cuda_flash_prefill_kernel_matches_host_reference`, `cuda_flash_prefill_matches_matmul_prefill` (the
s15 failure, fixed in `8b88026`) and `cuda_parallel_combine_matches_serial_combine`. KVCacheX reference
subset 3/3 in both modes.

## E35 A/B: block-parallel vs serial partition combine (`MININFER_CUDA_COMBINE=par|serial`)

`env_ab cab`: 3 rounds, arm order serial→par in r1 and r3, par→serial in r2; `--prompt-tokens
128,1024,2048,4096 --gen-tokens 64 --runs 3 --warmup 1 --max-ctx 8192 --kv-dtype f16`, graph decode.
Decode tok/s, median of 3 runs.

| model | ctx | serial r1 / r2 / r3 | par / serial r1 / r2 / r3 |
|---|---:|---|---|
| SmolLM2-360M | 128 | 247.5 / 244.0 / 239.2 | 0.995 / 1.000 / 0.997 |
| SmolLM2-360M | 1024 | 216.3 / 209.4 / 205.8 | 0.994 / 1.011 / 0.999 |
| SmolLM2-360M | 2048 | 190.7 / 184.1 / 179.8 | 0.993 / 1.008 / 1.002 |
| SmolLM2-360M | 4096 | 150.0 / 143.4 / 140.3 | 0.997 / 1.017 / 1.009 |
| Llama-3.2-1B | 128 | 147.7 / 143.8 / 144.2 | 0.994 / 1.006 / 0.997 |
| Llama-3.2-1B | 1024 | 137.2 / 133.0 / 133.9 | 0.997 / 1.008 / 0.993 |
| Llama-3.2-1B | 2048 | 126.4 / 121.6 / 122.4 | 0.997 / 1.008 / 0.998 |
| Llama-3.2-1B | 4096 | 110.1 / 104.6 / 105.3 | 0.990 / 1.010 / 0.997 |

Peak VRAM identical per model (1287 / 3111 MiB). Ratios 0.990-1.017, and the sign follows the arm
order (the arm run second in a round is ~1% faster), so the effect is within the order bias: **neutral**.

## nsys, decode at 2048-token context (SmolLM2-360M, f16 KV, graph decode, 64 tokens)

`nsys_decode_breakdown.py` (its "decode run" is the longest contiguous kernel run, which here also holds
the 2048-token prefill, so prefill kernels such as `mul_mat_q` and `mi_flash_prefill_f16_d64` appear and
the per-token totals over-count; the decode-only kernels are exact):

| us/token | kernel |
|---:|---|
| 1779.8 | `mi_gemv_q8r` |
| 1753.4 | `mi_attn_part_f16` |
| 740.7 | `mul_mat_q` (prefill) |
| 616.4 | `mi_add_rmsnorm_f32` |
| 272.0 | `mi_flash_prefill_f16_d64` (prefill) |
| 207.3 | `mi_attn_combine` |
| 134.4 | `ucopy_f32` |
| 133.8 | `bmul_f32` |
| 129.6 | `mul_mat_q_stream_k_fixup` (prefill) |
| 115.1 | `usilu_f32` |
| 78.6 | `mi_kv_write_f16` |
| 75.9 | `mi_silu_mul_f32` |

Kernels per token 346.8; GPU busy 6.312 ms/token; idle fraction of span 0.153; mean kernel 18.20 us.
At this context the decode partition-attention kernel costs as much as the whole Q8_0 GEMV (about a
third of the ~5.1 ms decode step measured in the fair bench below); the combine is ~0.2 ms, which bounds
what E35 could have gained.

## llama.cpp fair bench (`b12918`, `509468d5aa49609466d9e05e660d8c98c6d07b12`)

`scripts/fair_bench.py --prompts 128,512,1024,2048 --gen 64 --runs 3 --rounds 2 --cooldown 5` (KV f16 for
both engines, so MiniInfer used E34 flash prefill); Llama-3.2-1B `--prompts 128,1024 --rounds 1`.
Median (min-max) over n runs.

| model | prompt | engine | n | prefill tok/s | decode tok/s | TTFT ms | peak VRAM MiB |
|---|---:|---|---:|---:|---:|---:|---:|
| SmolLM2-360M | 128 | llama.cpp | 6 | 4746.4 (4065.2-4754.4) | 279.90 | 27.0* (26.9-31.5) | 397 |
| SmolLM2-360M | 128 | MiniInfer | 6 | 8319.1 (7805.9-8338.6) | 251.85 | 15.4* (15.4-16.4) | 1063 |
| SmolLM2-360M | 512 | llama.cpp | 6 | 8700.2 (7957.2-8850.2) | 273.59 | 58.8* (57.9-64.3) | 397 |
| SmolLM2-360M | 512 | MiniInfer | 6 | 12297.2 (12188.1-12606.8) | 237.50 | 41.6 (40.6-42.0) | 1063 |
| SmolLM2-360M | 1024 | llama.cpp | 6 | 12879.4 (11209.2-16572.8) | 266.11 | 79.7 (61.8-91.4) | 397 |
| SmolLM2-360M | 1024 | MiniInfer | 6 | 11248.7 (11132.0-11337.1) | 219.73 | 91.0 (90.3-92.0) | 1063 |
| SmolLM2-360M | 2048 | llama.cpp | 6 | 20498.3 (20268.2-20733.5) | 250.77 | 99.9 (98.8-101.0) | 397 |
| SmolLM2-360M | 2048 | MiniInfer | 6 | 10293.2 (10188.8-10395.8) | 195.26 | 199.0 (197.0-201.0) | 1063 |
| Llama-3.2-1B | 128 | llama.cpp | 3 | 3577.4 (3322.2-3584.3) | 166.06 | 35.8* (35.7-38.5) | 821 |
| Llama-3.2-1B | 128 | MiniInfer | 3 | 5786.0 (5736.1-5799.6) | 151.20 | 22.1* (22.1-22.3) | 2887 |
| Llama-3.2-1B | 1024 | llama.cpp | 3 | 9331.6 (7233.2-9381.0) | 161.51 | 109.7* (109.2-141.6) | 821 |
| Llama-3.2-1B | 1024 | MiniInfer | 3 | 5984.1 (5904.0-6008.3) | 141.96 | 171.1 (170.4-173.4) | 2887 |

\* The leading digits of these TTFT medians were cut off in the notebook view; the value shown is
prompt / median prefill, which matches the visible trailing digits and range. Decode min-max ranges were
partly cut off and are omitted.

- **llama.cpp / MiniInfer:** prefill SmolLM2 0.57 / 0.71 / 1.14 / 1.99, Llama-1B 0.62 / 1.56 (s13, before
  E34: 0.64 / 0.95 / 1.77 / 3.26 and 0.65 / 1.99). Decode 1.11 / 1.15 / 1.21 / 1.28 and 1.10 / 1.14 (as in s13).
- **MiniInfer vs s13 (same script):** prefill 1.09× / 1.34× / 1.44× / 1.63× (SmolLM2), 1.10× / 1.25×
  (Llama-1B). Cross-session, so this is consistent with, not a replacement for, the s15 same-session A/B.
- MiniInfer now prefills faster than llama.cpp at 128 and 512 tokens; llama.cpp leads at 1024 (1.14×,
  with a wide llama.cpp range) and 2048 (1.99×).
- Peak VRAM 1063 / 2887 MiB (s13: 1161 / 2953); llama.cpp 397 / 821.
