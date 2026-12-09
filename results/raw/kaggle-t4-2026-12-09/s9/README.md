# T4 session 9 (Kaggle, 2026-12-09, same VM as s8), branch `eng/e32-gemv` @ `94f60d8`

These numbers were transcribed from the notebook's printed summaries. q8r is the CUDA default at
this commit.

## s9a: build, test, probe, nsys
Command:
`GEMV_ROUNDS=3 PROBE_FILTER='gemv|default' NSYS_ENV='MININFER_CUDA_GEMV=candle' gpu_session.sh --stages build,test,probe,nsys`.

- Build: exit 0 after 479 s. Test: exit 0 after 89 s, 28 passed (11 + 11 + 3 + 3). Probe: exit 0
  after 166 s. nsys: exit 0.
- Probe setup: `bench --cache contiguous --kv-dtype f32 --prompt-tokens 128,1024 --gen-tokens 64
  --runs 3 --warmup 1`. The arm order is reversed every round: candle first in rounds 1 and 3, q8r
  first in round 2.
- Columns: label, context, median decode tok/s, min–max over the 3 runs, host-forward %, prefill
  tok/s.

```
llama1b_default        128  146.5 146.2-146.5 3% 4806
llama1b_default       1024  134.2 134.0-134.3 3% 3294
llama1b_gemv_candle_r1 128  143.7 143.4-143.8 3% 4498
llama1b_gemv_candle_r1 1024 131.7 131.7-132.1 3% 3564
llama1b_gemv_candle_r2 128  138.8 138.4-139.6 3% 4285
llama1b_gemv_candle_r2 1024 126.3 125.3-126.5 3% 3419
llama1b_gemv_candle_r3 128  135.0 134.2-135.1 3% 4180
llama1b_gemv_candle_r3 1024 122.0 121.7-122.7 3% 3292
llama1b_gemv_q8r_r1    128  149.7 149.5-149.8 3% 5091
llama1b_gemv_q8r_r1    1024 138.3 138.2-138.3 3% 3569
llama1b_gemv_q8r_r2    128  148.8 148.6-149.0 3% 5070
llama1b_gemv_q8r_r2    1024 137.3 137.2-137.4 3% 3476
llama1b_gemv_q8r_r3    128  146.8 146.6-147.0 4% 4788
llama1b_gemv_q8r_r3    1024 134.8 134.5-134.9 3% 3306
smol_default           128  248.4 247.4-249.3 17% 7386
smol_default           1024 221.0 220.9-221.7 16% 5344
smol_gemv_candle_r1    128  254.1 254.0-254.1 16% 7102
smol_gemv_candle_r1    1024 220.8 220.3-220.9 13% 5226
smol_gemv_candle_r2    128  250.2 250.0-250.4 15% 6945
smol_gemv_candle_r2    1024 215.3 215.2-215.7 13% 5072
smol_gemv_candle_r3    128  246.8 246.7-247.0 15% 6817
smol_gemv_candle_r3    1024 210.7 210.5-211.2 14% 4961
smol_gemv_q8r_r1       128  250.8 250.7-251.1 17% 7374
smol_gemv_q8r_r1       1024 222.3 222.1-222.5 15% 5283
smol_gemv_q8r_r2       128  250.2 249.2-250.6 17% 7357
smol_gemv_q8r_r2       1024 220.6 220.4-220.8 16% 5186
smol_gemv_q8r_r3       128  248.8 247.7-249.2 17% 7272
smol_gemv_q8r_r3       1024 215.9 215.8-217.2 15% 4950
```

## nsys, `MININFER_CUDA_GEMV=candle` (SmolLM2, prompt 512, graph decode)

The tool found 2 decode runs (of 10 kernel runs), 128 tokens.

Per-token totals:
- Kernels per token: 451.
- GPU busy per token: 4.761 ms.
- Wall per token (GPU span): 5.607 ms, i.e. 178.3 tok/s under nsys.
- Idle fraction: 0.151.
- Mean busy per kernel: 10.56 µs.

Kernel breakdown:

```
launches/token  us/token  kernel
 125.0  1965.6  mmvq_gguf_q8_0_f32_plain_cuda1
  31.0  1034.7  mi_attn_part_f32
  62.0   501.6  mi_add_rmsnorm_f32
 125.0   286.4  mmvq_gguf_quantize_q8_1_f32
   1.0   179.2  mul_mat_q
  31.0   125.9  mi_attn_combine
   0.8   125.1  badd_f32
  31.0    85.2  mi_kv_write_f32
  31.0    75.4  mi_silu_mul_f32
```

## s9b: llama.cpp fair bench, prefill profile, KVCacheX record

Same VM as s9, commit `94f60d8` (q8r GEMV default), llama.cpp `b12918`. Transcribed from notebook output.

### `scripts/fair_bench.py` (same GGUF, f16 K/V in both, 64 generated tokens)

Runs: 6 per cell for SmolLM2-360M, 3 for Llama-3.2-1B. Medians; ranges where the notebook printed them.
Memory and GPU utilisation were printed for the 128-token cells only.

| model | prompt | engine | prefill tok/s | decode tok/s | TTFT ms | peak RSS MiB | peak VRAM MiB | GPU util % |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| SmolLM2-360M | 128 | llama.cpp | 5165.8 | 279.53 (272.28–280.07) | 24.8 | 745 | 397 | 41 |
| SmolLM2-360M | 128 | MiniInfer | 7370.8 | 250.10 (245.59–250.83) | 17.4 | 536 | 1321 | 97 |
| SmolLM2-360M | 512 | llama.cpp | 8473.0 | 272.57 | 60.4 | | | |
| SmolLM2-360M | 512 | MiniInfer | 7087.9 | 236.25 | 72.2 | | | |
| SmolLM2-360M | 1024 | llama.cpp | 13468.7 | 265.31 | 76.0 | | | |
| SmolLM2-360M | 1024 | MiniInfer | 5565.9 | 220.41 | 184.0 | | | |
| SmolLM2-360M | 2048 | llama.cpp | 20641.5 | 250.11 | 99.2 | | | |
| SmolLM2-360M | 2048 | MiniInfer | 3778.0 | 195.35 | 542.1 | | | |
| Llama-3.2-1B | 128 | llama.cpp | 3438.5 | 166.16 | 37.2 | 1690 | 821 | 25 |
| Llama-3.2-1B | 128 | MiniInfer | 5284.6 | 151.71 | 24.2 | 671 | 3145 | 0 |
| Llama-3.2-1B | 1024 | llama.cpp | 8639.1 | 161.62 | 118.5 | | | |
| Llama-3.2-1B | 1024 | MiniInfer | 3770.6 | 142.34 | 271.6 | | | |

llama.cpp / MiniInfer decode: SmolLM2 1.12× (128), 1.15× (512), 1.20× (1024), 1.28× (2048);
Llama-3.2-1B 1.10× (128), 1.14× (1024). In s7 (before E32) the same ratios were 1.15–1.40× and 1.22–1.28×.
The Llama MiniInfer GPU-util sample of 0% is a sampling artifact of a short run, not a measurement.

### Prefill profile (nsys, SmolLM2-360M, f32 KV, 2 requests, default 512-token chunks)

| kernel | 1024 tokens (ms) | 2048 tokens (ms) |
|---|---:|---:|
| total kernel time | 500.0 | 1256.1 |
| `badd_f32` (causal mask add) | 108.38 (21.7%) | 321.79 (25.6%) |
| `softmax_f32` | 48.99 | 225.47 (17.9%) |
| `affine_f32` (score scale) | 28.56 | 88.91 (7.1%) |
| `mul_mat_q` (two variants) | 54.04 + 51.79 | 103.24 + 96.68 |
| `volta_sgemm` (two variants) | 30.72 + 28.79 | 96.95 + 85.38 |
| `ucopy` | 30.48 | 55.39 |

Mask, scale and softmax are about 51% of kernel time at 2048 tokens: the dominant prefill cost (E33).

### KVCacheX `run_gpu_validation.sh --full`

`STATUS: PASS (mode full)`, run `tesla-t4-20261209T185215Z-92dd8a05bb03`, KVCacheX commit `92dd8a0`, 1328 s.
Summary files are committed in KVCacheX under `results/gpu-validation/` (commit `93099f3`).
