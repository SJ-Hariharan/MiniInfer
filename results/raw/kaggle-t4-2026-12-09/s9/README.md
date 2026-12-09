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

## s9b: llamacpp, prefill, kvx
See the sections below once the run completes.
