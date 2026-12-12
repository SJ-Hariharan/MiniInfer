# T4 session 8 (Kaggle, 2026-12-09), branch `eng/e32-gemv` @ `4e3e6ef`

These numbers were transcribed from the notebook's printed summaries, because the session VM's
files are gone. The JSON was not downloaded.

- **GPU and driver:** 2x Tesla T4 (device 0 used), driver 580.178.04.
- **Model files:** the same GGUF files as s1–s7 (`scripts/kaggle/gpu_session.sh` setup).

## s8a: `--stages env,setup,build,test`
- Build: exit 0 after 1009 s. Test: exit 0 after 111 s.
- 28 CUDA tests passed, including the new `cuda_q8_gemv_decode_matches_ordinary_decode`. They ran
  in four binaries: 11 + 11 + 3 + 3. Every test name in the summary printed "ok".

## s8b: E32 GEMV A/B
Command: `PROBE_FILTER='gemv|default' NSYS_ENV='MININFER_CUDA_GEMV=q8r' gpu_session.sh --stages probe,nsys`.

Setup:
- `mininfer bench --backend cuda --cache contiguous --kv-dtype f32 --prompt-tokens 128,1024
  --gen-tokens 64 --runs 3 --warmup 1`.
- Graph decode and fused projections (defaults at `4e3e6ef`).
- The arm order was fixed, not alternated: per round, SmolLM2 ran candle, q8, q8r, then Llama ran
  q8r, q8, candle.

Columns: label, context, median decode tok/s, min–max over the 3 runs, host-forward %.

```
llama1b_default 128 129.6 129.5-130.6 3%
llama1b_default 1024 118.6 118.4-118.8 3%
llama1b_gemv_candle_r1 128 139.3 139.1-140.0 3%
llama1b_gemv_candle_r1 1024 126.4 126.2-127.1 3%
llama1b_gemv_candle_r2 128 130.9 130.8-131.0 3%
llama1b_gemv_candle_r2 1024 119.5 119.3-119.6 3%
llama1b_gemv_q8_r1 128 140.4 140.4-140.6 3%
llama1b_gemv_q8_r1 1024 129.4 129.1-129.6 3%
llama1b_gemv_q8_r2 128 137.1 137.0-137.3 3%
llama1b_gemv_q8_r2 1024 125.6 125.3-126.0 3%
llama1b_gemv_q8r_r1 128 149.4 149.2-149.4 4%
llama1b_gemv_q8r_r1 1024 138.1 138.1-138.2 3%
llama1b_gemv_q8r_r2 128 147.1 147.1-147.2 3%
llama1b_gemv_q8r_r2 1024 135.2 135.1-135.3 3%
smol_default 128 254.2 254.1-254.8 15%
smol_default 1024 219.6 219.4-220.1 13%
smol_gemv_candle_r1 128 253.1 252.1-253.3 16%
smol_gemv_candle_r1 1024 219.0 218.8-219.0 13%
smol_gemv_candle_r2 128 247.6 247.0-248.1 14%
smol_gemv_candle_r2 1024 212.2 212.2-212.5 13%
smol_gemv_q8_r1 128 244.4 242.6-245.0 17%
smol_gemv_q8_r1 1024 213.6 213.3-214.0 15%
smol_gemv_q8_r2 128 240.3 239.7-241.0 16%
smol_gemv_q8_r2 1024 208.8 208.5-208.8 14%
smol_gemv_q8r_r1 128 249.3 249.0-250.2 17%
smol_gemv_q8r_r1 1024 220.3 220.0-220.8 15%
smol_gemv_q8r_r2 128 249.0 248.7-249.2 17%
smol_gemv_q8r_r2 1024 216.0 215.4-216.3 15%
```

`*_default` used Candle's GEMV at this commit.

## nsys, `MININFER_CUDA_GEMV=q8r` (SmolLM2, prompt 512, graph decode)

Per-token totals:
- GPU busy per token: 4.321 ms.
- Wall per token (GPU span): 5.467 ms, i.e. 182.9 tok/s under nsys.
- Idle fraction: 0.210.
- Mean busy per kernel: 13.25 µs.

Kernel breakdown:

```
launches/token  us/token  kernel
 125.0  1777.8  mi_gemv_q8r
  31.0   969.9  mi_attn_part_f32
  62.0   599.3  mi_add_rmsnorm_f32
   1.0   179.8  mul_mat_q
  31.0   126.5  mi_attn_combine
   0.8   125.4  badd_f32
  31.0    80.1  mi_kv_write_f32
  31.0    77.4  mi_silu_mul_f32
   1.8    46.9  ucopy_f32
   0.2    44.6  softmax_f32
   1.0    39.6  fast_argmax_f32
```
