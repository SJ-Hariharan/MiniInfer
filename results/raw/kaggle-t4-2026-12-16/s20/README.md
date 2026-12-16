# T4 session s20 (Kaggle commit run 383548842, 2026-12-16)

- **Code:** MiniInfer 0d204e7 (dirty=0); KVCacheX 93099f3 (pinned at that commit).
- **Machine:** Tesla T4 ×2 (cc 7.5, driver 580.178.04, CUDA 13.0), 4 vCPU Xeon @ 2.00 GHz, 31 GB RAM.
  Every engine saw one GPU: `CUDA_VISIBLE_DEVICES`, and llama-bench reports `gpu_info: "Tesla T4"`.
- **Baseline:** llama.cpp 509468d, `-fa 1 -ngl 99`, f16 K/V. MiniInfer at its CUDA defaults, f16 K/V.
- **Workload:** prompt = ctx tokens, then 32 generated tokens, 1 run, no warm-up run. llama.cpp's
  decode is `-d ctx -n 32`.
- **Stage status:** env, setup, build, test, ladder and passkey all exit 0. Failing points are kept
  with their cause.

## Files

- `ladder_points.jsonl`: one line per point. It was transcribed from `ladder.log` and the per-point
  JSON in the run's Output (the browser text view of `/code/out/383548842?path=s20/...`). The
  full per-point JSON, VRAM samples and the bench JSON stay in that Kaggle output.
- `passkey.log`: verbatim. Order: Llama-3.2-1B Q8_0, Llama-3.2-3B Q4_K_M, Llama-3.1-8B Q4_K_M.
  Result: 27/27 PASS.
- `test.log` summary: `tests/cuda.rs` 17/17, plus the 3 kvx tests, in both
  `CANDLE_DEQUANTIZE_ALL=0` and `=1`. `env_switches` 1/1.

## Known defects of this run

- **MiniInfer 128K points:** the ladder asked for `--max-ctx` = ctx + 32 + 64 = 131168, above the
  training context. This is a harness bug, fixed after s20.
- **1B 4K point:** the first MiniInfer process of the session. Warm-up took 15.9 s and decode ran at
  44.7 ms/token while kernels JIT-compiled. Do not use it for ratios. The ladder now primes once per
  model before measuring.
