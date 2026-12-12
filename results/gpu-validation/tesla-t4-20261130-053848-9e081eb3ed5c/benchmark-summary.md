# MiniInfer CUDA validation: PASS (Kaggle committed run v4, Tesla T4, 2026-11-30 05:38, commit 9e081eb)

Transcribed from the Kaggle version log (notebook2398f46d49 version 4, "ran in 1166.3 s"); the
run's own files stay in that Kaggle version's output (`miniinfer-gpu-validation.tar.gz`).
Tesla T4 (15360 MiB, compute capability 7.5), driver 580.178.04, CUDA 13.0 (nvcc 13.0.88),
rustc 1.99.1, Candle 0.11.1, cudarc 0.19.10, KVCacheX d873ebb, SmolLM2-360M-Instruct Q8_0
(sha256 48ab3034...0201).

## Correctness: 16 of 16 CUDA test runs pass (8 tests x 2 modes), plus CPU library tests

| test | Q8 weights (tol 3.0) | f32 weights |
|---|---|---|
| model_runs_on_cuda (CUDA vs CPU prefill) | 1.011 | 6.914e-5 (tol 1e-2) |
| cuda_native_cache_matches_cpu_teacher_forced (prompts 1/17/130) | 1.115 / 0.787 / 0.942 | 3.073e-4 / 6.008e-5 / 6.866e-5 (tol 1e-2) |
| cuda_incremental_decode_matches_uncached_reference | 1.064 | 4.196e-5 (tol 1e-3) |
| kvx::cuda_kvcachex_paged_matches_native_cuda (prompts 1/15/16/17/130) | 0.441 / 0.962 / 0.761 / 0.920 / 1.002 | 2.630e-4 / 3.004e-5 / 2.003e-5 / 1.907e-5 / 2.861e-5 (tol 1e-3) |
| kvx::cuda_kvcachex_prefix_reuse_matches_fresh | 0.790 | 2.384e-5 (tol 1e-3) |
| cuda_batched_decode_matches_single_sequence | pass, all tokens equal | pass |
| kvx::cuda_kvcachex_batched_sequences_are_isolated | pass, all tokens equal to native batched | pass |
| cuda_greedy_answer_is_sensible | "The capital of France is Paris." | same |

(Values are max |dlogit| over the teacher-forced steps.)

## Benchmarks (5 measured rounds + 1 warm-up, 64 generated tokens, greedy, EOS ignored)

Single sequence (cache-ab), median decode tok/s (min-max), TTFT and prefill:

| prompt | native contiguous | KVCacheX paged (device storage + paged kernel) |
|---:|---|---|
| 128 | 173.2 (167.6-174.9), TTFT 19.9 ms, prefill 6419 tok/s | 191.5 (187.4-191.9), TTFT 28.4 ms, prefill 4505 tok/s |
| 512 | 176.0 (168.4-176.6), TTFT 71.6 ms, prefill 7155 tok/s | 137.3 (136.5-137.4), TTFT 201.9 ms, prefill 2536 tok/s |
| 1024 | 167.9 (166.1-169.7), TTFT 194.2 ms, prefill 5274 tok/s | 97.6 (97.6-97.7), TTFT 770.4 ms, prefill 1329 tok/s |

KVCacheX paged decode is +11% at 128 tokens, -22% at 512 and -42% at 1024; its prefill is 1.4x,
2.8x and 4.0x slower. The kernel keeps one score per attended position in shared memory and
runs one thread block per (query, head) without split-K, so cost grows with context; the native
path uses cuBLAS. The adapter's "paged-attn ms/tok" counter (~0.27 ms) measures host-side launch
time only: CUDA launches are asynchronous, so it is not the kernel's GPU time.

Multi-sequence (8 requests x 128-token prompts), aggregate decode tok/s (min-max):

| max batch | native contiguous | KVCacheX paged |
|---:|---|---|
| 1 | 172.1 (170-174) | 185.9 (184-187) |
| 2 | 178.2 (178-179) | 221.8 (218-224) |
| 4 | 238.5 (234-239) | 310.1 (307-311) |
| 8 | 292.3 (284-295) | 377.7 (375-379) |

Batch 8 vs 1: 1.70x native, 2.03x KVCacheX. At this short context (<= 192 positions) KVCacheX is
faster at every batch size (+8% to +30%); at long context it is slower (single-sequence table).
Peak GPU memory: recorded by nvidia-smi sampling in the run's benchmark-results.json (in the
Kaggle output tarball), not transcribed here.

STATUS: PASS
