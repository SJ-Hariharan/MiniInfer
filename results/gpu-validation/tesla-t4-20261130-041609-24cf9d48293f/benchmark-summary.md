# MiniInfer CUDA validation: FAIL (Kaggle committed run, Tesla T4, 2026-11-30 04:16, commit 24cf9d4)

Transcribed from the Kaggle version log (notebook2398f46d49, "ran in 2889.3 s"). Tesla T4
(15360 MiB, compute capability 7.5), driver 580.178.04, CUDA 13.0, rustc 1.99.1.

Build: `build-cuda` exit 0 (527.3 s), test binaries exit 0 (423.0 s). Each CUDA test ran alone
with a 900 s timeout.

| test | Q8 weights | f32 weights (CANDLE_DEQUANTIZE_ALL=1) |
|---|---|---|
| cuda_batched_decode_matches_single_sequence | pass (6/6, 9/9, 12/12, 15/15 tokens equal) | pass (same) |
| cuda_greedy_answer_is_sensible | pass ("The capital of France is Paris.") | pass (same) |
| cuda_incremental_decode_matches_uncached_reference | pass, max abs dlogit 1.064 (tol 3) | pass, 4.196e-5 (tol 1e-3) |
| cuda_native_cache_matches_cpu_teacher_forced (prompts 1/17/130) | pass, 1.115 / 0.787 / 0.942 (tol 3) | pass, 3.073e-4 / 6.008e-5 / 6.866e-5 (tol 1e-2) |
| kvx::cuda_kvcachex_batched_sequences_are_isolated | pass (5/5 ... 13/13 tokens equal to native batched) | pass (same) |
| kvx::cuda_kvcachex_paged_matches_native_cuda (prompts 1/15/16/17/130) | pass, 0.441 / 0.962 / 0.761 / 0.920 / 1.002 (tol 3) | pass, 2.630e-4 / 3.004e-5 / 2.003e-5 / 1.907e-5 / 2.861e-5 (tol 1e-3) |
| kvx::cuda_kvcachex_prefix_reuse_matches_fresh | pass, 0.790 (tol 3) | pass, 2.384e-5 (tol 1e-3) |
| model_runs_on_cuda | **timeout (900 s, killed)** | **timeout (900 s, killed)** |

Library unit tests (CPU, same build): pass. Benchmarks: not run (the script skips them after a
correctness failure).

`model_runs_on_cuda` printed its name and nothing else. It was the only CUDA test that never copied
a result to the host; commit 7a30d57 makes it read the logits back and compare them with the CPU.

STATUS: FAIL
