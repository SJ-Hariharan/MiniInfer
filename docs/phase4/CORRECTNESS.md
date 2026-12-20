# Phase IV correctness record

Rule: tolerances are fixed before a run and never loosened to pass; a failing case is recorded here
with its record path, not removed.

## Findings (validity)
| id | date | finding | impact | fix |
|---|---|---|---|---|
| C-1 | 2026-12-21 | `mininfer perplexity` ignored `--cache`: it always built the contiguous cache. `gpu_session.sh` stage `kvxquality` ran "kvcachex f16/int8" arms that therefore measured the contiguous cache. | No published claim used those arms (grep of docs: none). Any KVCacheX-pool quality claim before this fix is unsupported. | `perplexity` builds the `--cache` cache per chunk (`eval::perplexity_with`); output line and JSON record the cache. GPU test `cuda_kvcachex_perplexity_uses_the_pool`. CPU check: SmolLM2-360M, ctx 256 × 3 chunks: contiguous 74.4447 = kvcachex 74.4447 (pool path slower, 6.9 vs 5.1 s, i.e. it ran). |

## Local (no GPU) verification, 2026-12-21
| check | result |
|---|---|
| KVCacheX paged-attention unit tests (plan layout, short page list, bad ids) | 12/12 pass |
| KVCacheX clippy `-D warnings` (standalone, gpu-tests, all targets), core workspace tests | clean / 0 failed |
| Batched kernels, CPU emulation (`emu/emu_batch.cpp`), run 1 | 111/111 valid cases ok; worst err/mag vs f64: f32 2.72e-5, f16 3.52e-6, i8 2.25e-5; vs single-seq kernel 2.63e-5 / 1.14e-5 / 1.88e-5 (3 invalid test-case entries fixed, not kernel errors) |
| Batched kernels, CPU emulation, run 2 (adds seq-fastest order on ~half the cases; kernel sha256 6d25e8aa…) | 114/114 ok; worst err/mag vs f64: f32 1.79e-5, f16 2.92e-6, i8 2.87e-5; vs single-seq 2.65e-5 / 1.4e-6 / 2.79e-5 (KVCacheX emu/emulation-2026-12-21-batch.txt) |
| MiniInfer clippy `-D warnings`: default, `kvcachex`, `kvcachex-cuda` (stand-in nvcc type-check) | clean |
| MiniInfer CPU tests (`--features kvcachex --release`) | 75 passed, 0 failed |
| CI: KVCacheX `kvx/v0.4-batched` f36d8ee ci + cuda-compile (nvcc compute_60/75/80/90) | green |

## GPU (T4) — fixed acceptance before s29
* KVCacheX `tests/batch_gpu.rs`: batched writes bit-identical to single-sequence writes (pool
  snapshot); batched decode within 1e-4 + 1e-4·|x| of single-sequence decode for f32/f16/int8,
  shared pages, 8K shared prefix, 33000-length; stale plan rejected.
* MiniInfer `cuda_kvcachex_batched_decode_matches_per_sequence`: logits within `same_device_tol()`
  for f32/f16/int8 pools, prompts across block boundaries + a fork; launch counters exact; both
  `CANDLE_DEQUANTIZE_ALL` modes.
* Concurrent bench: batched-arm tokens equal per-seq-arm tokens (exact in f32; near-tie policy for
  f16/int8 — a divergence is accepted only where the per-seq top-2 logit gap is below the tolerance).

Results: pending s29 (run 385660123).
