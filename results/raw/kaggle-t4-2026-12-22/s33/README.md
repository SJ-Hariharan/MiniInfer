# s33: Kaggle Tesla T4, 2026-12-22

`scripts/kaggle/gpu_session.sh --stages env,setup,build,test,kvxbatch,kvx,probe`, MiniInfer `41ba0d8`, KVCacheX `926ffd7`. The first GPU run after the CPU kernels,
the int8 rule for tiny vectors and the write path of KVCacheX changed. The full output (73 files) is saved with version 10 of the Kaggle notebook; its
archive has SHA-256 `616cc55e5b070c9f50d089a352d13dedd6fa7628f792ae8c4cb3182336b0664a`. The files here were read through the notebook's page: `test.log` (without
the download progress at its start), `kvx.log`, the end of `kvxbatch.log`, and the end of the session log with the probe table.

| what | result |
|---|---|
| MiniInfer, quantized weights, default kernels | 25 of 25 tests pass |
| MiniInfer, quantized weights, KVCacheX reference kernels | 5 of 6. `cuda_kvcachex_perplexity_uses_the_pool` fails: 1.5514 in blocks, 1.5557 in the contiguous cache (0.28%, bound 0.1%). This was its first run in this mode |
| MiniInfer, `f32` weights, default kernels | 24 of 25. The known failure: batched decode over `f16` K/V differs from single sequences by up to 4.49e-3, bound 1e-3 |
| MiniInfer, `f32` weights, KVCacheX reference kernels | 6 of 6 |
| KVCacheX validation | every test step passes: storage, kernels, batched kernels, Candle, a real model |
| KVCacheX benchmarks | storage and attention ran; the format benchmark hit its 2400 s limit, and the stage's limit cut the batch benchmark, which ran in full in stage `kvxbatch` |

- **The `f16` failure is unchanged.** Every difference in `test.log` equals the one of s32 (2026-12-21). Compared with `f32` K/V, batched and single decoding are
  about equally far off (at most 1.70e-2 and 1.65e-2).
- **The perplexity failure** is not a sign of wrong K/V: with `f32` weights the same comparison agrees within 0.1%. With quantized weights, tiny differences between
  kernels are amplified. The test assumed otherwise. Its bound is now twice the change that the contiguous cache itself shows between chunk sizes (561fc23; written before
  the next run, s35).
- **Speed** (`probe_and_summary.txt`): 263 / 229 tok/s decode at 128 / 1024 tokens on SmolLM2-360M with the default settings; 250 / 221 in s18 (2026-12-11). Different
  sessions: this shows no regression, not a gain.
