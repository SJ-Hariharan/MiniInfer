# s35: Kaggle Tesla T4, 2026-12-22/23

`KVX_VALIDATION=--quick scripts/kaggle/gpu_session.sh --stages env,setup,build,test,kvx`, MiniInfer `561fc23`, KVCacheX `16aed11`: the GPU tests of the code after the last
audit fixes. The full output is saved with version 12 of the Kaggle notebook. `test.log` was read through the notebook's page (without the download progress
at its start).

| what | result |
|---|---|
| MiniInfer, quantized weights | 25 of 25; with KVCacheX's reference kernels 6 of 6 |
| MiniInfer, `f32` weights | 24 of 25; with KVCacheX's reference kernels 6 of 6 |
| KVCacheX validation (`--quick`) | PASS, [record](https://github.com/SJ-Hariharan/KVCacheX/tree/kvx/v0.5-exact/results/gpu-validation/tesla-t4-20261222T232835Z-16aed112f050) |

- The one failure is the known one: batched decode over `f16` K/V differs from single sequences by up to 4.49e-3 (bound 1e-3). Every number equals s33 and s32. No most likely token
  differed in the sequence that the test checks before it stops.
- `cuda_kvcachex_perplexity_uses_the_pool`, which failed in s33, passes with its new bound in every mode. The log does not show the measured noise (the test prints it only when it fails).
