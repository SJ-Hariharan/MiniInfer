# MiniInfer CUDA validation: FAIL (Kaggle, Tesla T4, 2026-11-29 18:01 UTC)

Transcribed from the notebook output; the run directory itself was lost with the Kaggle session.

- Every crate compiled, including Candle 0.11.1's CUDA kernels (nvcc 13.0, sm_75),
  kvx-paged-attention and kvcachex.
- Linking the `mininfer` binary failed after 495.7 s:
  `rust-lld: error: unable to find library -lcuda`.
- Cause: Kaggle mounts the driver's `libcuda.so` in `/usr/local/nvidia/lib64`, which is not on
  the linker path, and the image's CUDA 13.0 toolkit has no `libcuda.so` stub.
- No test, inference or benchmark ran. Fixed in commit 54026d2 (scripts/gpu_validation.py adds
  that directory to LIBRARY_PATH / LD_LIBRARY_PATH).

## Follow-up attempt (same session, commit 54026d2), no status

`build-cuda` then succeeded (link OK, 46.5 s incremental) and all test binaries compiled
(`build-tests-cuda` exit 0 in 396.4 s, including tests/cuda.rs). While `tests/cuda.rs` was running
(Q8 mode, >25 min, no result printed yet) the interactive Kaggle session ended; no test result
was observed. This attempt has no STATUS: it neither passed nor failed a test.

STATUS: FAIL
