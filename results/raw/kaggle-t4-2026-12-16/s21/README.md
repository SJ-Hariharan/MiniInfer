# T4 session s21 (Kaggle commit run 383580657, 2026-12-16): CANCELLED after 10.4 h

- **Code:** MiniInfer 93f9ef6 (dirty=0; before E48); KVCacheX ced47d9 (`kvx/v0.3-kv-formats`: fused
  f16/int8 split-K and device write kernels), per `Cargo.lock`.
- **Machine:** Kaggle Tesla T4 ×2, one GPU used. CPU: 4 vCPU Xeon @ 2.00 GHz, 31 GB RAM. Toolchain:
  rustc 1.99.1. Runtime libraries: libnvrtc.so.13, libcublas.so.13.
- **Stages requested:** env, setup, build, test, kvx, int8ladder, kvxquality, kvxladder.
- **Outcome:**
  - build: exit 0 after 1056 s.
  - test: **exit 1** after 125 s. The printed tail shows the `CANDLE_DEQUANTIZE_ALL=1` runs
    passing (`tests/cuda.rs` 18/18; the 3 kvx tests in reference mode 3/3) and env_switches 1/1.
    The failing command was therefore one of the `CANDLE_DEQUANTIZE_ALL=0` runs. Which test failed
    is unknown: the stage log was lost with the output.
  - kvx: started 06:50:03 UTC and printed nothing more for about 10 h. Cancelled at 16:52 UTC. A
    cancelled commit run keeps no output files.
  - int8ladder, kvxquality, kvxladder: never ran.

s20 ran the same `kvx` stage function at KVCacheX 93099f3, and its whole session took 1 h 58 min. So
the hang is in what KVCacheX added after 93099f3: three new GPU tests in
`integrations/candle/paged-attention/tests/kernel_gpu.rs`, and the f16/int8 storage and kernels they
exercise. Both s21 (ced47d9) and s22 (c949b89) hung in this stage. Reading the kernels and the host
code found no cause (E51). KVCacheX 7f56ad8 bounds every validation step (KVX_STEP_TIMEOUT), and
MiniInfer's session runner bounds every stage. The next session records the step that hangs
instead of losing the run.
