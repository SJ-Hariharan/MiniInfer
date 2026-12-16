# T4 session s21 (Kaggle commit run 383580657, 2026-12-16): CANCELLED after 10.4 h

- **Code:** MiniInfer 93f9ef6 (dirty=0; before E48); KVCacheX ced47d9 (`kvx/v0.3-kv-formats`: fused
  f16/int8 split-K and device write kernels), per `Cargo.lock`.
- **Machine:** Kaggle Tesla T4 ×2, one GPU used. CPU: 4 vCPU Xeon @ 2.00 GHz, 31 GB RAM. Toolchain:
  rustc 1.99.1. Runtime libraries: libnvrtc.so.13, libcublas.so.13.
- **Stages requested:** env, setup, build, test, kvx, int8ladder, kvxquality, kvxladder.
- **KVCacheX in the `kvx` stage:** c949b89, the branch tip when the stage fetched it. The MiniInfer
  build itself used ced47d9 (pinned).
- **Output after cancelling:** the page shows 0 B, but the files can be read at
  `https://www.kaggle.com/code/out/383580657?path=s21/<file>`. The quotes below come from them.
- **Outcome:**
  - build: exit 0 after 1056 s.
  - test: **exit 1**. With `CANDLE_DEQUANTIZE_ALL=0`, 17/18:
    `cuda_int8_kv_cache_matches_f16_cache` failed at prompt 1 (max |Δlogit| 5.349 against the fixed
    3.0; one argmax flip at a 0.051 near-tie). Its kvx reference run passed 3/3. With `=1`, 18/18
    and 3/3. env_switches 1/1. The same int8 failure, to the same digits, recurs in s22. E52 traces
    it to the int8-absmax-token-head format.
  - kvx (`kvx.log` and step logs): every step through `bench-attention` passed. That includes
    `kernel-gpu-tests` (439 s, with the three new f16/int8 tests), `cuda-storage-tests`,
    `candle-cuda-tests` and `candle-cuda-real-model`. `bench-formats` had finished
    `llama-3.1-8b L32768 n1` and was in the next 512-row case when I cancelled at 16:52 UTC. The
    cause was the CPU reference's speed, not a GPU hang (s22 README; KVCacheX b9cb059).
  - int8ladder, kvxquality, kvxladder: never ran.
