# T4 session s22 (Kaggle commit run 383602220, 2026-12-16): CANCELLED after 9.3 h

- **Code:** MiniInfer 9920791 (E50, dirty=0); KVCacheX c949b89 (`kvx/v0.3-kv-formats`, E48).
- **Machine:** Kaggle Tesla T4 ×2, one GPU used (`CUDA_VISIBLE_DEVICES=0`).
- **Command:** `NSYS_MODEL=8b NSYS_PROMPT=32768 NSYS_MAXCTX=32896 NSYS_ARGS=--kv-dtype f16
  KVX_LADDER_CTX="4096 16384 32768 65536" LADDER_CTX=131072 bash scripts/kaggle/gpu_session.sh
  --stages env,setup,build,test,flash2ab,nsys,kvx,kvxladder,int8ladder,ladder --kvx-ref kvx/v0.3-kv-formats`.
- **Outcome:** `kvx` started at 08:17:14 UTC and printed nothing more. It was still running at
  16:51 UTC, when I cancelled the run. `kvxladder`, `int8ladder` and `ladder` never ran.
- **Output after cancelling:** the run page shows "Output 0 B", but the files exist (isolator:
  59,218,188 bytes). They can be read at `https://www.kaggle.com/code/out/383602220?path=s22/<file>`.
  The quotes below come from those files: `test.log`, `kvx.log`, and the KVCacheX step logs.

## Stages

| stage | exit | time | result |
|---|---|---|---|
| env, setup | 0 | 1 s, 32 s | |
| build | 0 | 1100 s | |
| test | **1** | 137 s | `CANDLE_DEQUANTIZE_ALL=0`: 17/18; `cuda_int8_kv_cache_matches_f16_cache` failed (below); the kvx-only reference run passed 3/3. `=1`: 16/18 and 1/3; the two kvx tests failed (below). Everything else passed, including both flash-prefill tests, which run V1 and V2. |
| flash2ab | 0 | 1110 s | Table below. |
| nsys | 0 | 248 s | **Invalid decode attribution** (below). |
| kvx | stalled | ≥ 8.5 h | Every step through `bench-attention` passed: `kernel-gpu-tests` 428 s, including the new f16/int8 tests. `bench-formats` was still checking `llama-3.1-8b L16384 n512` against the CPU reference (below). |

### test: failures (verbatim, `test.log`)

`CANDLE_DEQUANTIZE_ALL=0` (identical in s21, at 93f9ef6):

```
prompt 1 chunk 1: CUDA int8 KV vs f16 KV: max |dlogit| 5.349e0 over 17 steps (tolerance 3); non-finite logits 0; argmax disagreements (step, got, expected, reference margin) [(13, 2683, 3725, 0.05121231)]
test result: FAILED. 17 passed; 1 failed; ... finished in 82.61s
```

E52 shows this is the int8 format's own error at a 1-token prompt with Q8_0 weights, not a kernel
bug. On the CPU, the same codec applied to an f32 cache gives 4.31.

`CANDLE_DEQUANTIZE_ALL=1`:

```
prompt 1: CUDA KVCacheX paged vs CUDA native: max |dlogit| 1.094e-4 over 17 steps (tolerance 0.001)
prompt 15: CUDA KVCacheX paged vs CUDA native: max |dlogit| 1.388e-2 over 17 steps (tolerance 0.001)
CUDA KVCacheX prefix hit vs fresh: max |dlogit| 4.869e-3 over 9 steps (tolerance 0.001); non-finite logits 0; argmax disagreements (step, got, expected, reference margin) []
thread 'kvx::cuda_kvcachex_prefix_reuse_matches_fresh' panicked at tests/cuda.rs:577:5:
failures:
    kvx::cuda_kvcachex_paged_matches_native_cuda
    kvx::cuda_kvcachex_prefix_reuse_matches_fresh
test result: FAILED. 1 passed; 2 failed; 0 ignored; 0 measured; 15 filtered out; finished in 4.65s
```

Cause (E51): E48 also turned KVCacheX's flash prefill on for **f32** pools, so prefill attention
rounds K/V to f16 there. MiniInfer's contiguous f32 cache keeps exact f32 attention. The same-device
bound (1e-3) assumes equal precision. Fixed in MiniInfer by enabling flash only for f16/int8 pools.

### flash2ab (verbatim; prefill tok/s, min-max over 2 ABBA rounds, 8 generated tokens)

```
model ctx v1 tok/s v2 tok/s v2/v1
Llama-3.2-1B-I 4096 4294-4586 4610-4881 1.07
Llama-3.2-1B-I 16384 3250-3621 3853-4050 1.15
Llama-3.2-1B-I 32768 2264-2527 2866-3008 1.23
Llama-3.2-3B-I 4096 1593-1637 1758-1805 1.10
Llama-3.2-3B-I 16384 979-996 1262-1290 1.29
Llama-3.2-3B-I 32768 623-625 888-894 1.43
Meta-Llama-3.1 4096 795-797 876-889 1.11
Meta-Llama-3.1 16384 507-508 697-709 1.39
Meta-Llama-3.1 32768 352-353 558-561 1.59
```

Every one of the 12 run records reported the kernel it ran (`flash_kernel V1` or `V2`, matching
its arm). The v1 and v2 ranges do not overlap at any point. This stage checks throughput only;
the v2 correctness tests are in `test`, whose full outcome is unknown (above).

### kvx: the "hang" was the CPU reference

`logs/bench-formats.log` ends with `llama-3.1-8b L16384 n1: done`. s21's ends one case later. Both
sessions got through the 512-row cases at the same rate, about 0.5 TFLOP of CPU reference work per
hour. `reference::dense_attention` read V one strided column per output element, and the bench
checked all 512 rows against it for six arms. Fixed in KVCacheX b9cb059. The kernels are not
implicated.

### nsys (verbatim head): not usable for decode

```
decode runs found: 2 (of 9 kernel runs); tokens 128
kernels per token: 1265.5
GPU busy per token: 1488.346 ms
  32.0 1019583.6 mi_flash_prefill_f16_d128
 160.0  352167.8 mul_mat_q
  15.8   13626.8 mi_attn_part_vec_d128_g4
  15.8    2747.1 mi_attn_combine
```

`nsys_decode_breakdown.py` took the longest idle-gap-free kernel runs as decode. At a 32K prompt
the prefill runs straight into the decode, so prefill kernels (the 32K flash prefill, the prefill
GEMMs) were counted as decode, and per-token figures were divided by 128 tokens. The script now
splits decode steps on `mi_pos_inc`, which runs once per token. The capture (`decode.sqlite`) is
binary and was not downloaded; s23 re-runs it.
