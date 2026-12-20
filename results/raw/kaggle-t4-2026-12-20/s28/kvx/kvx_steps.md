# KVCacheX GPU validation — Tesla T4 (s28), transcribed from benchmark-summary.md

Status: PASS (mode full). Commit 6064bdb305e76b677f2f4b2046b53eeebced9250.
GPU [0] Tesla T4 cc 7.5, 15360 MiB, driver 580.178.04, driver CUDA 13.0, nvcc 13.0.
Rust: rustc 1.99.1 (58cf8f9c3 2026-10-13); OS: Ubuntu 24.04.4 LTS.

## Steps

| step | kind | exit | time (s) | tests passed / failed / ignored |
|---|---|---:|---:|---|
| environment | setup | 0 | 0 | |
| core-cpu-tests | test | 0 | 58 | 103 / 0 / 0 |
| cuda-storage-tests | test | 0 | 44 | 16 / 0 / 0 |
| kvx-gpu-info | test | 0 | 8 | 0 / 0 / 0 |
| kernel-reference-cpu-tests | test | 0 | 13 | 12 / 0 / 0 |
| kernel-gpu-tests | test | 0 | 111 | 18 / 0 / 0 |
| candle-cpu-tests | test | 0 | 185 | 14 / 0 / 1 |
| candle-cuda-tests | test | 0 | 441 | 8 / 0 / 1 |
| fetch-models | setup | 0 | 1 | |
| candle-cuda-real-model | test | 0 | 3 | 1 / 0 / 0 |
| bench-storage | bench | 0 | 24 | |
| bench-attention | bench | 0 | 135 | |
| bench-formats | bench | 0 | 3430 | |
| build-kvx-candle-cuda | setup | 0 | 0 | |
| bench-e2e-paged-shared-prefix-c1 | bench | 0 | 39 | |
| bench-e2e-paged-shared-prefix-c4 | bench | 0 | 39 | |
| bench-e2e-paged-unique-c1 | bench | 0 | 40 | |
| bench-e2e-paged-unique-c4 | bench | 0 | 41 | |
| bench-e2e-gather-shared-prefix-c1 | bench | 0 | 50 | |
| bench-e2e-gather-shared-prefix-c4 | bench | 0 | 50 | |
| bench-e2e-gather-unique-c1 | bench | 0 | 50 | |
| bench-e2e-gather-unique-c4 | bench | 0 | 50 | |

## Paged-attention numerical agreement (GPU kernel vs f64 CPU reference)

Pass: every element within atol + rtol·|ref| (rtol 1e-4; atol 1e-5·max(1, √(L/256))), no NaN/Inf.

| test | cases | failed | longest context | worst max abs err | worst case |
|---|---:|---:|---:|---:|---|
| beyond_max | 1 | 0 | 10 | 2.98e-08 | h2/kv1 d8 bs16 pos9+1 qx1 |
| formats_long | 18 | 0 | 65537 | 1.49e-08 | h32/kv8 d64 bs16 pos4095+1 qx2_F16 |
| splitk_None_mha_gqa_mqa | 4800 | 0 | 101 | 1.79e-07 | h6/kv3 d100 bs4 pos4+5 qx1 |
| splitk_None_full_prefill | 18 | 0 | 300 | 1.79e-07 | h32/kv8 d128 bs16 pos0+130 qx2 |
| splitk_Some(7)_mha_gqa_mqa | 4800 | 0 | 101 | 1.79e-07 | h6/kv3 d100 bs4 pos4+5 qx1 |
| splitk_Some(7)_full_prefill | 18 | 0 | 300 | 1.79e-07 | h32/kv8 d128 bs16 pos0+130 qx2 |
| flash_prefill | 528 | 0 | 16064 | 3.71e-04 | h32/kv8 d128 bs16 pos0+130 qx2_Some(I8) |
| flash_off_for_decode | 1 | 0 | 1 | 0.00e+00 | h4/kv4 d64 bs1 pos0+1 qx1_F16 |
| full_prefill | 6 | 0 | 300 | 2.83e-07 | h32/kv8 d128 bs16 pos0+130 qx2 |
| long_context | 18 | 0 | 12160 | 2.09e-07 | h8/kv2 d64 bs16 pos12156+3 qx4 |
| mha_gqa_mqa | 1600 | 0 | 101 | 2.53e-07 | h6/kv3 d256 bs1 pos2+1 qx1 |
| edge | 6 | 0 | 42 | 2.38e-06 | large logits |
| shared_prefix | 3 | 0 | 29 | 5.96e-08 | a again |
| splitk_vs_reference | 1618 | 0 | 12160 | 2.55e-07 | h8/kv2 d256 bs4 pos2+5 qx1 |
| splitk_None_long | 18 | 0 | 12160 | 3.73e-08 | h8/kv2 d64 bs16 pos997+3 qx4 |
| splitk_Some(512)_long | 18 | 0 | 12160 | 4.52e-08 | h8/kv2 d64 bs16 pos997+3 qx4 |
| splitk_beyond_reference_limit | 9 | 0 | 65537 | 7.45e-09 | h15/kv5 d64 bs16 pos12160+1 qx2 |
| splitk_Some(1)_mha_gqa_mqa | 1600 | 0 | 101 | 1.79e-07 | h6/kv3 d160 bs1 pos3+5 qx1 |
| splitk_Some(1)_full_prefill | 6 | 0 | 300 | 2.09e-07 | h8/kv1 d128 bs32 pos0+100 qx2 |
| splitk_Some(64)_mha_gqa_mqa | 1600 | 0 | 101 | 1.79e-07 | h6/kv3 d100 bs4 pos4+5 qx1 |
| splitk_Some(64)_full_prefill | 6 | 0 | 300 | 1.79e-07 | h32/kv8 d128 bs16 pos0+130 qx2 |

## Real model (stories15M, f32)

max_abs_logit_diff: kvx_cuda_vs_native_cuda 1.21593475e-05, kvx_cuda_vs_native_cpu 4.196167e-05,
kvx_cuda_vs_kvx_cpu 4.196167e-05. Greedy tokens equal over 64 steps: native_cuda 64, native_cpu 64, kvx_cpu 64.

## Benchmark C — end-to-end Candle integration (stories15M, f32, batch 1 per forward)

Baseline candle-native is Candle's llama2.c example cache (Tensor::cat, unfused attention); a gain mostly
reflects kernel fusion on a launch-bound 15M model, not paging. Median over repetitions (IQR).

| run | arm | tok/s (IQR) | ITL p50 ms | TTFT p50 ms | prompt computed / cached | KV peak / alloc (MiB) | outputs = native |
|---|---|---|---:|---:|---|---|---|
| gather_shared-prefix_c1 | candle-native | 331.2 (1.9) | 2.894 | 1166.6 | 1388 / 0 | 1.78 / 1.78 | yes |
| gather_shared-prefix_c1 | kvcachex | 305.2 (2.4) | 3.152 | 1262.8 | 1388 / 0 | 1.90 / 3.80 | yes |
| gather_shared-prefix_c1 | kvcachex-prefix | 307.5 (7.8) | 3.176 | 1261.5 | 428 / 960 | 1.90 / 3.80 | yes |
| gather_shared-prefix_c4 | candle-native | 332.0 (2.1) | 11.659 | 1164.2 | 1388 / 0 | 7.05 / 7.05 | yes |
| gather_shared-prefix_c4 | kvcachex | 310.8 (8.9) | 12.521 | 1245.0 | 1388 / 0 | 7.59 / 9.49 | yes |
| gather_shared-prefix_c4 | kvcachex-prefix | 313.6 (3.6) | 12.515 | 1226.8 | 300 / 1088 | 5.06 / 9.49 | yes |
| gather_unique_c1 | candle-native | 331.4 (0.6) | 2.898 | 1160.7 | 1586 / 0 | 1.95 / 1.95 | yes |
| gather_unique_c1 | kvcachex | 301.5 (3.6) | 3.186 | 1280.0 | 1586 / 0 | 2.11 / 4.22 | yes |
| gather_unique_c4 | candle-native | 331.1 (2.8) | 11.705 | 1155.9 | 1586 / 0 | 7.71 / 7.71 | yes |
| gather_unique_c4 | kvcachex | 304.1 (4.6) | 12.667 | 1257.7 | 1586 / 0 | 8.44 / 10.55 | yes |
| paged_shared-prefix_c1 | candle-native | 333.6 (5.8) | 2.879 | 1155.8 | 1388 / 0 | 1.78 / 1.78 | yes |
| paged_shared-prefix_c1 | kvcachex | 436.1 (2.6) | 2.199 | 885.3 | 1388 / 0 | 1.90 / 3.80 | yes |
| paged_shared-prefix_c1 | kvcachex-prefix | 445.6 (12.2) | 2.192 | 865.9 | 428 / 960 | 1.90 / 3.80 | yes |
| paged_shared-prefix_c4 | candle-native | 330.1 (3.0) | 11.802 | 1169.1 | 1388 / 0 | 7.05 / 7.05 | yes |
| paged_shared-prefix_c4 | kvcachex | 429.6 (1.1) | 8.895 | 897.0 | 1388 / 0 | 7.59 / 9.49 | yes |
| paged_shared-prefix_c4 | kvcachex-prefix | 441.1 (5.7) | 8.896 | 877.3 | 300 / 1088 | 5.06 / 9.49 | yes |
| paged_unique_c1 | candle-native | 332.5 (3.1) | 2.875 | 1158.0 | 1586 / 0 | 1.95 / 1.95 | yes |
| paged_unique_c1 | kvcachex | 431.9 (2.1) | 2.196 | 895.3 | 1586 / 0 | 2.11 / 4.22 | yes |
| paged_unique_c4 | candle-native | 325.5 (1.2) | 11.722 | 1198.5 | 1586 / 0 | 7.71 / 7.71 | yes |
| paged_unique_c4 | kvcachex | 427.5 (3.2) | 8.749 | 909.6 | 1586 / 0 | 8.44 / 10.55 | yes |

kvcachex / native tok/s: gather 0.921 / 0.936 / 0.910 / 0.918; paged 1.307 / 1.301 / 1.299 / 1.313
(shared-prefix c1, c4, unique c1, c4). The gather unique kvcachex-prefix rows (299.1, 307.1 tok/s) and
paged unique kvcachex-prefix rows (429.4, 426.3) match their kvcachex rows (no shared prefix to reuse).
Benchmarks A (storage) and B (attention paging overhead) are in the Kaggle output only.
