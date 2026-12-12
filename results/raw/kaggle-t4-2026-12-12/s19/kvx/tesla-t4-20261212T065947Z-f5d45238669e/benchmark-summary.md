# KVCacheX GPU validation — Tesla T4

**Status: PASS** (mode `full`). Commit `f5d45238669e4f2d585aa1265324fd56cdb15386`.

## Environment

| GPU | cc | memory (MiB) | driver | driver CUDA | toolkit (nvcc) |
|---|---|---:|---|---|---|
| [0] Tesla T4 | 7.5 | 15360 | 580.178.04 | 13.0 | 13.0 |
| [1] Tesla T4 | 7.5 | 15360 | 580.178.04 | 13.0 | 13.0 |

Rust: `rustc 1.99.1 (58cf8f9c3 2026-10-13)`; OS: `"Ubuntu 24.04.4 LTS"`. Each GPU is listed separately; results below are for the selected device only.


## Steps

| step | kind | exit | time (s) | tests passed / failed / ignored |
|---|---|---:|---:|---|
| environment | setup | 0 | 0 |  |
| core-cpu-tests | test | 0 | 61 | 103 / 0 / 0 |
| cuda-storage-tests | test | 0 | 44 | 16 / 0 / 0 |
| kvx-gpu-info | test | 0 | 8 | 0 / 0 / 0 |
| kernel-reference-cpu-tests | test | 0 | 13 | 10 / 0 / 0 |
| kernel-gpu-tests | test | 0 | 19 | 14 / 0 / 0 |
| candle-cpu-tests | test | 0 | 190 | 14 / 0 / 1 |
| candle-cuda-tests | test | 0 | 444 | 8 / 0 / 1 |
| fetch-models | setup | 0 | 0 |  |
| candle-cuda-real-model | test | 0 | 4 | 1 / 0 / 0 |
| bench-storage | bench | 0 | 24 |  |
| bench-attention | bench | 0 | 144 |  |
| build-kvx-candle-cuda | setup | 0 | 0 |  |
| bench-e2e-paged-shared-prefix-c1 | bench | 0 | 41 |  |
| bench-e2e-paged-shared-prefix-c4 | bench | 0 | 40 |  |
| bench-e2e-paged-unique-c1 | bench | 0 | 41 |  |
| bench-e2e-paged-unique-c4 | bench | 0 | 42 |  |
| bench-e2e-gather-shared-prefix-c1 | bench | 0 | 52 |  |
| bench-e2e-gather-shared-prefix-c4 | bench | 0 | 52 |  |
| bench-e2e-gather-unique-c1 | bench | 0 | 53 |  |
| bench-e2e-gather-unique-c4 | bench | 0 | 53 |  |

## Paged-attention numerical agreement (GPU kernel vs f64 CPU reference)

Pass: every element within `atol + rtol·|ref|` (rtol 1e-4; atol 1e-5·max(1, √(L/256))), no NaN/Inf.

| test | cases | failed | longest context | worst max abs err | worst case |
|---|---:|---:|---:|---:|---|
| beyond_max | 1 | 0 | 10 | 2.98e-08 | h2/kv1 d8 bs16 pos9+1 qx1 |
| full_prefill | 6 | 0 | 300 | 2.83e-07 | h32/kv8 d128 bs16 pos0+130 qx2 |
| long_context | 18 | 0 | 12160 | 2.09e-07 | h8/kv2 d64 bs16 pos12156+3 qx4 |
| mha_gqa_mqa | 1600 | 0 | 101 | 2.53e-07 | h6/kv3 d256 bs1 pos2+1 qx1 |
| edge | 6 | 0 | 42 | 2.38e-06 | large logits |
| shared_prefix | 3 | 0 | 29 | 5.96e-08 | a again |
| splitk_vs_reference | 1618 | 0 | 12160 | 2.55e-07 | h8/kv2 d256 bs4 pos2+5 qx1 |
| splitk_None_long | 18 | 0 | 12160 | 3.73e-08 | h8/kv2 d64 bs16 pos997+3 qx4 |
| splitk_Some(512)_long | 18 | 0 | 12160 | 4.52e-08 | h8/kv2 d64 bs16 pos997+3 qx4 |
| splitk_beyond_reference_limit | 9 | 0 | 65537 | 7.45e-09 | h15/kv5 d64 bs16 pos12160+1 qx2 |
| splitk_None_mha_gqa_mqa | 1600 | 0 | 101 | 1.79e-07 | h6/kv3 d100 bs4 pos4+5 qx1 |
| splitk_None_full_prefill | 6 | 0 | 300 | 1.79e-07 | h32/kv8 d128 bs16 pos0+130 qx2 |
| splitk_Some(1)_mha_gqa_mqa | 1600 | 0 | 101 | 1.79e-07 | h6/kv3 d160 bs1 pos3+5 qx1 |
| splitk_Some(1)_full_prefill | 6 | 0 | 300 | 2.09e-07 | h8/kv1 d128 bs32 pos0+100 qx2 |
| splitk_Some(7)_mha_gqa_mqa | 1600 | 0 | 101 | 1.79e-07 | h6/kv3 d100 bs4 pos4+5 qx1 |
| splitk_Some(7)_full_prefill | 6 | 0 | 300 | 1.79e-07 | h32/kv8 d128 bs16 pos0+130 qx2 |
| splitk_Some(64)_mha_gqa_mqa | 1600 | 0 | 101 | 1.79e-07 | h6/kv3 d100 bs4 pos4+5 qx1 |
| splitk_Some(64)_full_prefill | 6 | 0 | 300 | 1.79e-07 | h32/kv8 d128 bs16 pos0+130 qx2 |

## Real model (stories15M, f32)

```json
{
 "model": "stories15M",
 "precision": "f32",
 "prompt_tokens": 21,
 "steps": 64,
 "max_abs_logit_diff": {
  "kvx_cuda_vs_native_cuda": 1.21593475e-05,
  "kvx_cuda_vs_native_cpu": 4.196167e-05,
  "kvx_cuda_vs_kvx_cpu": 4.196167e-05
 },
 "greedy_tokens_equal": {
  "native_cuda": 64,
  "native_cpu": 64,
  "kvx_cpu": 64
 }
}
```

## Benchmark A — storage transfers (wall clock incl. stream sync)

llama-3-8b f32 layout, block size 16, 64 blocks, 5 rounds × 200 reps. Median / IQR of per-round medians.

| backend | operation | movement | bytes | median µs | IQR µs | GB/s |
|---|---|---|---:|---:|---:|---:|
| cuda | write_1_slot | H2D | 8192 | 10.37 | 0.19 | 0.79 |
| cuda | write_block_plane | H2D | 131072 | 44.33 | 0.80 | 2.96 |
| cuda | read_1_slot | D2H | 8192 | 16.82 | 0.08 | 0.49 |
| cuda | read_block_plane | D2H | 131072 | 53.11 | 1.36 | 2.47 |
| cuda | copy_block_cow | D2D | 4194304 | 44.33 | 0.17 | 94.62 |
| cuda | device_write_1_slot | D2D | 8192 | 11.23 | 0.12 | 0.73 |
| cuda | device_write_block_plane | D2D | 131072 | 11.18 | 0.11 | 11.72 |
| cuda | device_gather_1_slot | D2D | 8192 | 11.11 | 0.16 | 0.74 |
| cuda | device_gather_block_plane | D2D | 131072 | 11.59 | 0.07 | 11.31 |
| cuda | alloc_zeroed_pool_and_free | device alloc | 268435456 | 198199.38 | 830.27 | 1.35 |
| cpu | write_1_slot | host memcpy | 8192 | 0.36 | 0.04 | 22.76 |
| cpu | write_block_plane | host memcpy | 131072 | 7.72 | 0.11 | 16.98 |
| cpu | read_1_slot | host memcpy | 8192 | 0.23 | 0.03 | 35.93 |
| cpu | read_block_plane | host memcpy | 131072 | 10.57 | 0.27 | 12.41 |
| cpu | copy_block_cow | host memcpy | 4194304 | 748.46 | 10.61 | 5.60 |

## Benchmark B — attention kernel (CUDA events)

Same kernel, same data; `contiguous` = one block holding the whole context (dense layout). Ratio > 1 means the paged layout is slower than the dense layout. This isolates paging overhead; it is **not** a comparison with an optimised dense kernel.

| heads/kv | d | L | q | scattered µs (IQR) | sequential µs (IQR) | contiguous µs (IQR) | scattered / contiguous |
|---|---:|---:|---:|---:|---:|---:|---:|
| 32/32 | 64 | 128 | 1 | 15.77 (0.00) | 15.77 (0.00) | 15.87 (0.03) | 0.994 |
| 32/32 | 64 | 512 | 1 | 55.34 (0.62) | 54.98 (1.01) | 55.42 (0.75) | 0.999 |
| 32/32 | 64 | 1024 | 1 | 102.86 (1.79) | 103.01 (1.35) | 103.48 (1.08) | 0.994 |
| 32/32 | 64 | 2048 | 1 | 196.38 (2.94) | 198.41 (2.23) | 203.74 (3.81) | 0.964 |
| 32/32 | 64 | 4096 | 1 | 384.82 (4.42) | 405.71 (15.40) | 419.11 (19.33) | 0.918 |
| 32/32 | 64 | 8192 | 1 | 789.17 (8.51) | 858.54 (20.83) | 857.46 (13.49) | 0.920 |
| 32/32 | 64 | 12160 | 1 | 1223.74 (11.93) | 1271.43 (2.82) | 1258.47 (24.15) | 0.972 |
| 32/32 | 64 | 32768 | 1 | 3429.81 (2.70) | 3410.08 (5.82) | 3408.04 (36.48) | 1.006 |
| 32/32 | 128 | 128 | 1 | 20.28 (0.04) | 19.77 (0.04) | 20.28 (0.04) | 1.000 |
| 32/32 | 128 | 512 | 1 | 81.18 (0.60) | 80.61 (0.47) | 81.30 (0.64) | 0.999 |
| 32/32 | 128 | 1024 | 1 | 152.90 (1.35) | 152.85 (1.33) | 151.70 (0.98) | 1.008 |
| 32/32 | 128 | 2048 | 1 | 292.83 (0.77) | 296.86 (1.40) | 303.75 (2.25) | 0.964 |
| 32/32 | 128 | 4096 | 1 | 582.56 (0.95) | 597.44 (2.64) | 602.27 (5.02) | 0.967 |
| 32/32 | 128 | 8192 | 1 | 1181.48 (3.14) | 1196.65 (4.36) | 1192.45 (3.12) | 0.991 |
| 32/32 | 128 | 12160 | 1 | 1773.03 (5.72) | 1780.40 (8.47) | 1782.51 (5.89) | 0.995 |
| 32/32 | 128 | 32768 | 1 | 4845.83 (19.87) | 4816.73 (13.11) | 4800.24 (17.70) | 1.009 |
| 32/8 | 64 | 128 | 1 | 25.98 (0.01) | 26.01 (0.03) | 25.91 (0.01) | 1.003 |
| 32/8 | 64 | 512 | 1 | 28.15 (0.03) | 28.30 (0.01) | 28.22 (0.01) | 0.998 |
| 32/8 | 64 | 1024 | 1 | 56.58 (0.08) | 56.63 (0.11) | 57.71 (0.03) | 0.980 |
| 32/8 | 64 | 2048 | 1 | 92.00 (0.99) | 91.87 (0.45) | 91.46 (0.61) | 1.006 |
| 32/8 | 64 | 4096 | 1 | 174.14 (1.55) | 177.19 (2.98) | 186.45 (9.84) | 0.934 |
| 32/8 | 64 | 8192 | 1 | 335.35 (4.44) | 388.28 (10.49) | 462.60 (39.73) | 0.725 |
| 32/8 | 64 | 12160 | 1 | 487.26 (5.33) | 597.15 (10.23) | 616.41 (3.69) | 0.790 |
| 32/8 | 64 | 32768 | 1 | 1554.35 (6.41) | 1564.82 (11.27) | 1570.11 (22.50) | 0.990 |
| 32/8 | 128 | 128 | 1 | 28.88 (1.32) | 28.88 (1.26) | 28.88 (1.08) | 1.000 |
| 32/8 | 128 | 512 | 1 | 35.43 (0.34) | 34.17 (0.36) | 35.96 (0.42) | 0.985 |
| 32/8 | 128 | 1024 | 1 | 69.92 (0.60) | 69.11 (0.49) | 69.40 (0.49) | 1.007 |
| 32/8 | 128 | 2048 | 1 | 107.56 (0.72) | 107.09 (1.15) | 107.31 (1.26) | 1.002 |
| 32/8 | 128 | 4096 | 1 | 192.65 (1.28) | 199.79 (8.48) | 212.91 (13.62) | 0.905 |
| 32/8 | 128 | 8192 | 1 | 367.74 (8.62) | 434.86 (9.39) | 500.17 (37.37) | 0.735 |
| 32/8 | 128 | 12160 | 1 | 567.60 (19.37) | 722.04 (132.49) | 719.70 (13.60) | 0.789 |
| 32/8 | 128 | 32768 | 1 | 1830.46 (13.75) | 1821.41 (14.40) | 1835.59 (17.88) | 0.997 |
| 32/1 | 64 | 128 | 1 | 26.92 (0.93) | 26.95 (0.81) | 26.92 (0.90) | 1.000 |
| 32/1 | 64 | 512 | 1 | 28.51 (0.19) | 28.50 (0.16) | 28.51 (0.19) | 1.000 |
| 32/1 | 64 | 1024 | 1 | 51.74 (0.38) | 51.71 (0.59) | 51.55 (0.52) | 1.004 |
| 32/1 | 64 | 2048 | 1 | 81.65 (1.12) | 81.67 (0.60) | 81.45 (0.57) | 1.003 |
| 32/1 | 64 | 4096 | 1 | 152.18 (0.68) | 151.65 (1.22) | 151.43 (4.55) | 1.005 |
| 32/1 | 64 | 8192 | 1 | 310.68 (2.60) | 316.63 (3.74) | 340.38 (11.20) | 0.913 |
| 32/1 | 64 | 12160 | 1 | 467.76 (5.95) | 513.84 (2.03) | 525.11 (8.91) | 0.891 |
| 32/1 | 64 | 32768 | 1 | 1379.25 (4.01) | 1390.80 (11.78) | 1389.77 (7.59) | 0.992 |
| 32/1 | 128 | 128 | 1 | 29.16 (1.81) | 29.15 (1.50) | 29.16 (1.37) | 1.000 |
| 32/1 | 128 | 512 | 1 | 30.38 (0.12) | 30.43 (0.15) | 30.40 (0.11) | 0.999 |
| 32/1 | 128 | 1024 | 1 | 56.12 (0.58) | 55.90 (0.59) | 55.74 (0.42) | 1.007 |
| 32/1 | 128 | 2048 | 1 | 85.68 (0.33) | 85.44 (0.53) | 85.20 (1.26) | 1.006 |
| 32/1 | 128 | 4096 | 1 | 167.66 (1.30) | 168.92 (5.01) | 176.91 (4.90) | 0.948 |
| 32/1 | 128 | 8192 | 1 | 323.17 (6.12) | 363.83 (3.81) | 387.70 (17.50) | 0.834 |
| 32/1 | 128 | 12160 | 1 | 486.75 (9.10) | 567.91 (6.00) | 576.56 (3.86) | 0.844 |
| 32/1 | 128 | 32768 | 1 | 1493.64 (9.74) | 1497.99 (7.70) | 1492.30 (7.34) | 1.001 |
| 15/5 | 64 | 513 | 1 | 24.31 (1.44) | 24.22 (1.30) | 23.77 (1.21) | 1.023 |
| 15/5 | 64 | 1025 | 1 | 25.73 (0.19) | 25.71 (0.18) | 25.72 (0.04) | 1.000 |
| 15/5 | 64 | 1985 | 1 | 54.94 (0.51) | 55.12 (0.19) | 54.83 (0.29) | 1.002 |
| 15/5 | 64 | 4096 | 1 | 97.53 (0.52) | 97.24 (0.64) | 96.72 (1.34) | 1.008 |
| 15/5 | 64 | 8192 | 1 | 182.37 (1.36) | 182.31 (8.16) | 196.73 (15.21) | 0.927 |
| 15/5 | 64 | 16384 | 1 | 468.47 (13.00) | 467.46 (14.45) | 473.57 (10.00) | 0.989 |
| 32/8 | 64 | 513 | 1 | 29.81 (2.24) | 29.65 (1.93) | 29.50 (1.26) | 1.011 |
| 32/8 | 64 | 1025 | 1 | 59.24 (0.81) | 58.32 (1.01) | 59.04 (0.61) | 1.003 |
| 32/8 | 64 | 1985 | 1 | 89.68 (2.65) | 90.85 (1.62) | 90.58 (0.82) | 0.990 |
| 32/8 | 64 | 16384 | 1 | 853.85 (27.49) | 842.47 (26.06) | 848.21 (11.53) | 1.007 |
| 32/8 | 128 | 512 | 16 | 331.52 (3.48) | 345.69 (3.50) | 360.45 (7.87) | 0.920 |
| 32/8 | 128 | 2048 | 16 | 1453.19 (5.82) | 1420.99 (6.01) | 1413.75 (4.71) | 1.028 |

## Benchmark C — end-to-end Candle integration (stories15M, f32, batch 1 per forward)

Closed-loop interleaved workload; median over repetitions (IQR in parentheses). The baseline `candle-native` is Candle's llama2.c example cache (`Tensor::cat`, unfused attention): a gain here mostly reflects kernel fusion on a launch-bound 15M model, not paging. Memory columns are block bookkeeping, not measured device memory.

| run | arm | tok/s (IQR) | ITL p50 ms | TTFT p50 ms (queue-incl.) | prompt computed / cached | KV peak / alloc (MiB) | outputs = native |
|---|---|---:|---:|---:|---|---|:---:|
| gather_shared-prefix_c1 | candle-native | 323.3 (3.6) | 3.001 | 1195.1 | 1388 / 0 | 1.78 / 1.78 | yes |
| gather_shared-prefix_c1 | kvcachex | 289.7 (1.5) | 3.333 | 1328.7 | 1388 / 0 | 1.90 / 3.80 | yes |
| gather_shared-prefix_c1 | kvcachex-prefix | 294.9 (6.2) | 3.335 | 1304.2 | 428 / 960 | 1.90 / 3.80 | yes |
| gather_shared-prefix_c1 | kvcachex / native tok/s | 0.896× | | | | | |
| gather_shared-prefix_c4 | candle-native | 319.5 (1.5) | 12.140 | 1206.6 | 1388 / 0 | 7.05 / 7.05 | yes |
| gather_shared-prefix_c4 | kvcachex | 295.4 (1.8) | 13.166 | 1307.0 | 1388 / 0 | 7.59 / 9.49 | yes |
| gather_shared-prefix_c4 | kvcachex-prefix | 300.6 (1.6) | 13.175 | 1287.3 | 300 / 1088 | 5.06 / 9.49 | yes |
| gather_shared-prefix_c4 | kvcachex / native tok/s | 0.925× | | | | | |
| gather_unique_c1 | candle-native | 320.3 (2.2) | 2.999 | 1202.6 | 1586 / 0 | 1.95 / 1.95 | yes |
| gather_unique_c1 | kvcachex | 288.6 (4.0) | 3.328 | 1328.0 | 1586 / 0 | 2.11 / 4.22 | yes |
| gather_unique_c1 | kvcachex-prefix | 291.5 (3.1) | 3.314 | 1323.1 | 1586 / 0 | 2.11 / 4.22 | yes |
| gather_unique_c1 | kvcachex / native tok/s | 0.901× | | | | | |
| gather_unique_c4 | candle-native | 313.4 (2.1) | 12.187 | 1238.6 | 1586 / 0 | 7.71 / 7.71 | yes |
| gather_unique_c4 | kvcachex | 289.0 (5.4) | 13.243 | 1332.7 | 1586 / 0 | 8.44 / 10.55 | yes |
| gather_unique_c4 | kvcachex-prefix | 287.7 (4.0) | 13.287 | 1353.5 | 1586 / 0 | 8.44 / 10.55 | yes |
| gather_unique_c4 | kvcachex / native tok/s | 0.922× | | | | | |
| paged_shared-prefix_c1 | candle-native | 323.1 (1.4) | 2.992 | 1193.5 | 1388 / 0 | 1.78 / 1.78 | yes |
| paged_shared-prefix_c1 | kvcachex | 422.1 (2.4) | 2.257 | 914.7 | 1388 / 0 | 1.90 / 3.80 | yes |
| paged_shared-prefix_c1 | kvcachex-prefix | 423.2 (7.7) | 2.305 | 910.0 | 428 / 960 | 1.90 / 3.80 | yes |
| paged_shared-prefix_c1 | kvcachex / native tok/s | 1.306× | | | | | |
| paged_shared-prefix_c4 | candle-native | 323.4 (4.3) | 11.966 | 1191.5 | 1388 / 0 | 7.05 / 7.05 | yes |
| paged_shared-prefix_c4 | kvcachex | 419.8 (3.9) | 9.088 | 916.8 | 1388 / 0 | 7.59 / 9.49 | yes |
| paged_shared-prefix_c4 | kvcachex-prefix | 435.2 (0.5) | 9.032 | 889.5 | 300 / 1088 | 5.06 / 9.49 | yes |
| paged_shared-prefix_c4 | kvcachex / native tok/s | 1.298× | | | | | |
| paged_unique_c1 | candle-native | 313.5 (2.3) | 3.061 | 1235.8 | 1586 / 0 | 1.95 / 1.95 | yes |
| paged_unique_c1 | kvcachex | 410.2 (4.8) | 2.319 | 941.0 | 1586 / 0 | 2.11 / 4.22 | yes |
| paged_unique_c1 | kvcachex-prefix | 406.9 (2.9) | 2.353 | 951.3 | 1586 / 0 | 2.11 / 4.22 | yes |
| paged_unique_c1 | kvcachex / native tok/s | 1.309× | | | | | |
| paged_unique_c4 | candle-native | 311.2 (5.6) | 12.264 | 1241.9 | 1586 / 0 | 7.71 / 7.71 | yes |
| paged_unique_c4 | kvcachex | 411.9 (3.1) | 9.158 | 948.6 | 1586 / 0 | 8.44 / 10.55 | yes |
| paged_unique_c4 | kvcachex-prefix | 407.2 (2.4) | 9.224 | 953.0 | 1586 / 0 | 8.44 / 10.55 | yes |
| paged_unique_c4 | kvcachex / native tok/s | 1.324× | | | | | |

Raw data: `benchmark-raw.json`, `bench/`, `kernel-accuracy.jsonl`, `logs/`. One session on one GPU is one data point; compare across sessions before drawing conclusions.
