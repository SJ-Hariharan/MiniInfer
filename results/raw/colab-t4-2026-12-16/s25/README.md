# T4 session s25 (Google Colab, T4 High-RAM, 2026-12-16/17)

- **Machine:** Colab Tesla T4 (15,360 MiB, driver 580.82.07); 8 vCPU, 50 GB RAM (High-RAM).
- **Code:** MiniInfer 31775d7 (`eng/v0.4-longctx`, dirty=0; E53 `auto` grid, E54 norms in
  Candle's order, E55 available but off, i.e. streaming loads); KVCacheX c949b89 (Cargo.lock);
  llama.cpp 509468d.
- **Provenance:** numbers are transcribed from the notebook's printed output. `runtime.unassign()`
  at the end deletes the VM's files, so the JSON reports were not kept.
- **Prelude, the first attempt (49aa9fe):**
  - The test stage failed two device-decode tests with Q8_0 weights:
    `Eager F32 diverged at step 42 with margin 0.069755554` (bound 0.05).
  - A same-build diagnosis on a new runtime (`MININFER_CUDA_DECODE_NORM=mi|candle` ×
    `MININFER_CUDA_DECODE_SPLITS=auto|tiles`):
    - Candle's norms passed;
    - E54's norms failed identically on both grids.
  - Fixed in 31775d7 (ledger "E54 fix"). An interrupted cell had lost the first runtime.
- **Command:** `WORK=/content/w SESSION_BUDGET=16200 DECSPLIT_MODELS=8b
  DECSPLIT_ARMS=auto,16,24,32,auto+pf,32+pf LADDER_MODELS=8b LADDER_CTX="4096 16384 32768 65536"
  KVXQ_MODELS="1b 3b 8b" REPCTX_MODELS=8b NSYS_MODEL=8b NSYS_PROMPT=32768 NSYS_MAXCTX=32896
  NSYS_ARGS="--kv-dtype f16" bash scripts/kaggle/gpu_session.sh --stages
  env,setup,build,test,decsplitab,ladder,kvxquality,repctx,nsys --out /content/s25`.

| stage | exit | time |
|---|---|---|
| build (incremental) | 0 | 315 s |
| test | 1 | 125 s |
| decsplitab | 0 | 791 s |
| ladder | 0 | 2343 s |
| kvxquality | 0 | 920 s |
| repctx | 0 | 1426 s |
| nsys | 0 | 190 s |

## test

| weights | cuda suite | kvx suite under `MININFER_KVX_ATTN=reference` |
|---|---|---|
| quantized | 18/19; only `cuda_int8_kv_cache_matches_f16_cache` failed: `prompt 1 chunk 1: CUDA int8 KV vs f16 KV: 5.3494167 > 3`, the known format failure (E52) | 4/4 |
| dequantized | 19/19, including E53's 3-partition and `auto` grids and E55's prefetch arms, against f64 at 2e-5 | 4/4 |

env_switches passed 1/1.

## decsplitab (8B, f16 KV, max-ctx 65,664; decode tok/s, median and range of 3 rounds)

`decode splits auto: 2 x 40 SMs x 5 blocks/SM / 8 KV heads = 50 partitions per KV head (tile grid 1026)`.
Every row had identical greedy output.

| ctx | auto | 16 | 24 | 32 | auto+pf | 32+pf |
|---|---|---|---|---|---|---|
| 4096 | 22.14 (21.34–23.57) | 21.89 (21.69–25.11) | 23.33 (21.82–24.89) | 23.14 (21.44–24.63) | 22.69 (21.32–24.22) | 22.57 (21.34–24.09) |
| 16384 | 18.89 (18.77–19.24) | 19.43 (19.21–19.46) | 19.16 (18.95–19.39) | 19.33 (19.22–19.49) | 19.07 (19.01–19.39) | 19.10 (19.07–19.43) |
| 32768 | 15.75 (15.73–15.77) | 15.90 (15.81–15.90) | 15.77 (15.75–15.82) | 16.11 (16.06–16.15) | 15.88 (15.81–15.88) | 15.91 (15.89–15.96) |
| 65536 | 11.73 (11.72–11.75) | 11.89 (11.83–11.92) | 11.81 (11.74–11.81) | 12.06 (12.03–12.06) | 11.92 (11.89–11.92) | 12.07 (12.05–12.09) |

E55's rule is met (ledger), so prefetch became the default in 9fb025a.

## ladder: 8B Q4_K_M, f16 KV, one run per point (`ladder_points.jsonl`)

| ctx | prefill MiniInfer / llama.cpp | ratio | decode MiniInfer / llama.cpp | ratio | VRAM diff (MiB) |
|---|---|---|---|---|---|
| 4K | 956.9 / 1120.2 | 0.854 | 31.08 / 34.75 | 0.894 | +336 |
| 16K | 755.3 / 794.9 | 0.950 | 21.90 / 22.68 | 0.966 | +324 |
| 32K | 557.9 / 629.0 | 0.887 | 16.33 / 19.46 | 0.839 | +308 |
| 64K | 403.0 / 430.0 | 0.937 | 12.02 / 14.84 | 0.810 | +276 |

**Decode before and after.** s23 (same harness, E36 grid, Kaggle T4) had decode at 0.916 / 1.010 /
0.750 / 0.697.

**Decomposition.** Per-token decode time, from the four points:

| engine | 4K | 16K | 32K | 64K | slope 32K→64K | intercept |
|---|---|---|---|---|---|---|
| MiniInfer | 32.2 ms | 45.7 ms | 61.2 ms | 83.2 ms | 0.67 ms per 1K positions (≈195 GB/s of f16 K/V) | ≈39 ms |
| llama.cpp | 28.8 ms | 44.1 ms | 51.4 ms | 67.4 ms | 0.49 ms per 1K (≈268 GB/s) | ≈35 ms |

## nsys: 8B decode at 32K, f16 KV, after E53/E54

- 124 decode tokens; 521 kernels per token.
- **60.13 ms GPU per token** (s24 before E53/E54: 74.73); 61.7 ms wall per token (16.2 tok/s).

| launches/token | µs/token | share | kernel | s24 µs/token |
|---|---|---|---|---|
| 128 | 26804.0 | 44.6% | mmvq_gguf_q4_k_f32_plain_cuda1 | 25271.7 |
| 32 | 21461.9 | 35.7% | mi_attn_part_vec_d128_g4 | 31163.3 |
| 33 | 9053.8 | 15.1% | mmvq_gguf_q6_k_f32_plain_cuda1 | 8479.1 |
| 64 | 821.2 | 1.4% | mi_add_rmsnorm_f32 | 2743.8 |
| 32 | 738.8 | 1.2% | mi_attn_combine | 5854.5 |
| 161 | 703.0 | 1.2% | mmvq_gguf_quantize_q8_1_f32 | 675.4 |

- **Attention:** E53 cut the partition kernel from 31.2 to 21.5 ms (4.29 GB at 200 GB/s) and the
  combine from 5.9 to 0.7 ms.
- **Norms:** E54 cut them from 2.7 to 0.8 ms.
- **Weights:** the GEMV kernels (Candle's) are now 61% of decode time, 36.6 ms per token.

## kvxquality: perplexity on the GPU (E44 corpus, ctx 512, 15 chunks, 3,825 scored tokens)

| model | llama.cpp f16 KV | llama.cpp q8_0 KV | MiniInfer f16 | MiniInfer int8 | KVCacheX pool f16 | KVCacheX pool int8 |
|---|---|---|---|---|---|---|
| Llama-3.2-1B Q8_0 | (cut from the printed summary) | 53.8559 | 53.8581 | 53.9741 (+0.22%) | 53.8581 | 53.9741 |
| Llama-3.2-3B Q4_K_M | 41.6850 | 41.6556 (−0.07%) | 41.6710 | 41.7897 (+0.28%) | 41.6710 | 41.7897 |
| Llama-3.1-8B Q4_K_M | 27.7879 | 27.7848 (−0.01%) | 27.8275 | 27.8037 (−0.09%) | 27.8275 | 27.8037 |

- The standard error is about ±5% of the perplexity, so every difference here is far inside it.
- llama.cpp's q8_0 (finer groups) costs a little less than MiniInfer's per-vector int8.
- KVCacheX pools give **exactly** the same perplexity as MiniInfer's contiguous cache in both
  formats.

**int8 passkey** (`--kv-dtype int8`): 1B, 3B and 8B each **9/9** at 4K / 16K / 32K and depths
0.1 / 0.5 / 0.9, so 27/27.

## repctx: repeated-context workloads, 8B f16 KV, scale 8192, max-ctx 10,752

- llama-server ran with its prompt cache: `np1` = 1 slot plus the host-RAM cache; `np4` = 4 slots
  on a unified KV the size of the KVCacheX pool.
- TTFT is summed over the workload's requests.

| workload | engine / arm | recomputed | reused | TTFT sum ms | TTFT p50 ms | peak VRAM MiB |
|---|---|---|---|---|---|---|
| agent | llama.cpp np1 | 10304 | 61248 | 12784.8 | 1386.1 | 6008 |
| agent | llama.cpp np4 | 10304 | 61248 | 12768.6 | 1376.4 | 10072 |
| agent | MiniInfer kvcachex | 10304 | 61248 | 17458.9 | 1879.4 | 10492 |
| agent | MiniInfer lcp | 10304 | 61248 | 14981.0 | 1610.6 | 6504 |
| agent | MiniInfer no-reuse | 71552 | 0 | 90053.3 | 9688.0 | 6506 |
| branching | llama.cpp np1 | 3200 | 65536 | 4201.5 | 505.6 | 6008 |
| branching | llama.cpp np4 | 3200 | 65536 | 4147.2 | 494.5 | 10072 |
| branching | **MiniInfer kvcachex** | **1280** | 67456 | **2509.4** | **258.9** | 10492 |
| branching | MiniInfer lcp | 3200 | 65536 | 4833.6 | 573.3 | 6504 |
| branching | MiniInfer no-reuse | 68736 | 0 | 86900.5 | 10838.2 | 6504 |
| doc-rotation | llama.cpp np1 | 16896 | 49152 | 18289.9 | 94.3 | 6008 |
| doc-rotation | llama.cpp np4 | 16896 | 49152 | 18745.4 | 97.6 | 10072 |
| doc-rotation | MiniInfer kvcachex | 16896 | 49152 | 24473.5 | 149.6 | 10492 |
| doc-rotation | MiniInfer lcp | 66048 | 0 | 83429.3 | 10363.4 | 6504 |
| doc-rotation | MiniInfer no-reuse | 66048 | 0 | 83446.5 | 10394.8 | 6504 |
| shared-system | llama.cpp np1 | 448 | 57344 | 820.1 | 116.5 | 6008 |
| shared-system | llama.cpp np4 | 448 | 57344 | 807.2 | 114.9 | 10072 |
| shared-system | MiniInfer kvcachex | 448 | 57344 | 1065.4 | 152.1 | 10492 |
| shared-system | MiniInfer lcp | 448 | 57344 | 1021.1 | 145.1 | 6504 |
| shared-system | MiniInfer no-reuse | 57792 | 0 | 72421.7 | 10379.3 | 6504 |

**Readings:**
- **Branching conversations: KVCacheX ahead of llama-server.**
  - KVCacheX keeps every branch's blocks and shares their common prefix. A return to an earlier
    branch reuses it.
  - llama-server's cache, like MiniInfer's longest-common-prefix arm, recomputes from the fork
    point.
  - KVCacheX recomputes 1,280 tokens against 3,200, and its summed TTFT is **1.65x lower** (2.51 s
    vs 4.15–4.20 s; p50 259 vs 495–506 ms).
- **Agent loop, document rotation, shared system prompt: same recompute as llama-server, more
  time.**
  - KVCacheX avoids exactly the tokens llama-server avoids.
  - llama-server is 1.3–1.4x faster per request, because MiniInfer's prefill of the new tokens
    is slower (0.85–0.95x), plus paged-path overhead.
  - On the agent loop KVCacheX is 17% slower than MiniInfer's own contiguous longest-common-prefix
    reuse.
- **Against MiniInfer without reuse,** KVCacheX cuts summed TTFT 5.2x (agent), 35x (branching),
  3.4x (doc rotation, where longest-common-prefix reuse cannot help) and 68x (shared system).
  - Recompute avoided is not latency avoided. For doc rotation, recompute falls 3.9x
    (66,048 → 16,896 tokens) but TTFT falls 3.4x.
- **Memory.** The KVCacheX arm's peak (10,492 MiB) is a pool sized for the workload's contexts,
  close to llama-server's 4-slot unified KV (10,072 MiB). One contiguous context takes 6,504 MiB.
