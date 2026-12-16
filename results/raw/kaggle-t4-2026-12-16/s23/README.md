# T4 session s23 (Kaggle commit run 383802339, 2026-12-16): Phase II ladders, flash v2 by default

- **Code:**
  - MiniInfer 2ced0de (E51: flash prefill v2 by default; decode on the E36 tile grid, before E53);
  - KVCacheX in the `kvx` stage: b9cb059 (`kvx/v0.3-kv-formats` tip, which includes the fixed CPU
    reference);
  - llama.cpp 509468d.
- **Machine:** Kaggle Tesla T4 ×2, one GPU (`CUDA_VISIBLE_DEVICES=0`). `SESSION_BUDGET=21600`.
  "Successfully ran in 14081.8s".
- **Stages:** `env,setup,build,test,nsys,ladder,int8ladder,kvx`, with `LADDER_MODELS="8b 3b"` and
  contexts 4K/16K/32K/64K/128K.
- **Provenance:** `ladder_points.jsonl` and `int8ladder_points.jsonl` are transcribed from the
  session's printed summary (the per-point JSON files under `/kaggle/working/s23/`). Rounding is to
  0.01.

## Equivalence

- Same GGUF and prompt length on both engines; 32 generated tokens; one run per point.
- llama.cpp: `llama-bench -fa 1 -ngl 99`.
  - Prefill: `-p ctx`.
  - Decode: `-n 32 -d ctx` (decode at depth).
- MiniInfer: `bench --prompt-tokens ctx --gen-tokens 32 --max-ctx` just above ctx.
- KV:
  - `ladder` is f16 on both engines.
  - `int8ladder` is MiniInfer int8 (int8-absmax-token-head: one f32 scale per 128-value head
    vector, 8.25 bits per value) against llama.cpp q8_0 (`-ctk q8_0 -ctv q8_0`: blocks of 32
    with an f16 scale, 8.5 bits per value). These are the nearest formats, not identical ones.
    Quality of both is in s25's `kvxquality`.
- Single runs, so a point carries run-to-run noise of a few percent. The 8B 16K decode point
  (1.01) is out of line with its neighbours and should be read with that in mind.

## stages

| stage | exit | time | result |
|---|---|---|---|
| build | 0 | 1057 s | |
| test | 1 | 145 s | Quantized weights: 18/19; the one failure is the known E47 int8-format test (E52). Dequantized: 19/19. The new kvx test (asserting the f16/int8 refusal under `MININFER_KVX_ATTN=reference`) failed here because it predates 6c38580, which fixed it. |
| nsys | 1 | 5 s | The 8B model had not been fetched yet (fixed in 6c38580; s24 ran this profile). |
| ladder | 0 | 4100 s | Below. |
| int8ladder | 0 | 6134 s | Below. |
| kvx | 1 | 2583 s | Every KVCacheX test passed on the T4, including `kernel-gpu-tests` (109 s), `cuda-storage-tests`, `candle-cuda-tests` (441 s) and `candle-cuda-real-model`. `bench-storage`, `bench-attention` and the eight `bench-e2e-*` steps passed. `bench-formats` **timed out** at its 1,200 s step limit, after `llama-3.2-3b L32768 n1`; its JSON is written only at the end, so it left no kernel times. |

## f16 KV (MiniInfer / llama.cpp; MiniInfer decode on the E36 tile grid)

| model | ctx | prefill | decode | VRAM diff (MiB) |
|---|---|---|---|---|
| 8B Q4_K_M | 4K | 0.855 | 0.916 | +336 |
| 8B Q4_K_M | 16K | 0.929 | 1.010 | +324 |
| 8B Q4_K_M | 32K | 0.888 | 0.750 | +308 |
| 8B Q4_K_M | 64K | 0.931 | 0.697 | +276 |
| 3B Q4_K_M | 4K | 0.832 | 0.901 | −8 |
| 3B Q4_K_M | 16K | 0.903 | 0.786 | −20 |
| 3B Q4_K_M | 32K | 0.886 | 0.673 | −36 |
| 3B Q4_K_M | 64K | 0.921 | 0.661 | −68 |

**128K at f16** needs a 16 GiB (8B) or 14 GiB (3B) KV cache, which does not fit a 15 GB T4. Both
engines failed to allocate it.

**Against s20** (same harness, flash v1, MiniInfer 0d204e7), 8B prefill went from 0.78 / 0.63 /
0.55 / 0.50 to 0.86 / 0.93 / 0.89 / 0.93 at 4K / 16K / 32K / 64K. That is E50's flash v2 (s22 A/B:
1.11–1.59x). Decode is unchanged in kind: it falls behind as context grows. E53 (s24: +11% at 32K,
+17% at 64K on 8B) came after this run.

## int8 KV (MiniInfer int8 / llama.cpp q8_0)

| model | ctx | prefill | decode | MiniInfer tok/s (prefill / decode) | llama.cpp tok/s | VRAM diff (MiB) |
|---|---|---|---|---|---|---|
| 8B Q4_K_M | 4K | 0.849 | 1.068 | 846.3 / 25.41 | 997.0 / 23.80 | +288 |
| 8B Q4_K_M | 16K | 0.776 | 1.084 | 606.8 / 16.85 | 781.6 / 15.54 | +228 |
| 8B Q4_K_M | 32K | 0.751 | 1.472 | 456.1 / 15.71 | 607.1 / 10.67 | +180 |
| 8B Q4_K_M | 64K | 0.728 | 1.729 | 303.2 / 10.91 | 416.7 / 6.31 | +70 |
| 8B Q4_K_M | **128K** | 0.736 | **2.215** | 181.6 / 7.11 | 246.9 / 3.21 | **−378** |
| 3B Q4_K_M | 4K | 0.849 | 1.070 | 1757.2 / 54.76 | 2068.8 / 51.18 | −60 |
| 3B Q4_K_M | 16K | 0.892 | 1.259 | 1207.3 / 35.33 | 1353.8 / 28.06 | −114 |
| 3B Q4_K_M | 32K | 0.881 | 1.483 | 855.9 / 25.07 | 971.8 / 16.90 | −154 |
| 3B Q4_K_M | 64K | 0.897 | 1.885 | 534.1 / 16.95 | 595.2 / 8.99 | −246 |
| 3B Q4_K_M | 128K | 0.970 | 2.241 | 306.6 / 10.24 | 316.0 / 4.57 | −694 |

**Llama-3.1-8B at 128K with an 8-bit KV cache runs on the T4 in both engines.** MiniInfer peaked at
13,562 MiB.
- With 8-bit KV, MiniInfer decodes 1.07–2.2x faster than llama.cpp at q8_0, and the gap grows
  with context. Its prefill is 0.73–0.97x llama.cpp's.
- At 8B 128K, MiniInfer's TTFT was 721 s; llama.cpp's was about 531 s (131,072 / 246.9). A
  128K request is TTFT-dominated, so end-to-end latency for 32 generated tokens is about 726 s vs
  541 s: llama.cpp still finishes first. MiniInfer is ahead per decoded token from roughly the
  [(721 − 531) / (1/3.21 − 1/7.11)] ≈ 1,110th generated token onward.
- **Why llama.cpp's q8_0 decode is slow here.** With a quantized cache its T4 (sm_75) flash
  decode path is much slower than its f16 path: 8B at 64K decodes at 6.31 tok/s with q8_0 against
  14.30 with f16. MiniInfer's int8 split-K dequantizes in registers and decodes *faster* than its
  own f16 path at long context: 10.91 vs 9.97 at 64K, because it reads half the bytes.
