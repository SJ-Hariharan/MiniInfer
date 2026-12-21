# s30: Kaggle T4, run 385667029 (notebook version 7), 2026-12-21

- MiniInfer 0e96f8e (KVCacheX f36d8ee).
- Stages: env, setup, build, lcppl, nsys (B5), sharedpfx with llama.cpp **b13552** (`LLAMA_TAG=b13552`).
- "Successfully ran in 7101 s".
- Transcribed from the Kaggle output viewer; nothing downloaded. No byte copies were taken this time, so the numbers carry no hash.

## lcppl: 8B Q4_K_M, ctx 32768, 6 chunks (196,602 scored tokens)

| cache | KV | ppl | ±SE |
|---|---|---|---|
| contiguous | f16 | 9.4985 | |
| contiguous | int8 (sinks 0–3 in f16) | 9.4981 | |
| KVCacheX paged | f16 | 9.4974 | |
| KVCacheX paged | int8-absmax-token-head (no sink protection) | 9.5040 | 0.0765 |

Top-1 agreement with contiguous f16:

| cache | agreement | max \|Δ logprob\| |
|---|---|---|
| contiguous int8 | 97.407% | 3.86 |
| KVCacheX f16 | 97.558% | 2.44 |
| KVCacheX int8 | 97.441% | 2.29 |

The paged f16 pool already flips about 2.4% of argmaxes against contiguous f16, through a different kernel and summation order. Paged int8 sits at the same level, so sink protection is not needed at 8B / 32K.

## nsys, B5 (8B, one decode request after one warm-up, 62 decode tokens; µs per token from `nsys_breakdown_<ctx>.json`)

| ctx | GPU busy ms/tok | wall ms/tok | attention | GEMV (q4k + q6k) | norm | other |
|---|---|---|---|---|---|---|
| 4096 | 40.63 | 42.64 | 3.82 ms (9.4%) | 35.23 ms (86.7%: 27.38 + 7.84) | 1.07 | 0.51 |
| 32768 | 63.51 | 65.66 | 20.42 ms (32.2%) | 41.29 ms (65.0%: 32.10 + 9.18) | 1.23 | 0.57 |

GEMV reads the same weight bytes at both contexts, yet costs 17% more at 32K.

`decode_<ctx>.smi.csv` (nvidia-smi every ~0.55 s; both T4s are listed, GPU 1 idle at 300 MHz) explains it:
- Every busy phase runs at the 70 W cap: `clocks_event_reasons` 0x4 = SW power cap, 58–69 W.
- Prefill holds 945–1095 MHz.
- In each decode stretch (the last capped stretch before the unthrottled 1590 MHz / 44 W tail), the SM clock drops:
  - 4K: 615–660 MHz (warm-up and measured)
  - 32K: 555–570 MHz (warm-up), then 510–540 MHz (measured); temperature up to 83 °C, against 75 °C at 4K.
- The measured decode's SM clock is ~17% lower at 32K (≈525 vs ≈630 MHz), which matches the 17% GEMV growth.

So B5 is not a code-path effect. The board's power cap gives a lower clock at a higher temperature after a 32K prefill. Memory clock is 5000 MHz in all busy phases.

## sharedpfx shared-8 against llama.cpp b13552 (budget 49152 tokens)

| arm | r1 makespan ms, tok/s, TTFT p50/p95 | r2 |
|---|---|---|
| MiniInfer kvcachex (per-seq decode) | 44084, 23.2, 12509 / 14031 | 47707, 21.5, 14315 / 16005 |
| llama.cpp `kvu` (`--kv-unified -np 8`, flash attention, `--no-context-shift`) | 26187, 39.1, 10823 / 11606 | 21998, 46.5, 9496 / 10186 |
| llama.cpp np-fit (5 slots × 8576) | 72298, 14.2, 48364 / 63358 | 65061, 15.7, 42575 / 56554 |

- Peak VRAM: kvu 10834 MiB, np-fit 10096 MiB, MiniInfer 11266 MiB.
- kvu logged "cross-slot copies 7 (57344 tok)", which is llama.cpp #32358's cross-slot shared-prefix copy, and reused 57344 tokens.
- Medians: kvu 24093 ms against MiniInfer per-seq 45895 ms, so llama.cpp b13552 is **×1.90 faster** on this workload.
- The Phase III E61 lead (measured against b12918, where `kvu` could not run this workload) does not hold against current llama.cpp.
- The batched MiniInfer arm was not in s30. s29 measured it at 33.3–33.4 s on shared-8: still ×1.39 slower than kvu's s30 median. That comparison crosses sessions; s31 runs both in one session.
- native-share: FileNotFoundError; never built (see s29 README; fixed in 654bf93).
- xInfer e92d65f: `error[E0308]` in `src/utils/guidance.rs:104`. Two `tokenizers` versions are in the graph: toktrie_hf_tokenizers 1.11.0 pulls in tokenizers 0.23.2, while xinfer uses 0.21.4. Upstream publishes no Cargo.lock. Fixed in 654bf93 by pinning toktrie_hf_tokenizers 1.9.1 (the newest release on tokenizers ^0.21.2) in the lockfile.
