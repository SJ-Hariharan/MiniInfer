# Phase IV baseline (what Phase IV starts from; verified against committed raw records)

Full detail and caveats: archive/reports/research/phase4/CURRENT_BASELINE.md (s27, Colab T4) — still valid.
This file adds the s28 results and the code state Phase IV starts from.

## Code
| repo | branch | head at start | notes |
|---|---|---|---|
| MiniInfer | `eng/v0.5-phase3` | 007fc67 | brief named f4db7e3; 007fc67 adds s28 tooling only |
| KVCacheX | `kvx/v0.3-kv-formats` | 6064bdb (pinned c949b89; diff of linked code = empty) | f16/int8 CUDA pools, split-K decode, paged flash prefill |

## Concurrent decode path at start (the P1 target)
`forward_decode_batch` with a KVCacheX CUDA pool ran attention **per sequence per layer**:
2 × layers block-table uploads and B × layers decode launches per step (B2 in BOTTLENECKS.md).
int8 KV was not reachable from the batch engine (B3).

## Single-stream decode vs llama.cpp (s27, 8B Q4_K_M, f16 KV, 5 reps)
4K 1.01× (parity) · 16K 0.90× · 32K 0.87× · 64K 0.84×. int8 vs llama.cpp q8_0: 1.62× / 2.14× /
2.90× at 32K / 64K / 128K (n=3 at 128K); llama.cpp f16 beats MI int8 wherever f16 fits.

## Shared-prefix concurrent (E61, s27, 8B, 8192-token shared prefix, 49152-token budget)
MI kvcachex vs llama-server np-fit tok/s: 1.64× (4), 1.51× (8), 1.40× (16, 3 rounds).
The gain is prefix-block sharing (MI without sharing: 0.35–0.82× of np-fit). VRAM MI 11266 vs LL
10102 MiB. llama `kvu` arms failed at 8/16 sessions (pre-#33562). Control workload never ran.

## Long-context quality (s28, Kaggle T4, results/raw/kaggle-t4-2026-12-20)
| | ppl (wikitext-style corpus, chunks) |
|---|---|
| MI 8B f16 32K (6×32768) | 9.4985 ± 0.0764 |
| MI 8B int8 32K | 9.4981 ± 0.0764 |
| llama.cpp f16 32K | 9.4720 ± 0.0761 |
| llama.cpp q8_0 32K | 9.4811 ± 0.0762 |
| MI 8B f16 / int8 64K (4×65536) | 9.3661 / 9.3678 |
| MI 8B int8 128K (2×131072) | 9.2392 ± 0.0642 |
MI f16 vs int8 top-1 agreement 97.41% (32K), 97.48% (64K). **Open:** MI f16 ppl is 0.28% above
llama.cpp f16 at 32K (same weights, same text) — unexplained; within the ± but systematic.
KVCacheX `run_gpu_validation --full` at 6064bdb: PASS (s28).

## Sequential repeated context
No advantage: llama.cpp 1.27–1.28× faster (shared-system, doc-rotation). Branching win not supported.
