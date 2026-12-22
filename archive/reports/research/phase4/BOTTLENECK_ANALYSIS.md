# BOTTLENECK_ANALYSIS (2026-12-18)

Evidence classes: [W] wall-clock record, [S] read from source, [H] hypothesis (untested), [X] invalid/unsupported.

## 0. Status after Opus review: attribution is OPEN
The gap's split between attention and GEMV is **unattributed**. See the GEMV anomaly in CURRENT_BASELINE.md (GEMV kernel time at 32K > whole 4K token). Sections below that say 'attention' are hypotheses about where the extra per-position cost sits, not findings. The s28 profile must cover MiniInfer at 4K AND 32K in one session, with SM/memory clocks and power logged per run.

## 1. What is established
- [W] 8B Q4_K_M f16 KV, T4: decode ratio MI/llama.cpp = 1.01x at 4K, 0.90x at 16K, 0.87x at 32K, 0.84x at 64K (5 reps, cell B). The gap is a **context-dependent** cost, not a fixed per-token cost.
- [W] Slope 4K->64K: MI +51.7 ms/token, llama.cpp +37.4 ms/token for +8.05 GB KV read -> ~156 vs ~215 GB/s effective. T4 peak 320 GB/s; neither is near peak, so llama.cpp is not the ceiling either.
- [W] int8 KV changes the picture: MI int8 decode 17.68 tok/s at 32K (cell C) vs MI f16 16.00 (cell B) (ratio 1.10x; different cells of one Colab session, so clocks/thermals may differ: indicative only) -- int8 halves KV bytes but gains only 10%, which is further evidence that the f16 decode attention at 32K is **not purely bandwidth-bound** (halving bytes would give ~1.3x if it were). Same-session A/B on the same engine would confirm (E59 s26: x1.007-1.128 for int8 graph decode vs ordinary int8 path, a different comparison).
- [X] The nsys attention comparison (MI 19.3 ms vs LL 10.4 ms at 32K) is invalid, see CURRENT_BASELINE.md correction.

## 2. Kernel as written (`src/cuda_decode/kernels.cu:825` `mi_attn_part_vec`, f16, D=128, GM=4, PF=true) [S]
- Block = 128 threads (4 warps); grid = (kv_head, partition). Each partition processes `tpb` tiles of 64 positions with an online softmax (E53). 16 lanes read one 16-byte K/V row slice (LPR=16, RPP=8, NIT=8).
- Compute is scalar fp32 FMA (no tensor cores): 4 heads x 8 elements per lane per row; scores reduced by 4 `shfl_xor` steps per head (16 shuffles per 16 B loaded).
- Per tile: 3 `__syncthreads`; K loads for tile i+1 are not issued until V accumulation of tile i finishes (no cross-tile software pipeline, no cp.async on sm_75). V loads are issued before softmax (E55 PF).
- Per block fixed cost: rotary on q (`mi_rope_at` per element, GM x 8 per lane), `vred` smem reduction, partial writes `G x D` floats; then `mi_attn_combine` merges all partitions (0.62 ms/token at ~514 partitions per the Phase III nsys note).
- Register/smem estimate [H, not from ptxas]: qv 32 + acc 32 + kraw 32 + vraw 32 regs live plus addressing -> likely >128 regs/thread, i.e. <=4 blocks/SM (16 warps, 50% occupancy). Needs `-Xptxas -v` output.

## 3. Hypotheses to discriminate (each needs a T4 measurement; none tested)
| id | hypothesis | falsified by |
|---|---|---|
| H1 | per-block prologue/epilogue + combine over hundreds of partitions dominates at long context | ncu: sum of kernel durations vs DRAM bytes; sweep `n_part` (fewer, longer partitions) at fixed ctx -> if time drops, H1 holds |
| H2 | no cross-tile prefetch: after a tile's V accumulate + 3 syncs the warp idles until the next K loads return; occupancy (regs) is too low to hide it | ncu `sm__warps_active`, stall reasons (long_scoreboard vs barrier); `-Xptxas -v` regs |
| H3 | shuffle/FMA/convert issue-bound at 4 heads x f16->f32 (scalar), so int8 (cheaper loads, same math) shows only ~1.1x | ncu `smsp__inst_executed` pipe utilization (alu/fma/shfl) |
| H4 | llama.cpp's gain is tensor-core GQA packing (survey rank #1) | not testable cheaply; would require writing an mma.m16n8k8 decode kernel on f16 (feasible on sm_75) |
Cheapest discriminating experiments first: (a) ncu of both engines with identical flags at 32K (fixes the invalid profile); (b) n_part sweep; (c) ptxas -v. No new kernel is justified until (a)-(c) exist.

## 4. Short-context / GEMV
- [W] Parity at 4K (8B 1.01x; 3B 0.90x [0.88-0.94], 3B is still behind at short context). The 3B 4K gap is a separate open item (GEMV / launch overhead?), not explained by long-context attention.
- Phase III E57 (Q4_K nw1 GEMV) gave x1.02-1.06 over Candle in a same-session A/B (s26, 3 rounds).

## 5. What it takes to act
All of the above needs a Colab/Kaggle T4 session. Proposed s28 cell (new, small, copies results per step): ncu/nsys both engines same method at 32K; `-Xptxas -v` for the attention kernels; n_part sweep. See NEXT_ACTIONS.md.

## 6. External evidence update (decode-attention agent, 2026-12-18; agent-reported)
- No public sm_75 decode-attention kernel beyond ~23% (derived) of peak was found; nothing >80% on Turing. Our ~156 GB/s (~49% of 320) is not obviously poor relative to what exists publicly; llama.cpp's ~215 GB/s (67%) is the bar.
- kvasir PR#12 uses the same structure as ours (block per kv-head x split, GQA heads share K/V loads, 16-byte loads, register prefetch) and reports 77% of peak at 8K on Ada. Differences worth reading: last-block merge instead of a separate combine launch (our combine = ~0.62 ms/token). This supports H1 (fixed per-partition/combine costs) as the cheapest lead.
- Triton is a poor route on T4 (reported scalar-FMA lowering of tl.dot on sm_75). Keep NVRTC/CUDA.
- llama.cpp upstream made no Turing decode-attention change Sep-Dec 2026 (so the llama.cpp bar has not moved; no need to re-baseline for that reason).
