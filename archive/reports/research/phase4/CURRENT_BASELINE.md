# CURRENT_BASELINE (verified against raw records, 2026-12-18)

Scope: Tesla T4 (sm_75), Colab session s27, MiniInfer `b5d01e0`/`1c74950`, llama.cpp as pinned by the harness.
Source records: `results/raw/colab-t4-2026-12-17/s27/` (cells A, B, C, F). Per-rep values were transcribed from the VM
with sha256 per point file (not machine-exported JSON on disk here) -> grade: **supported by committed transcribed records, 5 reps unless noted**.
Phase II numbers are NOT used (audit: provisional). The Phase III report (archive/reports/phase3-report.md) predates s27.

## Branches (most advanced working implementations)
| project | branch | head | notes |
|---|---|---|---|
| MiniInfer | `eng/v0.5-phase3` (worktree `mininfer-hyg`) | 091f3cd | contains E57-E62, harness; 183 commits; NOT merged to main |
| KVCacheX | `kvx/v0.3-kv-formats` (worktree `kvcachex-v03`) | 6064bdb | f16/int8 CUDA pools, paged flash prefill; `bench-formats` GPU timings never completed |
| main (both) | origin/main | MI 35c6640, KVX f5d4523 | behind; do not use as baseline |

## Decode / prefill vs llama.cpp, f16 KV (cell B, 5 reps, ranges in source)
| model | ctx | decode MI / LL tok/s | ratio [range] | prefill ratio [range] |
|---|---|---|---|---|
| 8B Q4_K_M | 4K | 30.57 / 30.19 | 1.01x [0.97-1.07] (overlap) | 0.89x [0.86-0.92] |
| 8B | 16K | 19.37 / 21.43 | 0.90x [0.89-0.96] | 0.87x [0.85-0.91] |
| 8B | 32K | 16.00 / 18.46 | 0.87x [0.85-0.90] | 0.89x [0.89-0.90] |
| 8B | 64K | 11.85 / 14.18 | 0.84x [0.83-0.85] | 0.94x [0.93-0.94] |
| 3B Q4_K_M | 4K / 16K / 32K / 64K | 57.1/63.7, 37.6/46.4, 28.4/30.2, 18.6/22.2 | 0.90 / 0.81 / 0.94 / 0.84 | 0.86 / 0.88 / 0.89 / 0.92 |
Both engines were `sw_power_cap` throttled; SM clocks differ per point (recorded, e.g. 8B 4K MI 795 vs LL 1110 MHz), so ratios carry clock noise.

## Where the 8B/32K decode gap is (nsys, same model/ctx/KV; MI cell A vs LL cell B)
| | MiniInfer us/token | llama.cpp us/token | MI/LL |
|---|---|---|---|
| attention | 19,294 (32 part_vec + 32 combine) | 10,414 | 1.85x |
| GEMV | 38,592 | 31,589 | 1.22x |
| total GPU | 59,597 | 43,913 | 1.36x |
MI idle between kernels ~0.03 ms (graph decode works).
**CORRECTION / DO NOT USE the attention ratio above as evidence.** The llama.cpp nsys attention figure is physically implausible:
8B f16 KV = 32 layers x 8 kvh x 128 x 2 (K,V) x 2 B = 131,072 B/position -> 4.295 GB at 32,768 positions; 4.295 GB / 10.414 ms = 412 GB/s,
above the T4's 320 GB/s peak. Also llama.cpp's measured decode (cell B, 18.46 tok/s = 54.2 ms/token wall) is 10 ms ABOVE its reported 43.9 ms
GPU kernel time, while MI's wall (62.5 ms) matches its kernel time (61.7 ms). The two profiles use different methods (MI: marker `mi_pos_inc`; LL: n33-minus-n1
difference), so the kernel-time gap (15.7 ms) overstates the wall gap (8.3 ms). The 1.85x/1.22x split is unreliable until llama.cpp is profiled with the same method.
**Use instead the wall-clock slopes from cell B (8B, 4K -> 64K, +61,440 positions = +8.05 GB of KV read per token):**
MI 84.4 - 32.7 = +51.7 ms/token -> ~156 GB/s effective; llama.cpp 70.5 - 33.1 = +37.4 ms/token -> ~215 GB/s. Both are well below 320 GB/s peak;
MI's slope is ~1.38x llama.cpp's, **but the slope is not necessarily pure KV bandwidth** (see open anomaly below). At 4K (KV 0.5 GB) the engines are at parity (1.01x).
Weight streaming at 4K: ~4.4 GB / ~30 ms ~ 147 GB/s for both engines (T4 clocks power-capped).
**OPEN ANOMALY (unattributed):** MI's GEMV kernel time at 32K (cell A nsys: 30.0 + 8.6 = 38.6 ms/token; s25 before E57: 36.6 ms) exceeds MI's ENTIRE 4K token (cell B: 32.7 ms), while llama.cpp's GEMV (31.6 ms at 32K, nsys diff method) is ~its whole 4K token (33.1 ms). Either MI's GEMV slows with context/under profiling (clocks, power cap, L2 interference, nsys graph-node tracing) or the profiles are not comparable. This could account for much of the 32K wall-clock gap, so the gap is **unattributed between attention and GEMV**. Needs a MI nsys at 4K and 32K in one session with clocks and power logged.
The llama.cpp nsys stage does run at the right depth (`llama-bench -p 0 -n 1|33 -d 32768`, scripts/kaggle/gpu_session.sh:400-419), so depth is not the explanation for the 412 GB/s anomaly; cause unknown.

## int8 KV (MI int8 vs llama.cpp q8_0 -- nearest format, NOT identical), 8B (cell C)
| ctx | decode MI / LL | ratio | prefill ratio | VRAM MiB MI/LL |
|---|---|---|---|---|
| 32K | 17.68 / 10.91 | 1.62x [1.58-1.65] | 0.90x | 7304/7046 |
| 64K | 13.39 / 6.26 | 2.14x [2.11-2.23] | 0.92x | 9416/9268 |
| 128K (n=3, supporting only) | 8.99 / 3.10 | 2.90x [2.80-3.02] | 0.98x | 13608/13922 |
**End-to-end crossover vs q8_0 (computed from the rows above; prefill time = tokens/rate): MI's slower prefill is repaid after ~175 / ~153 / ~44 generated tokens at 32K / 64K / 128K.**
**llama.cpp f16 beats MI int8 wherever f16 fits** (32K: LL f16 18.46 vs MI int8 17.68 decode tok/s; 64K: 14.18 vs 13.39; also better prefill). The claimable int8 win is where f16 cannot fit: 8B at 128K (n=3).
Quality: int8 passes the 3.0 logit bound after E58 (sink protection) on GPU test (s26). No perplexity/retrieval at 64K/128K has been run (E62 passkey pending).

## KVCacheX workload E61: concurrent sessions sharing an 8192-token prefix, 49152-token KV budget (6144 MiB f16), 8B (cell F)
Ratios to llama-server `np-fit` (best llama arm; ratio>1 tok/s = MI faster):
| sessions | MI kvcachex tok/s | LL np-fit tok/s | ratio | makespan ratio | TTFT p95 ratio | rounds |
|---|---|---|---|---|---|---|
| 4 | 18.7 | 11.4 | 1.64x | 0.61x | 0.32x | 5 |
| 8 | 24.3 | 16.0 | 1.51x | 0.66x | 0.25x | 5 |
| 16 | 34.2 | 24.4 | 1.40x | 0.71x | 0.24x | 3 (supporting) |
Ranges do not overlap. MiniInfer w/o sharing (noshare/contiguous) is 0.35-0.82x of np-fit: the gain is prefix-block sharing, not engine speed.
**Caveats:** (1) llama.cpp `kvu`/`kvu-ram` arms failed every request at 8 and 16 sessions (KV oversubscription) -- possible config artifact, not yet root-caused; `np-fit` is the fair arm. (2) MI kvcachex uses 11266 MiB vs LL 10102 MiB VRAM (more memory). (3) llama.cpp reused 24576 tokens at 8 sessions, so it does partially reuse. (4) distinct-16 no-prefix control never ran.

## Sequential repeated-context (repctx), 8B -- NO advantage
- shared-system: llama.cpp np1 warm client TTFT 696 ms vs KVCacheX 882 ms (llama 1.27x faster).
- doc-rotation: llama np3-pinned 16.96 s vs KVCacheX 21.65 s (llama 1.28x faster).
- branching: only n=1 partial round. KVCacheX 2179 ms vs llama np1-ram 1551 ms: **the Phase II "1.65x branching win" is not supported**.
- Stage exit timing: sharedpfx hit its 14400 s limit (exit 124); cell D (first attempt) lost to a Colab runtime reclaim.

## Not measured / unknown (do not infer)
- Tokens/s at 1B / SmolLM2 / Q8_0 weights on Phase III code. Short-context regression check vs the Phase II 255.7 tok/s (360M) number.
- TTFT, inter-token latency percentiles, KV bytes per token under each format (analytically: f16 = 2*layers*kvh*d*2 B; int8 ~ half + scales) from a record.
- Numerical accuracy beyond the 3.0 logit bound; perplexity/long-context retrieval at 64K+.
- Any GPU other than T4 (4070 Laptop result is v0.1-era and had one failing quant test).
- KVCacheX `bench-formats` kernel timings.
- E60 int8 flash-v2 f64-reference test: passed in s27 cell A (23/23 both modes, includes `cuda_int8_kv_kernels_match_f64_reference`).
