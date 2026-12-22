# Competitive analysis: MiniInfer + KVCacheX vs llama.cpp (Phase III)

Status 2026-12-21, branch `eng/v0.5-phase3`. Measured in GPU session s27 (Colab, one Tesla T4, sm_75,
15 GB); perplexity and KVCacheX format timings from s28 (Kaggle T4). Models: Llama-3.1-8B and Llama-3.2-3B Instruct, Q4_K_M GGUF, the same file for both engines.

Workloads covered:

- batch-1 decode and prefill up to 128K;
- multi-session workloads on 8B.

**Nothing here generalizes beyond the T4.** No other GPU architecture has been measured, and Turing's
lack of `cp.async`/bf16 shapes both engines' kernels.

## Evidence grade

| grade | meaning |
|---|---|
| **Primary** | ≥ 5 repetitions per side, same session, same GGUF, rotated engine order, machine-written records, and non-overlapping min-max ranges |
| **Supporting** | n = 3 |
| **Exploratory** | ratios formed across stages |

Records: `results/raw/colab-t4-2026-12-17/s27`. Method: `docs/benchmark-methodology.md`.

Both engines ran at the T4's software power cap throughout. SM clocks are reported beside each point
in `archive/reports/phase3-report.md` §4.

Ratios are MiniInfer / llama.cpp (`-fa 1`, full offload), medians with the conservative range.
For throughput, above 1 means MiniInfer is faster. For time (makespan, TTFT), below 1 means
MiniInfer is faster.

## Where MiniInfer wins

### 1. Long-context decode with an 8-bit KV cache

MiniInfer int8 vs llama.cpp q8_0, 8B, primary at 32K/64K:

| ctx | decode | prefill |
|---|---|---|
| 32K | **1.62x** [1.58–1.65] | 0.90x |
| 64K | **2.14x** [2.11–2.23] | 0.92x |
| 128K (prompt 131,039) | 2.90x [2.80–3.02], n=3 | 0.98x |

- **Capacity is not the differentiator.** Both engines fit 8B at 128K with 8-bit KV on the T4
  (15 GiB): MiniInfer 13,608 MiB, llama.cpp 13,922 MiB. The win is decode speed.
- **Retrieval** with int8 KV is intact: 12/12 at 64K and 128K, prose filler, 4 decoys.
- **Perplexity (s28, one run, War and Peace):** MiniInfer int8 is −0.003% from its own f16 at 32K
  and +0.018% at 64K. llama.cpp q8_0 is +0.096% from its f16 at 32K. Top-1 agreement int8 vs f16:
  97.4–97.5% (no noise floor measured). At 128K there is an int8 value only.
- **Absolute perplexity differs:** MiniInfer f16 is 0.28% above llama.cpp f16 at 32K on CUDA, in
  every chunk. The cause is not established. Do not read the two engines' perplexities as equal.
- **Mechanism:**
  - on Turing, llama.cpp runs quantized KV through its vector flash-attention kernel without GQA
    packing;
  - MiniInfer's int8 split-K decode reads 8.25 bits per value with GQA grouping, on the
    graph-captured decode step (E59);
  - int8 prefill runs on the GQA-packed flash v2 kernel (E60).
- **Limits:**
  - **Nearest format, not identical:** 8.25 vs 8.5 bits per value.
  - **It beats llama.cpp's quantized path only.** Against llama.cpp's own f16 cache, wherever that
    fits, MiniInfer int8 is slightly slower: 0.96x at 32K, 0.94x at 64K (exploratory, cross-stage).
  - **The win is a capacity-plus-speed trade.** Use it when the context does not fit in f16, or when
    the memory is needed for something else.

### 2. Concurrent sessions sharing a long prefix (KVCacheX, E61)

> **Superseded (Phase IV, 2026-12-21).** The table below is against llama.cpp **b12918**.
> llama.cpp b13552 adds cross-slot prefix sharing in unified-KV mode (#32358). With it, llama-server
> finishes shared-8 in 24.1 s, against 45.9 s for MiniInfer per-seq (s30, paired) and 33.4 s for
> MiniInfer's batched decode (s29). See `archive/reports/phase4/BENCHMARK_RESULTS.md`.

8B, 8192-token shared prefix plus 256 own tokens and 128 generated per session, all submitted at once.
The KV budget is equal: 49,152 cells (6 GiB).

| sessions | KVCacheX vs best llama-server (`np-fit`) makespan | TTFT p95 | evidence |
|---|---|---|---|
| 4 | **0.61x** (27.4 vs 45.0 s) | 0.32x | primary, 5 rounds |
| 8 | **0.66x** (42.2 vs 63.9 s) | 0.25x | primary, 5 rounds |
| 16 | 0.71x (59.9 vs 84.0 s) | 0.24x | supporting, 3 rounds |

- **Mechanism:**
  - KVCacheX stores and computes the shared prefix once;
  - llama-server's slots hold separate KV cells, so a session reuses a prefix only if it lands in a
    slot that already holds it;
  - from 8 sessions on, llama-server's `np-fit` also caps concurrency at 5, while KVCacheX runs every
    session at once.
- **Not paged attention:** without sharing, the same KVCacheX pool is 1.34–2.88x *slower* than
  `np-fit`.
- **llama-server's unified KV buffer (`kvu`, `kvu-ram`):**
  - 1.32x slower than `np-fit` at 4 sessions;
  - fails every request at 8 and 16: admitted sessions outgrow the buffer, and llama-server does not
    preempt.
- **Fairness:**
  - KVCacheX's process uses ~420 MiB more VRAM than `kvu` at the same KV cells: MiniInfer's fixed
    overhead;
  - `np-fit` holds 784 MiB less KV (it rounds down to 5 whole slots);
  - the no-shared-prefix control did not run;
  - the prefix is random tokens (token content does not change cost);
  - generation is greedy and ignores EOS on both sides.

### 3. Warm branching reuse (narrow)

One conversation forks into branches, visited one after another.

- KVCacheX warm TTFT is 2,179 ms vs llama-server np1 3,734 ms: **0.58x**, primary.
- With the cold first request counted it is 12,652 vs 11,904 ms: **1.06x slower**.
- llama-server `np1-ram` matches KVCacheX's token reuse but pays a host-RAM restore (6,671 ms).
- The Phase II "1.65x" claim is replaced by these two figures.

## Where MiniInfer loses

| workload | ratio | evidence |
|---|---|---|
| 8B decode, f16 KV, 16K / 32K / 64K | 0.90 / 0.87 / 0.84 | primary |
| 3B decode, f16 KV, 4K / 16K / 32K / 64K | 0.90 / 0.81 / 0.94 / 0.84 (16K is an unexplained anomaly) | primary |
| 8B decode, f16 KV, 4K | 1.01 [0.97–1.07] | no difference established |
| prefill, f16 KV, 8B and 3B, 4K–64K | 0.86–0.94 | primary |
| MiniInfer int8 vs llama.cpp f16, 32K / 64K | 0.96 / 0.94 decode | exploratory |
| shared system prompt, sequential (warm TTFT) | 1.27x slower than llama-server np1 | primary |
| document rotation, sequential | 1.28x slower than np3-pinned | primary |
| agent loop, sequential | 1.31x slower than np3-pinned | primary |

**Why it loses:**

1. **Decode at long context, f16 KV.**
   - On 8B at 32K, MiniInfer spends 59.6 ms of kernel time per token: GEMV 38.6 ms (65%),
     attention 19.3 ms (32%). llama.cpp spends 43.9 ms in total.
   - The measured gap is 8.3 ms per token (62.5 vs 54.2 ms, from the ladder's decode rates).
   - llama.cpp's by-difference nsys capture is not used, for two reasons. Its attention figure
     implies more than the T4's memory bandwidth, and its total (43.9 ms) misses about 10 ms of
     llama.cpp's measured per-token time.
   - Where llama.cpp's advantage comes from is open.
   - The ratio falls with context on 8B (1.01 → 0.84), which points at attention.
   - The upstream survey's top fix, GQA packed into the MMA N dimension for f16 decode, is not
     implemented.
2. **Prefill.**
   - llama.cpp's MMA flash-attention prefill is more mature. MiniInfer's flash v2 (E50/E60) is within
     the 0.85x target, not at parity.
3. **Sequential multi-turn reuse.**
   - llama-server's slot cache and host-RAM prompt cache already avoid recomputation when requests
     arrive one at a time. KVCacheX then saves nothing extra, and pays for paged attention.
   - In the agent loop KVCacheX is also 1.15x slower than MiniInfer's own simple prefix cache at equal
     reuse. That overhead is a profiling lead.

4. **KVCacheX's f16/int8 pools do not speed up decode** (s28 `bench-formats`). The paged kernel is
   fastest with f32 at every measured shape and length. The smaller formats only buy memory: at 8B
   and 64K, one attention call takes 3.79 ms with f32, 4.57 with f16 and 4.50 with int8.

## Architecture question

KVCacheX's measured value is sharing: memory capacity plus not recomputing a common prefix. Its
per-sequence throughput is lower, because MiniInfer's batch decode runs attention one sequence at a
time.

A paged kernel that processes many sequences in one launch, as vLLM's PagedAttention does, would
lift both the no-share and the shared arms. That is a redesign of MiniInfer's batch decode, not of
KVCacheX's block manager. It is the recommended next step for the KVCacheX line.

## Not applicable on T4 (from the upstream survey)

- 4-bit KV with tensor-core dequant;
- XQA, FA3 and PDL;
- `cp.async` pipelining;
- L2 tile rotation.

All of these need sm_80 or newer. Sources and the full ranking are in
`archive/reports/research/phase3-upstream.md`.
