# Phase III report: competitive specialization, correctness and release qualification

Branch `eng/v0.5-phase3` (MiniInfer), branched from `eng/v0.4-longctx` @ 3a43085. KVCacheX stays at
`kvx/v0.3-kv-formats` @ 6064bdb. Written 2026-12-17; measured results filled in 2026-12-19 from GPU sessions s26 (Kaggle T4) and s27
(Colab T4), and on 2026-12-21 from s28 (Kaggle T4: long-context perplexity, KVCacheX validation). Nothing is merged into `main`, and no tag exists.

Companion documents:

- `docs/correctness-report.md`
- `docs/competitive-analysis.md`
- `docs/benchmark-methodology.md`
- `archive/reports/audits/phase2-independent-audit.md`
- `archive/reports/research/phase3-upstream.md`
- raw records: `results/raw/kaggle-t4-2026-12-17/s26`, `results/raw/colab-t4-2026-12-17/s27`,
  `results/raw/kaggle-t4-2026-12-20/s28` (README in each)

## 1. Status

Phase III produced:

- an independent audit of Phase II;
- an upstream technique survey;
- a root-cause study of the int8 logit failure, with a fix;
- four GPU kernel changes (E57–E60);
- a rebuilt benchmark harness: 5 repetitions, rotated order, machine-written records, exact-PID VRAM,
  fair llama-server configurations;
- a KVCacheX specialization workload (E61, concurrent shared-prefix sessions under one KV budget);
- long-context retrieval with prose filler and decoys (E62).

**GPU sessions: s26 (Kaggle T4, kernel tests and same-session A/Bs), s27 (Colab T4, the
engine-vs-engine re-measurement) and s28 (Kaggle T4, long-context perplexity and the KVCacheX
validation record).** Every CUDA test now passes in both weight modes, including the
int8 f64-reference test that s26 could not run (s27 cell A, 23/23 twice).

The headline results on one T4 (all ratios MiniInfer / llama.cpp, 5 repetitions per side unless
marked n=3):

- **Long-context int8 decode is the clear MiniInfer advantage:**
  - against llama.cpp's q8_0 KV: 1.62x at 32K and 2.14x at 64K (primary), and 2.90x at 128K
    (n=3, supporting);
  - int8 prefill is at 0.90 / 0.92 / 0.98x;
  - retrieval with int8 KV: 12/12 at 64K and 128K.
- **f16 decode misses the 0.90x target at 8B 32K/64K and 3B 16K/64K:**
  - 8B: 1.01x at 4K (no difference established), 0.90 at 16K, 0.87 at 32K, 0.84 at 64K;
  - 3B: 0.90 / 0.81 / 0.94 / 0.84.
- **Prefill meets the 0.85x target:** 0.86–0.94 with f16 KV (3B 4K at the threshold, range 0.83–0.88);
  0.90–0.98 with int8 KV.
- **Long-context validation (s28, one run each, §4.6):**
  - int8 KV moves perplexity by −0.003% at 32K and +0.018% at 64K against MiniInfer's own f16
    (llama.cpp q8_0: +0.096% at 32K);
  - top-1 agreement int8 vs f16 is 97.4–97.5%, with no f16-vs-f16 noise floor to judge it by;
  - 128K int8 has an absolute perplexity only (no f16 or llama.cpp reference fits);
  - **open:** MiniInfer f16 is 0.22–0.31% above llama.cpp f16 in every chunk at 32K on CUDA.
    At 512 tokens on CPU and Metal the two agreed within about 0.1%. The cause is not established.
- **KVCacheX has one demonstrated advantage: concurrent sessions sharing a long prefix.**
  - At an equal 6 GiB KV budget, its makespan is 0.61x / 0.66x of llama-server's best working
    configuration at 4 / 8 sessions (primary), and 0.71x at 16 sessions (n=3).
  - It also wins the warm branching workload (0.58x TTFT).
  - It loses the other three repeated-context workloads (1.27–1.31x slower) and branching with
    the cold request counted (1.06x slower).

## 2. What was done

| id | change | verified by | GPU |
|---|---|---|---|
| audit | Independent adversarial audit of Phase II by a different model (Gemini via Antigravity), on clean clones | — | — |
| research | Upstream survey: llama.cpp, Candle, FlashAttention, FlashInfer, vLLM, SGLang, TensorRT-LLM, KIVI, KVQuant, PagedAttention, RadixAttention; ranked for the T4 | — | — |
| E56 | int8 K/V differential study: 5 MiniInfer arms plus an independent llama.cpp replay of the same token sequences | CPU, machine-written | — |
| E58 | Attention-sink protection for int8 K/V: first 4 positions in f16 (`MININFER_INT8_SINK`) | CPU study; emu 26/26; nvcc | **passed** `cuda_int8_kv_cache_matches_f16_cache` at the original 3.0 bound, every case, both weight modes (s26, s27) |
| E59 | int8 K/V on the graph-captured device decode step, with E53 multi-tile split-K | emu, 0 failures; nvcc | **passed** its GPU test; decode x1.007–1.197 over the ordinary int8 path (s26 A/B); on by default |
| E60 | int8 prefill on the GQA-packed flash v2 kernel | emu, 26/26; nvcc | int8 prefill x1.002–1.189 over v1, identical tokens (s26 A/B); default; **passed** `cuda_int8_kv_kernels_match_f64_reference`, both weight modes (s27) |
| E57 | Q4_K/Q6_K GEMV on the producer-written q8 input, 1/2/4 warps per row (`MININFER_CUDA_GEMV_K`) | emu, 5,232 checks, 0 failures; nvcc | **passed** both GPU tests (s26); nw1 decode x1.023–1.055 over Candle, nw2 x1.006–1.013, nw4 x0.969–0.996. Default since s26: `nw1` on cc 7.5 only, Candle elsewhere |
| harness | 5-rep ladders with equal work, rotated engine order, exact-PID VRAM, clocks, llama.cpp nsys/ncu, fair llama-server arms (`np3-pinned`, `np1-ram`), manifests, stage `p3ab` (same-session A/Bs of E57/E59/E60) | self-tests (54 + 53 checks) | `p3ab` ran (s26); ladders, int8 ladders, repctx ran (s27) |
| E61 | `bench --scenario concurrent` plus llama-server concurrent client (`np-fit`, `kvu`, `kvu-ram`), stage `sharedpfx` | CPU smoke; exact-mode token identity across arms | ran (s27): shared-4/8 5 rounds, shared-16 3 rounds; distinct-N control not run |
| E62 | Passkey with prose filler and decoys at 64K/128K, int8 and f16, optional llama.cpp on the same prompts | CPU smoke | ran (s27): 36 cases |

## 3. Phase II errata

These follow from the audit. The Phase II report (`archive/reports/phase2-report.md`) is left as written, and
this section supersedes it where they differ.

1. **"Every number comes from a committed raw record"** was untrue. The s20–s25 GPU numbers are
   transcriptions of notebook output (except `s20/passkey.log`), and all are single runs. Treat every
   Phase II GPU ratio as provisional.
2. **E47 int8 test**: it panicked on its first case (`(1, 1)`, 5.35 > 3.0), so its other three cases
   and the int8 flash prefill never ran with Q8_0 weights. "Every other case passes" was wrong.
   Fixed in E58: the test now runs every case.
3. **8B at 131,072 tokens**: the harness shrank the prompt to 131,040 + 32 generated tokens, and the
   VRAM figure comes from a sampler with a PID-fallback bug. Corrected in the Phase III harness
   (exact-PID sampling; equal 131,039 for both engines, after s27 found that 131,040 + GEN + 1
   exceeded MiniInfer's max-ctx, fixed in 1c74950).
4. **llama.cpp quantized-KV decode at "less than half its f16 speed"** holds only at 64K
   (0.44x on 8B). At 4K/16K/32K the figures are 0.69 / 0.70 / 0.57x on 8B.
5. **The "3.8 ms GEMV gap" and "needs both GEMV and attention fixes for 0.9x at 64K"** came from a
   2-point 32K→64K line. The 4-point fit gives a 0.83 ms intercept gap; 0.9x at 64K needs about
   8.3 ms, which attention alone could supply.
6. **The s24 combine note** said 1,026 partitions; at `NSYS_MAXCTX=32896` there are 514.
7. **E55 prefetch gains** were +0.8% / +1.6%, and `32+pf` regressed by 1.2% at 32K.
8. **"E53 adds 4–18% on 3B"**: the 4K row is internally inconsistent (+2.4% from its own numbers).
   The corrected range is +2–18%.
9. **`cp.async` does not exist on sm_75.** The Phase II "next step" that relied on it is void.
10. **"GPU perplexity within 0.3% for both engines"**: the llama.cpp f16 figure for 1B was truncated
    and is missing. The five present deltas are ≤ 0.29%.
11. **The branching TTFT win (1.65x)**:
    - it excluded the cold first request;
    - it compared MiniInfer's TTFT with llama-server's `prompt_ms`;
    - llama-server was not pinned with `id_slot` and its RAM cache was not tuned;
    - a local scale-256 run (ENGINEERING_LOG) showed llama-server matching.

    s27 measured it with every request kept and llama-server's fair arms (§4): KVCacheX wins
    warm (0.58x) but is 1.06x slower with the cold request counted.
12. **KVCacheX** has no committed Phase II GPU artifacts. Its "all suites pass" rests on transcribed
    logs.

## 4. Targets and measured results

Session s27, Colab T4. Ratios are MiniInfer / llama.cpp medians, with the conservative range
(min/max to max/min) in brackets. Records: `results/raw/colab-t4-2026-12-17/s27`.

**Clocks.** Every point ran with both engines at the T4's software power cap (`sw_power_cap`).
SM clock medians, MiniInfer / llama.cpp, are shown per point. Where they differ widely the
difference is part of the measurement, not a correction applied to it:

- 8B 4K: 795 / 1110 MHz;
- 3B 32K: 1140 / 1005 MHz;
- 3B 64K: 1170 / 975 MHz.

### 4.1 f16 KV ladder (5 reps per side)

| model | ctx | prefill | decode | decode ranges overlap | SM MHz mi/ll |
|---|---|---|---|---|---|
| 8B | 4K | 0.89 [0.86–0.92] | 1.01 [0.97–1.07] | **yes**: no difference established | 795 / 1110 |
| 8B | 16K | 0.87 [0.85–0.91] | 0.90 [0.89–0.96] | no | 990 / 1005 |
| 8B | 32K | 0.89 [0.89–0.90] | 0.87 [0.85–0.90] | no | 1005 / 1005 |
| 8B | 64K | 0.94 [0.93–0.94] | 0.84 [0.83–0.85] | no | 1020 / 975 |
| 3B | 4K | 0.86 [0.83–0.88] | 0.90 [0.88–0.94] | no | 1005 / 1065 |
| 3B | 16K | 0.88 [0.85–0.90] | 0.81 [0.76–0.86] | no | 1080 / 1005 |
| 3B | 32K | 0.89 [0.87–0.91] | 0.94 [0.93–0.96] | no | 1140 / 1005 |
| 3B | 64K | 0.92 [0.91–0.92] | 0.84 [0.82–0.85] | no | 1170 / 975 |

The 3B 16K decode point (0.81, between 0.90 at 4K and 0.94 at 32K, with MiniInfer's widest range,
35.70–39.70 tok/s) is an unexplained anomaly. It is reported as measured.

**Where the f16 decode time goes (8B, 32K, nsys).**

- MiniInfer: 59.6 ms of kernel time per token; GEMV 38.6 ms (65%), attention 19.3 ms (32%).
- llama.cpp: 43.9 ms per token in total, by difference of two captures.
- llama.cpp's attention/GEMV split from the same method (10.4 / 31.6 ms) is not used. 10.4 ms for
  about 4 GiB of f16 KV per token would need roughly 410 GB/s, above the T4's ~320 GB/s peak, so
  the by-difference grouping misattributes time.
- The by-difference total does not reconcile either. llama.cpp's measured decode is 18.46 tok/s,
  or 54.2 ms per token, about 10 ms more than its 43.9 ms kernel total. MiniInfer's capture
  reconciles: 59.6 ms of kernels, 61.7 ms of wall per token, against 62.5 ms in the ladder.
- The measured per-token gap is therefore **8.3 ms** (62.5 vs 54.2 ms). The llama.cpp by-difference
  method is unreliable as a whole, so no per-group comparison is drawn. The GEMV comparison is a
  lead, not a finding.

### 4.2 int8 KV ladder, 8B (MiniInfer int8-absmax-token-head vs llama.cpp q8_0; nearest format, not identical)

| ctx | prefill | decode | MiniInfer / llama.cpp decode tok/s | n | VRAM MiB mi/ll | SM MHz mi/ll |
|---|---|---|---|---|---|---|
| 32K | 0.90 [0.89–0.94] | **1.62 [1.58–1.65]** | 17.68 / 10.91 | 5/5 | 7304 / 7046 | 1035 / 1005 |
| 64K | 0.92 [0.92–0.93] | **2.14 [2.11–2.23]** | 13.39 / 6.26 | 5/5 | 9416 / 9268 | 1035 / 975 |
| 128K (prompt 131,039) | 0.98 [0.98–0.99] | 2.90 [2.80–3.02] | 8.99 / 3.10 | 3/3, supporting | 13608 / 13922 | 1050 / 930 |

**Cross-stage comparison (exploratory).** MiniInfer int8 against llama.cpp *f16*, same runtime but
different stages:

- 32K: 17.68 vs 18.46 tok/s (0.96x);
- 64K: 13.39 vs 14.18 tok/s (0.94x).

So at 32K and 64K, llama.cpp's f16 KV still decodes slightly faster than MiniInfer's int8.

### 4.3 Targets

| target (brief) | result |
|---|---|
| decode ≥ 0.90x llama.cpp at 4K / 16K / 32K / 64K | **not met.** 8B: 4K no difference established; 16K at the threshold (range dips to 0.89); 32K 0.87 and 64K 0.84 miss. 3B: 4K at the threshold (range 0.88–0.94); 16K 0.81, 64K 0.84 miss; 32K 0.94 meets |
| prefill ≥ 0.85x | **met**: 0.86–0.94 (f16), 0.90–0.98 (int8 vs q8_0). 3B 4K is at the threshold (0.86, range 0.83–0.88) |
| keep 128K int8 capacity and the long-context int8 decode advantage | **met**. 8B at 131,039 prompt tokens runs in 13,608 MiB (13.3 GiB of the T4's 15 GiB). llama.cpp q8_0 also fits (13,922 MiB), so capacity is not a differentiator. Decode 1.62x / 2.14x vs q8_0 at 32K / 64K (primary); 2.90x at 128K (n=3) |
| find and fix the int8 logit deviation | **done** (E56 → E58). The Phase II failing test passes every case at the unchanged 3.0 bound (s26, s27). The f64-reference kernel test passes in both weight modes (s27) |
| retrieval at 64K/128K, multiple depths, seeds, distractors | **done** (E62, §4.5) |
| perplexity and token agreement at 64K/128K | **partly done** (s28, §4.6). 32K and 64K: int8 vs f16 perplexity and agreement. 128K: int8 perplexity only, no reference fits. llama.cpp comparison at 32K only (its perplexity tool runs out of host RAM at 64K). A systematic 0.28% f16 offset against llama.cpp at 32K is open |
| KVCacheX: one realistic, repeatable advantage, or a clear "none" | **one advantage demonstrated**: concurrent shared-prefix sessions (§4.4). No advantage in sequential repeated-context workloads except warm branching |
| finish the GPU kernel-timing benchmark (KVCacheX `bench-formats`) | **done** (s28, §4.7). The result is negative for speed: f16 and int8 pools save memory but decode slower than f32 at every point |

### 4.4 KVCacheX workloads (8B, f16 KV)

**Concurrent shared-prefix (E61).** N sessions share an 8192-token prefix, plus 256 own tokens and
128 generated each, all submitted at t = 0.

The KV budget is equal at 49,152 cells (6 GiB). The KVCacheX pool is
`floor(budget / (16 × bytes per position))` blocks, exactly 6144 MiB here. Total process VRAM is not
equal:

| arm | process VRAM | KV cells held |
|---|---|---|
| KVCacheX | 11,266 MiB | 49,152 |
| llama-server `kvu` (`-c 49152`) | ~10,840 MiB | 49,152 |
| llama-server `np-fit` (5 slots × 8,576) | 10,102 MiB | 42,880 |

- KVCacheX vs `kvu`: the ~420 MiB gap is MiniInfer's fixed overhead (compare 5,704 vs 5,368 MiB at
  8B 4K in the ladder).
- `np-fit`: it holds fewer cells, about 784 MiB less KV.

| sessions | rounds | KVCacheX makespan | best llama-server (np-fit) | ratio | KVCacheX TTFT p95 / np-fit | KVCacheX no-share / np-fit |
|---|---|---|---|---|---|---|
| 4 | 5 | 27.4 s [26.1–27.5] | 45.0 s [44.6–45.8] | **0.61x** | 0.32x | 1.34x |
| 8 | 5 | 42.2 s [42.2–43.3] | 63.9 s [63.8–64.4] | **0.66x** | 0.25x | 1.89x |
| 16 | 3, supporting | 59.9 s [59.8–60.0] | 84.0 s [83.9–84.0] | 0.71x | 0.24x | 2.88x |

Min-max ranges do not overlap at any N.

**Two mechanisms.**

1. **Compute (every N).** KVCacheX prefills the shared prefix once and reuses it: 24,576 reused
   tokens at N = 4. llama-server's `np-fit` reused nothing at N = 4, because each session landed in
   its own slot. At N = 4 capacity is not binding (5 slots for 4 sessions), yet KVCacheX is 0.61x.
2. **Capacity (N ≥ 8).** `np-fit` runs at most 5 sessions at once, while KVCacheX runs all 8 or 16.
   `np-fit` reused 24,576 / 90,112 tokens at N = 8 / 16, when queued sessions landed in a slot that
   already held the prefix.

**What isolates sharing.**

- The `kvcachex-noshare` arm, same pool, no sharing, is 1.34x–2.88x *slower* than `np-fit`. So the
  gain is prefix sharing, not paged attention, which is slower here.
- The no-shared-prefix control (`distinct-N`) did not run (stage time limit).

**llama-server `kvu` / `kvu-ram`** (one unified buffer of 49,152 cells):

- At N = 4 they complete, but are 1.32x slower than `np-fit`.
- At N = 8 and 16 they fail every request. Admitted sessions grow past the buffer (8 × 8,576 >
  49,152), and the server returns "failed to find free space in the KV cache", then "Context size
  has been exceeded".
- This is the engine's documented behaviour without preemption, not a harness fault.

**Sequential repeated-context workloads (`repctx`, 5 rounds).** Warm figures leave out the cold first
request. The llama.cpp figure is client-side TTFT of its best arm (HTTP included, about 30 ms here).

| workload | KVCacheX | best llama-server | result |
|---|---|---|---|
| shared-system | 882 ms | np1 696 ms | 1.27x slower |
| doc-rotation | 21,652 ms | np3-pinned 16,961 ms | 1.28x slower |
| branching | 2,179 ms | np1 3,734 ms | **0.58x** (warm). With the cold request: 12,652 vs 11,904 ms, 1.06x slower |
| agent | 15,169 ms | np3-pinned 11,554 ms | 1.31x slower; also 1.15x slower than MiniInfer's own `lcp` cache (13,202 ms) with equal reuse: KVCacheX-path overhead, a profiling lead |

### 4.5 Retrieval (E62)

Llama-3.1-8B Q4_K_M, prose filler, 4 decoy numbers per prompt, depths 0.1 / 0.5 / 0.9, 2 seeds.
Prompts were sized by MiniInfer's own token count: 65,432–65,437 tokens at 64K and
131,022–131,028 at 128K.

| engine | int8 / q8_0, 64K | int8 / q8_0, 128K | f16, 64K |
|---|---|---|---|
| MiniInfer | 6/6 | 6/6 | 6/6 |
| llama.cpp | 5/6 | 6/6 | 5/6 |

- MiniInfer int8 matches f16 at 64K. At 128K int8 passes 6/6, but there is no f16 reference: f16 KV
  for 8B at 128K does not fit the T4.
- llama.cpp's two misses are the same case (64K, depth 0.5, seed 1) with the same decoy answer under
  both KV types, so they are not KV-related. The cause is untested. The leading candidate is the
  prompt format: llama.cpp read the same text without the chat template, about 9 tokens fewer.
- n = 2 seeds per cell. This is not evidence that either engine retrieves better.

### 4.6 Long-context perplexity and token agreement (s28)

Llama-3.1-8B Q4_K_M on *War and Peace* (Gutenberg #2600, 775,709 tokens). Chunks of `n_ctx` tokens,
BOS per chunk, second half scored (llama-perplexity's rule). CUDA flash prefill in 512-token pieces.
One run each. The ± values are standard errors over the scored tokens, not run-to-run dispersion.

| engine | KV | n_ctx | chunks | scored | perplexity |
|---|---|---:|---:|---:|---|
| MiniInfer | f16 | 32,768 | 6 | 98,298 | 9.4985 ± 0.0764 |
| MiniInfer | int8 | 32,768 | 6 | 98,298 | 9.4981 ± 0.0764 |
| llama.cpp | f16 | 32,768 | 6 | same rule | 9.4720 ± 0.0761 |
| llama.cpp | q8_0 | 32,768 | 6 | same rule | 9.4811 ± 0.0762 |
| MiniInfer | f16 | 65,536 | 4 | 131,068 | 9.3661 ± 0.0656 |
| MiniInfer | int8 | 65,536 | 4 | 131,068 | 9.3678 ± 0.0656 |
| MiniInfer | int8 | 131,072 | 2 | 131,070 | 9.2392 ± 0.0642 |

int8 vs f16, position by position: top-1 agreement 97.407% at 32K and 97.476% at 64K. The mean
|Δ logprob| is 0.046 and the p99 0.28 at both lengths.

- **8-bit KV costs almost no perplexity at 32K/64K:** −0.003% and +0.018% from f16. llama.cpp's
  q8_0 costs +0.096% at 32K. This is one run on one text, so it is not a ranking of the two formats.
- **The agreement figure has no noise floor.** No f16-vs-f16 run with a different kernel or batch
  exists, so 97.4% cannot be called good or bad on its own.
- **128K:** int8 perplexity only. f16 at 128K does not fit the T4. llama-perplexity holds a whole
  chunk's logits in host RAM (33.6 GB at 64K), so it was run at 32K only. The values at different
  lengths cover different token sets and are not comparable with each other.
- **Open: MiniInfer f16 sits 0.22–0.31% above llama.cpp f16 in every one of the six 32K chunks.**
  The offset is systematic, not one outlier. On CUDA at 512 tokens (s25) the same 8B file was
  already +0.14% (3B −0.03%). On CPU and Metal at 512 tokens the engines agreed within about 0.1%.
  So the offset is partly a CUDA/8B effect, and it about doubles at 32K. The cause is not
  established.
  - A code read rules out the Llama-3.1 RoPE scaling formula: both engines take it from the GGUF
    `rope_freqs.weight` tensor.
  - Remaining leads: f32 rope-angle rounding at large positions (the engines form the angles
    differently), the CUDA GEMV/flash numerics, and the batch shape (512 vs 2048/512).

  Until this is resolved, the docs do not say that MiniInfer's CUDA perplexity matches
  llama.cpp's.

### 4.7 KVCacheX validation and KV-format kernels (s28)

The `kvx` stage at 6064bdb passed: 22 steps, exit 0. All 172 tests passed, with 2 ignored and none
failed. Every paged-attention accuracy group passed against the f64 CPU reference, including formats
and split-K up to 65,537 positions. Record: `results/raw/kaggle-t4-2026-12-20/s28/kvx/`.

`bench-formats` timed the paged kernels on Llama-3.2-1B/3B and 3.1-8B shapes, 4K–64K positions, at
1 query (decode) and 512 queries (prefill). Median of 5 rounds.

| shape, 65,536 positions, 1 query | f32 µs | f16 µs | int8 µs |
|---|---:|---:|---:|
| 1B (32/8, d64) | 3351.8 | 3550.5 | 3996.3 |
| 3B (24/8, d128) | 3255.1 | 4006.7 | 4095.2 |
| 8B (32/8, d128) | 3794.6 | 4567.1 | 4497.7 |

- **The smaller formats buy memory, not speed.** f32 is the fastest decode format at all 12 shape ×
  length points. The int8 kernels read stored K/V at 17–35 GB/s, far under the T4's ~320 GB/s, so
  dequantization and arithmetic set the time, not bandwidth.
- At 512 queries the flash kernel is 17–48x faster than split-K. int8 is 6.5–18.8% slower than f16.
- The `max abs err` column checks each format against a reference built from its own stored values.
  It measures kernel arithmetic, not quantization error.

## 5. Hardware compatibility matrix

| platform | backend | status | evidence |
|---|---|---|---|
| NVIDIA T4 (sm_75), Linux, CUDA 12.x / 13.0 | CUDA | **tested**: all 23 CUDA tests pass in both weight modes; Phase III performance measured: same-session A/Bs, 3 rounds (Kaggle, s26); engine-vs-engine ladders, 5 reps (Colab, s27) | s18–s27 |
| NVIDIA RTX 4070 Laptop (sm_89), Windows, CUDA 12.8 | CUDA | v0.1-era run only. f32 mode passed; one quantized test failed (3.32 > 3.0). Not re-run since | `results/raw/windows_cuda` |
| sm_80 / sm_86 / sm_89 / sm_90 | CUDA | **untested**. Kernels need sm_75+ (`mma.sync m16n8k8`). No sm_80-specific path (`cp.async`, bf16) | — |
| below sm_75 | CUDA | unsupported: rejected at construction | code |
| Apple M1 | Metal | tested (Phase II, 1B at 8K: 0.82x llama.cpp decode, verified) | `results/raw/m1-metal-2026-12-17` |
| Apple M1 | CPU | tested; all E56/E61/E62 CPU work here | this report |
| x86-64 AVX2 (Kaggle Xeon) | CPU | tested in v0.3 (E41) | `results/raw/kaggle-cpu-2026-12-12` |
| Windows x86-64 | CPU / CUDA build | CI builds both (`check (windows-latest)`, `cuda-windows`) | CI |
| KV formats | f32, f16 everywhere; int8 contiguous cache on CUDA only; int8 KVCacheX pools on CUDA only | code |
| models | Llama-family GGUF (SmolLM2, Llama-3.2-1B/3B, Llama-3.1-8B); Q8_0, Q4_K_M, Q5_0 mixes | Phase I/II |

## 6. Release blockers

**MiniInfer `eng/v0.5-phase3`:**

1. ~~GPU validation of E57–E60~~: done. All 23 CUDA tests pass in both weight modes (s27).
2. ~~Re-measurement of the Phase II GPU claims~~: done (§4).
3. ~~Retrieval at 64K/128K~~: done (§4.5).
4. **Owner decision on the int8 tolerance policy** (`docs/correctness-report.md` §2).
5. ~~Stale docs~~: done (6e4cb24). README, BENCHMARKS, GPU_VALIDATION, CHANGELOG,
   known-limitations, model/platform support, architecture and code comments now carry the s27
   figures and the audit's E53/E55 corrections. Historical records (ENGINEERING_LOG,
   phase2-report, raw READMEs) are left as written.
6. **Perplexity and token agreement at 64K/128K**: partly done (s28, §4.6). 32K/64K int8 vs f16
   are in, and so is 128K int8 perplexity. Still open:
   - the systematic 0.28% f16 offset against llama.cpp at 32K on CUDA. It is +0.14% at 512 tokens
     on CUDA (s25), and the cause is unknown. Next: a 4K/16K CUDA comparison with llama.cpp, and a
     MiniInfer run with f64 rope angles to test the rounding lead;
   - **token agreement and a perplexity reference at 128K: a resource blocker.** f16 KV for 8B at
     128K needs about 16 GiB, more than the T4's 15 GiB. llama-perplexity at 128K needs about
     67 GB of host RAM for logits. Meeting this brief requirement needs a ≥24 GB GPU and a larger VM,
     which needs the owner's authorization;
   - an f16-vs-f16 noise floor for the agreement figure.
7. **The f16 decode target is missed** at 8B 32K/64K and 3B 16K/64K. It does not block an experimental release of the
   int8 path, but a general "competitive with llama.cpp" claim cannot be made.

**KVCacheX `kvx/v0.3-kv-formats`:**

1. ~~A committed GPU validation record~~: done (s28, `--full` PASS, §4.7). The KVCacheX branch has it
   at dd500d6 (`results/gpu-validation/tesla-t4-20261220T174401Z-6064bdb305e7/`). Its summary, run
   info and `bench-formats` log are byte copies whose sha256 equals the run manifest.
2. ~~`bench-formats` kernel timings~~: done (s28). f16/int8 pools are slower than f32 at decode
   (§4.7); the release notes must say that the formats trade speed for memory.
3. The `distinct-N` control for E61 (optional: `kvcachex-noshare` already isolates sharing).

## 7. Merge and release plan (owner approval required for every step)

1. **s26 (Kaggle): done.** Kernel tests and same-session A/Bs. E59 and E60 kept; E57 `nw1` became
   the cc 7.5 default.
2. **s27 (Colab): done.** Tests, nsys, f16 and int8 ladders, E61, `repctx`, E62. Results in §4.
3. **s28 (Kaggle): done.** KVCacheX `kvx` stage at 6064bdb with `bench-formats`; long-context
   perplexity and agreement (§4.6, §4.7). Records in `results/raw/kaggle-t4-2026-12-20/s28`.
4. **A 4K/16K CUDA perplexity comparison with llama.cpp**, to locate the 0.28% f16 offset
   (blocker 6). It fits a free T4 session.
5. ~~Update the stale docs~~: done (6e4cb24).
6. **Merges** (owner):
   - KVCacheX `kvx/v0.3-kv-formats` → its main, as a merge commit, once s28 is green;
   - MiniInfer `eng/v0.3` → `eng/v0.4-longctx` → `eng/v0.5-phase3` as one PR into `main`, with
     `KVCACHEX_REV` re-pinned to the merged KVCacheX commit.
7. **Tags** only on the owner's word. A suggested `v0.3.0` would name the int8 long-context path
   (8B at 128K on a 15 GB T4) as experimental, and would state the f16 decode gap.

Never: force-push, push to `main`, or tag without approval.

## 8. Decision (as of 2026-12-21)

**MiniInfer: candidate for an experimental research release of the int8 long-context path.**
Not a general release.

- **Wins (primary, 5 reps):**
  - long-context decode with an 8-bit KV cache, 1.62x / 2.14x faster than llama.cpp's q8_0 path
    at 32K / 64K;
  - int8 prefill at 0.90 / 0.92x of llama.cpp q8_0.
- **Supporting:**
  - 2.90x decode at 128K, prefill 0.98x (n=3);
  - retrieval intact with int8 KV (12/12, 64K and 128K; n = 2 seeds per cell);
  - int8 KV perplexity within 0.02% of f16 at 32K and 64K (s28, one run).
- **Not a differentiator:** both engines fit 8B at 128K with 8-bit KV. MiniInfer uses 314 MiB less
  (13,608 vs 13,922 MiB).
- **Losses:**
  - f16 decode at 8B 32K/64K and 3B 16K/64K (0.81–0.87x);
  - against llama.cpp's own f16 cache, which still decodes slightly faster than MiniInfer int8
    at 32K and 64K (0.94–0.96x, exploratory);
  - f16 prefill, at 0.86–0.94x: within the target, but still behind.
- **Before release:**
  - the owner's tolerance decision;
  - the merges;
  - either an explanation of the 0.28% CUDA f16 perplexity offset against llama.cpp, or a release
    note stating it;
  - **an unmet brief requirement:** token agreement (and any reference perplexity) at 128K. It
    cannot run on a T4: f16 KV does not fit, and llama-perplexity's logits exceed the VM's RAM. The
    owner either accepts the gap, with 128K backed by int8 perplexity and retrieval only, or
    authorizes a larger GPU.
- The scope of the win is narrow. Llama-3 GGUF on one T4 generation, against llama.cpp's quantized
  KV path. It is not a general speed advantage.

**KVCacheX: one demonstrated advantage; keep it as MiniInfer's multi-session cache.**

- **Concurrent sessions sharing a long prefix:** 0.61x / 0.66x of llama-server's best working
  makespan at 4 / 8 sessions, at an equal KV budget and with every request completed (primary).
  0.71x at 16 (n=3).
- The advantage comes from computing and storing the prefix once. Paged attention without sharing is
  slower than llama-server.
- **Sequential repeated-context workloads:** llama-server's slot and host-RAM caches win three of
  four (1.27–1.31x). The fourth, branching, is a warm-only win.
- **Release:** the s28 record is green, so the KVCacheX branch is ready for the owner's merge
  decision. The release notes must say that f16/int8 pools save memory and decode slower than f32.
- **Next engineering step:** batched paged attention across sequences in MiniInfer's batch decode.
  It would lift the no-share arm, and so the shared one. It is a redesign of the integration, not of
  KVCacheX's block manager.

## 9. Achievements vs hypotheses

**Achieved (measured on GPU, s26/s27, T4):**

- the root cause of the int8 deviation (attention sink plus Q8_0 activation amplification), and the
  sink fix, passing the unchanged 3.0 bound;
- every CUDA test passing in both weight modes, including the f64-reference int8 kernel test;
- E59 and E60 faster than the paths they replace; E57 nw1 faster than Candle's k-quant GEMV;
- the long-context int8 decode advantage over llama.cpp q8_0, re-measured with 5 repetitions
  (1.62x / 2.14x; 2.90x at n=3);
- prefill ≥ 0.85x at every point (3B 4K at the threshold);
- retrieval at 64K/128K with decoys;
- long-context perplexity at 32K/64K/128K, with int8 within 0.02% of f16 (s28);
- a green KVCacheX `--full` validation record with the format benchmark (s28);
- a KVCacheX advantage on concurrent shared-prefix sessions;
- a harness whose s27 bugs (128K off-by-one, passkey sizing, prompt echo) were found and fixed
  before the affected numbers were taken.

**Hypotheses that did not hold, or remain open:**

- f16 decode ≥ 0.90x at long context: not met at 8B 32K/64K and 3B 16K/64K. E57 closed the 4K gap (8B 4K: no
  difference established).
- The Phase II branching win: holds only warm (0.58x); with the cold request it reverses (1.06x
  slower).
- `kvu` as llama-server's strongest configuration for shared prefixes: false. It is slower at 4
  sessions and fails at 8 and 16.
- Where llama.cpp's f16 decode advantage comes from: its nsys split is not usable (§4.1). Open.
- That f16/int8 KVCacheX pools would also speed up paged decode: false on the T4 (§4.7). They save
  memory only.
- Why MiniInfer's CUDA f16 perplexity sits 0.28% above llama.cpp's at 32K (§4.6). Open.
