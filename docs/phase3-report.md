# Phase III report: competitive specialization, correctness and release qualification

Branch `eng/v0.5-phase3` (MiniInfer), branched from `eng/v0.4-longctx` @ 3a43085. KVCacheX stays at
`kvx/v0.3-kv-formats` @ 6064bdb. Date: 2026-12-17. Nothing is merged into `main`, and no tag exists.

Companion documents:

- `docs/correctness-report.md`
- `docs/competitive-analysis.md`
- `docs/benchmark-methodology.md`
- `docs/audits/phase2-independent-audit.md`
- `docs/research/phase3-upstream.md`

## 1. Status in one paragraph

Phase III produced the following:

- an independent audit of Phase II;
- an upstream technique survey;
- a root-cause study of the int8 logit failure, with a fix;
- four GPU kernel changes (E57–E60), each verified by CPU emulation against an f64 or ggml
  reference and compiled by nvcc in CI;
- a rebuilt benchmark harness: 5 repetitions, rotated order, machine-written records, exact-PID
  VRAM, fair llama-server configurations;
- a new KVCacheX specialization workload (E61, concurrent shared-prefix sessions under one KV
  budget), implemented and checked on CPU;
- long-context retrieval with prose filler and decoys (E62).

**GPU status: one session (s26, Kaggle T4, 2026-12-17).** It ran every CUDA test in both weight
modes and same-session A/Bs of E57, E59 and E60 (3 rounds, rotated; record:
`results/raw/kaggle-t4-2026-12-17/s26`). The new kernels pass their GPU tests except one f64-reference
test that never reached a kernel (a test bug, fixed, re-run pending). E59 and E60 are faster than the
paths they replace, and E57 with one warp per row beats Candle's k-quant GEMV by 2–5.5%. The
comparisons against llama.cpp (the targets in §4) are **not yet re-measured**: that is session s27,
after the Kaggle quota resets. Until then the only engine-vs-engine numbers are Phase II's, which the
audit classified as provisional.

## 2. What was done

| id | change | verified by | GPU |
|---|---|---|---|
| audit | Independent adversarial audit of Phase II by a different model (Gemini via Antigravity), on clean clones | — | — |
| research | Upstream survey: llama.cpp, Candle, FlashAttention, FlashInfer, vLLM, SGLang, TensorRT-LLM, KIVI, KVQuant, PagedAttention, RadixAttention; ranked for the T4 | — | — |
| E56 | int8 K/V differential study: 5 MiniInfer arms plus an independent llama.cpp replay of the same token sequences | CPU, machine-written | — |
| E58 | Attention-sink protection for int8 K/V: first 4 positions in f16 (`MININFER_INT8_SINK`) | CPU study; emu 26/26; nvcc | **passed** `cuda_int8_kv_cache_matches_f16_cache` at the original 3.0 bound, every case, both weight modes (s26) |
| E59 | int8 K/V on the graph-captured device decode step, with E53 multi-tile split-K | emu, 0 failures; nvcc | **passed** its GPU test; decode x1.007–1.197 over the ordinary int8 path (s26 A/B); on by default |
| E60 | int8 prefill on the GQA-packed flash v2 kernel | emu, 26/26; nvcc | int8 prefill x1.002–1.189 over v1, identical tokens (s26 A/B); default; its f64-reference GPU test is **not yet run** (test bug, fixed in 5fadbf0) |
| E57 | Q4_K/Q6_K GEMV on the producer-written q8 input, 1/2/4 warps per row (`MININFER_CUDA_GEMV_K`) | emu, 5,232 checks, 0 failures; nvcc | **passed** both GPU tests (s26); nw1 decode x1.023–1.055 over Candle, nw2 x1.006–1.013, nw4 x0.969–0.996. Default since s26: `nw1` on cc 7.5 only, Candle elsewhere |
| harness | 5-rep ladders with equal work, rotated engine order, exact-PID VRAM, clocks, llama.cpp nsys/ncu, fair llama-server arms (`np3-pinned`, `np1-ram`), manifests, stage `p3ab` (same-session A/Bs of E57/E59/E60) | self-tests (54 + 53 checks) | `p3ab` ran (s26), manifest hashes verified; ladders pending (s27) |
| E61 | `bench --scenario concurrent` plus llama-server concurrent client (`np-fit`, `kvu`, `kvu-ram`), stage `sharedpfx` | CPU smoke; exact-mode token identity across arms | pending |
| E62 | Passkey with prose filler and decoys at 64K/128K, int8 and f16, optional llama.cpp on the same prompts | CPU smoke | pending |

## 3. Phase II errata

These follow from the audit. The Phase II report (`docs/phase2-report.md`) is left as written, and
this section supersedes it where they differ.

1. **"Every number comes from a committed raw record"** was untrue. The s20–s25 GPU numbers are
   transcriptions of notebook output (except `s20/passkey.log`), and all are single runs. Treat every
   Phase II GPU ratio as provisional.
2. **E47 int8 test**: it panicked on its first case (`(1, 1)`, 5.35 > 3.0), so its other three cases
   and the int8 flash prefill never ran with Q8_0 weights. "Every other case passes" was wrong.
   Fixed in E58: the test now runs every case.
3. **8B at 131,072 tokens**: the harness shrank the prompt to 131,040 + 32 generated tokens, and the
   VRAM figure comes from a sampler with a PID-fallback bug. Corrected in the Phase III harness
   (equal 131,040 for both engines, exact-PID sampling).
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

    It is unproven until the Phase III `repctx` arms run.
12. **KVCacheX** has no committed Phase II GPU artifacts. Its "all suites pass" rests on transcribed
    logs.

## 4. Targets

| target (brief) | Phase III status | latest evidence (provisional, Phase II) |
|---|---|---|
| decode ≥ 0.90x llama.cpp at 4K / 16K / 32K / 64K | **not re-measured against llama.cpp**. E57 nw1 adds 5.0% at 8B 4K and 2.3% at 8B 32K over the s26 baseline (same-session A/B) | 8B 0.89 / 0.97 / 0.84 / 0.81 (s25) |
| prefill ≥ 0.85x | not measured | 8B 0.85–0.95 (s25) |
| keep 128K int8 capacity and the long-context int8 decode advantage | E59/E60 keep the format; capacity unchanged (+512 KiB of sink copies on 8B) | 8B 128K int8 on T4; decode 1.47–2.22x vs q8_0 at 32K–128K (s23) |
| int8 prefill toward 0.85x | E60: x1.019 / 1.122 / 1.189 at 8B 4K / 16K / 32K and x1.002–1.029 on 3B over the v1 int8 prefill (s26). Against llama.cpp q8_0: not re-measured (s27) | 0.74–0.85x vs q8_0 (s23) |
| find and fix the int8 logit deviation | **done** (E56 → E58): CPU study, then the GPU test that failed in Phase II passes every case at the unchanged 3.0 bound (s26) | — |
| retrieval at 64K/128K, multiple depths, seeds, distractors | harness done (E62); not run | 27/27 at 4K–32K, repeated filler (s20/s25) |
| KVCacheX: one realistic, repeatable advantage, or a clear "none" | candidate implemented (E61); not run on GPU | branching 1.65x (s25), unproven |
| finish the GPU kernel-timing benchmark (KVCacheX `bench-formats`) | KVCacheX 6064bdb writes JSON after every case; not re-run | timed out at 1,200 s in s23 |

## 5. Hardware compatibility matrix

| platform | backend | status | evidence |
|---|---|---|---|
| NVIDIA T4 (sm_75), Linux, CUDA 12.x / 13.0 | CUDA | Phase II features tested (provisional); Phase III kernels pass their GPU tests except the int8 f64-reference test, which has not run yet (test bug, fixed) | s18–s26 |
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

1. **GPU validation of E57–E60:** done in s26 except `cuda_int8_kv_kernels_match_f64_reference`,
   which failed before reaching a kernel (test bug, fixed in 5fadbf0). It must pass in both weight
   modes in s27.
2. **Re-measurement of the Phase II GPU claims** with the Phase III harness: 5 repetitions, rotated,
   machine-written (`ladder`, `int8ladder` at 4K–128K on 8B/3B). Until then, no performance number
   may be presented as a result.
3. Retrieval at 64K/128K (`passkey`).
4. Owner decision on the int8 tolerance policy (`docs/correctness-report.md` §2).
5. Stale docs flagged by the audit: README, BENCHMARKS, GPU_VALIDATION, known-limitations,
   CHANGELOG, and code comments that cite Phase II numbers.
6. ~~Default-off switches need a measured decision~~: decided from s26. `MININFER_CUDA_GEMV_K`
   defaults to `nw1` on cc 7.5 only (the one measured architecture); its tests and the s27 ladders
   run with that default.

**KVCacheX `kvx/v0.3-kv-formats`:**

1. A committed, machine-written GPU validation record. Phase II has none.
2. `bench-formats` kernel timings, now resumable per case.
3. The E61 result. Without a demonstrated workload advantage, KVCacheX's role is an internal paged
   cache, not a differentiator.

## 7. Merge and release plan (owner approval required for every step)

Order, each step only after the previous one is green:

1. **GPU session s26 (Kaggle commit run 384176891): done.** E59 and E60 kept, E57 `nw1` made the
   cc 7.5 default, two test bugs fixed; nsys skipped (session budget). Its gate was:
   - every CUDA test passes, or each failure is explained and fixed;
   - p3ab ratios are recorded.
   For any switch whose A/B is not ≥ 1.00 within noise: keep it off, or revert it (E57 nw*, E59, E60).
2. **s27 (about 4–6 h, after the Kaggle quota resets on Sat 2026-12-19):**
   `test` first (the two fixed tests), then `ladder,int8ladder` with `LADDER_MODELS="8b 3b"`,
   `REPS=5`, `REPS_OVERRIDE="131072:3"`, then `passkey`. Then `sharedpfx`, `repctx` (8B) and the
   8B 32K `nsys` profile s26 skipped. Set `SESSION_BUDGET` from the stage limits, not a guess.
3. **s28: KVCacheX** `kvx` stage at 6064bdb plus `bench-formats`. Commit the artifacts on the
   KVCacheX branch.
4. **Write the measured results into this report**, replacing every "not measured".
5. **Merges** (owner):
   - KVCacheX `kvx/v0.3-kv-formats` → its main, as a merge commit, if its record is green;
   - MiniInfer `eng/v0.3` → `eng/v0.4-longctx` → `eng/v0.5-phase3` as one PR into `main`, with
     `KVCACHEX_REV` re-pinned to the merged KVCacheX commit.
6. **Tags** only on the owner's word. A suggested `v0.3.0` would name the int8 long-context
   capability as experimental.

Never: force-push, push to `main`, or tag without approval.

## 8. Decision (as of 2026-12-17)

**MiniInfer: needs more engineering.**

- The Phase III code is complete as far as CPU, emulation and nvcc can verify it.
- Release qualification needs the GPU runs above. The v0.2 already on `main` is unaffected.
- **Wins (provisional):**
  - fits Llama-3.1-8B at 128K on a 15 GB T4 with an 8-bit KV cache;
  - decodes 1.5–2.2x faster than llama.cpp's q8_0 KV path at 32K–128K.
- **Losses:**
  - f16 decode (0.81–0.97x on 8B);
  - prefill (0.85–0.95x f16; 0.74–0.85x int8);
  - against llama.cpp f16 wherever f16 fits.
- The int8 long-context path is the candidate for an **experimental research release** once s26/s27
  confirm it.

**KVCacheX: needs more engineering, possibly an architectural change in how MiniInfer uses it.**

- Its one plausible advantage is memory sharing among concurrent sessions with a common prefix (E61).
- In sequential reuse workloads llama-server's slot and host-RAM caches match or beat it (s25,
  provisional).
- If E61 shows a capacity advantage but slower per-token decode, the next step is batched paged
  attention across sequences in MiniInfer's batch path. That is a redesign of the integration, not of
  KVCacheX's block manager.
- If E61 shows no advantage over `kvu-ram`, this report will say plainly that KVCacheX has no
  demonstrated workload advantage over llama-server on the T4.

## 9. Achievements vs hypotheses

**Achieved (verified on CPU, emulation or CI):**

- the root cause of the int8 deviation (attention sink plus Q8_0 activation amplification);
- the sink fix;
- int8 format parity with llama.cpp q8_0 on CPU;
- kernel correctness of E57–E60 in emulation, and nvcc compilation;
- GPU tests of E57, E58 and E59 (s26); E60 through the int8 cache test and identical end-to-end
  tokens, its f64-reference test pending;
- E59 and E60 faster than the paths they replace, E57 nw1 faster than Candle's k-quant GEMV
  (s26, T4, 3 rounds; not yet compared with llama.cpp);
- token-identical results across the KV cache arms in exact mode;
- a harness that can produce defensible numbers.

**Hypotheses (unmeasured):**

- E57 closes the 4K decode gap against llama.cpp (it adds 5% at 8B 4K; s25 had 0.89x);
- E60 lifts int8 prefill toward 0.85x of llama.cpp q8_0 (it adds 2–19% over v1);
- E61 gives KVCacheX a concurrency advantage at a fixed budget;
- every Phase II ratio holds under 5-rep measurement.
