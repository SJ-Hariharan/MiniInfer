# MiniInfer + KVCacheX: Performance Escalation, Phase II — final report (2026-12-17)

**Branches:** all pushed, **none merged**.
- MiniInfer `eng/v0.4-longctx` (from `eng/v0.3`).
- KVCacheX `kvx/v0.3-kv-formats` (from `main` f5d4523; tip b9cb059).

There are no tags, no merges to `main` and no force-pushes. Every number below comes from a
committed raw record, named next to it (paths relative to the MiniInfer checkout unless they say
KVCacheX). The full reasoning is in `ENGINEERING_LOG.md` (E42–E55).

**GPU sessions used in Phase II.** All are Tesla T4 (sm_75, 15 GB); one GPU per process; never
compared across GPU types.

| session | where | code | what it settled |
|---|---|---|---|
| s21, s22 | Kaggle (cancelled, outputs recovered) | MiniInfer 93f9ef6 / 9920791, KVCacheX ced47d9 / c949b89 | KVCacheX f16/int8 GPU tests; flash v2 A/B; int8 format failure |
| s23 | Kaggle, 3.9 h | 2ced0de, KVCacheX b9cb059 | 8B/3B ladders 4K–128K, f16 and 8-bit KV; every KVCacheX GPU test |
| s24 | Colab | 66a29a2 | 8B decode profile at 32K; E53 grid A/B (8B, 3B) |
| s25 | Colab High-RAM | 49aa9fe → 31775d7 | E54 failure and fix; E55 A/B; 8B ladder with E53; quantized-KV perplexity; repeated context on the GPU; profile after E53/E54 |

## 1. Bottom line against the targets

| target (T4, Q4_K_M) | result | evidence |
|---|---|---|
| 8B prefill ≥ 0.85x llama.cpp | **Met**: 0.85 / 0.95 / 0.89 / 0.94x at 4K / 16K / 32K / 64K | s25 ladder (s23 agrees: 0.86–0.93x) |
| 8B decode ≥ 0.9x llama.cpp | **Met up to 16K, not beyond**: 0.89 / 0.97 / 0.84 / 0.81x (s23 before E53/E54: 0.92 / 1.01 / 0.75 / 0.70) | s25 ladder; the gap is quantified in §3 |
| 128K with int8 KV on a T4 | **Met**: Llama-3.1-8B at 131,072 tokens, peak 13,562 MiB; f16 cannot fit in either engine | s23 int8 ladder |
| A defensible advantage in a repeated-context or memory-constrained workload | **Two, both narrow and stated with their costs** (below) | s23, s25 |

**The two advantages:**

1. **Long context on a memory-bound GPU with 8-bit KV.**
   - On 8B, MiniInfer int8 decodes 1.47x / 1.73x / 2.22x faster than llama.cpp with q8_0 KV at
     32K / 64K / 128K, at the same VRAM (+180 to −378 MiB).
   - Quality is the same within noise: GPU perplexity is within 0.3% of f16 for both engines, and
     int8 passkey is 27/27.
   - The cost: prefill is 0.73–0.75x, so a single request only finishes sooner once it generates
     more than about 590 (32K), 880 (64K) or 1,110 (128K) tokens.
   - It is an advantage against llama.cpp's quantized-KV decode on this GPU, which runs at less
     than half its f16 speed. It is not an advantage over llama.cpp at f16.
2. **Branching conversations with KVCacheX.**
   - KVCacheX keeps every branch's blocks, so returning to an earlier branch reuses its prefix.
     llama-server's prompt cache recomputes from the fork.
   - 8B on the T4: 1,280 recomputed tokens against 3,200, and **1.65x lower summed TTFT** (2.51 s
     vs 4.15 s).
   - In the other three workloads (agent loop, document rotation, shared system prompt) KVCacheX
     avoids exactly as much recompute as llama-server, and is 1.3–1.4x slower per request.

**Correctness.**
- Every GPU test passes on the T4 except one: E47's int8-vs-f16 logit test (5.35 > 3.0). It
  fails on the int8 format itself at a 1-token prompt (§4). It was kept failing, not loosened.
- One regression was caught and fixed during the work: E54's norm order (§3).

**The distinctions the brief asked for:**
- Results marked "CPU emulation" ran the kernel source on the CPU.
- "CI" means real nvcc compilation.
- "GPU test" and "GPU benchmark" ran on the T4.
- Full-model numbers are only the ladder, replay and perplexity rows.

**Ledger.** E52–E55, plus E54's fix.

## 2. Competitive position (T4, same GGUF, llama.cpp 509468d `-fa 1`, one GPU each)

| workload | MiniInfer / llama.cpp | source |
|---|---|---|
| 8B prefill, f16 KV, 4K–64K | 0.85–0.95x | s25 |
| 8B decode, f16 KV, 4K / 16K / 32K / 64K | 0.89 / 0.97 / 0.84 / 0.81x | s25 |
| 3B prefill / decode, f16 KV, 4K–64K | 0.83–0.92x / 0.90 → 0.66x (before E53; E53 adds 4–18% on 3B, s24) | s23, s24 |
| 8B decode, 8-bit KV (int8 vs q8_0), 4K → 128K | 1.07 / 1.08 / 1.47 / 1.73 / 2.22x | s23 |
| 8B prefill, 8-bit KV, 4K → 128K | 0.85 / 0.78 / 0.75 / 0.73 / 0.74x | s23 |
| 3B decode / prefill, 8-bit KV, 4K → 128K | 1.07–2.24x / 0.85–0.97x | s23 |
| VRAM, Q4_K_M | 3B −8 to −694 MiB; 8B +276 to +336 MiB (f16), −378 MiB at 128K int8 | s23, s25 |
| 128K f16 | neither engine fits (16 / 14 GiB KV) | s23 |
| Perplexity, f16 KV (3B, 8B) | 41.671 vs 41.685; 27.828 vs 27.788 (±5% standard error) | s25 |
| Repeated context, branching (8B) | TTFT 1.65x lower; recompute 0.40x | s25 |
| Repeated context, agent / doc rotation / shared prompt (8B) | same recompute; TTFT 1.37 / 1.31 / 1.32x higher (against 4 slots) | s25 |
| Metal (M1) decode, 1B at 8K | 0.82x | M1 record |

Capacity is not performance. The 128K result is a capacity result, held by both engines at 8-bit
KV. The performance claim is the decode ratio measured there.

## 3. Diagnosis and what changed

### Prefill (target met)

- s20 (flash v1) had 8B prefill at 0.78x of llama.cpp at 4K, falling to 0.50x at 64K. The gap
  grew with context, so it was in attention.
- **E50 flash v2:**
  - one CTA per 64-query tile with K/V staged once per tile;
  - Q held in registers;
  - an online softmax with no score round trip.
- s22 A/B: 1.11 / 1.39 / 1.59x faster than v1 on 8B at 4K / 16K / 32K, with no range overlap.
- It became the default in E51.
- Result (s23): 8B prefill is **0.86 / 0.93 / 0.89 / 0.93x** llama.cpp at 4K / 16K / 32K / 64K,
  and 3B is 0.83–0.92x.

### Decode at long context (target not met; quantified below)

**s24 profile** (8B Q4_K_M at 32K, f16 KV, E36 grid, nsys split per token on `mi_pos_inc`):
74.7 ms GPU per token.

| kernel | ms/token | share | note |
|---|---|---|---|
| `mi_attn_part_vec_d128_g4` (split-K partitions) | 31.16 | 41.7% | reads 4.29 GB of K/V per token, about 138 GB/s of the T4's 320 |
| Q4_K GEMV (Candle mmvq) | 25.27 | 33.8% | weights |
| Q6_K GEMV | 8.48 | 11.3% | |
| `mi_attn_combine` | 5.85 | 7.8% | 1,026 partitions per head merged serially |
| `mi_add_rmsnorm_f32` | 2.74 | 3.7% | 43 µs a call on 128 threads |

What was done, each with a pre-set decision rule and a same-session A/B:
- **E53, partitions merge runs of tiles in-block** (online softmax across tiles):
  - this cuts the combine's work and the partition kernel's fixed per-block cost;
  - the default `auto` grid is two waves of resident blocks (50 per KV head on a T4);
  - 8B decode **+11% at 32K and +17% at 64K**, 3B +12% / +18%, identical greedy output (s24).
- **E54, norms on 1,024 threads with the row in registers.**
  - The first version changed the reduction order. s25's GPU tests caught that: with Q8_0
    weights, greedy decode left the ordinary path at a 0.07 margin, and the test accepts only
    near-ties (< 0.05).
  - The fix reproduces Candle's reduction order bit for bit. The CPU emulator now requires bit
    equality (the first version fails that check), and s25 passes.
- **E55, all of a tile's K/V loads issued before use:** +0.6% / +1.5% at 32K / 64K (s25). It is
  now the default, but it shows the partition kernel is not limited mainly by loads in flight.

**Where it stands (s25, 8B f16).**
- Decode ratio: 0.89 / 0.97 / 0.84 / 0.81x at 4K / 16K / 32K / 64K.
- Profile at 32K: **60.1 ms per token** (from 74.7).
  - Attention partitions: 21.5 ms (from 31.2).
  - Combine: 0.7 ms (from 5.9).
  - Norms: 0.8 ms (from 2.7).
  - Candle's Q4_K/Q6_K GEMV and q8_1 quantizer: 36.6 ms, now 61% of decode.
- Per-token time over the four ladder points:
  - MiniInfer ≈ 39 ms + 0.67 ms per 1K positions;
  - llama.cpp ≈ 35 ms + 0.49 ms per 1K positions.

**Why the 0.9x target is not met.** At 64K the remaining 15.8 ms per token is about 3.8 ms of
context-independent work (the GEMV path) plus about 12 ms of attention. The attention part reads
f16 K/V at about 195 GB/s against llama.cpp's 268 (T4 peak 320). Reaching 0.9x at 64K needs both:
- about 35% more effective bandwidth in the partition kernel;
- a weight GEMV on par with llama.cpp's.

E55's small gain says more loads in flight are not the main lever. The next candidates are in §9.

### Weights

- The E32 q8r duplicate exists only for Q8_0 weights on CUDA (+1.0–1.1 GiB on 1B).
  `MININFER_CUDA_GEMV=auto` skips it when memory is short.
- On Q4_K_M models VRAM is at parity with llama.cpp:
  - 3B: −8 to −68 MiB;
  - 8B: +276 to +336 MiB at f16 (s23).

## 4. Quantized KV

**Format.** MiniInfer's int8 (and KVCacheX's `int8-absmax-token-head`) keeps one f32 scale per
128-value head vector, 8.25 bits per value. llama.cpp's nearest format is q8_0 (blocks of 32 with
an f16 scale, 8.5 bits). They are close but not identical; every comparison names both.

**Capacity (target met).** Llama-3.1-8B at **128K with 8-bit KV runs on the 15 GB T4**: MiniInfer
peaked at 13,562 MiB, llama.cpp at 13,940 MiB (s23). At f16, 128K does not fit in either engine
(16 GiB KV).

**Speed (s23).**
- MiniInfer's int8 split-K dequantizes in registers, so at long context it decodes *faster* than
  its own f16 path: 10.91 vs 9.97 tok/s at 8B 64K, because it reads half the bytes.
- llama.cpp with q8_0 on this GPU decodes at less than half its f16 speed: 6.31 vs 14.30 tok/s.
- Against llama.cpp q8_0, MiniInfer int8 decodes 1.07 / 1.08 / 1.47 / 1.73 / **2.22x** at 4K /
  16K / 32K / 64K / 128K on 8B, and 1.07–2.24x on 3B. Prefill is 0.73–0.85x on 8B and 0.85–0.97x
  on 3B.

**Quality.**
- The E47 logit test fails on the format, not on a kernel (E52): max |Δlogit| 5.35 against a 3.0
  bound, at a 1-token prompt with Q8_0 weights. The same codec on an f32 CPU cache gives 4.31.
  The bound is kept and the test keeps failing.
- Error concentrates at the attention-sink positions: V error at position 0 is 2–2.6x the mean
  (`results/raw/m1-cpu-2026-12-16/int8-kv-error/`). Keeping the first 4 positions exact cuts the
  worst case from 4.31 to 2.38.
- Real-text perplexity (CPU, E44 corpus, ctx 512, 15 chunks) moves very little:

| model | f32 K/V | int8 (format) | int8, first 4 exact |
|---|---|---|---|
| SmolLM2-360M | 39.5634 | 39.5509 (−0.03%) | 39.5548 |
| Llama-3.2-1B | 54.4825 | 54.5765 (+0.17%) | 54.5056 (+0.04%) |
| Llama-3.2-3B (Q4_K_M weights) | 42.7040 | 42.7604 (+0.13%) | 42.6709 (−0.08%) |

**On the GPU, against llama.cpp, same corpus and chunking** (s25; ±5% standard error):

| model | llama.cpp f16 | llama.cpp q8_0 | MiniInfer f16 | MiniInfer int8 | KVCacheX f16 / int8 |
|---|---|---|---|---|---|
| 1B Q8_0 | not in the printed output | 53.8559 | 53.8581 | 53.9741 (+0.22%) | identical to contiguous |
| 3B Q4_K_M | 41.6850 | 41.6556 (−0.07%) | 41.6710 | 41.7897 (+0.28%) | identical |
| 8B Q4_K_M | 27.7879 | 27.7848 (−0.01%) | 27.8275 | 27.8037 (−0.09%) | identical |

- **int8 passkey** (`--kv-dtype int8`): 1B, 3B and 8B each 9/9 at 4K / 16K / 32K (27/27).
- **Readings:**
  - int8 KV costs a few tenths of a percent of perplexity, well inside the noise. llama.cpp's
    q8_0, with finer groups, costs a little less.
  - Sink protection (keep the first positions in f16) would remove the remaining short-prompt
    error. Given these results it is low priority, and it is not implemented.

## 5. KVCacheX with MiniInfer

**Correctness on the GPU** (s21–s23, KVCacheX up to b9cb059). Every KVCacheX GPU suite passed on
the T4:
- `kernel-gpu-tests` (f16/int8 write, split-K and paged flash, contexts to 65,537);
- `cuda-storage-tests`, `candle-cuda-tests`, `candle-cuda-real-model`;
- MiniInfer's own kvx tests, 4/4 in both weight modes (s24, s25): paged against native, prefix
  hit against fresh, and the f16/int8 refusal under the reference kernel.

Session isolation, allocation and eviction, copy-on-write branching and multi-session paths are
covered by KVCacheX's CPU suites (`core-cpu-tests`, `candle-cpu-tests`), which also ran on the
GPU machine in s23. The eight end-to-end paged/gather benches (shared prefix and unique, 1 and 4
concurrent) also completed there.

**Repeated-context workloads (requirement 4).**
- `bench --scenario replay` plus `scripts/eng/repeated_context.py` replay four token-level
  workloads (shared system prompt, document rotation, branching conversation, coding-agent loop)
  through:
  - MiniInfer without reuse, with longest-common-prefix reuse, and with KVCacheX;
  - llama-server with its prompt cache on: 1 slot plus the host-RAM cache, and 4 slots.
- Result (E52, local):
  - **llama-server's prompt cache avoids exactly the recompute KVCacheX avoids**, token for
    token, in sequential workloads (doc rotation 1024 / 1536 recomputed / reused in both);
  - KVCacheX brings MiniInfer to parity there, not ahead.

**On the T4** (s25, 8B, f16 KV, contexts of about 8K, summed TTFT over each workload):

| workload | recomputed tokens: MiniInfer + KVCacheX / llama-server | TTFT: KVCacheX / llama-server (np4) | KVCacheX / MiniInfer without reuse |
|---|---|---|---|
| branching | 1,280 / 3,200 | 2.51 s / 4.15 s (**0.60x**) | 35x faster |
| agent loop | 10,304 / 10,304 | 17.46 s / 12.77 s (1.37x) | 5.2x faster |
| document rotation | 16,896 / 16,896 | 24.47 s / 18.75 s (1.31x) | 3.4x faster (recompute 3.9x less) |
| shared system prompt | 448 / 448 | 1.07 s / 0.81 s (1.32x) | 68x faster |

- **Memory.** KVCacheX's pool peaked at 10,492 MiB, against 10,072 MiB for llama-server's 4-slot
  unified KV; a single contiguous MiniInfer context takes 6,504 MiB.
- **Overhead.** On the agent loop, the paged path costs 17% over MiniInfer's own contiguous
  longest-common-prefix reuse.
- **Independence.** Both projects stay independently usable:
  - KVCacheX's CPU and GPU suites pass on their own;
  - MiniInfer runs without the `kvcachex` feature;
  - KVCacheX pools give the same perplexity as the contiguous cache.

**Recompute is not latency.** A reused prefix removes prefill work, but TTFT also includes the new
tokens, which attend over the whole cached context, plus host-side bookkeeping. The replay reports
tokens avoided and measured TTFT separately for that reason.

## 6. Evidence ladder (what each claim rests on)

| claim | CPU emulation of kernel source | real nvcc (CI) | GPU test (T4) | GPU benchmark (T4) |
|---|---|---|---|---|
| KVCacheX f16/int8 write and split-K | pass (154×2 cases; f16 2.42e-5, int8 1.31e-5) | pass | pass (s21–s23) | e2e benches (s23) |
| KVCacheX paged flash prefill f16/int8 | 33/33 | pass | pass (s21–s23) | kernel-time bench timed out (s23; §9) |
| MiniInfer flash v2 prefill | 18/18 | pass | pass (s22–s25) | s22 A/B; s23 ladder |
| MiniInfer contiguous int8 KV | 13/13 | pass | write and decode pass; logit test fails on the format | s23 int8 ladder to 128K |
| E53 multi-tile split-K | 144 cases (worst 1.4e-7) | pass | pass, 2e-5 vs f64 (s24, s25) | s24, s25 A/B |
| E54 norms (Candle order) | bit-exact at 20 sizes; the first version fails | pass | pass (s25, after the fix) | s25 nsys |
| E55 prefetch loads | 72 cases (worst 2.2e-7) | pass | pass (s25) | s25 A/B |
| int8 KV quality | CPU perplexity (no kernel) | — | E47 logit test (fails, format) | s23 int8 ladder; s25 GPU perplexity and int8 passkey 27/27 |

## 7. GPU runner and evidence practice

- One script (`scripts/kaggle/gpu_session.sh`) runs on Kaggle and Colab. It provides:
  - stage time limits and a session budget;
  - live progress, and a summary that prints every result;
  - failure digests, which since s25 include the panic message;
  - cached builds and models;
  - pinned commits printed with `dirty=0`;
  - warm-ups excluded; clocks and driver recorded.
- **What went wrong and was fixed:**
  - The s21/s22 "hangs" were a slow CPU reference in KVCacheX's format bench (fixed in b9cb059,
    plus step time limits). Cancelled Kaggle runs keep their files, and the s21/s22 records were
    recovered from them.
  - On Colab, the VM's files go with the runtime, at `runtime.unassign()` or when it is lost: an
    interrupted s25 cell came back to a fresh runtime. The s24/s25 records are transcriptions of
    the printed summaries, and their READMEs say so.
- **Compute.** Kaggle: about 28 of 30 weekly GPU hours (resets 2026-12-19). Colab: s24 about 1.2 h, s25
  about 2.7 h on T4 High-RAM, whose 8 vCPUs cut the build from 40 to 12 minutes.

## 8. Metal (M1, 8 GB)

`results/raw/m1-metal-2026-12-17/`: decode against llama.cpp `-fa 1`, run one after the other.

| model | context | ratio |
|---|---|---|
| SmolLM2-360M | 128 | 1.00 |
| Llama-3.2-3B | 128 | 0.97 |
| Llama-3.2-1B | 128 | 0.90 |
| Llama-3.2-1B | 8K | 0.82 |

- Per-dispatch overhead is ruled out: the model with the most layers and the least work per op,
  SmolLM2, is at parity.
- The context-dependent gap is attention: MiniInfer adds 1.13 ms per 1K positions, against 0.62
  for llama.cpp (about 30 vs 54 GB/s of f16 KV).
- No Metal trace was possible: `xctrace` needs Xcode, which this machine does not have.

## 9. Prioritized limitations and next steps

1. **Decode attention bandwidth** (largest remaining gap at ≥ 32K). The partition kernel reads
   f16 K/V at about 195 GB/s, against llama.cpp's 268. Next candidates:
   - half-precision dot products (`hfma2`) to cut the per-element instruction count;
   - cp.async staging of whole tiles in shared memory;
   - a partition count tuned per GPU (a fixed 32 beat `auto`'s 50 by 2–3% at 32K/64K on the T4;
     24 did not, which is unexplained).
2. **Weight GEMV.** Candle's Q4_K/Q6_K mmvq takes 36.6 ms per 8B token, about 3.8 ms above
   llama.cpp's context-independent cost. MiniInfer's own GEMV covers only Q8_0 (E32).
3. **Prefill with 8-bit KV is 0.73–0.85x on 8B** (0.85–0.97x on 3B). At 128K, TTFT (721 s vs
   531 s) decides end-to-end latency. Neither the int8 flash prefill nor a dequantized f16
   staging copy has been profiled.
4. **The int8 format fails E47's 1-token logit test** (5.35 > 3.0). Sink protection is designed
   but not implemented. Perplexity and passkey show real-text quality is unaffected.
5. **Paged-path overhead.** KVCacheX matches llama-server's recompute but is 1.3–1.4x slower per
   request, and 17% slower than MiniInfer's contiguous reuse on the agent loop. Only branching
   is a win.
6. **KVCacheX's kernel-time format bench never finished on a GPU.** It ran out of time in s23. It
   now writes after every case (KVCacheX 6064bdb), but has not been rerun.
7. **Evidence gaps:**
   - the 1B llama.cpp f16 perplexity was cut from s25's printed output;
   - passkey with int8 KV stops at 32K, so 128K retrieval is untested;
   - ladder points are single runs (A/B stages use rounds), and 4K points drift with clocks;
   - E53/E55 defaults are validated only on the T4 (sm_75).
8. **Metal decode at depth:** 1.13 vs 0.62 ms per 1K positions. It needs an Xcode trace, which
   this machine cannot take.
9. **Nothing is merged.** Both branches wait for the owner's review. No tags.
