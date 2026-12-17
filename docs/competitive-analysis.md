# Competitive analysis: MiniInfer + KVCacheX vs llama.cpp (Phase III)

Status 2026-12-17, branch `eng/v0.5-phase3`. Scope: one NVIDIA Tesla T4 (sm_75, 15 GB), Llama-3.x
GGUF models (1B Q8_0, 3B/8B Q4_K_M), batch-1 decode and long-context prefill, plus multi-session
workloads. **Nothing here generalizes beyond the T4.** No other GPU architecture has been
measured, and Turing's lack of `cp.async`/bf16 shapes both engines' kernels.

## Evidence grade

Every GPU number in this document comes from Phase II sessions s20–s25. The independent audit
(`docs/audits/phase2-independent-audit.md`) classified almost all of them as **provisional**:

- single runs;
- transcribed from notebook output rather than machine-written files;
- engine order not rotated;
- a VRAM sampler with a PID fallback bug.

Phase III rebuilt the harness for 5-rep, rotated, machine-written measurements (`docs/benchmark-methodology.md`),
but **no Phase III GPU session has run yet** (blocked on a browser sign-in; see `docs/phase3-report.md`).
Ratios below are therefore provisional, and none is claimed as a release-grade result.

Ratios are MiniInfer / llama.cpp (509468d, `-fa 1`, one GPU each, same GGUF); above 1 means MiniInfer is faster.

## Where MiniInfer loses

| workload | ratio | evidence |
|---|---|---|
| 8B decode, f16 KV, 4K / 16K / 32K / 64K | 0.89 / 0.97 / 0.84 / 0.81 | s25, provisional |
| 3B decode, f16 KV, 4K → 64K | 0.90 → 0.66 (before E53; s24 showed E53 adds 2–18% on 3B) | s23, provisional |
| 8B prefill, f16 KV, 4K–64K | 0.85–0.95 | s25, provisional |
| 8B prefill, int8 vs q8_0 KV, 4K → 128K | 0.85 → 0.74 | s23, provisional |
| MiniInfer int8 vs **llama.cpp f16**, wherever f16 fits (4K–64K) | 0.73–0.89 decode | audit, provisional |
| Sequential repeated-context workloads (agent loop, doc rotation, shared system prompt) vs llama-server with 4 slots | 1.31–1.37x higher summed TTFT | s25, provisional |

**Why it loses:**

1. **Q4_K/Q6_K GEMV.** Decode spends most of its time in weight GEMV. MiniInfer uses Candle's
   `mmvq`: 4 warps per row and a separate `quantize_q8_1` launch per projection. llama.cpp uses 2
   warps per row on Turing (PRs #23729, #29753) and quantizes the activation once.
   - E57 attacks this: own k-quant GEMV on the producer-written q8 input, 1/2/4 warps per row.
     Hypothesis, unmeasured: it closes most of the 0.89 at 4K.
2. **Decode attention bandwidth at long context.**
   - MiniInfer's split-K kernel sustains about 195 GB/s against about 268 GB/s for llama.cpp's
     tensor-core FA (s24/s25 profiles, transcribed). That gap is why the ratio falls with context.
   - The upstream research's top-ranked fix is GQA packed into the MMA N dimension. It is not
     implemented: E53/E55 tuned the split-K kernel instead.
   - The audit's 4-point OLS puts the 64K gap mainly in attention, not GEMV.
3. **Prefill.** llama.cpp's MMA FA prefill is more mature. E50 (flash v2) closed most of the gap
   for f16. For int8, E60 now moves the int8 cache onto v2; unmeasured.
4. **Sequential multi-turn reuse.** llama-server's slot cache plus host-RAM prompt cache already
   avoids recomputation in sequential workloads. KVCacheX's block cache then brings no saving and
   pays for paged attention.

## Where MiniInfer wins (provisional)

1. **8B at 128K on a 15 GB T4 with an 8-bit cache, decoding faster than llama.cpp's q8_0:**
   - decode 1.47x / 1.73x / 2.22x at 32K / 64K / 128K (s23);
   - mechanism: on Turing llama.cpp runs quantized KV through its vector FA kernel without GQA
     packing, while MiniInfer's int8 split-K reads 8.25 bits per value with GQA grouping;
   - limits:
     - it is a win against llama.cpp's *quantized* path only; against llama.cpp f16, MiniInfer int8
       loses where f16 fits;
     - prefill is slower (0.74–0.85x), so end to end MiniInfer wins only past about 590 (32K) /
       880 (64K) / 1,110 (128K) generated tokens;
     - formats are nearest, not identical: 8.25 vs 8.5 bits per value.
   - E59 (int8 on the graph decode step) and E60 (int8 flash v2 prefill) target both limits;
     unmeasured.
2. **Branching reuse (one conversation forking into branches, visited branch by branch):**
   - 0.40x the recomputed tokens and 1.65x lower summed TTFT than llama-server (s25);
   - the audit found this win fragile: the cold first request was excluded, `id_slot` was not
     pinned, the host-RAM cache was not tuned, and a local scale-256 run showed llama-server
     matching KVCacheX;
   - Phase III added fair llama-server arms (`np3-pinned`, `np1-ram`) and keeps every request.
     Until those run, **treat this as unproven**.

## Phase III specialization candidate: concurrent shared-prefix sessions (E61)

Workload: N agents or sessions that share one long prefix (a system prompt, a document, a repository
context), all active at once, under a fixed KV memory budget.

- **KVCacheX** stores the prefix's blocks once and admits a session for its unshared blocks only.
- **llama-server** slots do not share KV cells (only parent/child completions via `seq_cp`), so each
  concurrent session holds its own copy of the prefix. With `--kv-unified` the slots share one
  buffer of cells, but still not the prefix.
- The host-RAM cache avoids prefix *recompute*, not the *memory*.

Expected shape (a hypothesis until measured): at an 8K prefix and a 6 GiB f16 budget on 8B
(48K positions), llama-server fits about 5 concurrent sessions while KVCacheX fits dozens. The
advantage should then show in makespan and TTFT under load, and grow with N. Per-token decode is
likely *slower* in MiniInfer's batch path (attention is per sequence, not batched), so the
crossover in N is part of what has to be measured.

Status:

- MiniInfer side: implemented and CPU-checked (`bench --scenario concurrent`):
  - SmolLM2 on M1, 8 sessions × (512 shared + 32 own), 48 MiB budget;
  - the shared pool ran all 8 at once vs 2 for the unshared arms;
  - makespan 3.0 s vs 13.5–14.7 s;
  - identical tokens across arms with exact weights.
- llama-server side: concurrent client and the session stage `sharedpfx` in progress. The arms are
  `np-fit`, `kvu` and `kvu-ram`, at the same KV cell budget.
- If the T4 run shows no advantage over `kvu-ram`, this candidate fails. The report will then say
  that no workload advantage exists, and the architecture question below becomes the main
  recommendation.

## Architecture question

If E61 does not hold up, the remaining KVCacheX value is memory capacity under sharing. Turning that
into throughput requires batched attention across sequences, which the current per-sequence decode
path lacks: a paged kernel that processes many sequences in one launch, as vLLM's PagedAttention
does. That would be a redesign of MiniInfer's batch decode, not a kernel tweak.

## Not applicable on T4 (from the upstream survey)

- 4-bit KV with tensor-core dequant;
- XQA, FA3 and PDL;
- `cp.async` pipelining;
- L2 tile rotation.

All of these need sm_80 or newer. Sources and the full ranking are in
`docs/research/phase3-upstream.md`.
