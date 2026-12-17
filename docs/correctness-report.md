# Correctness report (Phase III)

Status on 2026-12-17, branch `eng/v0.5-phase3`. This report covers the quantized KV cache (int8), the
new Phase III kernels (E57–E60) and the workload harnesses (E61, E62). Every statement is marked
with the kind of evidence behind it:

- **verified (CPU)**: a machine-written record or test run on the Apple M1 in this repository;
- **verified (emu)**: the CUDA kernel *source* compiled as C++ and run by `src/cuda_decode/emu`
  (one OS thread per CUDA thread, `mma.sync` emulated), against an f64 reference;
- **verified (nvcc)**: compiled by NVIDIA's compiler in CI (`cuda-compile`, PTX), which checks the
  source but runs nothing;
- **pending GPU**: written and compiled, never run on an NVIDIA GPU. *Nothing in Phase III has run on
  a GPU yet* (the browser pane lost its Kaggle and Google sign-ins on 2026-12-17; see the release
  blockers in `docs/phase3-report.md`).

## 1. The int8 logit-deviation failure (E47)

**What failed.** `cuda_int8_kv_cache_matches_f16_cache` compares teacher-forced logits of the int8
cache with the f16 cache on SmolLM2-360M Q8_0 and bounds `max |dlogit|` by 3.0. On the T4 (s22) the
first case, a 1-token prompt (`(1, 1)`), measured **5.35**. As the independent audit pointed out
(`docs/audits/phase2-independent-audit.md`), the test panicked there, so its three other cases never
ran with quantized weights, and the int8 flash-prefill kernel was never exercised in that mode. The
Phase II report's "every other case passes" was wrong.

**Tolerance policy.** The bound was not loosened. The test now runs every case and reports every
violation (`compare_all`), and the default configuration must meet the unchanged 3.0 bound.

## 2. Differential study (E56) — verified (CPU)

Records: `results/raw/m1-cpu-2026-12-17/e56-int8-differential/` (machine-written JSONL plus
summaries; method in its README). Each row is one teacher-forced step: a prompt of n tokens, then 16
forced greedy tokens. Prompts: the chat prompt plus raw-text windows of `eval/ppl_corpus_v1.txt` at
n = 1, 17, 130, 512. Each step is scored against the same engine's f16 K/V. Arms:

- f32 K/V;
- `int8_head`: the shipped format, one f32 scale per 64/128-value head vector;
- `q8_0_emul`: llama.cpp's q8_0 rule, groups of 32 with an f16 scale;
- `int8_head_sink4`: the shipped format with the first 4 positions kept in f16 (E58);
- independently, **llama.cpp** (Homebrew 0.7.0, CPU, flash attention) replaying the identical token
  sequences through its C API with q8_0 K/V (`scripts/eng/kvlogits.c`).

Statistics are over all steps except the chat n = 1 sequence, which is reported in the last column.

SmolLM2-360M, Q8_0 weights, 510 steps per arm:

| engine / arm | median max-dlogit | p95 | max | mean KL | top-1 | top-1 where margin > 0.5 | chat n=1 max |
|---|---|---|---|---|---|---|---|
| llama.cpp q8_0 K/V | 0.455 | 0.784 | 1.16 | 2.33e-3 | 0.963 | 1.000 | 2.21 |
| MiniInfer f32 K/V | 0.436 | 0.748 | 1.19 | 2.15e-3 | 0.975 | 1.000 | 1.92 |
| MiniInfer int8_head | 0.499 | 0.832 | 1.21 | 2.89e-3 | 0.963 | 1.000 | **5.29** |
| MiniInfer q8_0_emul | 0.477 | 0.809 | 1.26 | 2.67e-3 | 0.975 | 1.000 | 3.64 |
| MiniInfer int8_head_sink4 | 0.480 | 0.823 | 1.26 | 2.66e-3 | 0.969 | 1.000 | **1.32** |

Same model with dequantized f32 weights (`CANDLE_DEQUANTIZE_ALL=1`): f32 vs f16 K/V median 0.005;
int8_head 0.183 (mean KL 5.0e-4), q8_0_emul 0.152, sink4 0.151; chat n=1: int8_head 1.59,
q8_0_emul 0.70, sink4 1.54.

Llama-3.2-1B-Instruct Q8_0, 374 steps: llama.cpp q8_0 0.267 (mean KL 1.07e-3), MiniInfer f32 0.220
(6.5e-4), int8_head 0.285 (1.30e-3), sink4 0.270 (1.10e-3); chat n=1 int8_head only 0.65.

**Findings**

1. Away from the first positions, the int8 format's error distribution is close to llama.cpp's q8_0
   (median 0.499 vs 0.455 on SmolLM2, 0.285 vs 0.267 on Llama-1B; mean KL within 1.25x).
2. With Q8_0 weights, **most of the deviation is not the KV format**. Rounding K/V to f16 alone moves
   logits by a median 0.436 (SmolLM2), against 0.005 with exact weights. Activations are quantized
   to q8 before every projection, which amplifies tiny K/V perturbations, so a max-|dlogit| bound
   with Q8_0 weights mostly measures that amplification.
3. **The E47 failure is a real format weakness at the attention sink**, specific to SmolLM2:
   - SmolLM2's first position carries outlier channels, so one scale per 64-value head vector is
     coarse there (5.29 against f16; q8_0's per-32 scales give 3.64; llama.cpp's own q8_0, 2.21);
   - Llama-3.2-1B does not show it (0.65);
   - keeping the first 4 positions in f16 removes it (1.32, below the f32-vs-f16 1.92).
4. Top-1 agreement is 1.000 wherever the reference's top-2 margin exceeds 0.5 nats, in every arm and
   engine. Every top-1 disagreement is a near tie.

**The 3.0 bound.** It was imported from the same-device policy for quantized weights: divergence is
accepted only at a reference near-tie (margin < 3.0). For a KV-format test it is a heuristic:
finding 2 shows it is dominated by weight-side amplification. A distributional criterion would fit
better. **Proposal (not adopted; owner decision):** with Q8_0 weights, require median and p95
max-|dlogit| within 1.25x of the f32-vs-f16 baseline, mean KL within 1.5x of llama.cpp q8_0 on the
same sequences, and top-1 agreement 1.000 at margin > 0.5. Until the owner decides, the 3.0 bound
stays, and sink protection is expected to meet it (pending GPU).

## 3. Fix: attention-sink protection (E58)

`Int8KvCache` keeps an f16 copy of the first `MININFER_INT8_SINK` positions (default 4, at most 16,
0 disables). The writer, the int8 flash prefill and the split-K decode read those positions from the
f16 copy. Cost: `2 * n_layer * n_kv_head * sink * head_dim * 2` bytes (512 KiB on Llama-3.1-8B).

- verified (CPU, E56 sink4 arm) as shown above;
- verified (emu): `emu_int8.cpp`, 26 cases: sink 0/4/16 × 13 shapes covering SmolLM2, Llama-1B/3B/8B,
  MHA, partial tiles and offsets. The int8 scales of sink positions are poisoned with NaN, so a
  kernel that read the int8 payload there would fail. 0 failed; worst flash-prefill error 1.97e-4 of
  max|V| (bound 2e-3); worst decode error 4.74e-6 relative (bound 2e-5); writer bit-exact;
- verified (nvcc): CI `cuda-compile`, run 49999442029;
- verified (GPU, s26 Kaggle T4, both weight modes): `cuda_int8_kv_cache_matches_f16_cache` passes
  every case with sink 4 under the unchanged 3.0 bound. This is the test that failed on its first
  case in Phase II;
- pending GPU: `cuda_int8_kv_kernels_match_f64_reference` (4 shapes × sink 0/4 × 4 lengths; prefill
  2e-3 × max|V|, decode 2e-5 relative; through both prefill kernels). In s26 it failed on its first
  append because the test passed K/V with an extra leading dimension, before any kernel ran. Fixed
  in 5fadbf0.

## 4. New kernels

| change | what | emulation | nvcc | GPU test (s26) |
|---|---|---|---|---|
| E57 | Q4_K/Q6_K GEMV on the producer-written q8 input, 1/2/4 warps per row (`MININFER_CUDA_GEMV_K`; default `nw1` on cc 7.5 since s26) | `emu_gemv_k.cpp`: 6 variants × 4 shapes × 2 seeds, every check against ggml's scalar formula; 0 failures out of 5,232 checks; worst 2.6e-7 of sum\|terms\|; five deliberately broken kernels each produced ≥ 1,000 failures | ok | passed: `cuda_kquant_gemv_matches_candle_qmatmul` (quantized mode; max \|dy\| / (\|W\|\|x\|) ≤ 3.7e-8; the dequantized mode ran out of memory on the 3B head, now skipped there) and `cuda_kquant_gemv_decode_matches_candle` (both modes), Llama-3.2-3B Q4_K_M |
| E59 | int8 K/V on the graph-capturable device decode step (multi-tile split-K, sink-aware) | `emu_int8_dev.cpp`: 5 shapes × sink 0/4 × L {1, 63, 65, 300} × grids {tiles, 3, 1}: 0 failed, worst 6.66e-6 (bound 2e-5), writes bit-exact | ok | passed, both modes: `cuda_int8_device_decode_matches_ordinary_int8_decode` (eager tiles, graph auto, graph fixed 2; a divergence must be a near tie, margin < 3.0) |
| E60 | int8 prefill on the GQA-packed flash v2 kernel | `emu_int8.cpp` (as E58): v1 and v2 against one reference, worst 1.97e-4 each | ok | the f64 reference test above: **not yet run** (test bug, fixed). Indirect: `cuda_int8_kv_cache_matches_f16_cache` passes with v2 as the default prefill kernel, and v1/v2 give identical greedy tokens in 18 end-to-end comparisons (s26) |

## 5. Workload harness checks

- **E61 concurrent shared-prefix** (`bench --scenario concurrent`), verified (CPU): SmolLM2, 8 requests
  of 512 shared + 32 own tokens, 16 generated.
  - With exact weights and f32 K/V, the `kvcachex`, `kvcachex-noshare` and `contiguous` arms produce
    **identical tokens for all 8 requests**, so prefix sharing and paged attention do not change
    results.
  - With Q8_0 weights, random-token prompts produce near-tie divergences between paged and native
    attention (finding 2 above).
- **E62 passkey** (prose filler, decoys), verified (CPU) on a 2K smoke run: Llama-3.2-1B, 2/2 pass.
  The 64K/128K runs are pending GPU.

## 6. Downstream quality evidence carried from Phase II (provisional)

These are transcribed single runs, as the audit classified them:

- GPU perplexity, int8 vs f16 K/V, ≤ +0.29% on 1B/3B/8B (s25);
- passkey 27/27 at 4K–32K with repeated filler (s20).

They are inputs, not Phase III results. Phase III re-measures retrieval at 64K/128K with prose filler
and 4 decoys, on int8 and f16 (stage `passkey`).

## 7. Open correctness items

1. Every "pending GPU" test above (session s26: stages `test`, `p3ab`).
2. Retrieval at 64K/128K, int8 and f16, 3 depths × 2 seeds, corpus filler with 4 decoys, MiniInfer and
   llama.cpp on the same prompts.
3. Owner decision on the distributional criterion in section 2.
4. `docs/known-limitations.md` should state that int8 K/V has been characterized only on the Llama-3
   family and SmolLM2; other architectures with stronger sinks may need a larger `MININFER_INT8_SINK`.
