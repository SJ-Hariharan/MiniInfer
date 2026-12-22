# Correctness report (Phase III)

Status on 2026-12-21 (GPU results from s26, s27 and s28 added), branch `eng/v0.5-phase3`. This report covers the quantized KV cache (int8), the
new Phase III kernels (E57–E60) and the workload harnesses (E61, E62). Every statement is marked
with the kind of evidence behind it:

- **verified (CPU)**: a machine-written record or test run on the Apple M1 in this repository;
- **verified (emu)**: the CUDA kernel *source* compiled as C++ and run by `src/cuda_decode/emu`
  (one OS thread per CUDA thread, `mma.sync` emulated), against an f64 reference;
- **verified (nvcc)**: compiled by NVIDIA's compiler in CI (`cuda-compile`, PTX), which checks the
  source but runs nothing;
- **verified (GPU)**: run on a Tesla T4. Session s26 is Kaggle (`results/raw/kaggle-t4-2026-12-17/s26`)
  s27 is Colab (`results/raw/colab-t4-2026-12-17/s27`), and s28 is Kaggle
  (`results/raw/kaggle-t4-2026-12-20/s28`). Every CUDA test in `tests/cuda.rs` passes in
  both weight modes in s27 (23/23 with `CANDLE_DEQUANTIZE_ALL=0` and `=1`).

## 1. The int8 logit-deviation failure (E47)

**What failed.** `cuda_int8_kv_cache_matches_f16_cache` compares teacher-forced logits of the int8
cache with the f16 cache on SmolLM2-360M Q8_0 and bounds `max |dlogit|` by 3.0. On the T4 (s22) the
first case, a 1-token prompt (`(1, 1)`), measured **5.35**. As the independent audit pointed out
(`archive/reports/audits/phase2-independent-audit.md`), the test panicked there, so its three other cases never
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
stays. Sink protection meets it on the GPU (s26, s27).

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
- verified (GPU, s26 and s27, both weight modes): `cuda_int8_kv_cache_matches_f16_cache` passes
  every case with sink 4 under the unchanged 3.0 bound. This is the test that failed on its first
  case in Phase II;
- verified (GPU, s27, both weight modes): `cuda_int8_kv_kernels_match_f64_reference` (4 shapes × sink
  0/4 × 4 lengths; prefill 2e-3 × max|V|, decode 2e-5 relative; through both prefill kernels). In s26
  it failed on its first append, before any kernel ran, because the test passed K/V with an extra
  leading dimension. Fixed in 5fadbf0.

## 4. New kernels

| change | what | emulation | nvcc | GPU test (s26, s27) |
|---|---|---|---|---|
| E57 | Q4_K/Q6_K GEMV on the producer-written q8 input, 1/2/4 warps per row (`MININFER_CUDA_GEMV_K`; default `nw1` on cc 7.5 since s26) | `emu_gemv_k.cpp`: 6 variants × 4 shapes × 2 seeds, every check against ggml's scalar formula; 0 failures out of 5,232 checks; worst 2.6e-7 of sum\|terms\|; five deliberately broken kernels each produced ≥ 1,000 failures | ok | passed: `cuda_kquant_gemv_matches_candle_qmatmul` (quantized mode; max \|dy\| / (\|W\|\|x\|) ≤ 3.7e-8; the dequantized mode ran out of memory on the 3B head, now skipped there) and `cuda_kquant_gemv_decode_matches_candle` (both modes), Llama-3.2-3B Q4_K_M |
| E59 | int8 K/V on the graph-capturable device decode step (multi-tile split-K, sink-aware) | `emu_int8_dev.cpp`: 5 shapes × sink 0/4 × L {1, 63, 65, 300} × grids {tiles, 3, 1}: 0 failed, worst 6.66e-6 (bound 2e-5), writes bit-exact | ok | passed, both modes: `cuda_int8_device_decode_matches_ordinary_int8_decode` (eager tiles, graph auto, graph fixed 2; a divergence must be a near tie, margin < 3.0) |
| E60 | int8 prefill on the GQA-packed flash v2 kernel | `emu_int8.cpp` (as E58): v1 and v2 against one reference, worst 1.97e-4 each | ok | passed (s27, both modes): the f64 reference test above, through v1 and v2. Also, v1/v2 give identical greedy tokens in 18 end-to-end comparisons (s26) |

## 5. Workload harness checks

- **E61 concurrent shared-prefix** (`bench --scenario concurrent`), verified (CPU): SmolLM2, 8 requests
  of 512 shared + 32 own tokens, 16 generated.
  - With exact weights and f32 K/V, the `kvcachex`, `kvcachex-noshare` and `contiguous` arms produce
    **identical tokens for all 8 requests**, so prefix sharing and paged attention do not change
    results.
  - With Q8_0 weights, random-token prompts produce near-tie divergences between paged and native
    attention (finding 2 above).
- **E62 passkey** (prose filler, decoys), verified (CPU) on a 2K smoke run: Llama-3.2-1B, 2/2 pass.
  GPU results are in section 6.
- **Harness defects found on the GPU in s27** were fixed before the affected numbers were taken:
  - 128K prompt off by one (1c74950);
  - passkey prompts oversized, and errored cases counted as done (7063c6f);
  - llama.cpp's echoed prompt scored as its answer (2fa3bc6).

  The invalid attempts are recorded and excluded (`results/raw/colab-t4-2026-12-17/s27/README.md`).

## 6. Long-context retrieval (E62) — verified (GPU, s27)

Setup:

- Llama-3.1-8B-Instruct Q4_K_M;
- prose filler (`eval/ppl_corpus_v1.txt`), 4 decoy numbers per prompt;
- depths 0.1 / 0.5 / 0.9, 2 seeds;
- prompts sized by MiniInfer's own token count: 65,432–65,437 tokens at 64K and 131,022–131,028 at
  128K (the training context is 131,072).

llama.cpp (`llama-completion`, `-fa on`, `--no-display-prompt`) read the same prompt text, checked by
sha256, without the chat template. MiniInfer's int8 format is absmax per token-head with 4 sink
positions in f16; llama.cpp's is q8_0. Record: `passkey_final.md`, `passkey_poll1.jsonl`.

| engine | int8 / q8_0, 64K | int8 / q8_0, 128K | f16, 64K |
|---|---|---|---|
| MiniInfer | 6/6, no decoy | 6/6, no decoy | 6/6, no decoy |
| llama.cpp | 5/6 (1 decoy) | 6/6 | 5/6 (1 decoy) |

- **64K:** MiniInfer's int8 matches its f16. There is no retrieval loss from the int8 format on this
  test.
- **128K:** int8 passes at the training-context limit, but there is **no f16 reference**. f16 KV for
  8B at 128K does not fit the T4.
- **llama.cpp's misses:** one case (64K, depth 0.5, seed 1), same decoy answer under both KV types. So
  it is not KV-related. Cause untested; the missing chat template is the leading candidate.
- **Sample size:** n = 2 seeds per cell is small. Neither engine is shown to retrieve better.

**Carried from Phase II (provisional, single transcribed runs):**

- GPU perplexity, int8 vs f16 K/V: ≤ +0.29% on 1B/3B/8B (s25);
- passkey 27/27 at 4K–32K with repeated filler (s20).

### 6.1 Long-context perplexity and token agreement — verified (GPU, s28)

Llama-3.1-8B Q4_K_M, *War and Peace* (775,709 tokens). Scoring follows llama-perplexity's rule:
chunks of `n_ctx`, BOS per chunk, second half scored. One run per cell.

| n_ctx | MiniInfer f16 | MiniInfer int8 | int8 vs f16 | top-1 agreement | mean / p99 \|Δ logprob\| | llama.cpp f16 / q8_0 |
|---:|---|---|---:|---:|---|---|
| 32,768 | 9.4985 | 9.4981 | −0.003% | 97.407% | 0.046 / 0.276 | 9.4720 / 9.4811 |
| 65,536 | 9.3661 | 9.3678 | +0.018% | 97.476% | 0.046 / 0.277 | not run (host RAM) |
| 131,072 | does not fit | 9.2392 | — | — | — | not run |

- **The int8 format costs almost nothing in perplexity at 32K and 64K.** That is consistent with the
  Phase II short-context figure (≤ +0.29%, s25).
- **The agreement figure has no noise floor.** There is no f16-vs-f16 run with another kernel or
  batch, so it is a recorded value, not a pass or fail.
- **128K has an absolute value only.** It shows that the run completes and gives a plausible
  number, nothing more.
- **Open: an f16 offset against llama.cpp on CUDA.** MiniInfer f16 is 0.22–0.31% above llama.cpp
  f16 in each of the six 32K chunks. The same 8B file was +0.14% on CUDA at 512 tokens (s25), and
  the engines agreed within about 0.1% on CPU and Metal. Both engines take Llama-3.1's RoPE
  scaling from `rope_freqs.weight`, so that is not the cause. See item 5 below.

## 7. Open correctness items

1. ~~Every pending GPU test~~: done (s27, 23/23 in both weight modes).
2. ~~Retrieval at 64K/128K~~: done (section 6). An f16 reference at 128K needs a larger GPU.
3. **Owner decision** on the distributional criterion in section 2.
4. **`docs/known-limitations.md`** should state that int8 K/V has been characterized only on the
   Llama-3 family and SmolLM2. Other architectures with stronger sinks may need a larger
   `MININFER_INT8_SINK`.
5. ~~Perplexity and token agreement at 64K/128K~~: run (s28, section 6.1). Left open:
   - **the 0.28% CUDA f16 offset against llama.cpp at 32K** (+0.14% at 512). Next: 4K/16K on CUDA,
     and an f64 rope-angle run;
   - an f16-vs-f16 noise floor for top-1 agreement;
   - **128K token agreement: a resource blocker.** It needs f16 KV for 8B at 128K (about 16 GiB),
     so a ≥24 GB GPU, which the owner would have to authorize.
6. **llama.cpp's retrieval miss with the chat template applied** (`llama-completion` without
   `-no-cnv`), to test the leading explanation. Optional.
