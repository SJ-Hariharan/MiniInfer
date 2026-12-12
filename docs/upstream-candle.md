# Candle 0.11.1 findings for upstream

Four problems in Candle 0.11.1 found while building MiniInfer, with reproductions and the state
of upstream on 2026-12-01 (section 4: 2026-12-02). **Nothing below has been posted.** Posting needs the repository
owner's GitHub account. Each section says whether an issue, a comment on an existing PR, or
nothing is appropriate, so nothing is filed twice.

## 1. Metal SDPA in-kernel causal mask leaks future keys (comment on PR #4062, no new issue)

**Upstream state.** [huggingface/candle#4062](https://github.com/huggingface/candle/pull/4062)
("Fix the Metal sdpa causal mask when there are fewer queries than keys", open since
2026-10-23, not merged) describes this bug and fixes it: it clamps `kb_lim` to `NK` and masks
every key block from the tile's first query onward. #3852 (open) adds only the clamp, which is
not sufficient (see below). No separate issue exists. **A new issue would be a duplicate**;
the useful contribution is an independent confirmation on the PR.

**Kernel.** `candle-metal-kernels-0.11.1/src/metal_src/scaled_dot_product_attention.metal`,
`attention<>`: `kb_lim = (q_max + BK - 1) / BK` is not clamped to `NK` (lines ~2063-2068), and
the masking window `kb >= kb_lim - (BQ + BK - 1) / BK - !align_K` (line ~2121) covers too few
key blocks when `(kL - qL) % BK != 0`.

**Reproduction** (`examples/sdpa_causal_repro.rs`, only Candle APIs): `candle_nn::ops::sdpa(q,
k, v, None, do_causal = true, ..)` on Metal vs a CPU reference with an explicit bottom-right
causal mask; f32, 4 heads, head_dim 64 (BQ = BK = 32), random inputs.

```
cargo run --release --features metal --example sdpa_causal_repro
```

Measured on an Apple M1 (macOS 15.5), 2026-12-01: **24 of 49 shapes wrong**, max |error| up to
2.75 (q_len 63, k_len 64). Wrong exactly when `k_len % 32 == 0` and `q_len % 32` is not 0 or 1;
k_len 100 is correct for every q_len. Selected rows:

| q_len | k_len | max abs error |
|---:|---:|---:|
| 2 | 64 | 2.8e-2 |
| 31 | 64 | 9.2e-1 |
| 32 | 64 | 7.2e-7 |
| 34 | 64 | 1.3e-1 |
| 63 | 64 | 2.75 |
| 34 | 800 | 6.8e-3 |
| 63 | 800 | 1.2e-1 |
| any | 100 | <= 8e-7 |

A simulation of the kernel's index logic over q_len 2..99, offsets 0..79 and all three tile
configurations gives the same rule (leak iff `kL % BK == 0` and `qL % BK` not in {0, 1}), shows
that the clamp alone (#3852) still leaks (e.g. qL 34, kL 64), and that the #4062 condition
leaves no leaks and no out-of-bounds K/V reads.

**Draft comment for #4062:**

> Independent confirmation on Apple M1 (candle 0.11.1): with `sdpa(.., None, do_causal=true,
> ..)`, f32, head_dim 64, 24 of 49 (q_len, k_len) shapes differ from an explicit-mask CPU
> reference, by up to 2.75, exactly when k_len % 32 == 0 and q_len % 32 is not 0 or 1 (e.g.
> q 63/k 64, q 34/k 800). Standalone reproduction (Candle APIs only): <link to
> examples/sdpa_causal_repro.rs>. A simulation of the kernel's index logic agrees, and also
> shows the `kb_lim` clamp alone (#3852) still leaks for q 34/k 64, while the masking-window
> change in this PR leaves no leaks. Downstream we work around it by passing an explicit mask on
> the affected shapes.

**MiniInfer workaround** (until a fixed Candle release): `in_kernel_causal_is_safe` in
`src/model.rs` accepts in-kernel causality only when the last tile's `kb_lim <= NK`, which
excludes every leaking shape; otherwise an explicit additive mask is passed.

## 2. `quantized_llama` ignores `rope_freqs.weight` (new issue: none exists)

**Upstream state.** No issue or PR mentions `rope_freqs` (searched 2026-12-01). The current
`main` `candle-transformers/src/models/quantized_llama.rs` reads only `llama.rope.freq_base` and
`llama.rope.dimension_count`.

**Problem.** llama.cpp's converter stores Llama-3.1/3.2 "llama3" RoPE scaling as a
per-frequency factor tensor `rope_freqs.weight` (shape `[head_dim / 2]`) and does not set
`llama.rope.scaling.type`. llama.cpp divides each frequency's angle by its factor
(`ggml_rope_ext` with `freq_factors`). Candle's `quantized_llama` loads such files without error
and rotates the low-frequency dimensions up to 8x too fast.

**Evidence** (MiniInfer had the same bug; fixed in this release). Llama-3.2-1B-Instruct Q8_0
(bartowski GGUF, sha256 `432f310a…`), project corpus, n_ctx 512, f16 KV, CPU, 15 chunks:
llama.cpp `llama-perplexity` 53.874; MiniInfer applying the factors (and llama.cpp's BOS
handling) 53.814 (-0.11%); the same with the factors ignored, as Candle does, is visibly
further from llama.cpp (54.85 vs 54.52 in the otherwise identical pre-BOS-fix runs, see
docs/experiment-log.md E19). The error grows with position.

**Draft issue title:** "quantized_llama: rope_freqs.weight (Llama 3.1/3.2 RoPE scaling) is
ignored". Body: the problem paragraph above, the measurement, and the one-line fix in
`precomput_freqs_cis`: divide each `theta_i` by `rope_freqs[i]` when the tensor is present.

## 3. CPU repack keeps a second copy of every repacked weight (new issue: none open)

**Upstream state.** [#3685](https://github.com/huggingface/candle/pull/3685) (closed
2026-06-30, not merged) proposed freeing Q4_K source blocks after the aarch64 repack. No open
issue or PR covers it.

**Cause** (candle-core 0.11.1): `QTensor` holds both `storage` and `repacked_qs: PackedCache`
(`quantized/mod.rs:65-70`); the packed copy is built lazily on the first matmul as a new
allocation (`quantized/repack.rs:229, 242, 311-334`) and the original is never dropped (still
used by `embedding`, `dequantize` and the unpacked fallback). Both live as long as the tensor.
There is no public API to drop either, so a downstream crate cannot avoid the cost without
`unsafe` layout assumptions.

**Measurement** (`examples/mem_phases.rs`, SmolLM2-360M Q8_0, M1, 2026-12-01): peak RSS 588.7
MiB after load and KV allocation, 903.2 MiB after the first 1-token forward: **+314.5 MiB** for
366.8 MiB of weights (same as the earlier +312 MiB, E6/E15).

**Draft issue title:** "CPU quantized repack keeps the original blocks: ~2x weight memory on
aarch64". Proposal: an opt-in to pack at load time and serve `embedding`/`dequantize` from the
packed layout (or keep the original only for tensors used as embeddings).

## 4. CUDA quantized matmul shares one scratch buffer across per-thread streams (new issue: none exists)

**Upstream state (2026-12-02).** No issue or PR found (searched `fast_mmvq`, `workspace mmvq`,
`per_thread_stream`). Related but different: #3476 (uninitialised workspace in `fast_mmvq`),
#4075 (out-of-bounds read at odd row counts), #4170 (cuDNN scratch reuse). **Status: suspected
from source, consistent with one observation; not yet confirmed with a minimal reproduction on a
GPU.** Do not file until a Candle-only reproduction has been run.

**Observation (E23).** On an RTX 4070 Laptop GPU (Windows, CUDA 12.8, Candle 0.11.1), five tests
sharing one quantized (Q8_0) model on `Device::new_cuda(0)`, run on five threads at once,
produced NaN logits, wrong argmax and a 9.87 logit difference from the CPU. With one test thread
the same tests gave correct results (and f32 weights agree with the CPU to 3e-4).

**Source reading.** `CudaDevice::new` uses `context.per_thread_stream()`, so each host thread
launches on its own stream and two threads' kernels can run concurrently. `quantized/fast_mmvq.rs`
keeps one grows-only Q8_1 scratch buffer per device (`WORKSPACE`), and its comment assumes "all
launches are on the device's default stream, so they are serialised": the mutex guard is held only
until the kernels are launched, not until they finish. Thread B can therefore overwrite the scratch
(its quantized activations) while thread A's matrix-vector kernel is still reading it. f32 weights
do not use the scratch, matching the observation.

**Draft issue (after confirming with a Candle-only repro: two threads, one `QMatMul`, compare
with a single-threaded result).**

> Title: CUDA: `fast_mmvq` Q8_1 workspace is shared across per-thread streams
>
> `CudaDevice::new` binds the per-thread default stream, but `fast_mmvq`'s per-device scratch
> workspace is protected only until launch and assumes a single serialised stream. Two host
> threads using the same `CudaDevice` with quantized matmuls can overwrite each other's Q8_1
> activations, giving wrong or NaN outputs. Repro: [Candle-only program]. Possible fixes: a
> workspace per stream, or an event/stream synchronisation before the guard is released.

