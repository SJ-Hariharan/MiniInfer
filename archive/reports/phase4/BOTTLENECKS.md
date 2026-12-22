# Phase IV bottleneck register

Evidence classes: **[S]** read from source (deterministic by construction), **[W]** wall-clock GPU
record, **[E]** CPU emulation of the kernel source, **[H]** hypothesis (untested). A [S] finding says
*what the code does*; only [W] says *how much it costs*.

## B1. Block-table upload thrash in concurrent decode — [S] + [W] (s29), FIXED

* `kvx-paged-attention` `PagedAttention` keeps ONE device block table and re-uploads it whenever the
  table differs from the previous call (`upload_table`, lib.rs). Both `forward_pool` (attend) and
  `write_kv` (f16/int8 writes) go through it.
* MiniInfer `LlamaModel::forward_decode_batch` (model.rs) loops over sequences inside every layer:
  `append` (→ `CudaPaged::write` → `write_kv`) then `attend` (→ `forward_pool`), each building a fresh
  host `Vec<u32>` block table from the manager.
* Consequence for B sequences with different tables: **2 × layers × B** table uploads per decode step
  for f16/int8 pools (B × layers for f32, whose writes are KVCacheX device copies), versus 0 for B = 1
  after the first step. Llama-3.1-8B, B = 8: 512 pageable H2D copies + 512 host Vec builds per step.
* Fix implemented (P4-E63): one flattened plan per step, uploaded once, reused by all layers. The
  counter `single_table_uploads` vs `plan_uploads` is in the concurrent bench JSON (`kvx_launch`).
* [W] s29 kvx-batch-bench (attention only, 8B geometry, B8): 12288 table uploads per-seq against 96
  plan uploads batched over the same run.

## B2. Per-sequence attention loop — [S] + [W] (s29), FIXED

* Per layer and sequence: `narrow + contiguous` ×3 (q, k, v), `to_dtype(F32) + transpose +
  contiguous` for q and for k/v rows, one output `alloc_zeros`, one write launch, one split-K launch
  (+ combine when split), then `Tensor::cat` of B outputs. ≈ 10–12 launches/allocations per
  (layer, sequence) → ~3,000 per step for 8B at B = 8, all serialized on one stream with host work in
  between.
* Fix implemented (P4-E63): per layer one batched write + one batched decode (+ one combine), one
  output allocation; the per-sequence loop stays as the oracle/fallback.
* [W] s29 attention-only ms/step, per-seq → batched (f16): shared 8K + own 256: B4 61.0 → 27.6 (×2.21),
  B8 124.5 → 50.9 (×2.45), B16 260.8 → 123.8 (×2.11); distinct 8448 B8 ×1.85; short 512 B8 ×3.77;
  int8 ×1.90–4.24; f32 ×1.40–2.52.
* [W] s29 end to end, 8B, 128 generated tokens/session (127 decode steps), 3 paired rounds:
  * shared-8: 44.4 s → 33.4 s (×1.33)
  * distinct-8: 123.1 → 115.5 s (×1.07)
  * shared-16 (1 round): 60.7 → 41.1 s (×1.48)
  Prefill dominates distinct workloads, so the end-to-end gain is smaller there.

## B3. int8 KV not reachable in the concurrent path — [S]

* `BatchEngine::with_options` rejected anything but f32/f16; the sharedpfx stage hard-coded f16.
* Fixed (P4-E64): int8 accepted with a KVCacheX CUDA pool; `SHAREDPFX_KV=int8`.
* Closed for 8B (s30): paged int8 without sink protection, 32K × 6 chunks, ppl 9.5040 against contiguous f16 9.4985
  (+0.058%, inside ±0.0765). Top-1 agreement 97.44%, against 97.56% for paged **f16**: kernel-path
  noise. Sink protection is not needed at 8B; it remains a risk for small models (E47).
* Historical note: KVCacheX's paged int8 format has **no attention-sink protection** (MiniInfer's contiguous
  int8 cache keeps positions 0–3 in f16, E58). Llama-3.1-8B contiguous int8 perplexity is within
  0.02% of f16 at 32K/64K (s28), but the paged format without sink protection is unmeasured at 8B and
  failed the 3.0 logit bound on SmolLM2 in E47 (the reason E58 exists). Must be measured before any
  concurrent-int8 claim.

## B4. KVCacheX split-K kernel memory access — [S] + [W] (bench-formats, s28)

* `kernel_splitk.cu` maps lanes to elements `d = lane + 32 j` with scalar loads: for f16 a warp issues
  DPL 2-byte loads per row (64 B per instruction), for int8 1-byte loads. s28 bench-formats: f32 is
  the fastest decode at every point; f16/int8 pools save memory only.
* The batched kernel (P4-E63) uses contiguous lane slices (`d = lane·DPL + j`) with one vector load per
  lane (16 B for f32/f16 at d128, 4 B int8) and a one-position register prefetch. Whether this closes
  the f16/int8 gap is a GPU question (kvx-batch-bench measures it).

## B5. Long-context single-request f16 decode gap (8B: 0.87× at 32K, 0.84× at 64K, s27) — OPEN (MiniInfer GEMV context growth: attributed)

Carried over from Phase III (archive/reports/research/phase4/BOTTLENECK_ANALYSIS.md).

[W] s30 nsys, MiniInfer 8B, 62 decode tokens, per token:

| ctx | GPU busy | attention | GEMV |
|---|---|---|---|
| 4K | 40.6 ms | 3.8 ms (9.4%) | 35.2 ms (86.7%) |
| 32K | 63.5 ms | 20.4 ms (32.2%) | 41.3 ms (65.0%) |

GEMV reads the same bytes at both contexts but takes 17% longer at 32K.

[W] The nvidia-smi log from the same runs explains it. Every busy phase is at the T4's 70 W software
power cap (event reason 0x4). The decode SM clock is 615–660 MHz at 4K and 510–540 MHz at 32K, with
temperature up to 83 °C against 75 °C. That is 17% lower, and the memory clock is 5000 MHz in both.
That attributes MiniInfer's own GEMV growth with context to the clock.

It does **not** explain the gap to llama.cpp, because both engines run under the same cap. The
mechanism also couples the two costs: at 32K, attention's KV traffic uses up the power headroom and
pulls the SM clock down for the GEMV too. So KV bytes cost twice: their own time, plus a slower
GEMV.

[H] It also says MiniInfer's k-quant GEMV is **SM-clock-sensitive**, i.e. not purely DRAM-bound at
capped clocks. It moves ~4.6 GB per token in 35 ms, about 130 GB/s, ~41% of the 320 GB/s peak.
llama.cpp's MMVQ (dp4a on q8_1-quantized activations) does less ALU work per weight byte, so it would
lose less to the clock drop at long context.

Attention at 32K (4.29 GB of f16 KV in 20.4 ms, about 210 GB/s, ~66% of peak) is the other part of the gap.

Next measurement: llama-bench tg at 4K/32K with the same nvidia-smi log, so both engines are compared
at a known clock. A dp4a/q8_1 GEMV path would be the fix if the clock sensitivity is confirmed.

## B6. Sequential repeated-context workloads (KVCacheX 27–31 % slower than llama-server) — OPEN

Not addressed by batching (one request at a time). Candidate causes [H]: KVCacheX prefill path vs
MiniInfer's contiguous flash prefill; prefix-hit bookkeeping cost; f32 vs f16 pool. Needs a profile.
