# Phase IV bottleneck register

Evidence classes: **[S]** read from source (deterministic by construction), **[W]** wall-clock GPU
record, **[E]** CPU emulation of the kernel source, **[H]** hypothesis (untested). A [S] finding says
*what the code does*; only [W] says *how much it costs*.

## B1. Block-table upload thrash in concurrent decode — [S], cost pending [W]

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

## B2. Per-sequence attention loop — [S], cost pending [W]

* Per layer and sequence: `narrow + contiguous` ×3 (q, k, v), `to_dtype(F32) + transpose +
  contiguous` for q and for k/v rows, one output `alloc_zeros`, one write launch, one split-K launch
  (+ combine when split), then `Tensor::cat` of B outputs. ≈ 10–12 launches/allocations per
  (layer, sequence) → ~3,000 per step for 8B at B = 8, all serialized on one stream with host work in
  between.
* Fix implemented (P4-E63): per layer one batched write + one batched decode (+ one combine), one
  output allocation; the per-sequence loop stays as the oracle/fallback.

## B3. int8 KV not reachable in the concurrent path — [S]

* `BatchEngine::with_options` rejected anything but f32/f16; the sharedpfx stage hard-coded f16.
* Fixed (P4-E64): int8 accepted with a KVCacheX CUDA pool; `SHAREDPFX_KV=int8`.
* Open: KVCacheX's paged int8 format has **no attention-sink protection** (MiniInfer's contiguous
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

## B5. Long-context single-request f16 decode gap (8B: 0.87× at 32K, 0.84× at 64K, s27) — OPEN

Carried over from Phase III (docs/research/phase4/BOTTLENECK_ANALYSIS.md). Attribution between
attention and GEMV is still open; the llama.cpp nsys attention split is invalid (implies > T4 peak
bandwidth). Next measurement: `-Xptxas -v` + n_part sweep + same-method ncu where permitted.

## B6. Sequential repeated-context workloads (KVCacheX 27–31 % slower than llama-server) — OPEN

Not addressed by batching (one request at a time). Candidate causes [H]: KVCacheX prefill path vs
MiniInfer's contiguous flash prefill; prefix-hit bookkeeping cost; f32 vs f16 pool. Needs a profile.
