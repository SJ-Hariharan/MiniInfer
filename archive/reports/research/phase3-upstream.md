> **Provenance.** Research survey produced for Phase III on 2026-12-17 by a research subagent and reviewed by the
> lead. Its "target state" paragraph quotes the Phase II report, including the "3.8 ms worse" GEMV gap, which the
> independent audit (`archive/reports/audits/phase2-independent-audit.md`) showed was a 2-point intercept; the 4-point fit gives
> about 0.83 ms. The technique rankings do not depend on that figure.

# Upstream research for MiniInfer / KVCacheX on Tesla T4 (sm_75)

Date of research: 2026-12-17. Method: raw source and GitHub API fetched directly (unauthenticated, so search was
limited), plus arXiv HTML pages read through a summarising fetcher. Line numbers refer to `master` of the named repo
as fetched on 2026-12-17; master drifts, so re-check before quoting. Anything not confirmed in a primary source is
tagged **unverified**. Statements that are my inference from reading code (not a benchmark or a statement by the
authors) are tagged **inferred**.

Target state being explained (from the brief): T4, Llama-3.1-8B Q4_K_M, batch 1, 32K f16 KV = 60 ms/token; split-K
attention 21.5 ms at about 195 GB/s (llama.cpp about 268 GB/s); Candle mmvq + q8_1 quantize 36.6 ms (about 3.8 ms
worse than llama.cpp).

Sanity arithmetic used below: Llama-3.1-8B has 32 layers, 8 KV heads, head dim 128. At 32K context the f16 K+V read
per token is 32768 x 8 x 128 x 2 (K,V) x 2 B x 32 layers = 4.29 GB. At 195 GB/s that is 22.0 ms (matches the
measured 21.5 ms), at 268 GB/s 16.0 ms, at the nominal 320 GB/s 13.4 ms. int8 KV halves the bytes: 2.15 GB (+ scales),
so 11.0 ms at 195 GB/s and about 8.0 ms at 268 GB/s.

---

## 1. llama.cpp CUDA

### 1.1 Kernel selection on sm_75 (`ggml_cuda_get_best_fattn_kernel`)

Source: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/fattn.cu (function starts at L801;
selection tail L949-L1049).

Definitions it relies on: `turing_mma_available(cc)` is true for sm_75 and newer NVIDIA. `GGML_CUDA_CC_ADA_LOVELACE`
is sm_89. `gqa_opt_applies` (L830) = `gqa_ratio >= 2 && mask && mask->ne[2]==1 && max_bias==0 && n_kv % 256 == 0`
(`FATTN_KQ_STRIDE`), also cleared if non-quantized tensors have strides not multiple of 16 B.

Decision path for sm_75 (the `if (turing_mma_available(cc))` block, L954-L984):

| Case | Condition | Kernel chosen |
|---|---|---|
| (a) f16 K/V decode, batch 1, GQA 4 (Llama-3.1-8B) | not quantized; the Ada-only VEC shortcut at L964-L967 needs `cc >= 89`, so it is skipped; `gqa_opt_applies` true so the L979 VEC fallback is skipped | `BEST_FATTN_KERNEL_MMA_F16` (L983). `ncols2` = smallest power of two >= gqa_ratio, capped at 8, so 4 query heads share each K/V tile (`ggml_cuda_flash_attn_ext_mma_f16_get_ncols2`, L423-L470) |
| (a') f16, no GQA opt (no mask, ALiBi, unpadded KV) | `!gqa_opt_applies && Q->ne[1]==1` | `VEC` (L979-L981) |
| (b) q8_0 K/V decode, batch 1 | quantized, not sparse_decode, `cc < 89`, `Q->ne[1]==1` | `BEST_FATTN_KERNEL_VEC` (L974-L976) |
| (c) prefill (Q->ne[1] > 1) | any | `MMA_F16`. For quantized K/V the MMA kernel is fed an f16 copy of the whole K/V converted on the host side (comment at L133-L134 of fattn.cu; `need_f16_K/V` in `launch_fattn`) |

On Ada (sm_89) the picture differs: f16 decode goes to VEC unless `gqa_ratio > 4 && (D>=256 || n_kv>=8192)` (L964-L967), and quantized decode
with up to 2 query columns goes to VEC (L968-L177). So llama.cpp's own tuning treats Turing and Ada differently, and
the T4 f16 number you measured (268 GB/s) is the MMA kernel, not the vec kernel.

Why this matters for "q8_0 KV is <0.5x f16 on T4": I did not profile it. From the source, three things
combine (all **inferred** except where a PR states it):

1. **No GQA packing in the vec kernel.** `flash_attn_ext_vec` maps one CUDA block to one *query head*
   (`head = blockIdx.z - sequence*ne02`, then `K += s12*(head / gqa_ratio)`, fattn-vec.cuh L112-L118,
   https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/fattn-vec.cuh#L112-L118). The 4 query
   heads of a KV head each stream the same K/V bytes and rely on L2 hits. At 32K the per-KV-head K+V footprint is
   about 8.4 MB (f16) or 4.2 MB (q8_0), versus a 4 MB L2 on T4 (L2 size from NVIDIA spec, **unverified** here), so
   hit rates are partial. The MMA kernel reads each tile once for the 4 heads.
2. **Dequant ALU in the vec kernel.** V is dequantised per element to f32 (the f16-dot path
   `V_DOT2_F32_F16_AVAILABLE` is an AMD/other-arch macro, fattn-vec.cuh L104-L112; PR #17558 states the vec kernel
   has no fp16 arithmetic on NVIDIA, https://github.com/ggml-org/llama.cpp/pull/17558). K uses q8_1-quantised Q and
   dp4a.
3. **Server path (kv-unified) used to convert the whole cache to f16 per call.** PR #32520 (merged 2026-12-01)
   says: with `--kv-unified` (default when slots are auto, server README L173) a quantized/bf16 cache was converted
   to f16 on every flash-attention call because only MMA read `kv_rows`; q8_0 decode went from 3.14 ms empty to 7.97 ms
   with an idle 34k cache on an RTX PRO 6000 (https://github.com/ggml-org/llama.cpp/pull/32520). If your
   "<0.5x" came from `llama-server` on an older build, this alone could explain it.

Launch/split policy of the vec kernel: `launch_fattn<..., stream_k=false, ...>` (fattn-vec.cuh L595), so vec uses
split-K ("parallel_blocks") plus `launch_fattn_combine_results` (fattn-common.cuh L1123-L1130). The MMA kernel uses
**stream-K** instead, with a fixup kernel (fattn-common.cuh L954-L1000, `should_use_stream_k` at L958-L975): on pre-Ada
NVIDIA it turns stream-K on when whole-tile efficiency is under 75%, which is always the case at batch 1
(8 KV-head tiles versus roughly 40 SMs x blocks/SM). Blocks = min(max_blocks, ntiles_KV x ntiles_dst), rounded down
to a multiple of ntiles_dst if that costs <=5% (L982-L992).

Non-stream-K split-K heuristic (vec path), fattn-common.cuh L1001-L1027: start at `parallel_blocks = max_blocks_per_sm`
(from `cudaOccupancyMaxActiveBlocksPerMultiprocessor`), cap at the number of KV tiles, then scan upward for the
`parallel_blocks` that maximises "wave efficiency" `nblocks_total / (nwaves x blocks_per_wave)`, stopping once
efficiency >= 95% and a further wave would be needed.

### 1.2 Is it a build flag? (GGML_CUDA_FA_ALL_QUANTS)

No for q8_0-q8_0. The option is now `GGML_CUDA_FA_QUANTS`, default `q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16`;
`GGML_CUDA_FA_ALL_QUANTS` is a deprecated alias for `=all`
(https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md#L340-L341). Mixed pairs (for example f16-K with
q8_0-V) that are not compiled "fall back to f16-f16 kernel with a warning" (fattn.cu L765 prints the "Add ... to
GGML_CUDA_FA_QUANTS" message), which is slow because the quantized cache is converted. A binary built with the
default list has the q8_0-q8_0 vec kernel, so the build flag is not the explanation if both K and V are q8_0.
Unverified: whether an older llama.cpp (before this rename) shipped without q8_0-q8_0 on your box.

### 1.3 mmvq for Q4_K

Source: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/mmvq.cu and
https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/vecdotq.cuh

- `vec_dot_q4_K_q8_1` (vecdotq.cuh L974-L1022) with `VDR_Q4_K_Q8_1_MMVQ = 2` (L506): each thread loads two ints of
  4-bit weights (8 bytes) plus matching q8_1 ints. Two dp4a per nibble half (`dot1`) plus one dp4a against 0x01010101
  to get the sum of q8 values for the min term (`dot2`), L510-L532. The scale unpacking is branchless so nvcc can
  hoist it (comment at L992).
- Block shape for `ncols_dst == 1` on Volta/Turing (`MMVQ_PARAMETERS_TURING`, selected for sm_70..sm_80 exclusive, mmvq.cu
  L128-L129 host, L161 device): `calc_nwarps` returns **2 warps (64 threads) for Q2_K..Q6_K and 4 warps for every other
  type** (mmvq.cu L617-L630). `calc_rows_per_block` returns 1 row per CUDA block for ncols=1 on this table
  (L700-L710; the 2-row variant is only for Generic/Pascal/RDNA1 and only for low-bit types via `mmvq_two_rows_ncols1`,
  L672-L684). `blocks_per_iter = vdr x nwarps x 32 / qi` so with qi=32 for Q4_K it is 4 super-blocks per iteration.
- Why 2 warps: PR #23729 (ncu on GTX 1660, sm_75): the fusion/`small_k` instantiation `mmvq<Q4_K,1,has_fusion=1,small_k=1>` used 89
  registers/thread at 128 threads/block, dropping occupancy from 1698 to 668 (-61%); nwarps 4 to 2 gave +6.2% tg on
  Qwen3-4B Q4_K_M, +8.3% on Qwen3-0.6B Q5_K_M, +3.3% Q5_K_M, Q4_0/Q8_0 unchanged
  (https://github.com/ggml-org/llama.cpp/pull/23729; state "closed", the table is present on master, so
  I treat it as landed, but I did not read the merge commit).
- PR #29753 routed sm_70 to the same table: +3.17% tg on V100 Qwen3.8-27B Q4_K_M
  (https://github.com/ggml-org/llama.cpp/pull/29753).
- PR #25479 (merged 2026-12-01) did the same idea for Pascal DP4A (2 warps for ncols=1): +4.5% geomean, Q4_K_M +10.4%
  on GTX 1060 (https://github.com/ggml-org/llama.cpp/pull/25479).

**What Candle does** (relevant to the 3.8 ms gap): Candle's new fast path (`candle-kernels/src/mmvq_gguf.cu`,
PR #3463, merged 2026-04-13, https://github.com/huggingface/candle/pull/3463) hard-codes
`nwarps = (ncols_dst <= 4) ? 4 : 2` and `rows_per_block = (ncols_dst==1) ? 1 : 2`
(https://github.com/huggingface/candle/blob/main/candle-kernels/src/mmvq_gguf.cu#L636-L642 and launcher L915-L929).
That is llama.cpp's *Generic* table, i.e. 4 warps for Q4_K/Q6_K at batch 1, which is exactly what #23729/#29753
replaced on Turing/Volta. This is the single most direct explanation of the Candle-vs-llama.cpp mmvq gap that I found.
(Whether the 89-register spill applies to Candle's kernel is not established; it depends on the has_fusion variant.)

### 1.4 Other relevant 2025-2026 llama.cpp PRs (all fetched from the GitHub API)

| PR | What | Why it matters here |
|---|---|---|
| #17505 (2025-12-03) https://github.com/ggml-org/llama.cpp/pull/17505 | Generalised mma FA, adds Volta, masks not padded | The MMA FA path T4 uses today |
| #17558 (2025-11-28) https://github.com/ggml-org/llama.cpp/pull/17558 | vec FA: no fp16 arithmetic where `v_dot_f32_f16` absent (overflow on GLM-4) | Do not use half accumulation for QK on T4 either; our f32 accumulation is the right call |
| #29753, #23729, #25479 | per-arch MMVQ nwarps (above) | mmvq gap |
| #30517 (2026-10-17) https://github.com/ggml-org/llama.cpp/pull/30517 | faster MMVQ for low-bit types (2-row blocks); Q4_K and Q8_0 measured 1.00x | Confirms Q4_K at ncols=1 is considered near its ceiling upstream; no new Q4_K trick to copy |
| #34122 (2026-12-14) https://github.com/ggml-org/llama.cpp/pull/34122 | RMS_NORM*w kernel writes the q8_1 rows itself; MMVQ reads them; removes the per-matmul quantize launches (3 for Q/K/V, 2 for gate/up) | Directly targets "q8_1 quantize" cost; gain table was on Blackwell, not T4 |
| #32520 (2026-12-01) https://github.com/ggml-org/llama.cpp/pull/32520 | vec FA reads K/V in place via kv_rows | q8_0 server decode (above) |
| #33682 (2026-12-07) https://github.com/ggml-org/llama.cpp/pull/33682 | sparse-decode FA for q8_0 cache (only for models with an `n_kv_max` hint) | Not applicable to dense Llama |
| #31234 (2026-12-14) https://github.com/ggml-org/llama.cpp/pull/31234 | tile kernel reads q4_0/q8_0 in place, dequantising while loading the tile; tuned on RDNA | Shows the "dequant into the tile at load" design; not T4-tuned |
| #31802 (OPEN) https://github.com/ggml-org/llama.cpp/pull/31802 | fused q8_0/q4_0/f8 KV dequant inside the MMA FA kernels, removing the f16 scratch copy; reports +17.6% at 32k to +79% at 171k on Ada for q8_0 | Template for our int8 prefill path. Measured on sm_89, not Turing, and still unmerged |
| #32407 (2026-11-17) https://github.com/ggml-org/llama.cpp/pull/32407 | rotate K/V tile read order for L2 reuse, only multi-stage (cp.async) MMA kernels | Not applicable to sm_75 (no multi-stage kernel there, see 2.4) |
| #22522 (2026-05-20) PDL | Programmatic dependent launch | Hopper+; not applicable |
| #30672 (2026-11-18) https://github.com/ggml-org/llama.cpp/pull/30672 | SKU-aware fp16/bf16 accumulation for cuBLAS | Irrelevant to decode on T4 |
| #29510 | `flash_attn_ext_rows` unified-KV gather | Server multi-slot only |

Prefill note: for sm_75 prefill llama.cpp uses `MMA_F16` with an f16 K/V (converted if quantized). On Turing the MMA
kernel has `nstages = 0` because `cp_async_available(cc)` is false (fattn-mma-f16.cuh L404), i.e. loads are
synchronous global->register->shared. That is the baseline your int8 prefill is being compared with (0.73-0.85x).

---

## 2. FlashAttention / FlashDecoding / FlashDecoding++ / FlashInfer

### 2.1 Flash-Decoding (Stanford CRFM / Dao et al., Oct 2023)

https://crfm.stanford.edu/2023/10/12/flashdecoding.html. Splits K/V into chunks that are views (no copy), runs
attention per chunk in parallel and writes a per-(row, split) log-sum-exp scalar, then a tiny reduction rescales and
sums splits. Works because softmax can be updated incrementally. Motivation: at batch 1 plain FlashAttention uses
"less than 1% of the GPU" on a 108-SM A100. Reported up to 8x end-to-end for CodeLlama-34B at 512-64k and up to 50x for
the attention op alone. Benefit grows with context. Applicable: yes, you already do it. Use the LSE trick for the
combine kernel (you do).

### 2.2 FlashDecoding++ (arXiv 2311.01282)

https://arxiv.org/abs/2311.01282 . Three ideas:
- **Asynchronised softmax with a unified max phi**: partial softmaxes need no cross-block max exchange. For Llama2-7B
  phi is chosen so that >99.99% of scores lie in (-16.8, 6.5); if a score leaves the safe range the block aborts and
  recomputes with the synchronised path. They say the synchronised update is 18.8% of attention cost (Llama2-7B,
  A100, 1024 tokens). OPT-6.7B is excluded because its score range is too wide.
- **Flat GEMM**: pad M to 8 instead of 64 for tensor-core GEMM and double-buffer shared memory.
- **Heuristic dataflow** between CUDA-core GEMV / flat GEMM / CUTLASS by M.
Evaluated on A100, RTX 3090, MI210, RX 7900 XTX; **no Turing/T4 numbers**. Average decode 1.24x over vLLM, 1.21x over
FlashDecoding. Applicability to us: the async-softmax unified max is model-specific, needs per-model calibration and a
fallback path, and removes only a small share of a memory-bound kernel: low value, higher correctness risk. "Pad M to 8"
is relevant: it is exactly the m16n8k8 N=8 tile with 4 valid columns for GQA 4.

### 2.3 FlashInfer (blog Feb 2024; arXiv 2501.01005)

- Blog https://flashinfer.ai/2024/02/02/introduce-flashinfer.html: for GQA it proposes using the prefill
  (multi-query, tensor-core) kernel for decode; Llama2-70B (tp=2, 32 q / 4 kv heads, d=128) tensor-core version beats
  FA 2.4.2 on A100/H100, CUDA-core version only reaches "40%+" of bandwidth; up to 2-3x over vLLM for GQA. The blog
  does not state a group-size threshold.
- Paper https://arxiv.org/abs/2501.01005 (HTML section 3.2.2, appendix A): GQA is handled by fusing the query-head
  group into the row dimension so one shared-memory K/V tile serves the whole group; the query tile of size 1 uses a
  CUDA-core template because the minimum MMA row count is 16; templates cover "sm75 to sm90a", FA2-style up to Ada.
- API docs: `use_tensor_cores` is described as "Will be faster for large group size in grouped query attention.
  Defaults to False" (https://github.com/flashinfer-ai/flashinfer/blob/main/flashinfer/decode.py#L1533-L1535). The
  often-quoted "group size >= 4" threshold is **unverified**: I found no number in the source.
- Even the CUDA-core decode kernel packs the group: `bdy = GROUP_SIZE`, `gdy = num_kv_heads`
  (https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/attention/scheduler.cuh#L160-L175).
  So the FlashInfer CUDA-core decode shares K/V across the group in shared memory, unlike llama.cpp's vec kernel.
  This is the same structure you already have (block per KV head, 4 heads share loads).
- **Split sizing**: `PartitionPagedKVCacheBinarySearchMinNumPagePerBatch` binary-searches the smallest KV chunk (in
  pages, floor of 128 tokens, `std::max(128/page_size, 1)`) such that
  `sum(ceil(pages_i / chunk)) x num_kv_heads <= occupancy x num_SMs`; split is skipped if
  `batch x kv_heads >= max_grid_size`, or if the search ends up not splitting
  (scheduler.cuh L60-L110 and L165-L215). The load-balanced scheduler of the paper (section 3.3.1) is Stream-K-like:
  chunk size L_kv = total KV work / number of CTAs, chunks assigned longest-first via a priority queue, no atomics (to
  stay deterministic), combine using the attention-composition operator.
- Cascade/shared-prefix attention: the paper describes it as composable block-sparse formats where the shared prefix
  uses a larger row block so queries reuse K/V from shared memory (section 3.1.2, 4.4; ITL down 13.7% at n=4 for 8B).
  Not relevant at batch 1 with one sequence, relevant for KVCacheX beam/branching later.

### 2.4 Which of these apply on sm_75

| Technique | sm_75 status |
|---|---|
| Split-KV + LSE combine | yes (pure CUDA) |
| GQA packing (K/V tile shared by group) | yes |
| Tensor-core QK^T / PV with the group as the N dimension (`mma.sync.m16n8k8` f16, Turing) | yes; this is what llama.cpp uses for f16 decode on T4 (1.1 case a) |
| cp.async multi-stage pipelines (FlashInfer `NUM_STAGES_SMEM`, llama.cpp `nstages`, FA2/3, XQA `ldgsts.cuh`) | **no** (sm_80+). llama.cpp sets `nstages = 0` for Turing, fattn-mma-f16.cuh L404 |
| Alternative to cp.async on sm_75 | register-staged software pipelining: issue N independent 16-byte `ld.global` for tile i+1 before computing tile i, write to smem after `__syncthreads`, 2+ resident blocks per SM so another block hides the stall; **inferred**, not copied from upstream |
| TMA / WGMMA (XQA mha_sm90) | no (Hopper) |
| Async-softmax unified max (FlashDecoding++) | possible but model-specific; low value |
| L2 tile rotation (#32407) | n/a, multi-stage only |
| PDL (#22522) | n/a |

### 2.5 TensorRT-LLM XQA

https://github.com/NVIDIA/TensorRT-LLM/blob/main/cpp/kernels/xqa/README.md and `mha.cu`. XQA is the decode kernel for
MQA/GQA ("Llama-70B on H200 1 GPU 1,227 to 2,941 tok/s/GPU with XQA", blog
https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/XQA-kernel.md). Knobs: `XQA_NB_SUB_SEQ` = number of
CUDA blocks per KV head (the split-K count), `XQA_USE_QGMMA` for the Hopper TMA+QGMMA kernel. In `mha.cu` the
architecture checks I could see are for 800/860/870/890/900/1200/1210 and it includes `ldgsts.cuh` (cp.async
wrapper). I did not find any sm_75 path (grep only, not a full read), so **XQA does not target Turing**. Design ideas
worth borrowing (inferred from file names/knobs only): head-group rows are the MMA M dimension, sub-sequence blocks per
KV head are a runtime knob.

---

## 3. vLLM, SGLang, llama.cpp server: prefix caching / reuse

### 3.1 vLLM

- **PagedAttention kernels**: the original `csrc/attention/attention_kernels.cu` (v1/v2) **no longer exists**. The docs
  page says "That file no longer exists" and attention now lives in backends (Triton, FlashAttention, FlashInfer)
  (https://github.com/vllm-project/vllm/blob/main/docs/design/paged_attention.md#L1-L15). I listed `csrc/attention` on
  main and it contains only merge_attn_states, mla, octave_* and dsa. The historical grid was
  `(num_heads, num_seqs, max_num_partitions)` (doc L128-L137): one block per query head and per partition, which is
  also the "no GQA packing" shape. Partition size 512 tokens for v2 is from my memory of the old kernel and is
  **unverified** from a current primary source.
- **Automatic Prefix Caching** (https://github.com/vllm-project/vllm/blob/main/docs/design/prefix_caching.md):
  - Hash per full block = hash(parent block hash, block token tuple, extra hashes: LoRA id, multimodal hashes,
    cache_salt). Only **full** blocks are cached ("Note 1"). Default hash `sha256` since v0.11 (collision safety),
    optional `xxhash`/CBOR variants.
  - Eviction: free blocks form a doubly-linked-list queue; freed blocks are appended in **reverse order** (deepest
    block evicted first), head is LRU; evicting a cached block drops its hash.
  - Weaknesses stated in the doc or implied: reuse granularity is the block size (a divergence mid-block recomputes
    that block); block table is append-only so a request can end up with a duplicate of a block that another request
    cached concurrently (doc "Time 1" example, removed only when the request is freed); hashing cost on the host.
- Use case: many requests sharing system prompts / documents; chat turns that append.

### 3.2 SGLang RadixAttention (arXiv 2312.07104)

https://arxiv.org/abs/2312.07104 . Radix tree whose edges carry token sequences, nodes point to KV (page = 1 token,
non-contiguous); LRU eviction of **leaves** first with per-node reference counts; cache and running requests share
one pool; cache-aware scheduling sorts the queue by matched prefix length (equivalent to DFS order, proven optimal
offline). Workloads: few-shot MMLU/HellaSwag, ReAct/agent traces, tree-of-thought, branch-solve-merge, JSON decoding,
multi-turn chat, DSPy RAG. Up to 6.4x throughput and 3.7x lower latency vs Guidance/vLLM/LMQL; hit rates 50-99%;
overhead 0.2 s of 74.3 s with zero reuse. Stated weaknesses: greedy longest-prefix scheduling can starve requests
(fairness left to future work), online ordering only approximates DFS, distributed version is weakly consistent. The
1-token page makes attention kernels read non-contiguous memory (this is from the paper's description; whether newer
SGLang versions add a page size option is **unverified**).

### 3.3 llama.cpp server

README: https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- `cache_prompt` (default on): the prompt is compared with the slot's previous completion and only the unseen suffix
  is evaluated (README L541, L637). So the reuse is "longest common prefix with the slot's last sequence". If a client
  alternates between branches A and B on the same slot, every switch re-prefills from the divergence point: this is the
  "single-slot recomputation on branch switch" weakness. Also warns results may become nondeterministic because
  prefill vs decode batch sizes differ numerically.
- `--cache-reuse N` / `n_cache_reuse`: min chunk size to reuse via **KV shifting** (RoPE re-rotation) when the new
  prompt matches non-prefix chunks (README L231, L582). Default 0 (off).
- `-sps/--slot-prompt-similarity` (default 0.10): how well a prompt must match a slot to be assigned to it (L256).
- `--slot-save-path` + `/slots/{id}?action=save|restore` file save/restore of one slot's KV (L235, L1317-L1337).
- **Host-memory prompt cache** `-cram/--cache-ram` (default 8192 MiB; PR #16391, merged 2025-10-09,
  https://github.com/ggml-org/llama.cpp/pull/16391): finished prompts are offloaded to host RAM and act as "extra
  slots"; prefix similarity decides whether to hot-swap one back. This is the upstream fix for branch switching.
  Also `-cdisk/--cache-disk` (experimental, README L170), `--cache-idle-slots` (L174), context checkpoints for
  hybrid/SWA models (`-ctxcp`, L167-L168; "a prompt that differs before the end can only be reused from a checkpoint").
- Open PRs on sharing: #30970 `--slot-attach` (share prefix cells between slots,
  https://github.com/ggml-org/llama.cpp/pull/30970), #32358, #33177 (disable cache-idle-slots by default with unified
  KV). All open at the time of fetching.

Summary of what each optimises: vLLM APC = multi-tenant chat/RAG with repeated system prompts, exact full-block
matches, hash lookup O(1) per block. SGLang radix = tree-shaped workloads (branching, agents, few-shot, tree search),
shares any prefix at token granularity with leaf-first LRU. llama.cpp = single-user/few-slot local use; per-slot
prefix match, optional KV-shift reuse, plus RAM/disk prompt cache.

Design implication for KVCacheX (my recommendation, not upstream text): hash-chain blocks (vLLM) give simple O(1)
lookup and trivial copy-on-write by refcount; a radix tree gives finer sharing and a natural branch structure but
needs 1-token or sub-block granularity and tree locking. If your pages are 16-64 tokens, the hash chain + refcount +
reverse-order free queue is the lower-risk design, and store the partial tail block per sequence so an append does
not invalidate the cache.

---

## 4. KV-cache quantization

### 4.1 What each paper recommends

| Paper | K | V | Extras |
|---|---|---|---|
| KIVI (arXiv 2402.02750, https://arxiv.org/abs/2402.02750) | **per-channel** (group G=32 along tokens) | **per-token** | recent R=128 tokens kept in full precision (residual queue; paper says window is R/2 for K and R for V), 2-bit asymmetric, tuning-free |
| KVQuant (arXiv 2401.18079, https://arxiv.org/abs/2401.18079) | per-channel **pre-RoPE**, non-uniform (sensitivity-weighted nuq), per-vector dense-and-sparse outliers | per-token | attention-sink-aware: first token kept in fp16 |
| QServe QoQ (arXiv 2405.04532, https://arxiv.org/abs/2405.04532) | per-head **dynamic** (scales/zeros stored per head per page), SmoothAttention (per-channel scaling lambda_i = max(|K_i|)^0.5, tied across RoPE pair channels) | per-head dynamic | KV4 |
| Atom (arXiv 2310.19102) | mixed-precision/group quant for W4A4 with 4-bit KV | | **not read**; included for completeness, unverified |
| StreamingLLM (arXiv 2309.17453, https://arxiv.org/abs/2309.17453) | n/a (eviction) | n/a | keep 4 initial "sink" tokens; positions assigned by cache slot, not text position |

Key facts with numbers:

- **K outliers are per-channel.** KIVI Table 2 (Llama-2-13B): attention-score error 47.00 for per-token K vs 9.60 per-channel K;
  for V the output error is 3.55 per-token vs 49.89 per-channel, so V should be per-token. QServe: key outlier
  channels about 10x larger than typical activations, values have no clear outlier pattern.
- **KVQuant LLaMA-7B Wikitext-2 PPL, fp16 = 5.68**: int4 per-token (no grouping) 5.98 (+0.30); int3 per-token 10.87;
  int3 per-channel-K/per-token-V 7.05 (Table 9, Appendix G), i.e. 3.82 PPL better; per-channel V is catastrophic (223).
  int2 per-token 11779. Pre-RoPE K at int3: 6.23 vs post-RoPE 7.05 (Table 10, Appendix H). 1% per-vector outliers at
  nuq3: 5.94 to 5.75 (Table 12). Attention-sink first token fp16: nuq2 8.47 to 7.23, nuq3 5.94 to 5.87, **nuq4 no
  change (5.72)** (Table 13, Appendix K). So sink handling only matters at <=3 bits.
- **KIVI Table 3 (fake quantisation)**: at 4 bits per-token K and V is already about lossless (Llama-2-7B CoQA 63.88
  to 64.82; GSM8K 13.50 to 12.28); at 2 bits per-channel K clearly beats per-token K (Llama-2-7B GSM8K 5.76 vs 0.83).
- **QServe**: KV4 costs +0.14 PPL on Llama-2-7B (Sec. 6.4), of which SmoothAttention recovers 0.05; attention kernel
  KV4 1.49x faster than TRT-LLM KV8 at 1024 tokens on A100 (0.28 vs 0.42 ms), but a *naive* KV4 kernel is **slower**
  than KV8 (0.88x) because dequant is CUDA-core bound (about 5 ALU ops per int4, A100 FP32 roofline turning point
  9.8 ops/byte); they cut it to about 2 ops with bit tricks and fp16 math.

### 4.2 8-bit error: what is and is not known

- No paper above reports 8-bit numbers in the sections I read (KIVI and KVQuant start at 4-bit; the int8 row of
  KVQuant is **not present** in what I could read, and the last ~25k characters of the KVQuant HTML were not read).
  Treat "int8 per-token K vs per-channel K gap" as **not established by these papers**. Extrapolating from the 4-bit
  per-token result (+0.30 PPL on LLaMA-7B), 8-bit has 16x finer steps so the gap should be small, but that is
  **inferred**.
- Best primary 8-bit datapoint I found: llama.cpp PR #7412 comment
  https://github.com/ggml-org/llama.cpp/pull/7412#issuecomment-2120427347 (model not stated in the snippet I read;
  PPL about 6.23). Columns are weights/K/V: f16/f16/f16 base PPL 6.2322, KLD 0.000189; **K=q8_0 only: PPL +0.0010,
  KLD 0.000944**; **V=q8_0 only: PPL +0.0006, KLD 0.000743**; both q8_0: PPL 6.2346 (+0.0024 over base), KLD 0.001552.
  So with q8_0 (absmax, **block of 32 channels** within a token, f16 scale) K is slightly more damaging than V (KLD
  1.27x), but both are tiny. This is the closest thing to "per-token absmax int8 for K": q8_0 groups 32 values of one
  token, i.e. finer than your 128-value (whole-head) f32 scale.
- Consequence for your scheme (**inferred**): a single absmax over 128 channels lets one outlier channel (10x per
  QServe) set the step for all channels, so your K error is somewhat larger than q8_0's block-32 error. At 8 bits that
  is probably still small, but it is cheap to check: measure KLD vs f16 for group 128 vs 32 on your own model. Going
  to group 32 costs about +0.25 bits/element (f16 scale per 32 = 0.5 bpv vs f32 per 128 = 0.25 bpv; 8.5 bpv total, like q8_0) and keeps the data path unchanged.
- Attention sinks: at 8 bits no mitigation is needed per KVQuant Table 13 (no change at 4 bits). Keep the first token
  in f16 only if you later go below 4 bits.
- Residual full-precision window (KIVI R=128) is mainly needed because per-channel K needs a group of G tokens before
  its scale exists. Per-token K (your choice) needs no residual window. That is a real advantage for decode
  simplicity.

---

## 5. Candle (huggingface/candle)

- CUDA quantized matmul state: two paths exist. (i) The legacy ggml-derived kernels in
  `candle-kernels/src/quantized.cu` (4845 lines, macro `NWARPS_*_{AMPERE,PASCAL,RDNA}`; last touched by #3644
  2026-06-25 and #3275 2026-01-06) driven from `candle-core/src/quantized/cuda.rs` (`mul_mat_vec_via_q8_1` launches
  `(nrows, 1, 1)` blocks of `(32, 4, 1)` threads for batch 1, with a comment pointing at llama.cpp commit facb8b56,
  cuda.rs L400-L420). (ii) The newer fast path from PR #3463 "Add fast CUDA MMVQ GGUF kernels" (merged 2026-04-13):
  `mmvq_gguf.cu` (1049 lines) with BF16/F16/F32 activations, on-the-fly q8_1 quantize kernels, per-device grow-only q8_1
  scratch workspace, batch 1-8 variants, `candle-core/src/quantized/fast_mmvq.rs`. Fix for uninitialised padding in the
  workspace: #3476 (open, https://github.com/huggingface/candle/pull/3476) and #3428 (merged 2026-03-30) for NaNs from
  over-reading row padding.
- Neither path has an arch table: nwarps 4 for batch <=4 and 2 for 5-8, 1 row per block at batch 1
  (https://github.com/huggingface/candle/blob/main/candle-kernels/src/mmvq_gguf.cu#L636-L642). I found **no 2025-2026
  Candle PR that tunes Q4_K GEMV for Turing**, and no flash-attention path for Turing: Candle's flash-attn crates are
  FA2/FA3 (sm_80+/sm_90) and my searches only returned unrelated open PRs (#4015 Hopper tiles, #4002 FA3 windows,
  #3347 qwen3). Search was via API keyword queries only, so a missed PR is possible. **Unverified negative.**
- Open PRs touching the kernel build: #4270 (load CUDA at run time, optional precompiled kernels), #4098 (embed PTX), #3494
  (build for pre-Volta). None affects decode speed.

---

## 6. Applicable to T4 (sm_75), ranked

Impact is stated against your measured 60 ms/token at 32K (attention 21.5 ms, mmvq about 36.6 ms, other about 2 ms).
Cost: S (<1 day), M (days), L (week+). Estimates marked "inferred" are mine; the benchmark numbers in brackets are upstream's on other GPUs.

| # | Technique | Targets | Expected impact | Cost | Correctness risk | sm_75 applicability / why |
|---|---|---|---|---|---|---|
| 1 | **Bring the decode attention kernel to about 268 GB/s** (match llama.cpp's MMA f16 kernel) and carry the fix to the int8 path. Candidate levers: (a) tensor-core QK^T and PV with Q heads as the N=8 MMA dimension (4 valid columns for GQA 4) using `mma.sync.m16n8k8` f16, which removes the half-to-f32 convert and FMA work from the ALUs; (b) register-staged multi-load pipelining plus 2+ blocks/SM since there is no cp.async; (c) stream-K or llama.cpp-style wave-efficiency choice of split count instead of fixed splits | attention 21.5 ms | f16: 21.5 to about 15.6 ms (-5.9 ms, -10% total). int8 KV at the same efficiency: about 8 ms, i.e. about -13 ms vs today's f16 and about -3 ms vs int8 at 195 GB/s (inferred from the 4.29 GB arithmetic above) | M (levers b, c) to L (lever a) | Low for b/c (same math). Medium for a (f16 rounding of P before PV; llama.cpp does it, PR #17558 shows the fp16-overflow risk is in the vec dot path, so keep f32 accumulate) | Yes: this is what upstream runs on T4 (1.1 case a). Gap cause is **inferred**, not profiled: bytes-in-flight and ALU issue, not the number of bytes |
| 2 | **Q4_K / Q6_K mmvq at 2 warps per block (64 threads, 1 row/block) on sm_75; check register use of the fused variants** | mmvq 36.6 ms | -2 to -3.8 ms. Upstream #23729: +6.2% on Qwen3-4B Q4_K_M (GTX 1660), +3.3% Q5_K_M; 6% of 36.6 ms is 2.2 ms; the whole 3.8 ms gap is plausible only if Candle's kernel suffers the same occupancy cliff (not established) | S (one launch-config constant per type, A/B with ncu occupancy) | Very low (same math, same results; upstream reports bit-identical PPL on V100 in #29753) | Yes; llama.cpp's Turing/Volta table does exactly this (mmvq.cu L617-L630) and Candle's launcher is the old generic table |
| 3 | **Fuse q8_1 quantization into the preceding RMSNorm and share it across Q/K/V and gate/up** (upstream #34122) | q8_1 quantize launches: 3 per layer for QKV to 1, 2 for gate/up to 1, so 3 fewer per layer = 96 launches per token | Probably 0.3-0.8 ms (**inferred**: 96 launches x 3-8 us; upstream measured only on Blackwell) | M (needs a graph-level fuse in MiniInfer, or at least quantize once and reuse for QKV and gate/up, which is S and gets most of the gain) | Low, upstream states bit-identical results to separate quantize | Yes (no arch dependency). The reuse-the-quantized-activation half is trivial and should be done first |
| 4 | **Finer int8 KV scale (group 32 with f16 scale, like q8_0) and a KLD check vs f16** | KV quality | none for speed (about +3% KV bytes: +0.25 bits/element of scale traffic) | S | Reduces risk. Evidence: q8_0 K+V is KLD 0.00155, PPL +0.0024 (#7412); K outlier channels about 10x (QServe), so a 128-wide absmax is the weak point | Yes; pure data format |
| 5 | **Dequant-in-tile for int8 prefill** (read int8 + scale, convert to f16 into the shared tile, then `mma.sync` f16; do not materialise an f16 copy) following #31802 / #31234 | int8 prefill at 0.73-0.85x llama.cpp | Closes part of the gap; upstream reports +17.6% (32k) to +79% (171k) for q8_0 vs its own convert-first path on Ada (**not Turing**) | M-L | Medium (new kernel, tile layouts); validate against f16 KV logits | Yes in principle; on sm_75 the load path is synchronous (no cp.async) so the dequant cost is exposed unless loads are register-staged. PR is still open upstream |
| 6 | **Hash-chain prefix cache with refcounted copy-on-write blocks, reverse-order free queue, extra hash for tenant/LoRA** (vLLM design) for KVCacheX | Workloads with shared prefixes or branch switching | Skips prefill of the shared prefix; at 8B Q4_K_M on T4 prefill is the dominant cost for long prompts, so a hit saves seconds. Not a decode-latency item | M | Medium (aliasing bugs; always hash the full prefix chain, store partial tail block separately) | Hardware-independent. Prefer over a radix tree unless you need sub-block sharing |
| 7 | **Host-RAM prompt cache with prefix-similarity swap-in** (llama.cpp #16391 design) | Branch switching in a single-sequence server | Same as 6 for a one-slot server; avoids full re-prefill when alternating branches | M | Low-medium | Hardware-independent; cheaper than 6 if you only ever run one sequence |
| 8 | **Split-count heuristic from FlashInfer**: smallest chunk (floor 128 tokens) such that `num_chunks x kv_heads <= occupancy x num_SMs`; skip splitting if that is not exceeded | Tail/wave efficiency of split-K | Small, maybe 1-4% of the attention kernel at 32K; larger at 4-8K where fixed splits may over/under-subscribe 40 SMs (**inferred**) | S | Very low | Yes. Both FlashInfer and llama.cpp (wave-efficiency scan, fattn-common.cuh L1001-L1027) show the same idea |
| 9 | KV 4-bit (KIVI/KVQuant/QServe style) | attention bytes | At most another about -4 ms (halving int8 bytes; inferred) | L | **High**: needs per-channel K or SmoothAttention, outlier handling; QServe KV4 costs +0.14 PPL even with SmoothAttention | Doubtful on T4: QServe's own data says naive 4-bit is **slower** than 8-bit (0.88x) because dequant is ALU-bound, and T4 has far less ALU than A100. Defer |
| 10 | FlashDecoding++ async softmax (unified max) | softmax sync | Negligible for a bandwidth-bound kernel | M | Medium-high (model-specific phi, overflow fallback) | Possible, not worth it |
| 11 | XQA, cp.async multi-stage kernels, L2 tile rotation (#32407), PDL (#22522), FA3 | | none | | | **Not applicable**: sm_80+/sm_90+ (cp.async, TMA, PDL); XQA has no sm_75 path (2.5) |

### Notes on things that are **not** established

- Why llama.cpp q8_0 KV decode is slow on your T4 was not profiled by me. The three candidates (no GQA packing in the vec kernel,
  fp32 dequant ALU, whole-cache f16 conversion on the kv-unified server path before 2026-12-01) are read from the source and PR
  #32520. The `GGML_CUDA_FA_QUANTS` build flag is not a candidate for q8_0-q8_0 (default includes it).
- I did not run any code on a GPU, did not read the Atom paper, and did not read the last 25k characters of the KVQuant HTML.
- `ldmatrix` for 8-bit operands, and the s8 IMMA instructions on Turing (`mma.m8n8k16.s8`), are from my memory of the PTX
  ISA and are **unverified** here. If true, they would permit an int8 QK^T on tensor cores with a q8-quantised Q (as llama.cpp's
  vec kernel does with dp4a), but P x V would still need f16 or a re-quantised P. Not recommended before items 1-3.
- Recommended order of work: 2 (hours), then 3 (quantize-once part), then 1(b,c), then 4, then 1(a), then 5; do 6/7 in parallel
  as they touch KVCacheX, not the kernels.

## Source index (primary)

- llama.cpp: fattn.cu, fattn-vec.cuh, fattn-common.cuh, fattn-mma-f16.cuh, mmvq.cu, vecdotq.cuh under
  https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-cuda ; docs/build.md; tools/server/README.md; PRs
  #7412, #16391, #17505, #17558, #22522, #23729, #25479, #29753, #30517, #30672, #30970, #31234, #31802, #32407,
  #32520, #33682, #34122.
- Candle: https://github.com/huggingface/candle (candle-kernels/src/mmvq_gguf.cu, quantized.cu,
  candle-core/src/quantized/cuda.rs, fast_mmvq.rs); PRs #3428, #3463, #3476.
- FlashInfer: flashinfer/decode.py, include/flashinfer/attention/scheduler.cuh; https://arxiv.org/abs/2501.01005 ; blog
  https://flashinfer.ai/2024/02/02/introduce-flashinfer.html
- Flash-Decoding: https://crfm.stanford.edu/2023/10/12/flashdecoding.html ; FlashDecoding++ https://arxiv.org/abs/2311.01282
- TensorRT-LLM XQA: cpp/kernels/xqa/{README.md,mha.cu} ; docs/source/blogs/XQA-kernel.md
- vLLM: docs/design/prefix_caching.md, docs/design/paged_attention.md, docs/design/attention_backends.md
- SGLang: https://arxiv.org/abs/2312.07104
- KIVI https://arxiv.org/abs/2402.02750 ; KVQuant https://arxiv.org/abs/2401.18079 ; QServe https://arxiv.org/abs/2405.04532 ;
  StreamingLLM https://arxiv.org/abs/2309.17453

---

## 7. llama-server prompt caching and fair-comparison configs

(Follow-up requested as "section 6"; numbered 7 because section 6 above is the ranked list.)

Sources, all `master` fetched 2026-12-17 (line numbers will drift):
- `S` = https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-slot-sched.cpp (slot selection, RAM prompt cache)
- `C` = https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-context.cpp (7403 lines)
- `R` = https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- `K` = https://github.com/ggml-org/llama.cpp/blob/master/src/llama-kv-cache.cpp
- `LB` = https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/llama-bench.cpp

Sizing used below: Llama-3.1-8B f16 KV = 32 layers x 2 x 8 heads x 128 x 2 B = 131,072 B = 128 KiB per token
(my arithmetic). An 8K prefix is about 1.0 GiB; 10K tokens about 1.25 GiB.

### 7.1 Slot selection and what happens to the slot's KV (`server_slot_sched::select`, S L951-L1065)

Order of decisions:
1. **`id_slot` given** (R L635, default -1): slot = `id_slot % n_slots` (out-of-range wraps, S L957-L960). If that slot is
   busy the task is deferred, not rerouted (S L967-L969; C L3105-3116). The task still goes through the cache-update
   logic below.
2. **Similarity pass** if `slot_prompt_similarity != 0` (S L979). `--slot-prompt-similarity/-sps`, README default **0.10**
   (R L256); the sched header default 0.0 is overwritten from params at C L1505. For each *idle, non-empty* slot
   (restricted to the requested slot when `id_slot` is set): `f_sim = LCP(slot tokens, new prompt) / new prompt length`
   (S L1008-L1009). So it is the **longest common prefix as a fraction of the new prompt**, not LCS and not a fraction
   of the slot. The best slot with `f_sim > threshold` (strict, S L1014) wins.
3. If the chosen slot would keep less than half of its own tokens (`f_keep = LCP / slot tokens < 0.5`, S L1032) the outgoing
   state is flagged to be saved to the RAM prompt cache.
4. **Fallback = LRU** (S L1040-L1048): prefer an empty slot, else the least-recently-used idle slot
   (sort at S L930-L937); this always flags `update_cache = true`.
5. Finally, `update_cache` is also set if the RAM prompt cache holds a better start than the slot (`has_better`, S L1062).
   Stateless tasks skip caching (S L1056).

What happens to the slot KV when a different prompt lands on it (C L4175-L4177 and L4400-L4406):
- With `cache_prompt` true (default, R L637, `--cache-prompt`): `n_past = LCP(slot.prompt, new prompt)`; everything after
  it is removed (`slot.mem.seq_rm(slot.id, p0, -1)`, C L4406) and only the suffix is prefilled. The old tail is gone
  unless it was saved to the RAM cache first (step 3/4/5).
- With `cache_prompt` false: `n_past = 0`, the whole slot is recomputed (C L4256).
- Consequence (derived from S L1032): **under the default similarity path, a branch switch that keeps more than half of
  the slot's old tokens does not save the old branch.** Example: slot holds 8K prefix + 2K branch A (f_keep = 0.8).
  Branch B arrives, f_sim is high, slot is chosen by similarity, A's 2K tail is trimmed and not saved, and revisiting A
  recomputes 2K. The save only happens when the old state is more than half discarded, or when the slot was picked by LRU.
- RAM-cache entry choice (`find_better`, S L760-L800 and `is_better_match` S L465): a cached prompt must have
  `f_keep >= 0.25` and a longer LCP than the slot's own state. There is **no `--cache-ram-similarity` flag**; I grepped
  the README and `common` args output: the only cache knobs are `-cram`, `-cdisk`, `--cache-disk-max-size`,
  `--cache-disk-min-tokens`, `--cache-idle-slots` (R L167-L174), plus `-sps`.

### 7.2 `--cache-reuse` and the host-RAM prompt cache

**`--cache-reuse N` / request field `n_cache_reuse`** (R L231, L582; default 0 = off): after the LCP, the server scans the
rest of the slot's old tokens for chunks of >= N tokens that match the new prompt further on, and moves them with
`seq_rm` + `seq_add(kv_shift)` (RoPE re-rotation) (C L4195-L4245; chunk loop starts about L4206). It is per-slot, needs
`llama_memory_can_shift` and no multimodal (C L4197-L4203; otherwise it warns and ignores). Use: middle of the prompt
edited or removed. It does not help for the shared-prefix cases (a)-(d), which the plain LCP already covers.

**Host-RAM prompt cache** (PR #16391, merged 2025-10-09, https://github.com/ggml-org/llama.cpp/pull/16391):
- Flag `-cram/--cache-ram N` MiB, default 8192; 0 = off; -1 = unlimited (R L169). Also a token cap equal to the context
  size, auto-raised if the memory limit allows (`update()`, S L885-L920).
- **Save** (`prompt_save`, C L355-L385): `llama_state_seq_get_data_ext` copies the whole sequence (device to host) into a
  new entry. Skipped if the prompt is already contained in an entry (S L664-L671); entries that are strict prefixes of the
  new one are deleted (S L692-L698); an entry larger than the whole limit is skipped (S L685); the oldest entries are popped
  to make room (S L704-L711, FIFO by insertion order, `pop_oldest`). Entries are **full copies**: two cached branches
  each hold their own copy of the shared prefix; there is no dedup inside the cache.
- **Restore** (`server_prompt_cache::load`, S L813-L883): `llama_state_seq_set_data_ext` copies host to device into the
  chosen slot; the entry is removed from the cache after restore. Logged at trace level as
  "prompt cache restore took X ms" (S L879) and "prompt cache update took X ms" (C L1936).
- Known bug fixed upstream only in an open PR: #34873 (open): when the cache is full, saving the outgoing state can evict the
  very entry about to be restored (`A, B, A` gives `cache_n` 0 on master), https://github.com/ggml-org/llama.cpp/pull/34873.
- **`--cache-idle-slots`** (default on, needs `-cram`; R L174): on each new task, idle slots are saved to the RAM cache
  and, with `--kv-unified`, cleared (C L1886-L1908, called at C L3144). PR #33177 (open) proposes turning it off by
  default with unified KV, https://github.com/ggml-org/llama.cpp/pull/33177.
- **Disk tier** `-cdisk` (experimental; R L170-L172, L359-L379): entries dropped from RAM go to disk; loaded only if at
  least 25% of the saved prompt matches and the match beats the RAM/slot best by `--cache-disk-min-tokens` (default 1024).

**TTFT cost of a restore.** No upstream benchmark number found. The cost is a device-to-host copy of the outgoing state
plus a host-to-device copy of the restored state, each about tokens x 128 KiB for the 8B f16 model (8K tokens = 1.0 GiB).
On T4 (PCIe 3.0 x16, about 12 GB/s theoretical, **unverified**; pageable memcpy is slower) I would expect on the order of
0.1-0.3 s each way for 1 GiB (**inferred, measure it**). Measure with `--verbosity` high (`-lv 4` or higher; trace logs
are needed for the "restore took" line).

**Does `timings.prompt_ms` include the restore?** By code order, **no (inferred)**: `update_prompt_cache()` runs while the
task is dispatched (C L3130-L3131), before the slot enters `SLOT_STATE_STARTED`, where
`slot.stats.update_prompt_start()` starts the prompt timer (C L4087); the timer end is advanced after each decoded batch
(`set_prompt_last`, C L5205-L5212). So `timings.prompt_ms` covers only the suffix prefill, and `timings.cache_n` reports reused
tokens (R L1596-L1612). For a fair comparison use client-side time-to-first-token (wall clock from request send to first
streamed token), not `prompt_ms`.

### 7.3 Do slots share KV cells?

- **Mechanism exists**: with a unified cache (single stream), `llama_memory_seq_cp` only adds the destination seq id to the
  existing cells (metadata only, no data copy): K L494-L513 ("both sequences are in the same stream, no data copy is
  necessary"). With non-unified (per-slot streams) it enqueues a real buffer copy (K L535-L575).
- **Where the server uses it**: only `copy_prompt_to` / `copy_state_to` (C L879-L896), called for **parent/child tasks**
  (`n_cmpl` > 1, i.e. N completions of one prompt, README L580): the parent prefills once, then each child slot gets the
  prompt via `seq_cp` (C L4410-L4420, L4828-L4847). So `n_cmpl=N` with `-kvu` shares the prompt cells; without `-kvu` it
  copies them. Children with their own suffix after a shared prefix exist (`n_tokens_shared`,
  tools/server/server-task.h L187-L188), but I did not find what request shape sets it (**unverified**; likely the decision
  feature, not general branching).
- **Independent requests do not share**: a slot restored from the RAM cache or prefilled from scratch has its own cells.
  Slot reuse by LCP (7.1) reuses *one slot's* copy serially. Concurrent requests that happen to start with the same
  system prompt each compute and store their own copy.
- **No merged mode deduplicates a shared system prompt across slots.** Open work: PR #30970 `--slot-attach`
  ("Two sessions cannot share one copy; each slot that has the prefix keeps its own copy"; proposes attaching a new slot to
  another slot's cells under a unified KV cache, min 256 tokens, on by default if merged),
  https://github.com/ggml-org/llama.cpp/pull/30970; PR #32358 (open, details empty),
  https://github.com/ggml-org/llama.cpp/pull/32358. Neither is in master as of the fetch.
- `-kvu` default is "enabled if number of slots is auto" (R L173), so with an explicit `-np N` pass `-kvu` yourself. In
  unified mode `-c` is the total pool and `--kv-unified-per-slot N` caps one slot (R L166, C L1513-L1530). In non-unified
  mode `-c` is split evenly (`n_ctx / n_parallel`).

### 7.4 `--slot-save-path` and the slot save/restore API

R L235 (flag), L1313-L1360 (endpoints). `POST /slots/{id}?action=save` with `{"filename": "x.bin"}`, `action=restore`,
`action=erase`.
- Implementation (C L3280-L3400): save writes the slot's **whole** token list + KV sequence state (+ checkpoints, + draft
  state) to a file; restore reads it into the target slot (`llama_state_seq_load_file`), replacing the slot's prompt; it fails
  with "No available space in KV cache" if the cells do not fit. Busy slots are deferred.
- README example (not a benchmark): 1745 tokens, 14.3 MB file, `save_ms` 49.9 (R L1322-L1330). The response carries
  `timings.save_ms` / `restore_ms`, so you can measure cost directly.
- Emulating branching checkpoints: yes, but only as **named full-slot snapshots**. Procedure: prefill exactly the 8K prefix in
  a slot (a request whose prompt is the prefix and a minimal `n_predict`; **unverified** that `n_predict` 0 is accepted),
  `save` as `prefix8k.bin`; for each branch, `restore` into a slot, then send the full prompt with that `id_slot`. Cost per
  restore = file read + host-to-device copy of the 8K state (about 1 GiB for 8B f16, disk-bound: the OS page cache helps
  after the first read). You cannot save a *prefix* of a slot, only its entire state, so snapshot before the branch diverges.
  It does not share cells between slots (each restored slot holds a full copy).

### 7.5 Recommended llama-server configuration per workload

Common flags for a fair T4 run: `-m <Q4_K_M gguf> -ngl 99 -fa on -ctk f16 -ctv f16 --no-warmup`, one model per run,
`--cache-prompt` (default). Use `-ctk q8_0 -ctv q8_0` only for the quantized-KV comparison (and note section 1.1: on sm_75
that runs the vec kernel; builds before 2026-12-01 also lack #32520 under `-kvu`).

**(a) Branching conversations, 3+ branches sharing an 8K prefix, round-robin revisit**
- VRAM-rich variant (best case for llama-server): one slot per branch, non-unified, each request pins its slot.
  `llama-server ... -np 3 -c $((3*(8192+SUFFIX+GEN)))` (non-unified: `-c` split per slot), `--cache-ram 0`; requests
  carry `"id_slot": k, "cache_prompt": true`. Each revisit prefills only the new turn. VRAM cost = 3 full copies
  (about 1 GiB per 8K for 8B f16), i.e. the prefix is **not** shared, which is exactly the case KVCacheX CoW should win
  at a fixed VRAM budget.
- VRAM-constrained variant (one slot, host RAM as the branch store): `-np 1 -c <8K+suffix+gen> --cache-ram 16384 -sps 0`.
  Why `-sps 0`: with the default similarity path the old branch is saved only if `f_keep < 0.5` (7.1), so short suffixes
  are silently dropped; with `-sps 0` the slot is chosen by LRU, which always saves (S L1040-L1048, **derived from the
  code, not documented**; verify with `cache_n` in the response timings). Each switch then costs a state save plus a
  restore (7.2). Watch bug #34873 if the cache can only hold one entry.
- Alternative: slot save files (7.4) as explicit checkpoints.

**(b) Agent retries / rollback**
- `-np 1 --cache-ram 8192` (default) and `cache_prompt: true`. A retry that re-sends the same prefix with a different
  continuation reprocesses only from the first differing token (LCP, C L4177) and trims the rest (C L4406).
  Rolling back to an *earlier* state after having moved on needs the RAM cache (it holds the old tail only if it was
  saved, see 7.1) or `--cache-reuse 256` (`"n_cache_reuse": 256`) if the edit is in the middle of the prompt. Hybrid/SWA
  models can only roll back to a context checkpoint (`-ctxcp`, `-cms`, R L167-L168); a dense Llama can seq_rm at any token.
- For deterministic comparison set `"cache_prompt": true` on every request; README L637 warns outputs can differ slightly
  between a cached-prefix run and a cold run because of batch-size numerics.

**(c) N concurrent branches sharing a long prefix under a fixed VRAM budget (best-of-N, tree search)**
- Identical prompt, N samples: one request with `"n_cmpl": N` (R L580) on `-np N -kvu -c <prefix + N*(suffix+gen)>`.
  The prefix is prefilled once and shared by `seq_cp` metadata (7.3). This is llama-server's real sharing mode.
  `--kv-unified-per-slot` bounds one branch.
- Distinct suffix per branch (real tree search): N separate requests with `"id_slot": k`, `-np N -kvu`. The first one
  computes the prefix; the others compute their own copy concurrently (no in-flight dedup) or, if they arrive after the
  first has finished, find it via the similarity pass only if they land on that same slot (so serial, not concurrent).
  Memory = N x prefix. With PR #30970 (open) a build could attach to shared cells; **not** in master.
- Fixed-budget fairness: cap with `-c` (non-unified) or the unified pool size, and report max N that fits.

**(d) Shared system prompt across many sessions**
- `-np S -kvu -c <pool> --cache-ram 8192 -sps 0.10` (default), requests unpinned (`id_slot: -1`). The similarity pass picks the
  slot whose prefix covers most of the new prompt; idle sessions go to the RAM cache. The system prompt exists once
  **per slot or per cache entry**, never shared. Expect: first request of each new session prefills only the user turn if
  a slot or cache entry still has the system prompt, otherwise the whole prompt.
- To see hit rates read `timings.cache_n` per response, and `/metrics` with `--metrics` (R L1301-L1310 lists disk cache
  counters; RAM cache has trace logs only).

### 7.6 CUDA FA kernel selection on sm_75 for quantized batch-1 decode, and llama-bench depth reuse

**Is there any way to avoid the vec kernel for quantized K/V batch-1 decode on sm_75?** From
`ggml_cuda_get_best_fattn_kernel` (fattn.cu L801-L1049) and its callers (L1055-L1109):
- **No env var or runtime switch**: `grep getenv|GGML_CUDA_FA|FORCE` in fattn.cu, fattn-common.cuh and fattn-mma-f16.cuh finds
  only the compile-time `GGML_CUDA_FA_*` pair macros (fattn.cu L651, L663). `-fa on|off|auto` (R L56) only chooses
  whether FA is used at all.
- **Build flag `GGML_CUDA_FA_QUANTS`** (docs/build.md L340) only decides which K/V pair has a vec instance. Without an instance the
  vec path *converts K and V to f16 and runs the f16 vec kernel* (fattn.cu L755-L772, warning text at L765), which is
  slower, not the MMA kernel.
- **K/V combination**: the branch is `quantized = ggml_is_quantized(K->type) || ggml_is_quantized(V->type)`
  (fattn.cu L956); for sm_75 `Q->ne[1] == 1` returns VEC for **any** pair containing a quantized type (L968-L977), including
  q8_0-K + f16-V and f16-K + q8_0-V. bf16/f8_e4m3 are not "quantized" by that predicate, but the MMA kernel then converts
  the whole cache to f16 on every call (`need_f16_K/V = true` for `BEST_FATTN_KERNEL_MMA_F16`, fattn.cu L1073-L1075),
  which costs about 1 read + 1 f16 write + 1 f16 read of the cache per token; bf16 is also not native on T4 (**inferred
  that it would be slower; not measured**).
- The only quantized-K/V route to MMA on this path is `sparse_decode` (fattn.cu L958-L962), which needs a GQA ratio > 4 **and**
  a sparse-attention model hint (PR #33682 is for q8_0 sparse decode). Llama-3.1-8B (GQA 4) does not qualify.
- Batch > 1 (`Q->ne[1] > 1`, e.g. a speculative verify batch) goes to MMA with an f16 conversion of the whole cache.
- Conclusion: **no supported configuration on master**. Getting MMA without the f16 materialisation needs source work, i.e.
  the fused-dequant MMA PR #31802 (open, measured on Ada) or editing the selection, which would just trade the vec kernel for
  a full-cache f16 conversion. Treat "llama.cpp q8_0 KV decode on T4" as "vec kernel" in your comparison, and also report
  llama.cpp f16-KV (MMA) as the bandwidth reference.

**Does `llama-bench` reuse the depth prefill across `-r` repetitions?** **Yes, partly** (LB L2286-L2289, L2431-L2470).
Each repetition calls `llama_memory_clear`, then for `-d D > 0` it restores a saved sequence state
(`llama_state_seq_set_data` of `cstate`, ref PR #16944 discussion) if `cstate.depth == D`, else it prefills D tokens
(`test_prompt`, L2451) and stores the state (`llama_state_seq_get_data`, L2461-L2462). So the **first repetition at a depth
refills; later repetitions and later tests at the same depth restore**. The timer starts after this step
(`t_start = get_time_ns()`, L2472), so neither the prefill nor the restore is in the reported t/s. If the saved state is
incompatible with the context (set_data returns 0), it falls back to a fresh prefill (L2443). Implication for a fair
comparison: llama-bench `tg` at `-d 32768` times pure decode over an already-filled cache, which matches a hot-cache decode
measurement in MiniInfer but not a "prefill + decode" end-to-end run.

### 7.7 Not verified in this section
- Any measured TTFT for a RAM-cache restore or slot restore on T4 (no upstream number exists; estimates above are mine).
- That `n_predict: 0` is accepted for prefix-only prefill.
- What request shape sets `n_tokens_shared`.
- PCIe throughput on your host.
- Whether `-sps 0` + `-np 1` always saves the outgoing branch: derived from S L1040-L1062, not tested.
