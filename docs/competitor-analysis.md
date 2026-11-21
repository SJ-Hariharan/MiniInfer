# MiniInfer competitor analysis (retrieved 2026-11-21)

Scope: engines relevant to a compact, single-user, memory-aware Rust runtime on Apple M1 8 GB, built on Candle tensor ops + GGUF reader.

## Method and caveats (read first)
- All pages were read via WebFetch/WebSearch on 2026-11-21. WebFetch returns a *small-model summary* of each page, not raw text. Every number below is as relayed by that summary; re-verify anything you will rely on (especially version numbers and dates) against the primary URL.
- Marked **[M]** = measured result reported by a source (author's own hardware/config, not independently reproduced by me). **[O]** = opinion/claim without data. **[S]** = read from source code.
- Inaccessible: LinkedIn (HTTP 403 on search; no public posts surfaced via web search), X/Twitter (not attempted: login-walled), Reddit (no thread surfaced by search; not fetched directly); independent reproduction of any benchmark was not possible. Not researched in depth: TensorRT-LLM (no 2026 release info returned; CUDA-only, irrelevant to M1), SGLang/vLLM internals beyond release notes, Ollama internals beyond release notes, the rvllm follow-up posts (optimization, CUDA).
- Discrepancy: the llama.cpp `releases/latest` API summary returned "v1.0.0 ... ggml v1.0.0" which does not match llama.cpp's `bNNNN` tagging; the releases HTML page showed b12602 (21 Nov 2026). I trust the HTML page and treat the API summary as unreliable.

## Candle (huggingface/candle) - MiniInfer's substrate
- **Versions** [crates.io API, https://crates.io/api/v1/crates/candle-core, retrieved 2026-11-21]: latest `candle-core` **0.11.1 (2026-10-31)**; 0.11.0 (2026-06-26); 0.10.2 (2026-04-01); 0.10.1 (2026-04-01); 0.10.0 (2026-03-31); 0.9.2 (2026-01-24); 0.9.1 (2025-05-01); 0.9.0 (2025-04-26). GitHub tags page (https://github.com/huggingface/candle/tags) showed 0.11.0 (Jun 26 2026) as newest and 0.10.2 as Jun 25 2026 - it conflicts with crates.io on 0.10.2's date and omits 0.11.1; GitHub /releases page showed no releases. Treat crates.io as authoritative for published versions; pin and verify with `cargo search`/`cargo info` locally.
- **GGUF**: `candle_core::quantized::gguf_file` reader; `quantized_llama::ModelWeights::from_gguf` reads `llama.*` metadata, loads `blk.N.*` tensors, ties output to embeddings if `output.weight` missing; also `from_ggml` (legacy). Architecture names like qwen2/qwen3/falcon/phi3/olmo2 only switch RoPE to NEOX-style; there is no per-arch implementation inside this file. MoE (`MlpOrMoe`) supported. [S: candle-transformers/src/models/quantized_llama.rs, main]
- **Quant dtypes** [S: candle-core/src/quantized/mod.rs]: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2K, Q3K, Q4K, Q5K, Q6K, Q8K (15). No IQ-quants, no MXFP4 in that file.
- **Metal quantized matmul** [S: candle-metal-kernels/src/kernels/quantized.rs and candle-core/src/quantized/metal.rs, main, 2026-11-21]:
  - GEMV (`kernel_mul_mv_<t>_f32`): all 15 dtypes. GEMM (`kernel_mul_mm_<t>_f32`): 13 dtypes; **Q8_1 and Q8K error (UnsupportedDTypeForOp)**. So Q4_0/Q4_1/Q5_*/Q8_0/Q2K-Q6K/F16/BF16/F32 all run on Metal. Kernels are ported from ggml.
  - Dispatch: input second-to-last dim == 1 -> `fwd_mv` (per-row GEMV loop in one encoder; supports rank 2/3 batch); else one GEMM call. GEMM path **asserts input dtype F32** (F16 activations panic/unsupported); output is always F32. Consistent with mini-vllm-rs README: "Candle's Metal quantized matmul does not support F16 activations".
  - `dequantize` on Metal = blit to staging buffer + `flush_and_wait` + **CPU conversion** (not a GPU kernel). `quantize*` is CPU-only then uploaded.
  - Each qmatmul allocates a fresh F32 output buffer (label "qmatmul"); no output buffer reuse in this layer.
  - History: MM (GEMM) kernels were missing for a long time; PR #2615 (opened 2024-11-14, **merged 2025-07-18**, https://github.com/huggingface/candle/pull/2615) switched to MM kernels except when rows==1. [M, community, M3 Max, 11 GGUF models, avg tok/s]: Candle CPU 2.58, Candle Metal (before) 27.07, MLX 62.96, llama.cpp 82.78, Candle Metal + PR 100.60. (The PR's own "73% faster" prose does not match these averages.)
  - `quantized_llama` uses `candle_nn::ops::sdpa` on Metal only when seq_len==1; otherwise `repeat_kv` + explicit matmul/mask/softmax. [S]
- **KV cache in quantized_llama** [S]: per-layer `Option<(Tensor,Tensor)>`, grown with `Tensor::cat` every step; no preallocation; `clear_kv_cache()` resets. Causal masks cached in a HashMap keyed `(seq_len, kv_len)`. -> This is an allocation/copy-per-token design; the main MiniInfer opportunity.
- **Open Metal issues**: #2659 (opened 2024-12-05; per-call latency growth 1.7 ms -> 250-500 ms, low GPU use 3-10% reported 2025-01/02; open, cause unconfirmed; maintainer notes Metal is async so timings need sync). #1939 (quantized much slower than llama.cpp, Mar 2024). #3410 (quantized_llama uses wrong RoPE convention for NEOX-style models; correctness). #2136 (dequantize only to F32, not F16).
- **Project health**: PR #2615 sat ~8 months unmerged with community complaints about maintainer bandwidth (opinion, in PR comments).

## llama.cpp (ggml-org/llama.cpp)
- Latest tag on releases page: **b12602 (2026-11-21)**; build-per-commit cadence (several per day). 
- Loading: GGUF, mmap by default; broadest quant set (Q*_0/K, IQ-quants, MXFP4 etc.); hand-written Metal kernels; Metal 4 tensor API on M5 (see LM Studio issue #2040: packaged runtime didn't enable it; upstream binary reportedly 2-3x faster prefill on M5 Max [M, single report]).
- KV cache: unified KV (`--kv-unified`, default on when slots=auto), per-slot prompt cache with LCP matching, optional quantized K/V (q8_0/q4_0; quantized V requires flash attention), slot save/restore to disk. Hybrid/SWA models (Qwen3.5/3.6, Gemma 4) can force full prompt reprocessing ("forcing full prompt re-processing due to lack of cache data") [reports].
- Scheduling: server with N slots and continuous batching across slots; single-user CLI path is straightforward decode.
- Speculative: MTP (`--spec-type draft-mtp`) on M1 Max was *slower* than baseline: 25.3 tok/s baseline vs 19.3-22.4 with MTP (Qwen3.5-9B Q4_K_M, build b9330, issue #23752, opened/closed 2026-05-27) [M]; maintainer called it "not a bug" (others see speedups).
- Quant tradeoff data [M] (atomgradient, Mar 2026, M2 Ultra, Qwen3.5-4B): Q6_K 62.0 tok/s (1.68x over F16) with +0.54% PPL; Q8_0 +0.18% PPL; Q2_K +267% PPL (unusable).

## Ollama
- Latest fetched: **v0.40.17 (2026-11-10)**. Notes: MLX engine for Apple silicon (safetensors models; "Inkling 2 Mini" 26B/5.4B active mentioned), Apple-silicon concurrent request serving, Vulkan mmap for iGPUs, context-shift setting no longer reloads the model.
- Historically a Go wrapper around llama.cpp (exact-prefix prompt cache via llama.cpp slots; secondary source). Ollama 0.19 introduced MLX path; third-party number [M, secondary, 403 on original]: Qwen3.5-35B-A3B on M4 Max 128 GB: Ollama pre-MLX 48 tok/s, llama.cpp 72, mlx-lm 131.8 (https://levelup.gitconnected.com/..., could not fetch: 403; relayed via search snippet only - low confidence).
- Not studied: internal scheduler/memory estimation.

## LM Studio
- Closed-source app; two engines: llama.cpp runtime and **mlx-engine** (MIT, built on mlx-lm/mlx-vlm). Post dated **2026-06-05** (https://lmstudio.ai/blog/mlx-engine-agentic-workloads): mlx-engine v1.8.5 adds disk-backed KV checkpointing every 256 tokens with LRU, restores longest cached prefix, moves local-attention KV off unified memory, continuous batching for vision runner. [M, vendor, M3 Max 36 GB, Qwen3.6-27B-MLX-4bit]: 4-way parallel chat 37.6 s -> 16.78 s (2.2x); extra RAM on long parallel prompts +6.47 GB -> +1.18 GB; 2nd identical image request 23.79 s -> 6.88 s.
- Cache is a scratch file in /tmp cleared on model unload (design note: ephemeral prefix cache).

## MLX and mlx-lm (ml-explore)
- mlx **v0.32.4 (2026-10-14)**: 1-bit affine quantization on Metal, "tuned quantized matmul dispatch on M1", Metal fence deadlock fix, strides/contiguity fixes. mlx-lm **v0.32.2 (2026-10-16)** (version numbers as relayed by the fetch summary; both close to each other, verify).
- Model: lazy array graph, unified memory, Metal kernels incl. affine group quantization (2/3/4/6/8 bit, now 1-bit); safetensors primary format. mlx-lm: rotating/windowed KV cache, quantized KV cache, prompt-cache files (from prior knowledge; not re-verified this session).
- Apple-Silicon-specific: native unified-memory arrays, M5 NAX kernels (per vllm-metal post).

## mistral.rs (EricLBuehler)
- Latest fetched release: **v0.9.5 (2026-10-19)** (fetch summary truncated; could not read notes). Candle-derived fork lineage (Candle fork with extra Metal/CUDA kernels).
- Features per README/docs: GGUF (2-8 bit), GPTQ, AWQ, HQQ, FP8, BNB, runtime ISQ (weights loaded on CPU, quantized, then moved to device), PagedAttention on CUDA and Apple Silicon, block-level prefix cache (`--prefix-cache-n`, default 16; older sequence-level cacher when PagedAttention off), continuous batching, AFQ (MLX-style) quantization on Metal (requires ISQ re-quantization). Docs: https://ericlbuehler.github.io/mistral.rs/ (PAGED_ATTENTION.html, guides/install/macos-metal).
- Open issue note: "Quantized Mistral: prompt processing slower than llama.cpp" #153 (old).
- Relevance: closest existing Rust+Candle-lineage engine; it is a server-first, multi-model design, much larger than MiniInfer's scope.

## vLLM / vLLM Metal / SGLang / TensorRT-LLM / MLC-LLM (server-class; mostly CUDA)
- **vLLM v0.34.0 (2026-11-16)**: extensible KV cache on by default (sized from memory free after warmup), default block size now 64, Model Runner V1 removed, Rust frontend support for the Responses API. [Release notes as relayed.]
- **vllm-metal v0.28.0 post (2026-09-22)** https://vllm.ai/blog/2026-09-22-vllm-metal-v0-28-0: vLLM scheduler + paged KV + chunked prefill on top of mlx_lm model code, custom paged *varlen* Metal attention kernel (`cu_seqlens`), warmup measures weights+activations then the remainder is a fixed KV pool (`--gpu-memory-utilization`), mixed prefill/decode batches, experimental prefix cache for hybrid models, MTP only for Gemma 4 + greedy. [M, M5 Pro 64 GB, Qwen3.6-35B-A3B 4-bit, 8 requests ~6K tokens]: batch A wall time vllm-metal 3.87 s, mlx_lm 4.52, llama.cpp 5.29, oMLX 7.32; batch B (one long prompt) 3.64 / 10.99 / 5.33 / 7.22 - i.e. padding cost hurts mlx_lm; MTP on Gemma 4 E4B: +20% tok/s at concurrency 1, +9% at 16.
- **vllm-mlx** (waybarrios/vllm-mlx; paper arXiv 2601.19139, v1 2026-01-27, v2 2026-01-29): [M, author, M4 Max] 21-87% higher throughput than llama.cpp (Qwen3-0.6B..Nemotron-30B), peak 525 tok/s text, 4.3x aggregate at 16 concurrent requests, 28x speedup on repeated image queries via content cache. Preprint, self-benchmarked. PyPI page: Qwen3-0.6B-8bit 328 tok/s single vs 1112 tok/s with 5 concurrent. (Note: different project from the official `vllm-metal`.)
- **SGLang v0.5.23 (2026-11-02)**: RadixAttention lineage (HiCache L3 file storage for MLA prefix cache), paged experts, TPU plugin. CUDA/ROCm/TPU focus, no relevant Apple path.
- **TensorRT-LLM**: NVIDIA-only; no 2026 release data retrieved. Not applicable to M1.
- **MLC-LLM**: TVM-compiled kernels, Metal supported (macOS/iOS), main branch active (last commit 2026-11-16 per a secondary source); release tagging unclear (v0.20.0 tag dated 2026-07-07 per one secondary source). Ahead-of-time compilation per model/device; heavy toolchain.

## Other Rust / native-Metal implementations
- **Ferrum** (Rust, MIT; v0.8.4 announced 2026-09-02, v0.8.9 by 2026-09-09; https://users.rust-lang.org/t/ferrum-0-8-4-a-single-binary-rust-llm-runtime-for-metal-and-cuda/142183): single binary, Metal + CUDA, OpenAI API, GGUF-style tags (q4_k_m). No benchmarks/KV details on the page.
- **uLLM** (nobottomline/ullm, created ~June 2026): GGUF/safetensors/MLX loading, Metal forward, grammar decoding (search-result description only).
- **Ferrox** (antonellof/ferrox): GGUF dense+MoE, CPU/Metal/CUDA, claims head-to-head vs llama.cpp (not verified).
- **infr** (kryptic-sh): Vulkan-first, native Metal, WIP. **llama-rs 0.16.x / llama-gguf** (llama.cpp re-implementation in Rust, `BatchedEngine`, default max batch 8). **ruvllm** (Candle-based Metal path). **vllm-lite** (Candle backend). Maintenance and quality of all of these unverified.
- **BaseRT** (C++, not Rust; HF paper 2607.00501, ~July 2026): direct Metal, no MLX. [M, authors, M4 Pro 24 GB]: decode 1.04-1.56x vs llama.cpp, 1.01-1.35x vs MLX; prefill roughly on par for dense, up to 1.81x on MoE; M3 base 1.13-1.34x decode vs llama.cpp. Techniques: zero-allocation decode loop with all buffers and KV preallocated at load, per-format GEMV (decode) and GEMM (prefill) kernels dequantizing in-loop, op fusion, per-chip tuning, decode scheduler amortizing CPU-GPU sync. Single-device only, no batching. **Most directly relevant evidence for MiniInfer's design space.**

## The two requested sources
### rvllm (Alex Ermolaev, 2026-09-20) https://ermolushka.github.io/posts/rvllm/
- Built: small Rust engine on candle (CPU only), loads GGUF, runs SmolLM2-360M; continuous batching across prompts with a shared paged KV block pool (separate `kv-cache-scheduler` crate); prefix cache skips recomputing shared prompt prefix; explicit `write_positions` / `read_blocks` per forward; greedy or nucleus sampling; `--arrival-step` simulates staggered arrivals. Llama-family only (RMSNorm, RoPE rotate-half, GQA, SwiGLU).
- Found/limits: weights read from GGUF but **matmuls run in F32 (no quantized compute)**; no streaming/server. **No benchmark numbers in the post** (no tok/s, memory, or llama.cpp comparison). Roadmap: hand-written CUDA (cudarc, cuBLAS baseline) then Metal (`metal-rs`, MPSMatrixMultiplication baseline), goal to beat llama.cpp on batched throughput (b>1); author concedes llama.cpp wins single-request latency due to SIMD kernels [O]. Code: github.com/ermolushka/rvllm.
### mini-vllm-rs (fork https://github.com/NEMOyota/mini-vllm-rs-reference of lun0522/mini-vllm-rs)
- Built: Candle-based educational Rust server (CPU/Metal/CUDA), 3 processes (request handler over gRPC/UDS, model runner child, control), heterogeneous CPU+GPU routing (5 policies), GGUF Qwen2/Llama (Q4_K_M), 3 KV modes (contiguous default, paged, paged+prefix cache; page 16 tokens; default target cache 2 GiB), scheduler (FCFS/shortest-prefill/round-robin, chunked prefill, 512-token budget, max 4 active), speculative decoding (draft model, fixed 4 tokens, rollback). Rust toolchain pinned 1.98.0.
- Findings (README, qualitative, no numbers on the page): Candle Metal quantized matmul does not support F16 activations -> GPU backends use F32; CUDA F16 gave incorrect generation (under investigation); **Metal GEMV replaces quantized matmul when rows <= 4** (`MINI_VLLM_METAL_GEMV_MAX_ROWS`); on CPU contiguous attention beat paged attention, concatenated V beat page-wise V matmul, so paged attention defaults off; paged attention only on CPU - Metal/CUDA rebuild contiguous tensors before attention; F16 CPU activations routed through the F32 path to recover speed.
- Companion blog (https://dev.to/lun0522/why-continuous-batching-made-my-llm-inference-engine-slower-3pjb, "part 2 of 7", dated Oct 11, year not stated; likely 2026): M2 Mac mini 16 GB, 4-bit Qwen2.5-7B, 2 concurrent 512-token requests: **16.8 tok/s unbatched -> 8.7 tok/s batched ("almost cut in half")**. Root cause: Candle Metal quantized matmul uses GEMV only for 1-row input; two stacked rows hit the slower GEMM kernel. Fix: split small inputs into rows, run GEMV per row, concat; batch 2 -> 16.25 tok/s (vs 16.15 unbatched); GEMV still wins at 3-4, GEMM wins at 5 -> threshold 4. Side finding: greedy output can diverge because a 124-row prefill chose GEMM and left slightly different KV numerics. [M, author]. This is the "continuous batching ~2x slower in a Rust engine" report; it is a blog, **not** a LinkedIn post (LinkedIn inaccessible, see notes file).

## Comparison table
| Engine | Language / tensor stack | Model format | Quant on Metal | KV cache design | Prefix cache | Batching | Apple-Si notes |
|---|---|---|---|---|---|---|---|
| Candle (quantized_llama) | Rust, own kernels (ggml-derived Metal) | GGUF | Q2K-Q8_0 GEMV+GEMM; Q8_1/Q8K GEMV only; F32 acts only | per-layer tensors, `cat` each step, no prealloc | none | none (batch 1 path) | MV only when rows==1; GEMM since PR#2615 (merged 2025-07) |
| llama.cpp | C/C++ ggml | GGUF, mmap | widest incl. IQ; Metal 4 tensor API on M5 | unified/slot cache, optional q8_0/q4_0 KV | LCP slot cache, disk slot save | slots + cont. batching | reference perf; MTP slower on M1 Max |
| Ollama | Go + llama.cpp / MLX | GGUF, safetensors | via backend | via backend | exact prefix | concurrent reqs (v0.40.x) | MLX path for safetensors |
| LM Studio | closed app; llama.cpp + mlx-engine | GGUF, MLX | via backend | disk KV checkpoints @256 tok (MLX) | longest-prefix restore | cont. batching (vision runner, MLX) | Metal 4 gap on M5 (bug #2040) |
| MLX / mlx-lm | C++/Python, Metal | safetensors | affine 1-8 bit, tuned for M1 | rotating/quantized KV, prompt cache files | prompt-cache files | basic | native unified memory |
| mistral.rs | Rust, Candle fork | GGUF, safetensors, ISQ | GGUF + AFQ | PagedAttention (CUDA+Metal) | block-level | continuous batching | closest Rust peer |
| vLLM / vllm-metal | Python; MLX+Metal kernels | HF, GGUF | MLX quant | paged, fixed pool post-warmup | experimental (hybrid) | continuous, chunked prefill | varlen paged Metal kernel; M5 NAX |
| SGLang | Python/CUDA | HF | n/a | RadixAttention/HiCache | radix tree | continuous | none |
| TensorRT-LLM | C++/CUDA | engines | n/a | paged | yes | in-flight | none (NVIDIA only) |
| MLC-LLM | TVM compiled | MLC-compiled | Metal codegen | paged | limited | yes | AOT compile |
| BaseRT | C++ native Metal | own format | per-format GEMV/GEMM | prealloc at load | none | none | per-chip tuning, zero-alloc decode |
| rvllm | Rust + candle CPU | GGUF | none (F32 matmul) | paged block pool | yes | continuous | CPU only |
| mini-vllm-rs | Rust + candle | GGUF | candle Metal | contiguous/paged/prefix | yes | continuous + spec decode | GEMV<=4 rows hack |

## What is already solved
- GGUF parsing and a full dense/MoE Llama-family forward in Rust on Candle (quantized_llama); quantized GEMV+GEMM on Metal exist in Candle for all common K/legacy quants.
- Paged KV + prefix cache + continuous batching: vLLM/SGLang/mistral.rs/vllm-metal/mini-vllm-rs/rvllm. Not novel; do not build for a single user.
- Fastest M-series decode/prefill: llama.cpp, MLX, BaseRT already tuned per chip.
- Disk-backed prefix/KV checkpoints (LM Studio mlx-engine, llama.cpp slot save).
- Speculative decoding exists but is **unreliable on Apple Silicon** (llama.cpp MTP regressions; vllm-metal MTP only Gemma 4 greedy).

## Where an opportunity remains for a compact single-user, memory-aware runtime
1. **Zero-allocation decode on Candle**: quantized_llama grows KV with `Tensor::cat` and allocates a fresh F32 buffer per qmatmul. A preallocated, fixed-capacity KV arena sized from the 8 GB budget (BaseRT does this in C++; evidence that it matters) - a Rust+Candle implementation is not published as far as found.
2. **Memory-budget planner**: pick quant, context length and KV dtype from free unified memory at load (vLLM v0.34 does post-warmup sizing; llama.cpp offers flags but no planner; none target 8 GB). Quantized KV (q8_0) halves KV bytes vs F16 in llama.cpp; Candle has no quantized KV.
3. **F16/BF16 activations on Metal** quantized path: blocked in Candle (F32-only GEMM). Doubles activation bandwidth; fixing requires kernel work upstream or a fork.
4. **Single-user prefill/decode specialization**: row-count-aware GEMV/GEMM selection (mini-vllm-rs measured crossover at 4 rows on M2) and chunked prefill sized to memory; avoid scheduler complexity.
5. **Persistent prefix cache for repeated system prompts** (disk/mmap) without paging machinery - LM Studio does it for MLX only.
6. **Honest benchmarking harness** (see notes file): pinned build, warmup, sync Metal before timing, report prefill/decode separately, thermal state, RAM pressure on 8 GB.

## Lessons for MiniInfer
1. Pin Candle (0.11.1 on crates.io as of 2026-11-21) and vendor/patch Metal kernels if needed; verify PR #2615 MM kernels are in your pinned version (merged 2025-07-18, so 0.9.2-alpha.2+ / 0.10+ likely; confirm by grepping `call_quantized_matmul_mm_t`).
2. Never assume batching helps: with Candle Metal, rows>1 changes kernel and can halve throughput (measured 16.8 -> 8.7 tok/s). For single user, keep batch 1 decode; for prefill use GEMM; keep a measured GEMV-row threshold (~4) configurable.
3. Keep activations F32 on Metal quantized path; do not enable F16 until kernels support it (mini-vllm-rs hit this; CUDA F16 was also wrong).
4. Replace `Tensor::cat` KV growth with preallocated per-layer buffers + `slice_set`/index writes; contiguous attention beat paged on CPU in mini-vllm-rs, and paged attention is rebuilt-to-contiguous on Metal anyway - paging buys nothing for one user.
5. Use `candle_nn::ops::sdpa` on Metal for decode (already what quantized_llama does at seq_len==1); consider also prefill.
6. Treat speculative decoding/MTP as opt-in and benchmark: net negative on M1 Max in llama.cpp #23752.
7. Metal timing needs explicit sync (Candle #2659 maintainer comment) or tok/s is wrong; low GPU-utilization reports may be measurement or CPU-side overhead (logits sampling flagged as suspect, unconfirmed).
8. Greedy-decoding determinism can break when batch composition changes kernel choice (mini-vllm-rs) - fix kernel selection by shape policy, and test with fixed seeds.
9. Correctness: check RoPE convention (Candle #3410) for Qwen/NEOX-style GGUFs.
10. Hybrid/SWA models (Qwen3.5/3.6, Gemma 4) break simple prefix reuse in llama.cpp; if supporting them, plan cache checkpoints rather than rewind.
