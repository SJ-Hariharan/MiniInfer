# MiniInfer research audit

Index and decision record. The detailed source notes stay in their own files; this page links to them and does not copy them:

- [research-papers.md](research-papers.md): papers, per-paper reading depth and algorithm notes
- [competitor-analysis.md](competitor-analysis.md): engines, Candle internals, what is already solved
- [research-notes-discussions.md](research-notes-discussions.md): developer posts, issues, source-access report
- [experiment-log.md](../../../docs/experiment-log.md): MiniInfer's own measurements, E1 to E12
- [model-support.md](../../../docs/model-support.md): what the runtime accepts and rejects

Retrieved 2026-11-21. Target: single-user, single-request Rust runtime on Apple M1, 8 GB unified memory, CPU first, optional Metal through Candle, contiguous per-layer KV cache.

## 1. Scope and method

- Sources were read with WebFetch and WebSearch on 2026-11-21. WebFetch returned small-model summaries, not raw page text. Version numbers, dates and quoted figures must be re-checked against the primary URL before anyone relies on them.
- Evidence depth varies by item:
  - Abstract only: 2610.31479 (HTML returned 404, PDF unreadable) and 2609.27746 (HTML 404), and LaCache (proceedings page only).
  - Body read (HTML): PagedAttention (2309.06180), vAttention (2405.04437), the KV-cache survey (2603.20397).
  - The I/O survey was read only through search snippets and a Sciety record. Springer returned a cookie redirect and no content.
- Access gaps: LinkedIn returned HTTP 403 and no LinkedIn post was found. X was not attempted (login wall). No Reddit or Hacker News thread on the topic surfaced. r/rust was not retrieved.
- Benchmarks quoted from other sources were not reproduced. Anything marked "measured by the source" is that author's own hardware and configuration.
- Version discrepancies noted during the pass:
  - Candle: crates.io lists 0.11.1 as latest; the GitHub tags page shows 0.11.0 as newest and dates 0.10.2 differently. MiniInfer pins `=0.11.1` in `Cargo.toml`, which matches crates.io and the experiment log.
  - llama.cpp: the releases API summary gave a version string that does not match llama.cpp's build tags. The releases HTML page (b12602, 2026-11-21) was trusted.

## 2. Papers

| paper | link status | depth read | adopted in v0.1? | future experiment? |
|---|---|---|---|---|
| PagedAttention (arXiv 2309.06180) | resolves, title and authors match | full (HTML) | No. Contiguous per-layer cache instead | Only if multi-sequence, beam search or prefix sharing is added |
| vAttention (arXiv 2405.04437) | resolves, matches | full (HTML, first 100k chars) | Idea only: contiguous layout, preallocated to max context. No lazy commit | Measure whether lazy commit (mmap, page on first touch) saves RSS on M1 before relying on it |
| KV Cache Optimization Strategies, survey (arXiv 2603.20397) | resolves, matches | full (HTML, first 100k chars) | No (reference) | KV int8 quantization is the first candidate; eviction only after an accuracy harness exists |
| Evaluating LLM inference optimizations on Apple Silicon (arXiv 2610.31479) | resolves, matches | abstract only | Methodology only: single-request decode benchmarks, measure before adopting | KV pruning and quantization, each gated by its own M1 benchmark. Speculative decoding skipped |
| KV Cache Working Set / KVSET (arXiv 2609.27746) | resolves, matches | abstract only | No | Only if a prefix or session cache is added for multi-turn chat |
| LaCache (ICML 2025, PMLR 267) | resolves, matches | abstract only | No | Optional budgeted-cache mode after the baseline works |
| I/O for LLM Inference survey (Springer, 10.1007/s10462-026-11651-1) | Springer blocked; corroborated by a Research Square preprint and a Sciety record, not by the journal page | search snippets only | No (background) | None specific. Used for roofline framing of benchmarks |

Per-paper notes:

- **PagedAttention**: the paper's fixed-block KV management fixes cross-request fragmentation and enables sharing. With one request there is no cross-request fragmentation and nothing to share, while the paper reports a 20-26% attention-kernel slowdown relative to a contiguous kernel. MiniInfer keeps the cache contiguous.
- **vAttention**: the CUDA VMM mechanism and the driver patch do not apply on macOS. MiniInfer took only the layout idea (keep K/V contiguous, allocate for the maximum context up front). The MTLBuffer lazy-commit question is unverified.
- **KV survey**: a map of eviction, quantization and offload techniques. It gives no Apple Silicon or CPU-only data, so it does not count as evidence for M1 performance. It is why the cache API should allow a quantized or evicting backend to be swapped in later.
- **2610.31479**: the most directly relevant paper, and a warning against assuming portability. The abstract reports that KV pruning gave up to 1.75x end-to-end throughput on Apple machines, that every evaluated speculative-decoding method reduced throughput on Apple, and that quantization gains varied by machine. Chips, RAM sizes, models and pruning methods are not verified from the abstract, and it is not known whether an 8 GB M1 was among the four machines.
- **KVSET**: sizes a multi-tenant prefix cache with a Mattson-style hit-rate curve. Irrelevant until MiniInfer has a prefix cache that outlives a request.
- **LaCache**: training-free, lossy, and per-layer cache lengths differ. MiniInfer's per-layer cache object is kept independent so a ladder-shaped policy could be added later.
- **I/O survey**: background only. Its framing (weight I/O versus KV I/O on the roofline) is used to think about what the benchmarks should report.

## 3. Engines

**Already solved elsewhere** (from competitor-analysis.md, "What is already solved"):

- GGUF parsing and a full dense or MoE Llama-family forward in Rust on Candle (`quantized_llama`). Candle has quantized GEMV and GEMM on Metal for the common K-quants and legacy quants.
- Paged KV, prefix caching and continuous batching exist in vLLM, SGLang, mistral.rs, vllm-metal, mini-vllm-rs and rvllm. None of these is novel, and none is built for a single user.
- The fastest M-series decode and prefill are in llama.cpp, MLX and BaseRT, each tuned per chip.
- Disk-backed prefix or KV checkpoints exist (LM Studio's mlx-engine, llama.cpp slot save).
- Speculative decoding exists but is unreliable on Apple Silicon (see section 4).

**Remaining opportunity for a compact, single-user, memory-aware runtime** (the candidates in competitor-analysis.md, with MiniInfer's status):

1. Zero-allocation decode on Candle. Candle's `quantized_llama` grows KV with `Tensor::cat` and allocates a fresh F32 buffer per quantized matmul. MiniInfer uses a preallocated contiguous cache (E8 shows the gap). Per-matmul allocation is not addressed.
2. Memory-budget planner. MiniInfer has a memory estimate that includes the CPU repack copy (E6). It does not choose quantization or KV dtype from free memory.
3. F16 or BF16 activations on the Metal quantized path. Blocked in Candle, which runs GEMM on F32 activations only. MiniInfer keeps F32 on Metal.
4. Row-count-aware GEMV and GEMM selection. Not implemented, because MiniInfer does not batch.
5. Persistent prefix cache for repeated system prompts. MiniInfer's reuse is in-session only (E10). The optional KVCacheX adapter is a cross-request prefix store (E11).
6. Benchmarking discipline (pinned build, warm-up, separate prefill and decode, thermal caution). MiniInfer applies this in part: warm-up reported separately (E5), interleaved arms and repeated runs (E10, E11), and rejection of a bias found in a first run (E10).

## 4. Developer-discussion findings that changed decisions

Labels: **measured by the source** means the author reports a measurement on their own setup. **opinion** means a claim or anecdote without data.

| finding | label | effect on MiniInfer |
|---|---|---|
| Continuous batching made a Rust engine about 2x slower. dev.to post by lun0522, "Why continuous batching made my LLM inference engine slower" (part 2 of 7, dated Oct 11, year not stated). It is a blog post, not a LinkedIn post (LinkedIn was unreachable). M2 Mac mini (16 GB per the post), 4-bit Qwen2.5-7B, two concurrent 512-token requests: **16.8 tok/s unbatched, 8.7 tok/s batched**. Stated cause: Candle's Metal quantized matmul uses GEMV only for a single input row, and two stacked rows fall to the slower GEMM kernel. A per-row GEMV split gave 16.25 tok/s at batch 2 and the crossover was at 4 rows. | measured by the source (single machine) | Confirms no batching in v0.1. The decode path stays batch 1. The 4-row crossover is recorded for later if batching is revisited |
| Greedy output diverged after batching, because a 124-row prefill chose GEMM and changed KV numerics. | measured by the source (one case) | Reinforces fixed kernel policy by shape. Determinism tests must use fixed seeds |
| Candle issue #2659: Metal per-call time grows from 1.7 ms to 250-500 ms; maintainer says Metal is async and timings need a sync. Cause unconfirmed. | opinion (reporter timings may be unsynced) | Timing must synchronize Metal before reading the clock. MiniInfer does: every timed step ends by copying logits to the host (`Sampler::sample` calls `to_vec1`), which waits for the GPU; the warm-up also synchronises |
| llama.cpp issue #23752: M1 Max, Qwen3.5-9B Q4_K_M, baseline 25.3 tok/s vs MTP 19.3-22.4 tok/s, acceptance 100% at n-max 0 yet still slower. | measured by the source | No speculative decoding in v0.1. Opt-in and benchmark only, if ever |
| aiweekly.co claims MTP degrades Apple Silicon up to 25%. Page returned 403. | opinion (secondary, unverified) | Not used for any decision |
| Candle issue #2074 (CUDA, 2024): GEMV/GEMM crossover at small batch; a vec-kernel fix took batch 2 from 133 ms to 22 ms. | measured by the source (CUDA) | Background for the row-count point above. Not Metal evidence |
| mini-vllm-rs README: on CPU, contiguous attention beat paged attention, and paged attention is rebuilt to contiguous on Metal and CUDA. | opinion (README conclusions, numbers in linked reports not read) | Agrees with MiniInfer's own E7 and E8 measurements. Paging not adopted |
| Candle issue #3410: quantized_llama uses the wrong RoPE convention for NEOX-style models (Qwen2, Falcon, Phi). | opinion (correctness report, date not read) | Reason to accept only `general.architecture = llama` with interleaved RoPE (see model-support.md) |
| LM Studio mlx-engine (vendor, 2026-06-05): disk KV checkpoints every 256 tokens; 4-way parallel chat 37.6 s to 16.78 s on M3 Max, 36 GB. | measured by the vendor | Not adopted. MiniInfer's prefix reuse is in-session RAM only (E10) |
| vllm-metal post (vendor, 2026-09-22): padded batching collapsed with one long prompt on Apple Silicon; varlen paged attention stayed near 3.6-3.9 s. | measured by the vendor (vendor interest noted) | Supports keeping single-request scheduling. No batching |
| llama.cpp issue #21450: M1 Pro, q8_0 KV fails because quantized V needs flash attention; q4_0/q4_0 and f16/f16 work. | opinion (single report, snippet only) | Reinforces that KV quantization is not free. MiniInfer has no quantized KV yet |
| atomgradient (Mar 2026, M2 Ultra, Qwen3.5-4B): Q8_0 +0.18% PPL, Q6_K 1.68x faster than F16 at +0.54% PPL, Q2_K unusable. The same post notes an invalid earlier result from silent backend fallback. | measured by the source (single author, greedy) | Background only. The log does not cite it. The silent-fallback pitfall matches the need to confirm which backend ran (E9 compares backends explicitly) |

Broader pattern across these sources: vendor and single-author benchmarks choose configurations that favour their own system, and speculative-decoding results flip sign by chip and model. No independent reproduction of any batching-regression claim was found.

## 5. Decisions traced to evidence

| decision | evidence | where verified in MiniInfer |
|---|---|---|
| Candle as tensor backend | Candle already provides the GGUF reader and quantized kernels (competitor-analysis, "already solved") | `Cargo.toml` pins `candle-core` and `candle-nn` `=0.11.1`. E2: prefill logits vs Candle `quantized_llama` on the same file, max abs diff 0.0 |
| SmolLM2-360M Q8_0 Llama GGUF as the single model | Fits 8 GB with headroom: E1 peak RSS 789.8 MiB, decode 46.35 tok/s, coherent output | `models/smollm2-360m-instruct-q8_0.gguf`; `tests/model_correctness.rs`, `tests/metal.rs`, `tests/kvcachex.rs` use it |
| Contiguous preallocated per-layer KV, no PagedAttention | Single request needs no paging (section 2). E8 at 1984 tokens: contiguous transposed 36.4 tok/s vs concat 21.3 tok/s | `src/kv_cache.rs`: preallocated `Tensor::zeros` per layer (around lines 163-164). Concat cache kept only as a baseline (around line 219) |
| K stored transposed on CPU | E7: decode attention at 2048 tokens, transposed 358.7 µs vs strided 661.5 µs. E8: +29% over row-major K at 1984 tokens | `src/kv_cache.rs` writes K as `(heads, head_dim, seq)` (around line 182) |
| Row-major K on Metal | E9: Candle 0.11.1 Metal matmul rejects the transposed prefix view ("Invalid arguments") | `src/kv_cache.rs` `build_cache` chooses layout per device (around lines 318-326) |
| Threads = performance cores | E3: at 4 threads decode 62.7 / 47.8 tok/s vs 40.0 / 34.6 at 8 threads (prompts 128 / 512) | `src/sysinfo.rs` reads `hw.perflevel0.physicalcpu` (lines 41, 116); `src/main.rs` line 59 documents the default |
| Warm-up at load | E5: CPU TTFT for 37 tokens 762 ms to 124 ms; warm-up 650 ms, reported separately. Metal first prefill 19.2 s without warm-up | `src/model.rs` `warmup()` (line 273); `src/main.rs` line 215 |
| Repack copy in the memory estimate | E6: Candle keeps original and repacked Q8_0 blocks; +312 MiB at first forward. Estimate 1104.3 MiB vs measured 1137.8 MiB | `src/model.rs` `cpu_repack_bytes()` (line 184) |
| No speculative decoding | llama.cpp #23752 (slower on M1 Max); 2610.31479 abstract (all evaluated methods slower on Apple) | No draft-model or speculative code in `src/` (grep finds none) |
| No KV quantization yet | f16 KV does not speed up CPU decode (E7: 664.9 µs vs 661.5 µs at 2048 for the f32 strided path). E2: f16 KV changes prefill logits by up to 0.649 (Q8 mode) vs 0.090 (f32 mode). Survey lists int8 KV as the first candidate | `KvGeometry.dtype` allows F16 (`src/kv_cache.rs` around line 26). No quantized-KV path was found in `src/kv_cache.rs` |
| No continuous batching | Batched decode halved throughput in the dev.to case (section 4). Single-user target | No batch scheduler in `src/` (the only "batch" hit is a test name in `sampling.rs`). `src/generate.rs` serves one request |
| In-session prefix reuse | E10: TTFT p50 at 272 tokens 1189.1 ms to 121.5 ms; at 1040 tokens 5848.0 ms to 144.5 ms. Decode equal within noise | `src/generate.rs` `reuse_prefix` (lines 21-22, 121-132). Reuse is RAM-only and in-session |
| KVCacheX optional, with dense mirror | E11: at 528 tokens TTFT 2589.8 ms no reuse vs 162.3 ms mirror; mirror decode 59.75 vs 60.56 tok/s. Gather mode 24.70 tok/s (decode loss). Mirror is the default | `Cargo.toml`: `kvcachex` feature and optional path dependency (lines 17, 34-35). `src/kvx_adapter.rs`; `src/kv_cache.rs` lines 294-311; `src/generate.rs` line 83 sets `kvx_mirror: true` |

## 6. Open items found during this pass

- `src/model.rs` `is_supported_dtype` accepts Q8K. The Candle Metal GEMM path rejects Q8_1 and Q8K (competitor-analysis, from Candle source). The experiment log has no Metal run with a Q8K file, so Q8K on Metal is accepted but untested (it would fail at the first multi-row matmul; tracked in known-limitations.md).
- The 2610.31479 abstract does not say whether an 8 GB M1 was among its test machines. Its full PDF should be read before any number from it is cited.
- The dev.to post's year is not stated in the page as read. Its date should be confirmed before it is cited as recent.
