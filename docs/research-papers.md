# MiniInfer research audit

Retrieved 2026-11-21. Target: single-user, single-request Rust runtime, Apple M1 8 GB unified memory, CPU first, optional Metal via Candle, contiguous per-layer KV cache.

Evidence depth key: FULL = body text read via arXiv HTML; ABS = abstract/landing page only (PDF text and HTML were not extractable: 2610.31479 and 2609.27746 HTML returned 404, PDF binary unreadable with available tools; LaCache and the survey have no body text read). Claims beyond what was read are marked "not verified".

## 1. PagedAttention (vLLM)
- URL: https://arxiv.org/abs/2309.06180 . Resolves; matches title ("Efficient Memory Management for Large Language Model Serving with PagedAttention", Kwon et al., SOSP 2023). Submitted 2023-09-12. Depth: FULL (HTML).
- Problem: multi-request GPU serving wastes KV memory via reservation and fragmentation; prior systems used only 20.4-38.2% of KV memory for real token state, capping batch size.
- Algorithm: KV cache split into fixed blocks (vLLM default 16 tokens; 16-128 best on ShareGPT, >32 hurt on short Alpaca). Per-request block table maps logical to physical blocks, allocated on demand when last block fills. Refcounted blocks with copy-on-write enable sharing (parallel sampling saves 6-66% memory depending on workload, beam search 38-66%). Preemption by swap to CPU or recomputation (recompute cost independent of block size; swap bad with small blocks).
- Hardware: NVIDIA A100 (40/80 GB), up to 8 GPUs, PCIe swap.
- Limitations: the paged attention kernel is 20-26% slower on attention than FasterTransformer's contiguous kernel; benefit shrinks when compute-bound or memory is ample (OPT-175B); requires custom kernels.
- M1: concept portable (it is a data structure), benefit absent: one request means no fragmentation across requests, no sharing, no batch to enlarge. Paying the 20-26% kernel indirection cost buys nothing.
- Initial runtime: no. Contiguous preallocated per-layer cache. Future: block table only if multi-sequence, beam search, or prefix sharing is added; or if context-length growth makes realloc copies costly (more likely handled by chunked growth, see below).

## 2. vAttention
- URL: https://arxiv.org/abs/2405.04437 . Resolves; matches ("vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention", Prabhu et al.; ASPLOS 2025). Submitted 2024-05-07, v3 2025-01-29. Depth: FULL (HTML first 100k of 125k chars).
- Problem: PagedAttention makes KV virtual layout non-contiguous, forcing kernel rewrites, a second memory manager, runtime overhead (vLLM paged decode kernel up to 2.8x slower than FlashAttention-2 in their measurement).
- Mechanism: reserve large contiguous virtual buffer per request, map physical pages on demand using CUDA VMM APIs (cuMemAddressReserve/cuMemCreate/cuMemMap...). Stock CUDA gives 2 MB pages; they patched NVIDIA's open-source driver for 64-256 KB pages. Deferred reclamation (reuse a finished request's mapped pages), eager mapping of next request, background thread maps next-iteration pages to hide 5-15 ms API latency. Up to 1.23x throughput vs paged kernels.
- Hardware: A100 80 GB (TP-1/TP-2), H100 for FA3; prototype on vLLM 0.2.7; modified NVIDIA driver.
- Limitations: CUDA-specific; small pages need driver patch; preemption not swap; FA2 min block 256 tokens.
- M1: the CUDA mechanism does not apply. The transferable idea is "keep KV contiguous in virtual address space, commit physical memory lazily". On macOS: mmap/anonymous memory with lazy commit gives this for free on CPU (reserve max-context virtual range per layer, pages faulted in on first touch; 16 KB page size on Apple Silicon). Caveat: not verified how macOS compresses/purges untouched pages; and a Metal buffer must be allocated at full size (MTLBuffer is not lazily committed).
- Initial runtime: the idea yes, in simplest form: allocate per-layer K/V at max_context up front (or reserve virtual range and rely on lazy faulting) and keep contiguous. Future: measure whether lazy commit actually saves RSS on M1 before relying on it.

## 3. KV Cache Optimization Strategies for Scalable and Efficient LLM Inference
- URL: https://arxiv.org/abs/2603.20397 . Resolves; matches. Xu, Khaira, Singh; submitted 2026-03-20. Survey. Depth: FULL (HTML first 100k of 119k chars).
- Problem: KV memory grows with context; survey of remedies.
- Taxonomy: eviction (H2O, SnapKV, Ada-KV, RocketKV, KVzip...), compression/quantization (KIVI, KVQuant, MiniCache, PALU), hybrid memory/offload (PagedAttention, InfiniGen, LayerKV...), new attention (linear etc.; need retraining), combinations (FlexGen, ShadowKV...). Conclusion: no single technique dominates; suggests adaptive multi-stage pipelines. Abstract says seven scenarios; body has eight subsections (5.1-5.8). Section 5.4 (edge/memory-limited) recommends eviction + compression; says hybrid-memory methods unsuitable there.
- Hardware: GPU-centric; CPU only as offload tier; no CPU-only inference coverage; no Apple Silicon mention.
- Limitations: survey with no dedicated limitations section; no new measurements by itself (comparison tables only; not independently verified).
- M1: use as a map, not evidence for M1 performance.
- Initial runtime: nothing implemented; design the cache API so a quantized or evicting backend could be swapped in later. Future: KV quantization (int8) first candidate since 8 GB memory and long context is the stated pain; eviction only if accuracy evaluation harness exists.

## 4. Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon
- URL: https://arxiv.org/abs/2610.31479 . Resolves; matches. Yemets et al. (8 authors); submitted 2026-10-22 (v1). Depth: ABS only (HTML 404; PDF unreadable). Details below are from the abstract page only; chips, RAM sizes, models, runtimes, and pruning methods used are NOT verified.
- Problem: do server-GPU optimizations help on Apple Silicon?
- Tested: KV-cache pruning, speculative decoding, ported GPU kernels, post-training quantization; 4 Apple machines, single-request decode, RTX 4090 comparison where possible.
- Findings (abstract): KV pruning up to 1.75x end-to-end throughput on Apple (may reduce throughput on desktop NVIDIA); all evaluated speculative decoding methods reduced throughput on Apple; CUDA kernel designs transfer partially (public Metal lacks async copy; transferable parts up to 1.20x decode); quantization gains vary by machine. Conclusion: speedup is a joint property of technique, runtime, hardware, workload.
- Limitations: abstract-only reading; whether the 8 GB M1 was among the machines is unknown (not verified).
- M1 relevance: the most directly relevant paper, and it is a warning: do not assume portability. Speculative decoding is negative evidence for M1 (memory-bandwidth-bound decode still pays extra draft and verify cost; mechanism not verified from the paper).
- Initial runtime: take the methodology (single-request decode benchmarks, measure before adopting). Future: KV pruning (only after quality evaluation) and quantization, each gated by own M1 benchmark. Skip speculative decoding.
- Action: read the full PDF manually before citing numbers beyond the abstract.

## 5. The KV Cache Working Set: Online Capacity Planning for LLM Inference Systems
- URL: https://arxiv.org/abs/2609.27746 . Resolves; matches. Li, Wang, Ruan, Li, Gong; submitted 2026-09-23 (cs.DC). Depth: ABS only (HTML 404).
- Problem: how much prefix-cache capacity is needed to reach a target hit rate, notably for agentic workloads with growing histories.
- Algorithm: KVSET, online analyzer using the Mattson stack algorithm to estimate hit rate over many capacities in one pass; minimum capacity = max LRU depth among prefix pages needed for target hit rate; validated against production traces; open source with online and trace-replay modes.
- Hardware: not stated in abstract; serving-cluster oriented.
- Limitations: not verified beyond abstract.
- M1: irrelevant to a single-request runtime with no prefix cache. Initial: no. Future: only if MiniInfer later adds a prefix/session cache for multi-turn chat; then Mattson-style hit-rate curves could size it against the 8 GB budget.

## 6. LaCache: Ladder-Shaped KV Caching
- URL: https://proceedings.mlr.press/v267/shi25b.html . Resolves; matches ("LaCache: Ladder-Shaped KV Caching for Efficient Long-Context Modeling of Large Language Models", Shi, Fu, ..., Kautz, Molchanov, Lin; ICML 2025, PMLR 267, pp. 54892-54903; July 2025, exact day not stated). Depth: ABS only.
- Problem: KV memory growth for long context under a fixed budget, training-free.
- Algorithm: ladder-shaped pattern storing KV both sequentially within layers and across layers shallow-to-deep (different layers keep different token subsets, extending covered dependency span for the same budget), plus iterative compaction that progressively compresses older entries to admit new tokens.
- Hardware: not stated in what was read; evaluated across tasks/models (details not verified).
- Limitations: lossy eviction/compaction; accuracy depends on model/task; per-layer variable-length caches complicate a uniform contiguous layout (inference, not from the paper).
- M1: algorithmically hardware-agnostic; fits 8 GB long-context pressure. Not validated on Apple.
- Initial runtime: no. Future experiment: after baseline works, optional budgeted-cache mode; ladder pattern means per-layer cache lengths differ, so keep per-layer cache an independent object (matches the contiguous per-layer design).

## 7. I/O for LLM Inference: A Survey of Storage and Memory Bottlenecks
- URL: https://link.springer.com/article/10.1007/s10462-026-11651-1 . Springer URL did NOT return content to WebFetch (303 to idp cookie handshake, then 302 back with error=cookies_not_supported). Not verified from Springer itself.
- Corroboration: a search result and Sciety record (https://sciety.org/articles/activity/10.21203/rs.3.rs-9036613/v1) list "I/O for LLM Inference: A Survey of Storage and Memory Bottlenecks", sole author Rajarshi Chowdhury (Oracle per search snippet), Research Square preprint posted 2026-03-19, published version dated 2026-07-24; DOI prefix 10.1007/s10462 is Springer's Artificial Intelligence Review prefix, but no page I could read names the journal (not verified). Sciety showed "No abstract available".
- Content (from search snippets, not read first-hand): three data flows (weights, KV cache, activations), roofline placement, stacking optimizations makes bottleneck alternate between weight I/O and KV I/O; open problems include edge deployment and I/O-aware benchmarking.
- M1: the framing is directly useful: M1 decode is memory-bandwidth-bound (weights dominate at short context, KV at long). Treat as background only; unverified.
- Initial: no code; use roofline thinking to set benchmarks (tokens/s vs bytes moved). Future: none specific.

## Summary table

| paper | initial runtime? | future experiment? | why |
|---|---|---|---|
| PagedAttention | No | Only if multi-sequence/beam/prefix sharing added | Fixes cross-request fragmentation, absent with one request; kernel indirection costs 20-26% attention latency |
| vAttention | Idea only: contiguous cache, preallocate to max context | Lazy commit via mmap on CPU; measure RSS on M1 | CUDA VMM and driver patch not portable; MTLBuffer not lazily committed (unverified) |
| KV Cache Optimization Strategies (survey) | No (reference) | KV int8 quantization candidate; eviction later | No M1/CPU data; says eviction+compression suit edge |
| LLM Inference Opts on Apple Silicon | Methodology yes (benchmark before adopting) | KV pruning, quantization, each gated by M1 benchmark | Only M-series evidence; spec decoding slowed on Apple; read full text first |
| KV Cache Working Set (KVSET) | No | Only if prefix/session cache added | Multi-tenant prefix-cache sizing; irrelevant to single request |
| LaCache | No | Optional budgeted-cache mode after baseline | Training-free, hardware-agnostic, lossy; per-layer lengths vary |
| I/O survey | No (background) | None | Unverified from publisher; useful roofline framing |
