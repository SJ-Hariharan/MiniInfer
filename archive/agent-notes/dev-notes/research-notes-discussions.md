# Developer discussion findings (retrieved 2026-11-21)

Legend: **M** = measured data in the source; **O** = opinion/anecdote; **S** = secondary (blog/aggregator relaying something). All via WebSearch/WebFetch (small-model summaries); verify before citing.

## Source access report
- LinkedIn: search URL returned HTTP 403; web search surfaced only unrelated LinkedIn profile pages. **No LinkedIn post on continuous batching making a Rust engine ~2x slower was found or accessible.** The closest match is a dev.to blog (below), which may be what the LinkedIn post referenced - unconfirmed.
- X/Twitter: not attempted (login-walled).
- Reddit (r/LocalLLaMA, r/rust): search surfaced no specific thread; no direct fetch done. No Reddit claim is recorded here except as relayed secondhand (marked S).
- Hacker News: search returned no relevant thread (only one unrelated HN item IDs without content read).
- Medium/gitconnected: some pages 403 (levelup.gitconnected.com Ollama-MLX article) - content only via search snippet.
- aiweekly.co (MTP article) 403.

## Findings
| # | URL | Date | Claim | Type |
|---|---|---|---|---|
| 1 | https://dev.to/lun0522/why-continuous-batching-made-my-llm-inference-engine-slower-3pjb | "Oct 11" (year not stated; part 2 of 7) | M2 Mac mini 16 GB, 4-bit Qwen2.5-7B, 2 concurrent 512-token requests: 16.8 tok/s unbatched -> 8.7 batched ("almost cut in half"). Cause: Candle Metal quantized matmul uses GEMV only for 1-row input; 2 rows -> slower GEMM. Fix: per-row GEMV for <=4 rows (16.25 tok/s); GEMM wins at 5+. | M (author, single machine) |
| 2 | same | same | Greedy outputs diverged after batching because a 124-row batch used GEMM, perturbing KV numerics; two top token scores swapped. | M/O (single case) |
| 3 | https://github.com/NEMOyota/mini-vllm-rs-reference | 2026 (footer) | Candle Metal quantized matmul has no F16-activation support; CUDA F16 gave wrong generation; CPU contiguous attention beats paged; paged attention only on CPU; 14 benchmark reports linked (no numbers on README). | O/M mixed (README conclusions, numbers in linked docs not read) |
| 4 | https://github.com/huggingface/candle/pull/2615 | opened 2024-11-14, merged 2025-07-18 | Metal qmatmul MM kernels. M3 Max avg tok/s over 11 GGUFs: Candle CPU 2.58, Candle Metal 27.07, MLX 62.96, llama.cpp 82.78, Candle+PR 100.60. Commenters complained about 8-month review stall; one speculated HF abandoned Candle (O, unsupported). | M (community) + O |
| 5 | https://github.com/huggingface/candle/issues/2074 | 2024-04-16 (closed 04-19) | CUDA quantized small-batch: bs2 133 ms (new kernels) vs 22 ms after vec-kernel fix (#2075); bs5-9 ~120-140 ms. llama.cpp uses vec kernels up to batch 4. Same GEMV/GEMM crossover lesson as #1. | M |
| 6 | https://github.com/huggingface/candle/issues/2659 | opened 2024-12-05; comments to 2025-02-05; open | Metal: per-call time grows 1.7 ms -> 250-500 ms; GPU use 3-10% on M2 for 7B Qwen; maintainer: Metal is async, sync before timing. Cause unconfirmed. | O/M (reporter timings possibly unsynced) |
| 7 | https://github.com/huggingface/candle/issues/1939 | 2024-03-26 | Candle quantized much slower than llama.cpp on same model (Metal). | O (report) |
| 8 | https://github.com/huggingface/candle/issues/2136 | 2024 | Candle dequantizes only to F32; llama.cpp can dequantize to F16. | O |
| 9 | https://github.com/huggingface/candle/issues/3410 | 2025/26 (date not read) | quantized_llama uses wrong RoPE convention for NEOX-style models (Qwen2, Falcon, Phi); output degrades vs llama.cpp on CPU and Metal. | O (correctness report) |
| 10 | https://github.com/ggml-org/llama.cpp/issues/23752 | 2026-05-27 (closed same day; follow-up 06-11) | M1 Max 32 GB, Qwen3.5-9B Q4_K_M, build b9330: baseline 25.3 tok/s vs MTP 19.3-22.4 (up to ~28% slower); acceptance 100% at n-max 0 yet slower. Maintainer: "not a bug". Another report of 5-14x slowdown on Qwen3.6-35B-A3B-MTP (via search summary, not verified). | M |
| 11 | https://aiweekly.co/alerts/mtp-hurts-apple-silicon-llm-speed-up-to-25 | 2026 (403, not read) | Claims MTP degrades Apple Silicon up to 25% (cites Reddit). | S (unverified) |
| 12 | https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/2040 | 2026 (via search snippet) | M5 Max: LM Studio's llama.cpp runtime did not enable Metal 4 tensor API; upstream binary 2-3x faster prompt processing at same decode. | M (single report, snippet only) |
| 13 | https://github.com/ggml-org/llama.cpp/discussions/18244 and issues around cache reuse (via search) | 2026 | Hybrid/SWA models (Qwen3.5/3.6, Gemma 4) trigger "forcing full prompt re-processing due to lack of cache data"; a checkpoint change reportedly broke reuse for agent workloads (V2EX thread https://www.v2ex.com/t/1219800). Diagnose via `cache_n` vs `prompt_n` in server timings. | O/M (logs in reports; not verified) |
| 14 | blog relayed in search (Medium, Michael Hannecke "Tuning llama-server on Apple Silicon") | 2026 | Auto slots = 4 on a Mac; prompt cache grew >3 GB; author reduced to 1 slot. Relevant to memory on 8 GB. | O/S |
| 15 | https://github.com/ggml-org/llama.cpp/issues/21450 | 2026 | M1 Pro: q4_0/q4_0 and f16/f16 KV work, q8_0/q4_0 fails because quantized V needs flash attention. | O (single report, search snippet) |
| 16 | https://github.com/ggml-org/llama.cpp/discussions/4167 | ongoing | Canonical llama-bench thread for Apple Silicon (PP and TG by chip); methodology: llama-bench on 7B Q4_0 fixed pp512/tg128. Secondary mirror quotes M4 Max PP ~886 tok/s. | M (community, not read directly) |
| 17 | https://atomgradient.github.io/apple-silicon-llm-inference | Mar 2026 | M2 Ultra, Qwen3.5-4B: Q6_K 62.0 tok/s (1.68x F16), +0.54% PPL; Q8_0 +0.18%; Q2_K +267% PPL. Spec decoding: same-model drafts -25%; cross-device over GGML_RPC -79% to -83%. Author notes an invalid earlier result due to silent local fallback (a benchmark-methodology pitfall). | M (single author, greedy only) |
| 18 | https://vllm.ai/blog/2026-09-22-vllm-metal-v0-28-0 | 2026-09-22 | On Apple Silicon, padded batching (mlx_lm) collapses with one long prompt: 4.52 s -> 10.99 s wall for 8 requests, while varlen paged attention stays ~3.6-3.9 s; at concurrency 4, mlx_lm completed only a minority of requests. Note: from the vLLM-metal authors (vendor interest). | M (vendor) |
| 19 | https://arxiv.org/abs/2601.19139 (vllm-mlx) | 2026-01-27/29 | M4 Max: 21-87% over llama.cpp, 4.3x aggregate at 16 concurrent; self-benchmarked preprint. | M (author) |
| 20 | https://lmstudio.ai/blog/mlx-engine-agentic-workloads | 2026-06-05 | Hybrid-attention and sliding-window models cannot rewind KV freely, hence disk checkpoints at 256-token boundaries; local-attention KV moved off unified memory (RAM +6.47 GB -> +1.18 GB on long parallel prompts). | M (vendor, M3 Max 36 GB) |
| 21 | https://huggingface.co/papers/2607.00501 (BaseRT) | ~Jul 2026 | Zero-allocation decode with preallocated buffers+KV, per-format GEMV/GEMM, decode scheduler amortising CPU-GPU sync: 1.04-1.56x decode over llama.cpp on M4 Pro. | M (authors) |
| 22 | https://ermolushka.github.io/posts/rvllm/ | 2026-09-20 | Author states llama.cpp wins single-request latency due to SIMD kernels; rvllm aims at batched throughput. No numbers. | O |

## Benchmark methodology problems observed (cross-source)
- Metal timing without queue sync gives misleading latencies (Candle #2659 maintainer comment).
- Different kernel selection per batch shape changes both speed and numerics (#1, #2, #5) - results at batch 1 do not extrapolate.
- Silent fallback invalidated a cross-device result (#17); always confirm which backend actually ran.
- Vendor benchmarks pick configs favourable to themselves (#18, #19, #20): single machine, own baselines, greedy decoding.
- MTP/speculative results flip sign by model and chip (#10, #11).
- Secondary aggregator pages (markaicode, craftrigs, promptquorum etc.) appeared in results; treated as non-authoritative and not used for numbers.

## Not found / gaps
- No Reddit/HN threads found on KV-cache allocation overhead specifically, or Metal-specific prefix-cache misses beyond the llama.cpp reports above.
- No independent reproduction of any batching-regression claim.
- r/rust discussions on Candle Metal not retrieved.
