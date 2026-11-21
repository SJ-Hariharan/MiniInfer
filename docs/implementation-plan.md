# Implementation plan and status

Status as of 2026-11-21. "Done" means built, tested and measured on the M1 8 GB machine;
see experiment-log.md for the numbers.

| phase | content | status |
|---|---|---|
| 0 | environment audit, research (papers, engines, discussions), architecture | done: research-audit.md, competitor-analysis.md, research-papers.md, architecture.md |
| 1 | GGUF loading + validation, tokenizer, Llama forward pass, greedy generation, incremental KV cache, CLI with streaming and timings | done |
| 2 | correctness: unit tests for RMSNorm, RoPE, softmax/mask, GQA, cache append/limits/isolation; model tests (incremental vs uncached, chunked prefill, cache implementations, prefix reuse, EOS, context limit, Candle reference, f16 KV); llama.cpp text comparison | done; exact only in f32-weight mode (see known-limitations.md) |
| 3 | benchmark harness (warm-up, repeated runs, median/p90, JSON with host/model/settings), context scaling, prefix reuse | done |
| 4 | Metal feasibility | done: correct and benchmarked; row-major K on Metal |
| 5 | profile-driven optimisation | done: P-core threads (+57% decode), transposed K (+29%/+76% at 1984 tokens vs row-K/concat), load-time warm-up; rejected: row-alignment padding, f16 KV on CPU |
| 6 | KVCacheX optional adapter + evaluation | done: kvcachex-evaluation.md |
| 7 | cross-hardware script (owner consent, local only) | script written; **waiting for participants** (no other machine has run it; see docs/benchmarking-with-friends.md) |
| 8 | documentation | done |
| 5b | fused Metal SDPA decode (E13, E13b) | on `exp/metal-sdpa-decode`: correct; process-level A/B inconclusive, paired in-process A/B meets the bar (+11.4% at 1024, +21.0% at 1984); now the Metal decode default |
| 5c | fused Metal SDPA prefill (E14, E14b) | on `exp/metal-sdpa-prefill`: correct (`tests/metal_prefill.rs`); paired in-process A/B meets the bar (1.13x / 1.94x / 2.33x / 2.91x at 64 / 512 / 1024 / 1984 tokens); now the Metal prefill default; refreshed 6-round Metal comparison vs llama.cpp (E14b) |

## Why this order
Correctness before speed: the forward pass was validated against an independent
implementation (Candle's `quantized_llama`) and MiniInfer's own uncached path before any
optimisation. Every optimisation was profiled first (attn_bench, mem_phases) and then
measured end to end, interleaved against the previous version.

## Next engineering tasks (in priority order)
1. **Fused attention for long contexts.** Metal decode and prefill: done. Decode uses Candle's
   fused `sdpa` (E13, E13b: +4.9% / +11.4% / +17.0% / +21.0% at 64 / 1024 / 1500 / 1984 tokens in
   a paired in-process A/B). Prefill uses `sdpa_full` (E14: 1.13x / 1.94x / 2.33x / 2.91x at 64 /
   512 / 1024 / 1984 tokens in a paired in-process A/B; Metal prefill is 906-950 tok/s from 128 to
   1984 in the slower GPU state, E14b). Candle 0.11.1's in-kernel causal path is wrong on some
   shapes; MiniInfer uses an explicit expanded mask there (E14). Matmul stays selectable and is the
   fallback for both. Remaining: CPU decode attention at long context (unchanged); optionally report
   the Candle `kb_lim` clamp bug upstream; f16 KV fused prefill speed is not measured (correctness
   only).
2. **Weight memory on CPU.** Investigated (E15): **deferred, needs an upstream Candle change.**
   Candle 0.11.1 and current `main` keep the original and the repacked blocks in private fields
   with no switch or API to drop either, and the embedding lookup still reads the original. The
   precise proposal (pack at load and serve embedding/dequantize from one layout) is written in
   E15; filing it upstream needs the owner's approval.
3. **Quality evaluation.** Done (E17): `mininfer perplexity` reproduces `llama-perplexity`;
   MiniInfer agrees with llama.cpp to <= 0.10% (CPU) and <= 0.004% (Metal) on Q8_0 and Q4_K_M;
   f16 vs f32 KV within 0.13%. Limited to a project-docs corpus and n_ctx 512; a standard corpus
   (e.g. wikitext-2) would need a download the owner has not requested.
4. **Second model.** Done in the form available locally (E16): a Q4_K_M requantization of the Q8_0
   file exercises Q4_K/Q6_K (32 tensors) plus Q5_0 fallbacks; all CPU and Metal correctness suites
   pass on it. Not done: a second *architecture or model family* (would need a download), and making
   Q5_0 fast (Candle has no repacked Q5_0 CPU kernel; MiniInfer is ~5x slower on CPU there than on
   Q8_0 and well behind llama.cpp on this file).
5. **Cross-hardware runs**: waiting for willing participants (docs/benchmarking-with-friends.md).
   No results from other machines exist yet.
6. Ollama and LM Studio comparisons: deferred (conditional on the owner; not needed for the
   llama.cpp comparison on the same GGUF).

**Next priority:** results from other machines (item 5); then, if wanted, the upstream Candle proposal from E15 and a second model family.
