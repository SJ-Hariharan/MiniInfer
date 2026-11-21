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
| 7 | cross-hardware script (owner consent, local only) | script written; not yet run on another machine |
| 8 | documentation | done |
| 5b | fused Metal SDPA decode (E13, E13b) | on `exp/metal-sdpa-decode`: correct; process-level A/B inconclusive, paired in-process A/B meets the bar (+11.4% at 1024, +21.0% at 1984); now the Metal decode default |

## Why this order
Correctness before speed: the forward pass was validated against an independent
implementation (Candle's `quantized_llama`) and MiniInfer's own uncached path before any
optimisation. Every optimisation was profiled first (attn_bench, mem_phases) and then
measured end to end, interleaved against the previous version.

## Next engineering tasks (in priority order)
1. **Fused attention for long contexts.** Metal decode: done. Candle's fused `sdpa` is the Metal
   decode default (E13, E13b: +4.9% / +11.4% / +17.0% / +21.0% at 64 / 1024 / 1500 / 1984 tokens in
   a paired in-process A/B; matmul stays selectable and is the fallback). Next: Metal prefill
   (333 tok/s at 1984), where Candle's `sdpa_full` path (q_seq > 1, needs a matching-dtype mask of
   shape (1, heads, s, L)) is the candidate; measure it with the same paired method. CPU decode at
   long context is unchanged.
2. **Weight memory on CPU.** Propose upstream to Candle: drop the original blocks after
   repacking, or repack at load time. This would save ~312 MiB (roughly a third of peak RSS).
3. **Quality evaluation.** Perplexity on a fixed text for f32 vs f16 KV, and against
   llama.cpp's `llama-perplexity` on the same file.
4. **Second model.** A Q4_K_M Llama GGUF, to exercise K-quants and their repacking.
5. **Cross-hardware runs** with owner consent (scripts/cross_hardware_bench.sh).
6. Ollama and LM Studio comparisons, if the user approves starting/installing them.
