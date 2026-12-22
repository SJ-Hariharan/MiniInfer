# COMPETITIVE_ANALYSIS (delta to docs/competitive-analysis.md and archive/reports/research/phase3-upstream.md; those remain the base)
Updates from s27 + this session's agents (evidence grades in RESEARCH_DATABASE):
- llama.cpp f16 decode: parity at 4K, 0.84x at 64K (8B). Same-session ladders, 5 reps. llama.cpp made no Turing decode-attention change Sep-Dec 2026 (agent-reported).
- llama.cpp quantised-KV decode is slow on T4 (3.10 tok/s at 128K vs MI int8 8.99, n=3): MI advantage real in these runs; baseline is the nearest format (q8_0), `-fa 1`, never profiled.
- llama-server multi-session: no cross-slot prefix sharing (not found upstream); `kvu` exhaustion killed all requests before PR #33562 (merged 2026-12-18, unverified). KVCacheX 1.4-1.64x vs np-fit; sequential repeated-context llama.cpp is 1.27x faster.
- Prior art for prefix sharing: SGLang RadixAttention, vLLM APC, LMCache. Our differentiation is context (small Rust engine, T4, fixed VRAM), not the idea.
- Not done: source-level archaeology of vLLM/SGLang/TRT-LLM/FlashInfer/MLC/ExLlama/KTransformers/Candle beyond the Phase III survey.

Durability risks: (a) int8 decode advantage mechanism = GQA-packed quantized-KV attention; fork PR professorpalmer/llama.cpp-ada-ternary#1 (attn-04) adds exactly that to llama.cpp's vec FA; if upstream follows, the gap closes. (b) Prefix sharing is prior art in vLLM/SGLang; whether either runs this 8B workload on a T4 within 15 GB has not been checked (if yes, it is the right competitor arm).
