# OPPORTUNITY_RANKING (draft 1, pre-Opus challenge; scores are prioritisation aids, not measurements)

Rubric /100: benefit 30, compatibility 20, evidence 15, differentiation 15, feasibility 10, correctness/maintainability 10.

| id | candidate | tier | score | est. cost | key risk | status |
|---|---|---|---|---|---|---|
| O1 | Baseline-integrity fixes: correct nsys attention claim and "branching 1.65x" in docs; rerun llama-server `kvu` on a build with preempt (PR #33562); distinct-16 no-prefix control; rerun branching >=5 rounds | P0 | 82 | low (docs + 1 GPU cell) | none; prevents false claims | ready, needs user GPU cell |
| O2 | Attribute then diagnose the long-context f16 decode gap (attention vs GEMV is open): MI nsys at 4K+32K in one session with clocks/power; same-method ncu of both engines, ptxas -v, n_part sweep, then cheapest fix (e.g. merge partials in last block as kvasir PR#12 does, removing the combine launch ~0.62 ms/token) | P0 | 74 | low-med | gap may be smaller than assumed (wall slopes: 1.38x per-position cost) | blocked on GPU profile |
| O3 (FIRST in s28) | Quality evidence for int8 KV at 64K/128K (E62 passkey with decoys, perplexity f16 vs int8, sink on/off) so the 1.6-2.9x decode advantage is a *claimable* feature | P1 | 78 | low (harness exists) | int8 may degrade retrieval; that is a finding | ready, GPU |
| O4 | KVCacheX specialization: shared-prefix concurrent sessions under a fixed KV budget (1.4-1.64x tok/s vs np-fit, 5 reps at 4/8) | P1 | 70 | low-med to harden | llama.cpp could be given more VRAM (8 sessions x 8.6K = 68.6K cells ~ 9 GB KV may fit in 15 GB T4); win at 16 sessions is robust, at 4 smaller; prefix sharing is prior art (SGLang/vLLM) | needs controls (O1) |
| O5 | GQA-packed tensor-core (mma.sync m16n8k8) f16 decode attention | P2 | 55 | high | no public sm_75 evidence it beats vector kernels at batch 1; cannot be validated without T4 | only after O2 says attention is issue/occupancy-bound |
| O6 | INT4 KV with Hadamard rotation (SAW-INT4 style), fused with int8 split-K | P2 | 48 | high | no public code, approximate, quality unknown; sink/outlier handling | prototype quality on CPU first |
| O7 | Persistent-agent cache save/restore + selective recompute using KVCacheX blocks | P3 | 40 | med-high | llama-server already has slot save/restore + host-RAM cache; sequential repctx showed no advantage | defer |
| O8 | Approximate eviction (SnapKV/Quest/H2O) as opt-in mode | P3 | 30 | high | quality risk; not exact | defer |

Not investigated this session (no claim made either way): speculative/prompt-lookup decoding, chunked prefill and continuous batching beyond E61, CPU SIMD / Apple Silicon paths, CUDA graphs beyond the existing decode graph, FlashInfer source archaeology, Dynamo/TensorRT-LLM/MLC/ExLlama/KTransformers internals, GPU MODE / X discussions (no X access used).

Re-rank note (Opus review): O3 first because it gates the strongest claim; also raise 128K int8 ladder from 3 to 5 reps. Rust install deferred until O2 attribution exists.
