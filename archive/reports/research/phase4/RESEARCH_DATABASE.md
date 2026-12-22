# RESEARCH_DATABASE (all three research agents reported)

Agent-reported (Haiku) items; primary pages not independently re-read by orchestrator. No item verified on T4 by an independent party. No sm_75 decode-attention kernel >80% of peak bandwidth found anywhere (best T4 figure ~23%, derived).

| id | technique | date | evidence class | sm_75 | status |
|---|---|---|---|---|---|
| kvq-01 | SAW-INT4: token-wise INT4 KV + block-diagonal Hadamard rotation, fused rotate-quantize for paged KV | 2026-04-21 | paper-reported only (abstract read) | unknown | unverified; no code found |
| kvq-02 | KVLinC: Hadamard-rotated V + learned linear correction for quantized K (2-bit) | 2025-10 | paper-reported only | unknown | reject for now |
| kvq-03 | TurboQuant: random rotation + scalar quant + QJL correction | 2025-04 (ICLR 2026) | paper-reported only (not fetched in full) | unknown | read paper before ranking |
| kvq-04 | AmesianX/TurboQuant llama.cpp fork (CUDA dequant/MMVQ/fattn) | 2026 | public implementation, author-reported numbers, no independent repro | not targeted | source to inspect |
| kvq-05 | fused-turboquant 0.1.0 (Triton encode/decode) | 2026-03-31 | public implementation, author-reported | Triton on Turing unverified | reject: slower, wrong stack |
| kvq-06 | turbo-attn 0.1.1 | ? | anecdotal/unverified (search snippet; page failed to load) | - | reject: unverified |
| kvq-07 | llama.cpp issue #24485: quantized-KV FA needs -DGGML_CUDA_FA_ALL_QUANTS=ON or falls back to CPU attention | 2026-06-11 (closed not planned 2026-07-26) | single reporter, not reproduced | to verify in build log | LOW priority: archive/reports/research/phase3-upstream.md 1.2 already shows q8_0-q8_0 FA vec kernel is in the default build (GGML_CUDA_FA_QUANTS default list); only mixed K/V pairs are gated. Not applicable to our K=V=q8_0 baseline. |
| kvq-08 | Sparse Frontier eval framework (SnapKV, Ada-SnapKV, TOVA, Quest) | 2025-04 / ACL 2026 Findings | public implementation | not a kernel | P3 |
| kvq-09 | RocketKV: SnapKV-style eviction then top-k selection | 2025-02 | paper-reported only | - | P3 |
| kvq-10 | InnerQ: group-wise inner-dim KV quant, fused CUDA kernels on Jetson (sm_87) | 2026-02 | anecdotal (search snippet) | unknown | read paper |
| kvq-11 | Open-TQ-Metal: fused int4 attention on Apple Metal | 2026-04 | anecdotal (snippet) | N/A | not applicable to T4 |
| kvq-12 | Hurwitz Quaternion Multiplicative Quantization (Triton fused attention) | unverified | anecdotal (snippet) | - | reject |
| attn-01 | llama.cpp PR #32521 reduce FA latency in decode | 2026-11-18 (draft, unmerged) | partial independent: P40 comment shows no gain | not Turing-specific; small | ignore |
| attn-02 | llama.cpp PR #29152 tune FA for Gemma 4 (Ampere+) | 2026-09-20 merged | public implementation | none (Ampere+ only) | ignore; llama-tq claim that it fixes Turing spills is NOT supported by the PR |
| attn-03 | llama.cpp issue #28760 sm_75 uses Ampere mmq config table | 2026-09-11 (closed not planned) | single reporter | weights path, not attention | note only: our llama.cpp baseline may be under-tuned on Turing mmq; direction favours llama.cpp being improvable |
| attn-04 | GQA head packing in vec FA kernel for quantized KV (fork PR) | 2026-09-29 open; review requested changes 2026-11-29 | public implementation, author-reported, confounded | untested on sm_75 | read source; concerns: register spills at wider packing |
| attn-05 | vibevoice.c PR#31 fa2 decode with GQA group on CUDA cores; flashinfer tensor-core decode | 2026-09-19 | public implementation, author-reported | claimed, only PTX-JIT on sm_86; not run on Turing | reference only |
| attn-06 | kvasir PR#12 flash-decoding: block per (kv head, split), 4 q heads share K/V, 16B loads, register prefetch, merge in last block | 2026-11-23 merged | public implementation, author-reported | decode path uses plain loads so portable; unmeasured on T4 | MOST RELEVANT: same design as MiniInfer's (E36/E53/E55), already ~77% of peak on Ada -> design is not the differentiator; tuning/T4 specifics are. Read source for the last-block merge (saves the combine launch: ours costs ~0.62 ms/token) |
| attn-07 | Triton split-KV flash-decoding validated on T4 | 2026 | public implementation; orchestrator-agent derived ~73 GB/s (~23% peak), assumes no GQA | yes | reject: low bandwidth, wrong stack |
| attn-08 | Triton GQA-aware paged decode attention | 2026-11-12 merged | public implementation, derived | not shown | reference: GQA-aware decode reaches ~75% on Ampere |
| attn-09 | attention-lab: Triton on T4 regression (Triton 3.8 ~4% vs 3.2 ~27-29% peak; tl.dot -> scalar FMA on sm_75) | 2026-11-21 | anecdotal (README, unverified; cites Triton PR #5066 not checked) | yes | implication: Triton is a poor path on T4; keep hand-written CUDA |
| attn-10 | llama-tq fork changelog: Turing (2x RTX 2060) GQA decode kernel claims, Qwen3-4B 32k 38.9->46.0 t/s; q8_0 decode +6% at 8k | 2026-10 | anecdotal (fork changelog) | Turing | unverified; one internal inconsistency found (cites #29152 wrongly) |
| sp-01 | llama.cpp PR #33562: pause+recompute request when unified KV is full (--kv-unified-preempt, default on) | opened 2026-12-02, merged 2026-12-18 (a537382) per PR page | agent read PR page only; diff not checked | n/a | ACTION: rerun kvu/kvu-ram arms on a build containing it. Before it (PR #16736 behaviour): exhaustion terminates all active slots = matches our all-requests-failed result |
| sp-02 | llama.cpp has no cross-slot physical prefix sharing (only same-slot prefix match + host-RAM prompt cache #16391) | 2025-2026 | agent searched PRs/discussions; not found (absence of evidence) | n/a | supports KVCacheX differentiator hypothesis (unverified absence) |
| sp-03 | SGLang RadixAttention / vLLM APC / LMCache | 2023-2025 | paper-reported only | not targeted | prior art: prefix sharing is not novel; KVCacheX's niche = small Rust engine on cheap GPUs |

Full fields: RESEARCH_DATABASE.json.