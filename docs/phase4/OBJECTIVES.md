# Phase IV objectives and acceptance criteria

Specialization: many requests over one long shared context on one cheap GPU (Tesla T4, sm_75,
15 GB, 320 GB/s). Model of record: Llama-3.1-8B-Instruct Q4_K_M (GGUF), f16 or int8 KV.
Everything else (1B, SmolLM2) is a correctness/coverage model, not a performance claim.

| P | objective | acceptance (fixed before measuring) | status |
|---|---|---|---|
| P0 | correctness, dependency integrity, benchmark validity | MiniInfer pins KVCacheX by SHA that contains every linked change; CI green on both repos; every GPU claim has a raw record + sha256 + run id; no tolerance loosened | pin/lock/CI/secret scan done; every claim has run id + record; s30 numbers transcribed (no byte copies) |
| P1 | batched paged attention (one plan upload, one write + one decode launch per layer for the whole batch) | `batch_gpu` all pass; MiniInfer `cuda_kvcachex_batched_decode_matches_per_sequence` passes in both `CANDLE_DEQUANTIZE_ALL` modes; batched tokens == per-seq tokens (exact in f32; near-tie policy otherwise); adopt as default only if batched makespan <= per-seq at every session count (paired rounds) | kernel PASS; makespan criterion MET (14/14 paired rounds, s29); mode-1 tests OPEN, so off by default |
| P2 | quantized (int8) concurrent KV | paged-int8 quality measured against contiguous int8 (sink-protected) and f16 (ppl + top-1 agreement on 8B 32K); concurrent A/B vs f16 at the same budget; sink protection decided from numbers | quality PASS at 8B 32K (no sink protection needed, s30); concurrent int8 A/B not run |
| P3 | native llama.cpp prefix-sharing comparison | arm J (C API, `llama_memory_seq_cp`, unified KV) runs the same workload file as MiniInfer; current llama.cpp (b13552+, contains #32358/#33562) server arm measured | llama-server b13552 measured: ×1.90 faster than MI per-seq (s30); native arm never ran (fixed; s31) |
| P4 | long-context f16/int8 decode | B5 gap attributed with same-method evidence before any kernel rewrite | MI GEMV context growth attributed to the power-cap clock (s30); gap vs llama.cpp OPEN |
| P5 | shared-prefix compute reuse, cache-aware scheduling | bounded experiment: seq-fastest block order (L2) first; cascade only if the bandwidth ceiling (~2x at B=8) justifies it after P1 | seq-fastest REJECTED (×0.69–1.05, s29); cascade deferred |
| P6 | productization, independent audit, release evidence | RELEASE_CHECKLIST all checked or explicitly waived with reason; independent adversarial review; FINAL_REPORT with maturity scores | interim FINAL_REPORT; open: mode-1 tests, bench token policy, final after s31 |

Non-goals: new model families, sm_80+ features (cp.async, bf16, fp8), Triton, paid compute, merging
or tagging without the owner's authorization.

Budget: Colab <= 140 CU (hard), keep >= 20 CU reserve until final validation; Kaggle quota first.
