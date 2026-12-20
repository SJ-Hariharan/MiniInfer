# Phase IV objectives and acceptance criteria

Specialization: many requests over one long shared context on one cheap GPU (Tesla T4, sm_75,
15 GB, 320 GB/s). Model of record: Llama-3.1-8B-Instruct Q4_K_M (GGUF), f16 or int8 KV.
Everything else (1B, SmolLM2) is a correctness/coverage model, not a performance claim.

| P | objective | acceptance (fixed before measuring) | status |
|---|---|---|---|
| P0 | correctness, dependency integrity, benchmark validity | MiniInfer pins KVCacheX by SHA that contains every linked change; CI green on both repos; every GPU claim has a raw record + sha256 + run id; no tolerance loosened | in progress |
| P1 | batched paged attention (one plan upload, one write + one decode launch per layer for the whole batch) | `batch_gpu` all pass; MiniInfer `cuda_kvcachex_batched_decode_matches_per_sequence` passes in both `CANDLE_DEQUANTIZE_ALL` modes; batched tokens == per-seq tokens (exact in f32; near-tie policy otherwise); adopt as default only if batched makespan <= per-seq at every session count (paired rounds) | GPU pending (s29) |
| P2 | quantized (int8) concurrent KV | paged-int8 quality measured against contiguous int8 (sink-protected) and f16 (ppl + top-1 agreement on 8B 32K); concurrent A/B vs f16 at the same budget; sink protection decided from numbers | implemented in batch engine; GPU pending |
| P3 | native llama.cpp prefix-sharing comparison | arm J (C API, `llama_memory_seq_cp`, unified KV) runs the same workload file as MiniInfer; current llama.cpp (b13552+, contains #32358/#33562) server arm measured | harness done; GPU pending |
| P4 | long-context f16/int8 decode | B5 gap attributed with same-method evidence before any kernel rewrite | open |
| P5 | shared-prefix compute reuse, cache-aware scheduling | bounded experiment: seq-fastest block order (L2) first; cascade only if the bandwidth ceiling (~2x at B=8) justifies it after P1 | seq-fastest implemented; GPU pending |
| P6 | productization, independent audit, release evidence | RELEASE_CHECKLIST all checked or explicitly waived with reason; independent adversarial review; FINAL_REPORT with maturity scores | pending |

Non-goals: new model families, sm_80+ features (cp.async, bf16, fp8), Triton, paid compute, merging
or tagging without the owner's authorization.

Budget: Colab <= 140 CU (hard), keep >= 20 CU reserve until final validation; Kaggle quota first.
