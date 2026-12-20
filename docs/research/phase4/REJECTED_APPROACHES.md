# REJECTED_APPROACHES (this session; reasons are evidence-based and revisable)
- Triton attention kernels on T4: reported tl.dot lowering to scalar FMA on sm_75, T4 split-KV Triton example ~23% of peak (derived); our stack is Rust+NVRTC. (attn-07, attn-09; claims partly unverified)
- fused-turboquant: Triton/Python; its own 4-bit decode is slower than fp16 (2.8 vs 3.9 tok/s, GB10). (kvq-05)
- KVLinC: needs trained correction adapters. (kvq-02)  turbo-attn / Hurwitz quaternion quant: unverified or slow prefill. (kvq-06, kvq-12)
- Anything needing cp.async / bf16 / fp8 / sm_80+ (already voided in Phase III errata #9). Open-TQ-Metal: Apple only.
- Importing llama-tq / fork changelog claims: self-reported, one internal inconsistency found (cites #29152 for a Turing fix the PR does not make).
- Rewriting the attention kernel before a same-method profile exists (Opus advisor's and my own reading of the evidence: the nsys comparison was invalid).
