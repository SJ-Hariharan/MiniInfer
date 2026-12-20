# Rejected approaches (Phase IV; carries docs/research/phase4/REJECTED_APPROACHES.md forward)

Each entry: what, why (evidence), what would reopen it.

* **Triton kernels on T4** — tl.dot lowers to scalar FMA on sm_75 (R); stack is Rust + NVRTC.
  Reopen: never for this target.
* **sm_80+ features** (cp.async, bf16, fp8, wgmma) — T4 is sm_75. Reopen: a second GPU target.
* **fused-turboquant, KVLinC, turbo-attn, Hurwitz quaternion KV quant** — Python/Triton, trained
  adapters, or slower than fp16 decode in their own numbers. Reopen: a peer-reviewed sm_75 result.
* **llama.cpp sparse FA PRs (#34075 q4_0, #33682 q8_0)** — sparse dispatch only; our workload is
  dense full attention. Reopen: never for dense decode.
* **Rewriting the split-K attention kernel before a same-method profile** — the s27 nsys comparison
  with llama.cpp was invalid (412 GB/s > 320 GB/s peak). Reopen: B5 profile attributes the gap.
* **Per-request pre-plan inside the per-sequence loop** (upload each sequence's table once per step
  instead of per layer) — halves uploads but keeps B×layers launches; superseded by the batched
  kernel (AD-1). Reopen: if batched decode fails correctness on GPU.
* **Cascade attention as the first P5 step** — at B = 4–16 Hydragen/FlashInfer report minimal or
  negative gains and FlashInfer cascade on sm_75 is unverified; a seq-fastest block order is free
  and tests the same L2 hypothesis. Reopen: seq-fastest shows L2 reuse helps and B ≥ 8 makespan is
  attention-bound.
* **Importing llama-tq / fork changelog claims** — self-reported, internally inconsistent.
* **mistral.rs as the T4 Rust competitor arm** — its own hardware reference sets Ampere (cc 8.0)
  as the minimum and ships no sm_75 CUDA artifacts; a source build on sm_75 is "untested and
  unsupported" by upstream, so a slow or failing result would say nothing fair about mistral.rs.
  Reopen: upstream adds sm_75, or a second (Ampere+) GPU target. xInfer/vLLM.rs remains the Rust arm.
