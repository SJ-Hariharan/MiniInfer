# MiniInfer + KVCacheX release plan (v0.2)

Owner: lead engineer (Claude), started 2026-12-08. Revised as evidence arrives; the log of what
changed and why is at the end. The companion plan in KVCacheX (`RELEASE_PLAN.md` there) covers only
KVCacheX-internal items and points here for shared priorities.

## 1. What the products are (and are not)

**KVCacheX**: an embeddable, dependency-free, safe-Rust KV-cache manager for Rust inference
engines. It is the reusable piece that engines otherwise rebuild inside themselves (mistral.rs,
candle-vllm and vLLM each own a private block manager). The reasons to choose it:
- exact prefix sharing: every reused block is verified token by token, so a hash collision can
  never hand one request another request's KV (vLLM documents its non-cryptographic hash as a
  theoretical collision risk and recommends SHA-256 for multi-tenant use);
- isolation by construction: reuse is scoped by `ModelIdentity` + `RequestIdentity` (tenant,
  adapter, salt) in every block, not only the first; this is the defence the KV-cache timing
  side-channel papers (Song et al. 2024 "Early Bird", SafeKV 2025) call for;
- copy-on-write forks, failure-atomic admission, bounded host offload, exact byte accounting;
- CPU attention that reads K/V blocks in place (`read_runs`), so paging costs nothing on the CPU.
It is **not** an inference engine, a scheduler or a vLLM replacement. GPU storage and kernels are
experimental until the GPU evidence below exists.

**MiniInfer**: a small, readable, correct Rust engine for dense Llama-family GGUF models on one
machine, primarily Apple Silicon (CPU and Metal), with NVIDIA CUDA experimental. Its specific gap:
a single binary with llama.cpp-level numerical agreement, multi-session prefix reuse and
iteration-level batching through KVCacheX, measured honestly against llama.cpp on the same files.
It is **not** a feature competitor to llama.cpp, mistral.rs or vLLM (no MoE, no multimodal, no
quant formats beyond what Candle loads, no tensor parallelism).

## 2. Audit summary (2026-12-08)

| area | state | evidence |
|---|---|---|
| numerics vs llama.cpp | complete | PPL within 0.004-0.11% on 2 models, CPU/Metal/CUDA |
| M1 CPU perf | competitive | decode ahead from 512 tokens; behind at 128 (pre-E27) |
| M1 Metal perf | partly | decode within 10%; prefill 1.29-1.40x slower than llama.cpp |
| CUDA perf (RTX 4070 laptop) | **not competitive** | decode ~90 tok/s flat at every length vs 327-376 |
| Windows CPU perf | **not competitive** | 2-5x slower than llama.cpp, cause unknown |
| KVCacheX in MiniInfer (CPU) | working | paged decode 1.06-1.29x native; prefix reuse in batch engine |
| KVCacheX GPU (storage, kernels, split-K, host tier) | unverified | compiled + CPU emulation only; 2 old T4 runs |
| CUDA quantized test (3.32 > 3.0) | open | likely quantization noise; well-posed test written, not run |
| release hygiene | **blocked** | 37 MiniInfer / 19 KVCacheX commits only on branches; `eng/*` never ran CI; MiniInfer pins a KVCacheX feature-branch commit |
| user-facing API | partial | CLI `run/bench/batch/perplexity`; no stable library doc, no server |

The flat ~90 tok/s CUDA decode at every context length, with 32 layers x ~35 Candle ops per layer,
is the signature of host-side dispatch (launch + allocation) cost, not GPU arithmetic. That is a
hypothesis until the probe below measures it.

## 3. Priorities

**P0 Release integrity (no new features until done)**
1. One integration branch per repo (`eng/release-v0.2`, `kvx/release-v0.2`) with CI green on
   Linux, macOS, Windows and the CUDA compile jobs; draft PRs to `main` (KVCacheX PR #1 superseded).
2. MiniInfer pins a KVCacheX commit that is on origin (done: 38fbc1e, e30eaca, then 93099f3 = `kvx/release-v0.2` head with KVCacheX 0.2.0 on 2026-12-09); at release, a KVCacheX tag. KVCacheX PR #2 must merge first, without squashing, so 93099f3 stays reachable from `main`.
3. All real-model tests pass locally in both numeric modes (CPU + Metal) at the release commit.

**P1 GPU truth (Kaggle T4 now; RTX 4070 laptop later)** via `scripts/kaggle/gpu_session.sh`
1. Correctness: MiniInfer CUDA tests (both modes, incl. the new quantized-noise test F and the
   KVCacheX CUDA tests with reference and split-K kernels); KVCacheX `run_gpu_validation.sh --full`.
2. Distinguish explanations for slow CUDA decode:
   - H1 host dispatch bound -> `decode_forward_ms / decode_ms` near 1, and Llama-3.2-1B (16 layers,
     3x weights) decodes *faster* than SmolLM2-360M (32 layers).
   - H2 kernel bound (slow mmvq / attention) -> forward share low; 1B slower in proportion to bytes.
   - H3 synchronisation inside forward -> forward share high but nsys shows device idle gaps
     at a memcpy/sync.
   Plus llama.cpp on the same T4 and GGUF (fair_bench), so the gap is measured there, not assumed.
3. Decision rule: if H1, reduce launches on the decode path (fused projections, KVCacheX paged
   attention replacing ~10 ops, fused SwiGLU) and evaluate a CUDA-graph decode step (needs static
   shapes: device-side sequence lengths, which the paged layout provides). If H2, fix the kernel.
   Every change is A/B'd on the GPU with tokens checked; losers are reverted and logged.

**P2 Apple Silicon gaps (local, measurable now)**
1. Metal prefill 1.3-1.4x behind llama.cpp: profile per-op time before changing anything.
2. Re-run the like-for-like llama.cpp comparison after E27 (README table predates it).

**P3 Practical use**
1. A documented library API (`Session`, `BatchEngine`) with a runnable example.
2. Only if P0-P2 leave time: a minimal OpenAI-compatible HTTP endpoint over `BatchEngine`, the
   workload where KVCacheX prefix reuse with tenant identity matters. Not before.

**Out of scope for v0.2**: new model families, new quant formats, speculative decoding, fp8,
KVCacheX disk tier, multi-GPU.

## 4. Definition of done for v0.2

- Both release PRs green in CI; every real-model test passes on M1 CPU + Metal in both modes.
- GPU: every MiniInfer and KVCacheX CUDA test run on at least one real NVIDIA GPU with raw logs
  in `results/`; failures either fixed or documented as known limitations with the evidence.
- README performance tables regenerated from raw results at the release commits, each claim
  labelled with hardware, commit, repeat count and spread; CUDA labelled by what was measured.
- No supported path is claimed complete while untested: CUDA stays "experimental" unless its
  tests pass on a GPU and its performance is stated against llama.cpp on that GPU.

## 5. Revision log

- 2026-12-08: plan written. Windows results from "today" were not available on this machine
  (newest Windows data: 2026-12-02, already in `results/raw/windows_*`). Kaggle GPU session queued.
- 2026-12-09/10, Kaggle T4 sessions s1-s13. Results are in `results/raw/kaggle-t4-2026-12-0{8,9}/`
  and in ENGINEERING_LOG E31-E33.
  - CUDA decode:
    - The graph decode, fused projections and the E32 q8r GEMV are now defaults.
    - llama.cpp is 1.10-1.28x faster at decode (1.8-1.9x before).
  - CUDA prefill:
    - E33 fused softmax is the default.
    - llama.cpp is 1.8-3.3x faster at 1024-2048 tokens (2.4-5.5x before). MiniInfer is faster at 128.
  - Tests:
    - All MiniInfer CUDA tests pass in both modes (s12: 13/13).
    - KVCacheX formal GPU record PASS (`93099f3`, results/gpu-validation/tesla-t4-...).
    - The quantized-noise test is resolved: the CUDA quantized path is as accurate as the CPU one.
  - Still open: RTX 4070 re-run on Windows; VRAM 2.9-3.6x llama.cpp's; the M1 Metal prefill gap.
  - Both PRs are to be marked ready. Merge order: KVCacheX #2, then MiniInfer #1. No tags until the
    owner approves.
