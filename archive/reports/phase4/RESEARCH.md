# Phase IV research refresh (2026-12-21)

Builds on archive/reports/research/phase3-upstream.md, docs/competitive-analysis.md and
archive/reports/research/phase4/RESEARCH_DATABASE.md (2026-12-18); only what changes decisions is recorded
here. Sources were read by research agents (web/GitHub); claims marked *unverified* were not
confirmed against source code or a run. Treat everything here as leads until a T4 run says so.

## llama.cpp (baseline engine)
* Tags: both `bNNNNN` builds and semver releases now exist. **v1.2.0** (2026-12-16, commit 7b923e6)
  is 450 commits after our historical pin **b12918** (509468d, 2026-12-01). `b13552` (2026-12-20) is
  the newest build tag seen.
* CUDA FA changes since b12918 (titles/bodies only, Turing applicability *unverified*): #33161
  (constant V load length, unpadded head dims; in v1.2.0), #31234 (q4_0/q8_0 K/V in the tile kernel;
  in v1.2.0 — touches our q8_0 comparison), #33995 (group Q heads for indexed bias on Turing+; after
  v1.2.0). → The "current llama.cpp" arm (H) must be re-measured, not assumed equal to b12918.
* Server: **#32358 "allow shared-prefix prompt across slots"** (2026-12-17) and **#33562** (pause +
  recompute when unified KV is full, 2026-12-18, a537382) are both AFTER v1.2.0. A llama-server built
  at b13552+ may share prefix cells across slots — the strongest server-level baseline for E61.
  Plan: arm I = llama-server at a pinned commit containing both, with `--kv-unified`.
* C API at v1.2.0: `llama_memory_seq_cp(mem, src, dst, p0, p1)` present; `llama_batch_init` and
  `llama_decode` present but DEPRECATED in favour of `llama_batch_ext_*` / `llama_process`. Our
  native harness (scripts/eng/llama_shared.cpp) uses the deprecated calls with
  `-Wno-deprecated-declarations`; it compiles against b12918 headers (syntax check) — re-check at the
  newer pin before the run.
* PR #34075 (sparse FA decode for q4_0 K/V): open, sparse dispatch only; not applicable to dense
  full attention. #33682 (sparse FA for q8_0) likewise sparse. Rejected as a lead (REJECTED_APPROACHES).

## Shared-prefix compute reuse (cascade / Hydragen / bifurcated)
* vLLM V1 (v0.10.0 source): cascade only when common prefix >= 256 tokens AND >= 8 requests (comment:
  "too few queries, probably not worth"), plus a cost model when FlashDecoding is used. Current `main`
  location *unverified*.
* FlashInfer cascade: reported 26–31× on H100 at batch >= 128 and 32K shared prefix; README lists
  sm_75 support "not all features": cascade on sm_75 *unverified*. A later paper (FoldAttention)
  reports FlashInfer's plain paged decode beating its cascade wrapper 2.3–7.9× at its sizes.
* Hydragen: prefix attention as one matrix-matrix product over all queries sharing it; gains "minimal"
  at small batch / short prefix; large at batch 1024. Bifurcated attention: >2.1× at 16 samples,
  context > 8K, MHA 7B (no GQA).
* SGLang decode uses plain paged decode; prefix benefit = RadixAttention KV reuse.
* **Our regime** (B = 4–16, 8K shared prefix, GQA 4, Q4_K_M weights ≈ 4.9 GB): with f16 KV, B = 8
  reads ≈ 8 × 1.07 GB of identical prefix KV per step vs ≈ 4.9 GB of weights — the shared prefix is
  the dominant byte stream, so attending it once has a bandwidth ceiling of roughly 2× per step at
  B = 8 (my arithmetic; ignores suffix KV, merge cost, L2 effects). Worth a bounded experiment AFTER
  batched decode lands. Cheapest first step implemented: sequence-fastest block order in the batched
  kernel (L2 reuse of shared pages, zero extra launches) — `kvx-batch-bench` arm `batched_seqfast`.

## Rust competitors
* **attention.rs** (MIT): Candle kernel library; README claims an SM75 m16n8k8 FP16 flash path
  (*kernel source not read*); paged decode via 2-D block table (num_seqs × max_blocks), one launch per
  batch; f16/bf16/fp8 KV, no int8. Not a serving runtime → not a standalone baseline.
* **xInfer / vLLM.rs** (MIT): continuous batching, prefix caching, CUDA graphs, GGUF Q4_K_M; sm_75
  stated as a build target (drop flashinfer/cutlass features); T4 untested by upstream. Best Rust
  competitor candidate; cargo build with nvcc on the VM (time unknown).
* **mistral.rs** (MIT): PagedAttention + prefix caching on CUDA, GGUF; T4 support unstated; pip wheels
  exist (cheapest smoke test).
* Decision: try mistral.rs (pip) as the cheap Rust smoke test and xInfer as the Rust-native arm, each
  time-boxed to one short Kaggle session; record failures as such.
