# Phase IV architecture decisions

## AD-1 (2026-12-21) Batched paged decode lives in KVCacheX, planned once per step

**Decision.** KVCacheX's `kvx-paged-attention` gets a separate `batch` module (`BatchDecoder`) with
its own NVRTC module (`kernel_batch.cu`): a device-resident plan
`[indptr | lens | wpos | pages]` (one u32 buffer, one H2D copy per scheduler step), a batched write
kernel (f32 copy / f16 RNE / int8 absmax-token-head, bit-identical to the single-sequence write
path) and a batched split-K decode kernel (one launch per layer for all sequences, plus a combine
when split). The single-sequence `PagedAttention` is unchanged and remains the oracle.

**Why here.** KVCacheX owns block tables and pool layout; the plan is a view of its state. MiniInfer
keeps model execution and only decides *when* a batch is eligible (`KvxBatch::try_begin`).

**Plan validity.** Copy-on-write happens in `append_tokens` (MiniInfer's `begin_step`), *before* the
plan is built, so page membership cannot change during the step's layers. `BatchDecoder` bumps a
generation per upload; MiniInfer's `CudaPaged::batch_layer` rejects a stale generation or a sequence
count mismatch; KVCacheX re-checks every write slot each layer (`device_batch_write_target`, O(B),
no allocation).

**Eligibility / fallback.** All caches are KVCacheX sequences of one CUDA pool, none gather-only,
head_dim ∈ {64, 128, 256}, the pool's `batched` flag on (`MININFER_KVX_BATCH=on`, or the bench arms
`kvcachex-batch` / `kvcachex-noshare-batch`). Anything else → the per-sequence loop. Default **off**
until a GPU A/B and the correctness tests pass.

**Rejected alternatives.** (a) Cache one device table per sequence in `PagedAttention` (fixes B1, not
B2's launch count). (b) FlashInfer-style dependency (Python/C++ toolchain, no sm_75 guarantee for all
paths, licence/integration cost). (c) Fusing write+attend into one kernel (saves one launch/layer;
deferred until profiling shows launches still matter).

## AD-2 (2026-12-21) Native llama.cpp sharing arm is engine-level, C API, same token workloads

`scripts/eng/llama_shared.cpp` (unified KV, `llama_memory_seq_cp` from a prefix holder sequence,
continuous admission, greedy, EOS ignored). Compared with MiniInfer's engine-level concurrent bench
(category "strict engine comparison" where model/weights match; KV formats: f16 vs f16, int8 vs q8_0
= nearest-format category). llama-server rows stay a separate server-level category.

## AD-3 (2026-12-21) Dependency integrity

* MiniInfer's Cargo.toml pins KVCacheX by full SHA; `KVCACHEX_REV` in main.rs must match (unit test).
* `gpu_session.sh` now defaults `--kvx-ref` to that SHA (the old default `kvx/release-v0.2` was not
  the linked revision).
* Development builds use a command-line `--config patch...path=` override (never committed); every
  GPU run uses a pushed SHA with no override, and records it.
* c949b89 → 6064bdb changed nothing MiniInfer links (only kvx-format-bench, the CPU reference and
  validation scripts): the Phase III pin gap was cosmetic.
