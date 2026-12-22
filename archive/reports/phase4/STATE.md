# Phase IV — durable state (read this first after any interruption)

Last updated: 2026-12-21. Supersedes archive/reports/research/phase4/STATE.md (2026-12-18; its claims "no Rust
toolchain" and "head 091f3cd" are stale: toolchain 1.99.1 is installed, heads are below).

## Objective (short)
Make MiniInfer + KVCacheX a measurable, reproducible specialist for many requests over one long
shared context on a cheap GPU (T4), closing the concurrent execution gap first (P1: batched paged
attention), then quantized concurrent KV (P2), a native llama.cpp sharing comparison (P3), and the
long-context f16 decode gap (P4). Priorities and rules: the Phase IV brief; decisions:
ARCHITECTURE_DECISIONS.md; open bottlenecks: BOTTLENECKS.md.

## Heads
| repo | worktree | branch | base | state |
|---|---|---|---|---|
| MiniInfer | ~/Desktop/claude/mininfer-hyg | `eng/v0.6-phase4` | 007fc67 (`eng/v0.5-phase3`) | see `git log` |
| KVCacheX | ~/Desktop/claude/kvcachex-v03 | `kvx/v0.4-batched` | dd500d6 (`kvx/v0.3-kv-formats`) | see `git log` |

MiniInfer pins KVCacheX by SHA in Cargo.toml (+ `KVCACHEX_REV` in src/main.rs). Phase III pinned
c949b89; c949b89 → 6064bdb changed no linked code. Phase IV re-pins to the `kvx/v0.4-batched` head.

## Done so far (2026-12-21)
* Orientation; pin audit (cosmetic gap); `gpu_session.sh` `--kvx-ref` default = Cargo.toml pin.
* P4-E63 batched paged decode: KVCacheX `batch.rs` + `kernel_batch.cu` + `emu/emu_batch.cpp` +
  `tests/batch_gpu.rs` + `kvx-batch-bench`; KVCacheX core `device_batch_write_target`; MiniInfer
  `KvxBatch` in `forward_decode_batch` (opt-in), counters, GPU test
  `cuda_kvcachex_batched_decode_matches_per_sequence`.
* P4-E64 int8 in the batch engine (KVCacheX CUDA pools).
* P4-E65 native llama.cpp explicit-sharing harness + `shared_prefix.py native`.
* sharedpfx: control first, `SHAREDPFX_CONTROL_ONLY`, `SHAREDPFX_ARMS`, `SHAREDPFX_KV`, batched and
  native arms by default; new stage `kvxbatch`.

## Verified locally (no GPU)
* KVCacheX paged-attention: unit tests 12/12, clippy (standalone, gpu-tests, all targets) clean, fmt.
* Batched kernels under CPU emulation (emu_batch): every case vs f64 reference and vs the
  single-sequence split-K kernel — see EXPERIMENT_REGISTRY.jsonl for the run result.
* MiniInfer: clippy `-D warnings` clean for `kvcachex-cuda` (stand-in nvcc type-check) and
  `kvcachex` (CPU); CPU test suite passes with the local KVCacheX override.

## NOT verified (GPU pending)
Everything that runs a kernel on a GPU: batch_gpu tests, MiniInfer CUDA tests incl. the new one,
kvx-batch-bench, concurrent A/B, native llama.cpp arm, int8 concurrent quality.

## Blockers
None. User signed in to Kaggle in the browser pane (2026-12-21).

## GPU runs
* **s29** (run 385660123): ended "Canceled by request" after 19149 s; I did not issue the cancel. Recovered:
  * kvxbatch ×1.8–2.5 attention-only (f16, 8K)
  * cuda tests 24/24 in the default pass; reference-mode test bug fixed; dequantized-mode OOMs and a hang are open (s31 dbg)
  * sharedpfx: batched faster than per-seq in every paired round (shared-8 ×1.33, distinct-8 ×1.07, shared-16 ×1.48 with 1 round)
  * results/raw/kaggle-t4-2026-12-21/s29/README.md
* **s30** (run 385667029, 7101 s, success; B5 against llama.cpp still OPEN):
  * paged int8 at 8B 32K is fine, so sink protection is not needed
  * MiniInfer GEMV growth with context attributed to the power-cap SM clock
  * llama.cpp b13552 `kvu` is ×1.90 faster than MI per-seq on shared-8, and about ×1.39 faster than MI batched (s29, cross-session)
  * native and xInfer arms broken (fixed in 654bf93)
  * results/raw/kaggle-t4-2026-12-21/s30/README.md
* **s31** (run 386006657, 6092 s, success):
  * Paired same-session results at 8 / 16 sessions: MI batched is ×1.40 / ×1.53 slower than llama.cpp b13552; native C-API sharing ≈ `kvu`.
  * dbg: the s29 hang did not recur, and the s29 OOMs are tests sharing one process (one test alone peaks at 14.8 GB).
  * **Remaining failure:** with dequantization on, the f16 pool's batched-vs-per-seq gap is 2.96e-3 against a 1e-3 bound (f32: 2.8e-5). Diagnostics added in 6e53ae5.
  * results/raw/kaggle-t4-2026-12-21/s31/README.md
* **s32** (run 386056504, 5060 s, success; results/raw/kaggle-t4-2026-12-21/s32/README.md):
  * f16 gap diagnosed. In dequantized mode, f16 K/V storage moves the logits 0.5–1.7e-2 on both paths. The batched-vs-per-seq gap (1.5–4.5e-3) is 10–41% of that, and the batched path is no farther from the f32 result (ratio 0.90–1.19). It is rounding amplification, not a kernel defect. The 1e-3 bound is unchanged and fails; changing the criterion is the owner's decision.
  * shared-8 repeat: MI batched ×1.35 slower than llama `kvu`.
  * xInfer cannot admit the workload: it caps each request at pool / max-num-seqs = 4456 tokens.

## Compute
0 Colab units. Kaggle: 10.39 GPU-h (s29–s32); nothing running (COMPUTE_LEDGER.md).

## Exact next actions
See NEXT_ACTIONS.md.

## Resume
```
cd ~/Desktop/claude/mininfer-hyg && git status --short && git log --oneline -5 && cat archive/reports/phase4/STATE.md archive/reports/phase4/NEXT_ACTIONS.md
cd ~/Desktop/claude/kvcachex-v03 && git status --short && git log --oneline -5
```
Local dev build against the unpushed KVCacheX tree (never commit the override):
```
source ./env.sh; export CARGO_HOME=~/Desktop/claude/mininfer/.cargo-home
P1='patch."https://github.com/SJ-Hariharan/KVCacheX".kvcachex.path="../kvcachex-v03/crates/kvcachex"'
P2='patch."https://github.com/SJ-Hariharan/KVCacheX".kvx-paged-attention.path="../kvcachex-v03/integrations/candle/paged-attention"'
PATH=~/Desktop/claude/kvcachex-v03/.fake-cuda/bin:$PATH CUDA_COMPUTE_CAP=75 CUDA_ROOT=$TMPDIR/cudaroot \
  CARGO_TARGET_DIR=~/Desktop/claude/mininfer/target/cuda-check cargo clippy --offline --features kvcachex-cuda --all-targets --config "$P1" --config "$P2"
```
