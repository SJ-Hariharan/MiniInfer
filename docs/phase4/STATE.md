# Phase IV — durable state (read this first after any interruption)

Last updated: 2026-12-21. Supersedes docs/research/phase4/STATE.md (2026-12-18; its claims "no Rust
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
* **s29** (Kaggle commit, notebook38ab00bb85 v6, run 385660123, started 2026-12-21 02:04 IST):
  stages env,setup,build,kvxbatch,test,sharedpfx; SESSION_BUDGET 25200 s; SHAREDPFX_SESSIONS=8,16,
  CONTROL=8, ROUNDS=3, KVXBATCH_ROUNDS=5. Artifacts → results/raw/kaggle-t4-2026-12-21/s29/.
* **s30** (Kaggle commit, v7, run 385667029, started 02:31 IST, parallel): stages
  env,setup,build,lcppl,nsys,sharedpfx at 0e96f8e; LCPPL_RUNS 32K f16/int8 contiguous + kvcachex,
  NSYS_MODEL=8b NSYS_PROMPTS="4096 32768", LLAMA_TAG=b13552, SHAREDPFX_ARMS="mi:kvcachex ll:kvu
  ll:np-fit nv:native-share xi:xinfer", sessions 8, no control, 2 rounds.

## Compute
0 Colab units; Kaggle: s29 and s30 running (COMPUTE_LEDGER.md).

## Exact next actions
See NEXT_ACTIONS.md.

## Resume
```
cd ~/Desktop/claude/mininfer-hyg && git status --short && git log --oneline -5 && cat docs/phase4/STATE.md docs/phase4/NEXT_ACTIONS.md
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
