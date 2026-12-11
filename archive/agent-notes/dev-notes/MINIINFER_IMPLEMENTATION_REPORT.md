# MiniInfer implementation report: KVCacheX integration

Date: 2026-11-29

Repository: `https://github.com/SJ-Hariharan/MiniInfer`
Work branch: `miniinfer/integrate-kvcachex` (pushed; `main` not modified)
Baseline: `main` at `5c0d5e4` ("Prepare MiniInfer for external benchmark help and publication")
Companion documents: `MINIINFER_INITIAL_AUDIT.md` (audit), `ARCHITECTURE.md`, `GPU_VALIDATION.md`, `BENCHMARKS.md`.

Summary of status:

- CPU path with KVCacheX: implemented, tested, benchmarked on Apple M1.
- Metal path: implemented, tested and benchmarked on Apple M1. KVCacheX is not supported on Metal.
- CUDA path (`kvcachex-cuda`): compiles in CI with nvcc 12.4. It has not been executed on any GPU.
- CUDA runtime: PASS on a Kaggle Tesla T4 (commit 9e081eb) after two FAIL runs that were fixed. See section 12.

---

## 1. Initial project state

### 1.1 Repository

- MiniInfer is a single crate, `mininfer`, providing a library and a binary. Edition 2021, toolchain pinned to 1.99.1 in `rust-toolchain.toml`, `unsafe_code = "deny"`.
- Pinned dependencies: `candle-core` and `candle-nn` `=0.11.1`, `tokenizers` `=0.23.2`, `candle-transformers` `=0.11.1` (dev-dependency, reference test only).
- The baseline repository had 5 commits. `main` equalled `origin/main` at `5c0d5e4`. The working tree was clean.
- Two local branches, `exp/metal-sdpa-decode` and `exp/metal-sdpa-prefill`, were already merged into `main` by fast-forward.
- There was no CI. The `.github/` directory did not exist.
- Cargo features at baseline: `metal`, `cuda` (documented as experimental, never built), `accelerate`, `kvcachex` (optional git dependency pinned to `3ad9f1e`, the KVCacheX `main` branch).

### 1.2 KVCacheX at baseline

- Separate repository `https://github.com/SJ-Hariharan/KVCacheX`, checked out at `d873ebb` on branch `kvx/gpu-validation-release`. That branch corresponds to PR #1, which was not merged. `main` was at `3ad9f1e`; the two differ by 11 commits.
- Workspace crates: `crates/kvcachex` (library, `unsafe` forbidden) and `crates/kvx` (CLI and simulator).
- `integrations/candle` contains `kvcachex-candle` and `kvx-paged-attention`. The latter holds one NVRTC-compiled CUDA kernel that reads K and V through a block table, with a CPU reference in `src/reference.rs`.
- KVCacheX's own notes state that nothing in KVCacheX had been executed on a GPU.

### 1.3 Baseline tests (Apple M1, macOS, run before any change)

| command | result |
|---|---|
| `cargo test --release --offline --locked` | 23 unit tests pass; `tests/model_correctness.rs` 9 tests pass; Metal test files compile and run 0 tests |
| `cargo test --release --offline --locked --features kvcachex` | the same 23 unit and 9 model tests pass; `tests/kvcachex.rs` 2 tests pass: `kvcachex_matches_native_without_reuse`, `kvcachex_prefix_hits_are_exact_and_survive_alternation` |
| Metal tests | not run at baseline |
| CUDA build | not run at baseline |

---

## 2. Actual architecture discovered

### 2.1 Inference path at baseline

1. `model.rs` reads the GGUF header through `gguf_file::Content::read`, validates `LlamaConfig` and the tensor inventory, and loads weights as `QMatMul`. The token embedding stays quantized and is shared with `lm_head` when embeddings are tied.
2. `LlamaModel::forward` takes a single `&mut dyn KvCache`. For each layer it applies RMSNorm, Q/K/V projections, interleaved RoPE (`rope_i`), `cache.append`, attention, output projection, and the SwiGLU MLP.
3. Attention was a dense matmul path with grouped-query attention done without replicating K and V. The query heads of each KV group are reshaped into one matmul. Metal used Candle's fused SDPA kernels when eligible.
4. `generate.rs` implements `Session`: prefix reuse (cache `start_request` or in-session longest common prefix with `truncate`), chunked prefill, the decode loop, and `GenStats`.
5. `sampling.rs` implements greedy argmax (lowest index on ties) and seeded temperature and top-p sampling.

### 2.2 The baseline KVCacheX adapter

The adapter was `src/kvx_adapter.rs`, a single file. It had two modes:

- `mirror` (default): one `PagedKvCache` per session plus a full dense `ContiguousKvCache` of the active sequence. Writes went to both. Attention always read the mirror. KVCacheX served only prefix hits, which were gathered into the mirror once per request.
- `gather`: on every layer and every decode step it called `read_range_into` for all positions, then performed a second copy to re-lay out the data into Candle tensors.

Both modes were CPU-only and `f32`-only. There was no pool shared between sequences, so KVCacheX fork, copy-on-write and cross-sequence sharing were never used. `LlamaModel::forward` had no batched form and there was no scheduler.

---

## 3. Problems confirmed

### 3.1 Audit findings F1 to F10

Severity as assigned in `MINIINFER_INITIAL_AUDIT.md`. Status is as of the final commit on `miniinfer/integrate-kvcachex`.

| ID | Severity | Finding (baseline) | Status |
|---|---|---|---|
| F1 | High | The default KVCacheX mode was a dense mirror. Attention never read KVCacheX blocks; K and V of the active sequence were stored twice. | Fixed. The mirror mode was removed. Attention reads blocks in place (`KvAccess::Paged`, `paged_attention.rs`). |
| F2 | High | Gather mode copied the full sequence twice per layer per decode step. The 60-70 % reduction was quoted from `docs/kvcachex-evaluation.md`, not re-measured. | Fixed for decode: the default decode path reads blocks in place. The gather mode is kept only as the ablation `CacheKind::KvcachexGather`. Prefill still gathers on CPU (section 5.5). Measured gather cost is in section 15. |
| F3 | High | No multi-sequence support: no batched decode, no scheduler, one pool per session. | Fixed. Shared `KvxPool`, `KvxSeq` handles, `forward_decode_batch`, `BatchEngine` (`src/batch.rs`). Limits in section 16. |
| F4 | High | No CUDA path for the KV cache. The adapter rejected non-CPU devices. The `cuda` feature had never been compiled. | Partly fixed. `kvcachex-cuda` code exists and compiles in CI. It has not been run on a GPU (section 11, 12). |
| F5 | Medium | NaN and Inf logits were not detected. `argmax` with `>` returned 0 for a NaN at index 0 and skipped other NaNs. | Fixed. Non-finite logits are rejected with `MiError::Numerical` (`src/sampling.rs`). |
| F6 | Medium | Token ids were not range-checked before the embedding lookup. | Fixed. Ids at or above the vocabulary size are rejected with `MiError::Config` in `LlamaModel::forward` before the lookup. |
| F7 | Low | KVCacheX errors were mapped to `MiError::Config`. `OutOfBlocks` was mapped to `OutOfMemory` only in `start_request`. | Fixed. A single `kvx_err` mapping is used everywhere: `OutOfBlocks` becomes `OutOfMemory`; every other KVCacheX error becomes `MiError::Cache`. |
| F8 | Medium | No CI. | Fixed. GitHub Actions run with 7 jobs (section 8.3). |
| F9 | Medium | In Q8_0 mode the KVCacheX equivalence test accepted any free-running divergence after 8 identical greedy tokens. It did not check for near-ties. | Fixed. The rule was replaced (section 8.4). |
| F10 | Medium | MiniInfer pinned KVCacheX `main` at `3ad9f1e`, which lacks the device-to-device interop and the paged-attention kernel. Those were on an unmerged branch at `d873ebb`. | Mitigated, not closed. MiniInfer now pins `d873ebb`, which is on an unmerged branch. Risk in section 5.6. |

### 3.2 Test bug found during the work

The adapter's unit test comparing paged attention with the gather path used an unseeded random query and an absolute tolerance of 1e-2 on values of magnitude about 1e5. That tolerance is below f32 resolution at that magnitude. The test failed in the f32 pass. It was fixed with a deterministic query and a relative bound of 1e-6. A wrong slot, head or plane shifts values by at least 5e-6 relative, so the bound still detects those errors.

---

## 4. Changes implemented

### 4.1 Cache abstraction (`src/kv_cache.rs`, `src/model.rs`)

- `KvCache::append(layer, k, v)` now returns a `KvAccess`:
  - `KvAccess::Dense(KvView)`: the caller runs the matmul path (or the Metal fused kernel) on dense views.
  - `KvAccess::Paged`: the caller calls `KvCache::attend(layer, q, scale)`, and the cache computes attention in place over its own storage. `attend` takes `q` of shape `(1, n_head, s, head_dim)` with RoPE applied and returns `(1, s, n_head * head_dim)`.
- `KvCache::commit(s)` is called only after every layer succeeded. It checks that every layer appended exactly `s` positions. A failed step leaves `len()` unchanged.
- `start_request(prompt)` is the hook through which a cache with its own prefix index reports how many prompt tokens it already holds.
- `kv_cache::build_cache_with` selects the concrete cache. `model.rs` depends only on the trait.

### 4.2 KVCacheX pool and sequences (`src/kvx_adapter/mod.rs`)

- `KvxPool` wraps one `PagedKvCache` and is shared through `Rc<RefCell<Pool>>`. The adapter is single-threaded and the pool is not `Send`.
- `KvxPool::for_session` sizes the pool as `pool_contexts` full contexts of blocks, so that released prompts stay in the prefix cache.
- `KvxSeq` is one sequence handle. It implements the `KvCache` trait.
- `KvxPool::fork(parent)` creates a child that shares the parent's blocks (copy-on-write on the first append into a shared partial block).
- `KvxPool::new` rejects Metal devices with an explicit error.
- `KvxPool::check_invariants()` calls KVCacheX's structural check. Tests call it after operation sequences.
- Counters (`AdapterCounters`) are reported under `stats_json()["adapter"]`: `paged_attention_calls`, `gather_calls`, `gathered_bytes`, `written_bytes`, `paged_attention_ns`, `gather_ns`, `slot_lookup_ns`.

### 4.3 CPU paged attention (`src/paged_attention.rs`)

- `paged_attention_cpu` computes causal grouped-query attention over a list of borrowed K and V slices, one per position.
- Split-K over 64-position chunks per KV head, with a flash-decoding style partial-softmax merge across chunks, parallelised with rayon across heads and chunks.
- The module has no dependency on KVCacheX. It takes slices, a query and a scale.
- An earlier version used one task per query row. It measured the same in the model (13.3 ms/token against 13.9 ms/token), and the split-K version was kept.

### 4.4 CUDA adapter (`src/kvx_adapter/cuda.rs`, feature `kvcachex-cuda`)

- The KVCacheX `CudaKvStorage` is allocated on Candle's own CUDA stream (`CudaKvStorage::on_stream`). KVCacheX copies and Candle kernels run in stream order. No second stream and no extra synchronisation.
- Writes are device-to-device copies (`write_range_device`) from Candle tensors.
- Attention for prefill and decode uses KVCacheX's `kvx-paged-attention` kernel, compiled with NVRTC when the pool is created and launched on Candle's stream from a Candle `CustomOp1`.
- No K or V crosses PCIe. No dense copy is made.
- Code type-checks and compiles in CI. It has not been executed on a GPU.

### 4.5 Batched decode (`src/model.rs`, `forward_decode_batch`)

- Runs one decode step for `B` independent sequences. Embedding, the projections, the MLP and `lm_head` run once over `B` rows.
- RoPE is applied per row at each sequence's own position. Attention runs per sequence against that sequence's cache, which may be dense or paged.
- All caches are validated before any work starts. If any layer fails, no cache is committed.

### 4.6 BatchEngine (`src/batch.rs`)

- Keeps a request queue and an active set, and runs three steps per iteration: admission, one batched decode step, completion.
- Admission, for a KVCacheX pool, requires the worst-case block count `ceil(min(prompt + max_new, max_ctx) / block_size)` to fit in the pool. Requests that can never fit are rejected at submission.
- Admitted requests run chunked prefill and sample their first token. Finished sequences release their cache immediately.
- This is iteration-level scheduling. Requests join and leave between decode iterations.

### 4.7 Other code changes

- Token-range check in `LlamaModel::forward` (F6).
- Non-finite logit rejection in `src/sampling.rs` returning `MiError::Numerical` (F5).
- `kvx_err` error mapping in the adapter (F7).
- CLI: a `batch` command in `src/main.rs` that runs requests through `BatchEngine`.
- Benchmark scenarios in the `bench` subcommand: `cache-ab` (single sequence, arms compared) and `batch` (concurrent requests).
- `examples/kvx_ops_bench.rs` (requires `kvcachex`): per-layer microbenchmark of write, gather, paged attention and native matmul attention.
- Cargo features: `kvcachex` (git dependency pinned to `d873ebb`), `kvcachex-cuda` (implies `cuda`, `kvcachex`, `kvcachex/cuda-api`, `kvx-paged-attention`). The `kvx-paged-attention` git dependency uses the same revision.
- Test files: see section 7.
- Kaggle validation: `notebooks/kaggle_miniinfer_cuda_validation.ipynb`, `scripts/gpu_validation.py` (runs the CUDA checks on a GPU host), `scripts/make_kaggle_notebook.py` (generates the notebook from the script), `scripts/fetch_model.sh` (downloads the GGUF model and tokenizer into `models/`).
- CI: a GitHub Actions workflow under `.github/workflows/`, added in commit `da06bba` (section 8.3).
- Documentation: `ARCHITECTURE.md`, `GPU_VALIDATION.md`, `CONTRIBUTING.md` (commit `0cf4cf0`); `BENCHMARKS.md` and `README.md` updated with results.
- Removed: the dense mirror mode of the adapter. The gather mode remains only as an ablation.
- KVCacheX itself was not modified. No API change was required (section 5.7).

---

## 5. KVCacheX integration design

### 5.1 Ownership

- KVCacheX owns all cache state: block allocation and reclamation, per-sequence block tables, reference counts, copy-on-write, the exact token-level prefix index with LRU eviction, and the K and V values.
- MiniInfer owns the computation of K and V, the attention arithmetic, and the adapter that translates between the two.
- MiniInfer has no block allocator, no block table and no second copy of cache state when the `kvcachex` feature is enabled.
- `kvx_adapter` never reimplements allocation, block tables, reference counts or the prefix index.

### 5.2 Lifecycle of a `KvxSeq`

1. No KVCacheX sequence exists until one of two things happens.
2. `start_request(prompt)` opens a sequence. KVCacheX matches the prompt against the prefix index. The adapter always recomputes at least the last prompt token, because its logits select the first output token.
3. If `start_request` was not called, the first forward step opens a sequence for that step's tokens. A prefix hit in that case is safe: the stored positions already hold the K and V of the same tokens at the same positions.
4. Per step: `begin_step(tokens)` reserves slots (`append_tokens`), which can copy shared blocks on copy-on-write. `append(layer, k, v)` writes new rows and skips positions already stored. Attention then runs (`attend` for paged, dense views otherwise). `commit(s)` calls `mark_computed`, which makes full blocks visible to later prefix lookups.
5. The sequence is released when the next request starts, on `truncate(0)`, and on drop. Released blocks remain in KVCacheX's LRU as reusable prefix blocks until evicted.
6. KVCacheX sequences cannot be truncated to a non-zero length. Prefix reuse for them goes through `start_request`.

### 5.3 Data movement by step and device

| step | device | where the new K/V go | attention reads | K/V copied |
|---|---|---|---|---|
| append (new rows) | CPU | `write_range`, one copy of the new rows, position-major | n/a | new rows only |
| append (new rows) | CUDA | `write_range_device`, device-to-device | n/a | new rows only, no PCIe |
| decode, `s = 1` (`Kvcachex`) | CPU | blocks | `paged_attention_cpu` over borrowed slices | no |
| prefill, `s > 1` | CPU | blocks | gather into reused host buffer, re-layout, matmul path | yes, O(L) per layer per chunk; counted in `gathered_bytes` |
| any step, `KvcachexGather` | CPU | blocks | gather everything, matmul path | yes, every step |
| prefill and decode | CUDA | device blocks | `kvx-paged-attention` kernel in place | no |
| any step | Metal | n/a (native contiguous cache) | Candle fused SDPA | no |

### 5.4 Error mapping

| source | MiniInfer error | notes |
|---|---|---|
| KVCacheX `OutOfBlocks` | `MiError::OutOfMemory` | atomic: no state change |
| any other KVCacheX error | `MiError::Cache` | cache state inconsistency and other storage errors |
| position at or beyond `max_ctx` | `MiError::ContextFull` | checked before any write |
| non-finite logits | `MiError::Numerical` | rejected before sampling |
| token id at or above vocabulary size | `MiError::Config` | checked before the embedding lookup |
| KVCacheX on Metal | explicit error from `KvxPool::new` | no fallback to another cache or device |
| non-`f32` KV request | `Unsupported` | KVCacheX storage is `f32` only |

KVCacheX documents that a fatal storage error or a failed copy-on-write copy poisons the cache. MiniInfer does not add a recovery path for poisoned caches; the sequence is unusable after such an error.

### 5.5 Why prefill still gathers on CPU

- Prefill runs the matmul path over a gathered dense copy of the sequence, once per chunk per layer.
- This is an intermediate design. Decode attention runs once per generated token and benefits most from in-place reads. Prefill performs O(s·L) work per layer, for which an optimised GEMM was expected to be a better fit than the simple CPU paged kernel.
- That expectation was a design decision and was not measured before the choice was made.
- Measured cost, `cache-ab` on CPU, amortised prefill gather per generated token: 0.08 ms (prompt 128), 0.31 ms (512), 0.98 ms (1024), 3.45 ms (1984).
- Prefill throughput is essentially equal across arms (for example at prompt 1024: 290.4 tok/s native against 284.5 tok/s paged).

### 5.6 CUDA stream sharing and dependency pinning

- Stream sharing: KVCacheX's `CudaKvStorage` is created with `on_stream` on Candle's stream. No cross-stream events are used. This relies on Candle and KVCacheX both issuing work on the same stream in program order. Correctness of this has not been validated on a GPU.
- Dependency pinning: MiniInfer depends on KVCacheX revision `d873ebb7a82cda26e1c75f366011e00ef8ca7d0d` for both `kvcachex` and `kvx-paged-attention`. That commit is the tip of branch `kvx/gpu-validation-release`, which backs KVCacheX PR #1 and is not merged.
- Risk: if that branch were deleted or rewritten before merge, the pinned commit could become unreachable and the build would fail. The fix is to merge (or tag) the PR in KVCacheX so that `d873ebb` stays reachable, and then to repin to the merge commit. The previous pin, `3ad9f1e` on KVCacheX `main`, lacks the `kvx-paged-attention` crate, so it cannot build the CUDA path.

### 5.7 KVCacheX unmodified

- KVCacheX was not modified. No branch was created in KVCacheX. The integration uses only its public API (`PagedKvCache`, `CacheManager`, `BlockPool`, `CpuKvStorage`, `CudaKvStorage`, `kvx-paged-attention`).
- Both projects are licensed MIT OR Apache-2.0. No KVCacheX source was copied into MiniInfer; KVCacheX is a dependency only.

---

## 6. Files added and modified

### 6.1 Added

- `src/paged_attention.rs`: CPU paged attention kernel.
- `src/batch.rs`: `BatchEngine`.
- `src/kvx_adapter/mod.rs`: KVCacheX adapter (replaces `src/kvx_adapter.rs`).
- `src/kvx_adapter/cuda.rs`: CUDA storage and paged-attention adapter (feature `kvcachex-cuda`).
- `src/kvx_adapter/tests.rs`: adapter unit tests.
- `tests/batch.rs`: batched decode and scheduler tests.
- `tests/cuda.rs`: CUDA tests (compiled in CI; not run).
- `examples/kvx_ops_bench.rs`: per-layer microbenchmark.
- `notebooks/kaggle_miniinfer_cuda_validation.ipynb`: Kaggle validation notebook.
- `scripts/gpu_validation.py`: CUDA validation driver for a GPU host.
- `scripts/make_kaggle_notebook.py`: generates the notebook from the driver.
- `scripts/fetch_model.sh`: downloads the GGUF model and tokenizer.
- `scripts/bench_kvcachex_integration.sh`: benchmark driver for the integration benchmarks.
- `.github/workflows/`: CI workflow (added in `da06bba`).
- `ARCHITECTURE.md`, `GPU_VALIDATION.md`, `CONTRIBUTING.md`.
- `MINIINFER_INITIAL_AUDIT.md`, `MINIINFER_IMPLEMENTATION_REPORT.md` (this file).
- `results/raw/kvcachex-integration/20261129-223205/`: raw benchmark output.

### 6.2 Modified

- `src/model.rs`: `KvAccess` use, `forward_decode_batch`, token-range check.
- `src/kv_cache.rs`: `KvAccess`, `attend`, `commit` validation, `start_request` hook, `CacheKind` values for the KVCacheX modes.
- `src/generate.rs`: `Session` integration with `start_request` and `KvAccess`.
- `src/sampling.rs`: non-finite logit rejection.
- `src/main.rs`: `batch` command; `cache-ab` and `batch` bench scenarios.
- `Cargo.toml`, `Cargo.lock`: features `kvcachex` and `kvcachex-cuda`, git pins.
- `tests/kvcachex.rs`: rewritten and extended (section 7).
- `tests/metal.rs`: batched decode test added.
- `README.md`, `BENCHMARKS.md`, `docs/`: updated. The exact list is `git diff --stat 5c0d5e4..miniinfer/integrate-kvcachex`.

### 6.3 Removed

- The dense mirror mode of the adapter (F1).
- `src/kvx_adapter.rs` as a single file (replaced by the `src/kvx_adapter/` directory).

---

## 7. Tests added

Counts are per the test runs in section 8.

- `src/paged_attention.rs`: 3 tests, for the CPU paged attention kernel. Gated by `kvcachex`.
- `src/kvx_adapter/tests.rs`: 8 tests, for the adapter. One is the paged-versus-gather comparison with the corrected deterministic bound (section 3.2). One is the random model-based test (section 7.1).
- `src/sampling.rs`: 1 test, for non-finite logit rejection.
- `src/main.rs`: 1 test, for the revision check in the CLI.
- `tests/kvcachex.rs`: 4 tests. Two baseline tests were rewritten, including the free-running quantized comparison whose rule changed (F9, section 8.4). Two tests are new.
- `tests/batch.rs`: 4 tests. Batch engine output compared with single-sequence `Session` output at max_batch 1, 3 and 6, in both Q8 and f32 modes.
- `tests/metal.rs`: +1 test, batched decode on Metal.
- `tests/cuda.rs`: 8 tests, compiled in CI and not run. Includes the "Paris" answer test (section 13).

### 7.1 Random model-based adapter test

- 12 seeds, 640 successful steps, 413 allocation failures, 155 forks (94 with copy-on-write of a shared partial block).
- Every step matched the reference. KVCacheX `check_invariants` was called after every operation. No blocks were leaked.

---

## 8. Tests executed and exact results

### 8.1 Apple M1 local matrix

Machine: Apple M1, 8 GB, macOS 15.5, toolchain 1.99.1. All results PASS after the one test-design bug described in section 3 was fixed (its first f32 run failed).

| configuration | results |
|---|---|
| default features, Q8 mode and f32 mode (`CANDLE_DEQUANTIZE_ALL=1`) | 27 lib unit + 1 bin unit + 2 batch + 9 model_correctness |
| `--features kvcachex`, Q8 and f32 | 35 lib unit (includes 8 adapter tests and 3 paged-attention tests) + 1 bin unit + 4 batch + 4 kvcachex integration + 9 model_correctness |
| `--features metal,kvcachex` (Metal GPU) | 35 lib unit + 1 bin unit + 4 batch + 4 kvcachex + 2 metal (includes the new batched-decode test) + 4 metal_prefill + 4 metal_sdpa + 9 model_correctness |

Clippy with `-D warnings` is clean for default, `kvcachex`, `metal`, `metal,kvcachex`, `accelerate`, `cuda` and `kvcachex-cuda`. The last two were type-checked on the Mac with a stand-in `nvcc`. `cargo fmt` is clean.

### 8.2 Commands to reproduce

```
./scripts/fetch_model.sh
cargo test --release --locked
cargo test --release --locked --features kvcachex
CANDLE_DEQUANTIZE_ALL=1 cargo test --release --locked --features kvcachex
cargo test --release --locked --features metal,kvcachex
```

### 8.3 CI run 46286830504 (commit `da06bba`)

All 7 jobs succeeded.

| job | content |
|---|---|
| fmt | `cargo fmt --check` |
| clippy ubuntu (default) | `-D warnings` |
| clippy ubuntu (kvcachex) | `-D warnings` |
| clippy macos (metal,kvcachex) | `-D warnings` |
| test ubuntu | model downloaded; `kvcachex`; Q8 and f32 modes |
| test macos | same as ubuntu |
| cuda-compile | container `nvidia/cuda:12.4.1-devel-ubuntu22.04`, real nvcc; `cargo build --release --locked --features kvcachex-cuda --all-targets`; no GPU; nothing executed |

### 8.4 Quantized-mode comparison rule (changed, F9)

- Before: the free-running Q8_0 comparison accepted any divergence after 8 identical greedy tokens. The rule did not look at the logits.
- After: a free-running divergence is accepted only if it occurs at a step whose reference top-2 logit margin is below the pre-existing tolerance of 3.0 logits. Argmax agreement is still required on every teacher-forced step whose reference margin exceeds 3.0.
- Why: the old rule tied acceptance to a token count. The new rule ties it to the evidence: a divergence is a failure unless the reference itself was nearly tied.
- Observed: paged decoding diverged from native in 2 of 4 prefix-alternation requests, at reference top-2 margins of 0.087 and 0.041 logits. Both are well below 3.0, so both pass the rule. These are near-ties, not wrong K or V.
- Q8 reference differences are larger than in f32 (section 14), which is expected for quantized weights.

---

## 9. Apple Silicon CPU results

Machine as in section 8.1. CPU runs used 4 threads (performance cores). Load time (GGUF read and weight placement): 115 to 154 ms. Warm-up (first-use repacking): 424 to 511 ms. Peak process RSS: 2.25 GB for the cache-ab run (three arms, caches up to 2048 positions); 1.18 GB (native) and 1.15 GB (KVCacheX) for the batch CPU run. Peak memory per arm was not isolated.

### 9.1 cache-ab (single sequence, 5 measured rounds plus 1 warm-up, arms rotated per round, fresh session per request, 64 generated tokens, EOS ignored, greedy)

Median decode tok/s (min-max); TTFT in ms (median):

| prompt | native contiguous | KVCacheX paged | KVCacheX gather every step |
|---|---|---|---|
| 128 | 88.91 (79.62-90.13), TTFT 334.5 | 87.95 (86.51-89.65), TTFT 354.3 | 54.06 (41.29-57.70), TTFT 352.1 |
| 512 | 74.81 (73.52-75.63), TTFT 1584.7 | 64.98 (64.00-65.39), TTFT 1591.8 | 26.60 (25.88-29.86), TTFT 1598.5 |
| 1024 | 58.68 (58.32-59.15), TTFT 3526.7 | 47.46 (45.49-47.58), TTFT 3599.4 | 16.17 (16.08-16.32), TTFT 3588.8 |
| 1984 | 42.87 (38.21-43.12), TTFT 8193.9 | 31.41 (30.47-31.66), TTFT 8404.9 | 9.17 (9.11-9.99), TTFT 8510.6 |

Relative to native: paged is -1 %, -13 %, -19 %, -27 %; gather is -39 %, -64 %, -72 %, -79 % (prompts 128, 512, 1024, 1984).

Per generated token, from the adapter counters: paged attention 3.23, 7.43, 13.02 and 22.82 ms, of which slot lookups 0.09, 0.29, 0.53 and 1.02 ms. Gather arm: 5.44, 17.20, 34.41 and 73.35 ms of gather per token, copying 12.5, 42.5, 83.1 and 161.2 MiB per token.

### 9.2 Per-layer microbenchmark (`examples/kvx_ops_bench`)

32-layer storage. Caches flushed with 64 MiB before every repetition. Default rayon pool (8 threads). Median microseconds for one layer:

| L | write 1 position | gather (dense) | paged attention (decode) | native matmul attention (decode) |
|---|---|---|---|---|
| 128 | 2.0 | 134.8 | 105.7 | 123.4 |
| 512 | 2.3 | 507.8 | 168.0 | 204.2 |
| 1024 | 2.4 | 1289.5 | 252.1 | 437.8 |
| 2048 | 2.2 | 2891.9 | 554.2 | 595.0 |

In isolation the paged kernel is not slower than the native path. In the model it is slower (section 18.1).

### 9.3 Batch CPU (8 requests of 128-token prompts, 64 generated each, EOS ignored, 5 rounds, sizes rotated)

Median aggregate decode tok/s (min-max), generated tok/s over wall time, mean first-token ms:

| configuration | B1 | B2 | B4 | B8 |
|---|---|---|---|---|
| CPU native contiguous | 92.2 (91-92) / 61.3 / 3987 | 106.9 (103-107) / 67.1 / 3368 | 157.0 (156-158) / 83.6 / 2394 | 169.4 (166-175) / 87.6 / 1524 |
| CPU KVCacheX paged | 91.9 (90-92) / 62.0 / 3938 | 105.0 (105-105) / 67.5 / 3349 | 150.7 (149-152) / 83.5 / 2365 | 168.2 (166-169) / 88.8 / 1488 |

Aggregate decode throughput at B8 relative to B1: 1.84x (native) and 1.83x (KVCacheX). Wall-clock generated tok/s includes per-request prefills, which run alone and stall decode. The first-token figure is measured from engine start and includes queueing.

---

## 10. Apple Silicon Metal results

- Metal inference with the native contiguous cache and fused SDPA kernels is tested (`tests/metal.rs`, `tests/metal_prefill.rs`, `tests/metal_sdpa.rs`). All pass in the matrix of section 8.1.
- Metal batched decode is tested by the new test in `tests/metal.rs`.
- KVCacheX is not supported on Metal. `KvxPool::new` returns an explicit `MiError::Unsupported`. There is no fallback to another cache or device.
- Metal batch benchmark (same workload as section 9.3), median aggregate decode tok/s (min-max) / generated tok/s / mean first-token ms:

| configuration | B1 | B2 | B4 | B8 |
|---|---|---|---|---|
| Metal native contiguous | 101.4 (101-102) / 86.3 / 2683 | 74.8 (75-75) / 65.7 / 3052 | 135.5 (135-136) / 108.5 / 1401 | 244.6 (245-246) / 173.1 / 403 |

- Aggregate decode throughput at B8 relative to B1: 2.41x.
- B2 is slower than B1 in every round (74.8 against 101.4). The cause was not investigated. Section 18.4 records the unverified hypothesis.
- Peak RSS for the Metal batch run: 0.57 GB.

---

## 11. Kaggle CUDA compilation status

- The `kvcachex-cuda` and `cuda` features compile in the CI `cuda-compile` job with a real nvcc 12.4 in the `nvidia/cuda:12.4.1-devel-ubuntu22.04` container, with `--all-targets`. This is compilation only.
- The same features were type-checked locally on the Mac with a stand-in `nvcc`, and clippy with `-D warnings` is clean.
- The code has not been compiled on Kaggle. The Kaggle notebook has not been run.

---

## 12. Kaggle CUDA runtime status

Reason for the block:

- No Kaggle CLI and no Kaggle API token exist on the development machine.
- The browser available to the agent is not signed in to Kaggle.
- The agent cannot enter credentials. Kaggle sign-in is the owner's step.

Consequently the owner must run the notebook, or sign in so that the session can be driven.

CUDA runtime: PASS (Kaggle Tesla T4, commit 9e081eb)

Kaggle Tesla T4 (CUDA 13.0, driver 580.178.04), 2026-11-30, commit 9e081eb: **STATUS: PASS**.
All 16 CUDA test runs pass (8 tests in Q8 and f32 modes): KVCacheX paged attention on the GPU
matches the native CUDA cache to <= 2.6e-4 logits (f32), CUDA matches CPU to <= 3.1e-4 (f32),
batched decode matches single-sequence decode token for token, and the greedy answer test passes.
Earlier runs (FAIL: link error; FAIL: model_runs_on_cuda hang, fixed in 7a30d57) are kept.
Record: results/gpu-validation/tesla-t4-20261130-053848-9e081eb3ed5c/.

---

## 13. End-to-end inference results

- f32 mode (`CANDLE_DEQUANTIZE_ALL=1`): paged decoding, gather decoding, native contiguous decoding, in-session longest common prefix reuse and KVCacheX prefix-hit sessions all produced identical greedy tokens on every request: 24 of 24 requests.
- Q8 mode (default weights): gather is bit-identical to native. Paged decoding diverged from native in 2 of 4 prefix-alternation requests, at near-ties (section 8.4). In the batch test, paged against native gave identical outputs for the first 6/6, 10/11, 15/15, 6/6, 11/11 and 9/9 tokens of six requests, as recorded.
- CPU tests include `greedy_answer_is_sensible` in `tests/model_correctness.rs`, which passes in every configuration.
- A "Paris" answer test exists for the CUDA path in `tests/cuda.rs`. It has not been run.

---

## 14. Numerical correctness results

### 14.1 Teacher-forced, f32 mode

20 teacher-forced decode steps, block size 16, compared against `forward_uncached`. Each cell gives max |dlogit| / mean |dlogit|, and argmax agreement where recorded. Tolerance 1e-3 (pre-existing in `model_correctness`).

| prompt length | paged (KVCacheX, in-place decode) | gather | native contiguous |
|---|---|---|---|
| 1 | 4.64e-4 / 2.52e-5, 21/21 | 4.25e-4 / 2.72e-5, 21/21 | 4.25e-4 / 2.72e-5 |
| 15 | 6.89e-5 / 7.55e-6, 21/21 | 6.96e-5 / 7.66e-6 | 6.96e-5 / 7.66e-6 |
| 16 | 8.58e-5 / 7.96e-6, 21/21 | 7.63e-5 | 7.63e-5 |
| 17 | 5.15e-5 / 6.93e-6, 21/21 | 5.53e-5 | 5.53e-5 |
| 47 | 8.77e-5 / 8.13e-6, 21/21 | 7.92e-5 | 7.92e-5 |
| 130 | 7.06e-5 / 8.15e-6, 21/21 | 6.29e-5 | 6.29e-5 |

"-" entries carry no argmax figure in the recorded results. Maximum relative error is at most 2.4e-5 in every cell. No NaN or Inf values occurred.

### 14.2 Stored K and V

- KVCacheX stored K and V against the native cache: maximum absolute difference at most 1.07e-5, across all 32 layers, at 3 positions per layer.

### 14.3 Q8 mode

| comparison | result |
|---|---|
| gather against native | bit-identical |
| paged against uncached, max |dlogit| | 0.89 to 1.26 |
| native against uncached, max |dlogit| | 0.70 to 1.19 |
| argmax agreement | on every step whose reference margin is above 3.0 |

Quantized-weight differences are larger than f32 differences. The paged and native numbers are of the same order.

### 14.4 Batched against single-sequence decode

| comparison | max absolute logit difference |
|---|---|
| batched decode (B = 6) against single-sequence, Q8 mode | 0 (bit-identical) |
| batched decode (B = 6) against single-sequence, f32 mode | 4.4e-5 |
| batch engine against single-sequence `Session`, max_batch 1, 3, 6 | identical outputs, both modes |

---

## 15. Benchmark methodology and results

Summary only. The full methodology and raw data are in `BENCHMARKS.md` and `results/raw/kvcachex-integration/20261129-223205/`. The benchmark script is `scripts/bench_kvcachex_integration.sh`, run at commit `0cf4cf0` (`src/` identical to `da06bba` apart from one doc comment).

Methodology:

- Model: SmolLM2-360M-Instruct, GGUF Q8_0 (default) and f32-dequantized (`CANDLE_DEQUANTIZE_ALL=1`).
- Machine: Apple M1, 8 GB. CPU runs with 4 threads (performance cores).
- `cache-ab`: 5 measured rounds plus 1 warm-up round; arms rotated per round; a fresh session per request; 64 generated tokens; EOS ignored; greedy sampling. Medians with min-max.
- `batch`: 8 requests of 128-token prompts; 64 generated tokens each; EOS ignored; 5 rounds; batch sizes rotated.
- Microbenchmark: caches flushed with 64 MiB before each repetition; medians; 8-thread rayon pool.

Headline results:

| result | value |
|---|---|
| paged against native, single sequence, CPU | -1 % to -27 % (prompt 128 to 1984) |
| gather against native, single sequence, CPU | -39 % to -79 % |
| aggregate decode throughput B8 / B1, CPU native | 1.84x |
| aggregate decode throughput B8 / B1, CPU KVCacheX | 1.83x |
| aggregate decode throughput B8 / B1, Metal native | 2.41x |
| KVCacheX paged against native, CPU batch B8 | 168.2 against 169.4 tok/s (within the min-max ranges) |

No CUDA performance numbers exist.

---

## 16. Multi-sequence support status

What exists:

- Shared `KvxPool` with per-sequence `KvxSeq` handles, prefix reuse across sequences through the exact prefix index, fork and copy-on-write at the adapter level.
- `forward_decode_batch` with one batched decode step over `B` sequences.
- `BatchEngine` with a request queue, admission bounded by worst-case block count, iteration-level join and leave, and immediate release on completion.
- CLI `batch` command.

What it is not:

- Not continuous batching with mixed prefill. A joining request's prefill runs alone and stalls the decode of the other sequences.
- No preemption of active sequences. A request that does not fit waits; it is not evicted.
- No batched attention kernels. Attention runs once per sequence.
- Fork and copy-on-write are exercised by adapter tests only. The CLI does not expose parallel sampling.
- Not multi-threaded. The engine is single-threaded and the KVCacheX pool is not `Send`.

---

## 17. Remaining bugs and limitations

1. Prefill on CPU gathers the sequence on every chunk (section 5.5). This is an intermediate design, measured but not optimised.
2. The unexplained in-model paged-attention gap (section 18.1).
3. Q8 free-running paged decoding can diverge from native at near-ties. The divergence is expected, but the test rule is new (section 8.4).
4. The CUDA path is untested at runtime. Stream sharing, the kernel's numerical output, and the 12288-position limit have not been checked on a GPU.
5. `kvx-paged-attention` limits attention to at most 12288 positions (`MAX_CONTEXT`) on CUDA.
6. Gather mode is not implemented on device storage. `KvxSeq` returns `Unsupported` for a dense gather on CUDA.
7. KVCacheX storage is `f32` only. There is no f16 or bf16 KV. KV memory is therefore twice what `f16` would need.
8. KVCacheX is not available on Metal.
9. A poisoned KVCacheX cache (fatal storage error or failed copy-on-write) is not recovered. The sequence is unusable after such an error.
10. Peak memory per cache arm is not isolated; the reported peak RSS covers a whole process.
11. Pool allocation (zeroing) cost was measured only in the microbenchmark: 0.07 to 6 ms per pool, noisy.
12. The dependency on KVCacheX PR #1 (section 5.6) remains until the PR is merged.
13. Only the `llama` GGUF architecture is supported, and only SmolLM2-360M-Instruct has been tested.
14. Single user. No server, no authentication.
15. The model's sequences cannot be truncated to a non-zero length in KVCacheX.
16. The prefill and decode of a joining request block other sequences (section 16).

---

## 18. Known performance bottlenecks

### 18.1 Unexplained in-model paged-attention gap

- In isolation (section 9.2) the paged kernel is not slower than the native matmul path. At L = 1024 it takes 252.1 us per layer against 437.8 us for native.
- In the model, paged attention takes 13.02 ms per generated token at prompt 1024. The native path implies about 7 ms per token. The gap is about 6 ms per token.
- Ruled out:
  - slot lookups: 0.53 ms per token at 1024, not the cause;
  - split-K chunk size: 16, 64 and 256 tried, giving 14.6, about 13 and 13.4 ms per token;
  - block layout stride, in both hot and cold microbenchmarks;
  - the one-task-per-row kernel version: 13.3 ms against 13.9 ms per token, the same as split-K.
- Not yet tried: a sampling profile (Instruments), SIMD intrinsics in the kernel, and borrowed per-block runs through a small `CpuKvStorage` API in KVCacheX.

### 18.2 Prefill gather

Prefill gathers the sequence on CPU for every chunk, at 0.08 to 3.45 ms per generated token amortised (section 5.5). The cost grows with context.

### 18.3 Solo prefills stall decode

A request's prefill runs alone. Other active sequences receive no decode steps during it. This lowers the wall-clock generated tok/s of the batch benchmark. Mixing prefill chunks into decode batches is not implemented.

### 18.4 Metal B2 anomaly

- Metal B2 aggregate decode is 74.8 tok/s against 101.4 tok/s for B1, in every round.
- Cause not investigated. One unverified hypothesis: a different quantized matmul kernel is selected for two rows. This must be checked before it is relied on.

---

## 19. Git branches, commits and pull requests

Repository: `https://github.com/SJ-Hariharan/MiniInfer`

Branch `miniinfer/integrate-kvcachex`, based on `main` at `5c0d5e4`. `main` is untouched.

Commits, oldest first:

| commit | content |
|---|---|
| `5b911b0` | initial audit (`MINIINFER_INITIAL_AUDIT.md`) |
| `04ebce0` | reject non-finite logits |
| `298ca8d` | integrate KVCacheX as shared paged pool, batched decode; tests including `tests/cuda.rs` |
| `fa5134f` | CLI batch command; `cache-ab` and `batch` bench scenarios |
| `8c69942` | Kaggle CUDA validation notebook, driver and model fetcher |
| `da06bba` | CI |
| `0cf4cf0` | docs: ARCHITECTURE, GPU_VALIDATION, CONTRIBUTING |

Later commits hold the benchmark results, the README and BENCHMARKS updates, and this report. See `git log` for their hashes.

Pull request: not opened. The GitHub CLI token on this machine is invalid (`gh auth status` fails). Git push over HTTPS works. The pull request can be created at:

`https://github.com/SJ-Hariharan/MiniInfer/pull/new/miniinfer/integrate-kvcachex`

KVCacheX:

- Repository `https://github.com/SJ-Hariharan/KVCacheX`. No branch created. Not modified.
- Pinned revision `d873ebb7a82cda26e1c75f366011e00ef8ca7d0d`, the tip of `kvx/gpu-validation-release`, PR #1: `https://github.com/SJ-Hariharan/KVCacheX/pull/1` (unmerged).

---

## 20. Exact next steps

1. Owner runs `notebooks/kaggle_miniinfer_cuda_validation.ipynb` on Kaggle (or runs `python3 scripts/gpu_validation.py` on a GPU host) and commits the results to the repository.
2. Merge KVCacheX PR #1, or tag `d873ebb`, so the pinned commit stays reachable. Then repin MiniInfer to the merge commit in `Cargo.toml` and rerun the test matrix.
3. Open the MiniInfer pull request from `miniinfer/integrate-kvcachex` at the URL in section 19, once a valid GitHub token is available.
4. Investigate the in-model paged-attention gap: profile with Instruments or a sampling profiler, try SIMD intrinsics in `src/paged_attention.rs`, and, if block lookups matter, add a small borrowed per-block-run API to KVCacheX `CpuKvStorage`.
5. Implement paged prefill on CPU, or a fused gather that avoids the dense copy for each chunk.
6. Mix prefill chunks into decode batches in `BatchEngine`, to stop solo prefills from stalling decode.
7. Investigate the Metal B2 anomaly (section 18.4): compare the selected quantized matmul kernels for 1 and 2 rows.
8. Add f16 KV storage in KVCacheX, to halve KV memory on CPU and CUDA.

---

## Appendix: reproduce

Run from the repository root `/Users/hariharan/Desktop/claude/mininfer`.

```
# 1. Fetch the model and tokenizer into models/
./scripts/fetch_model.sh

# 2. CPU tests, default features (Q8 mode, then f32 mode)
cargo test --release --locked
CANDLE_DEQUANTIZE_ALL=1 cargo test --release --locked

# 3. CPU tests with KVCacheX (Q8 mode, then f32 mode)
cargo test --release --locked --features kvcachex
CANDLE_DEQUANTIZE_ALL=1 cargo test --release --locked --features kvcachex

# 4. Metal tests with KVCacheX (Apple GPU)
cargo test --release --locked --features metal,kvcachex

# 5. Integration benchmarks (cache-ab and batch, CPU and Metal)
./scripts/bench_kvcachex_integration.sh

# 6. CUDA validation (on a host with an NVIDIA GPU, CUDA toolkit 12.4 or compatible)
python3 scripts/gpu_validation.py
```

The Kaggle route is the notebook `notebooks/kaggle_miniinfer_cuda_validation.ipynb`, generated from `scripts/gpu_validation.py` by `scripts/make_kaggle_notebook.py`.

---

## Appendix: capability table

| label | capabilities |
|---|---|
| Implemented and tested | CPU inference (Q8_0 and f32-dequantized) of SmolLM2-360M-Instruct GGUF; Metal inference with the native cache, including batched decode; KVCacheX CPU integration (shared pool, paged decode attention in place, prefix reuse, fork and copy-on-write at adapter level, reclamation, allocation failure); batched decode and iteration-level scheduling on CPU (native and KVCacheX), Metal (native) and CUDA (native and KVCacheX); CUDA model path and KVCacheX CUDA integration on one Tesla T4 (Kaggle, STATUS: PASS); NaN and Inf logit rejection; token-range validation; CLI batch command; benchmarks; CI |
| Implemented but not tested on target hardware | CUDA on NVIDIA GPUs other than the T4 |
| Partially implemented | zero-copy paged attention on CPU, decode only (prefill gathers); multi-sequence scheduling without mixed prefill and decode batches and without preemption; fork and copy-on-write not exposed in the CLI |
| Not implemented | continuous batching with chunked prefill mixed into decode batches; KVCacheX on Metal; f16 and bf16 KV in KVCacheX storage; batched attention kernels; server; model architectures other than llama-family GGUF |
| Blocked | none |
