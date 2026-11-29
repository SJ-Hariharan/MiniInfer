# MiniInfer: initial audit (baseline before the KVCacheX integration work)

Date: 2026-11-29

Baseline: MiniInfer `main` at commit `5c0d5e4` ("Prepare MiniInfer for external benchmark help and publication").

Method: all findings were verified against the source code at commit `5c0d5e4`. Earlier audits, including `../CONSOLIDATED_AUDIT.md` (2026-11-27), were treated as leads to check, not as established facts. Where an earlier audit and the source disagree, the source is what is reported here.

---

## 1. Repository state

### 1.1 MiniInfer

- Path: `/Users/hariharan/Desktop/claude/mininfer`
- Branch `main` equals `origin/main` equals `5c0d5e4`. The working tree is clean.
- Remote `origin`: `https://github.com/SJ-Hariharan/MiniInfer`
- Local-only branches `exp/metal-sdpa-decode` and `exp/metal-sdpa-prefill` exist. Both are already merged into `main` by fast-forward.
- Ignored and untracked paths:
  - `.cargo-home/` (project-local cargo registry)
  - `.venv-bench/`
  - `models/` (GGUF model and tokenizer files; not committed)
  - `results/cross-hardware/`
- There is no CI configuration. The `.github/` directory is absent.
- The repository has 5 commits in total.
- Work for this task is performed on a new branch, `miniinfer/integrate-kvcachex`.

### 1.2 Crate layout and build configuration

- Single crate `mininfer`, providing both a library and a binary.
- Edition 2021.
- Toolchain pinned to 1.99.1 in `rust-toolchain.toml`.
- Lint configuration: `unsafe_code = "deny"`.
- Pinned dependencies:
  - `candle-core` and `candle-nn` `=0.11.1`
  - `tokenizers` `=0.23.2`
  - `candle-transformers` `=0.11.1`, development dependency only, used by the reference test
- Cargo features:
  - `metal`
  - `cuda` (documented as experimental; never built)
  - `accelerate`
  - `kvcachex` (optional git dependency on KVCacheX, pinned to revision `3ad9f1e`, which is the KVCacheX `main` branch)

### 1.3 Source and test inventory

Source files, with line counts:

| File | Lines |
|---|---|
| `src/main.rs` | 1014 |
| `src/model.rs` | 982 |
| `src/kv_cache.rs` | 574 |
| `src/kvx_adapter.rs` | 319 |
| `src/generate.rs` | 227 |
| `src/memory.rs` | 227 |
| `src/config.rs` | 239 |
| `src/tokenizer.rs` | 211 |
| `src/sysinfo.rs` | 158 |
| `src/sampling.rs` | 137 |
| `src/eval.rs` | 124 |

- `src/main.rs` implements the CLI with the subcommands `run`, `info`, `bench`, and `perplexity`.
- Integration tests: `tests/model_correctness.rs`, `tests/kvcachex.rs`, `tests/metal.rs`, `tests/metal_prefill.rs`, `tests/metal_sdpa.rs`.
- Examples: `attn_bench`, `margins`, `mem_phases`, `metal_attn_bench`.
- `benches/` exists and is empty.
- Documentation is in `docs/`, including `architecture`, `benchmark-methodology`, `experiment-log`, `known-limitations`, `kvcachex-evaluation`, and `model-support`.

### 1.4 KVCacheX

- Path: `/Users/hariharan/Desktop/claude/kvcachex`
- Separate repository: `https://github.com/SJ-Hariharan/KVCacheX`
- Checked-out branch: `kvx/gpu-validation-release` at `d873ebb`. This equals its remote branch. It corresponds to PR #1, which is not merged.
- Branch `main` is at `3ad9f1e`.
- The two branches differ by 11 commits.
- The working tree is clean.
- Workspace crates:
  - `crates/kvcachex`: library, no default dependencies, `unsafe` forbidden.
  - `crates/kvx`: CLI and simulator.
- Separate workspace `integrations/candle` contains:
  - `kvcachex-candle`, a reference integration with Candle's `llama2.c` model.
  - `kvx-paged-attention`, which holds one NVRTC-compiled CUDA kernel that reads K and V through a block table. A CPU reference implementation is in `src/reference.rs`.
- According to KVCacheX's own notes, nothing in KVCacheX has yet been executed on a GPU.

---

## 2. KVCacheX public API (as consumed by MiniInfer)

### 2.1 Block management

- `CacheManager` and `BlockPool`:
  - fixed-size blocks
  - per-sequence block tables
  - reference counts
  - fork with copy-on-write; `append_tokens` returns a list of `BlockCopy` entries
  - exact, token-verified prefix cache (hash plus exact comparison), with namespaces
  - LRU list of released cached blocks
  - `check_invariants()`

### 2.2 PagedKvCache

`PagedKvCache<S: KvStorage>` exposes:

- `create_sequence(namespace, prompt)` returning `Admission { seq, cached_tokens }`
- `append_tokens`
- `write_range`
- `read_range_into`: position-ordered gather into caller-provided buffers
- `read`: zero-copy borrowed slot view; host storage only
- `mark_computed`
- `fork`
- `release`
- `synchronize`

Error behaviour:

- The cache is poisoned on fatal storage errors and on any copy-on-write copy failure.
- `CacheError::OutOfBlocks` is atomic: it leaves no state change.

### 2.3 Storage backends

- `CpuKvStorage`: one host `Vec<f32>`.
- `CudaKvStorage`: available under the `cuda` or `cuda-api` feature. Uses `cudarc` `=0.19.10`.
  - `on_stream(stream, ..)` places the pool on a caller-provided CUDA stream.
  - `write_range_device` and `gather_range_device` perform device-to-device copies.
  - `device_buffer()` exposes the buffer for kernels.
- Layout per block: `[layer][K|V][slot][kv_head*head_dim]`. Storage is `f32` regardless of the model's geometry dtype.

---

## 3. MiniInfer inference path at baseline

### 3.1 Model loading and validation

- The GGUF file is read with `gguf_file::Content::read`.
- `LlamaConfig::from_gguf_metadata` followed by `validate` checks:
  - zero dimensions are rejected
  - `n_embd % n_head` must be zero
  - `n_head % n_kv_head` must be zero (grouped-query and multi-query attention are supported)
  - `head_dim` must be even
  - partial RoPE is rejected
  - other architectures, mixture-of-experts models, and RoPE scaling are rejected
- `validate_tensors` checks tensor names and shapes and detects tied embeddings.
- Weights are loaded as `QMatMul` on the selected device.
- The token embedding stays quantized and is shared with the output head when embeddings are tied.

### 3.2 Tokenizer

- The Hugging Face `tokenizer.json` is cross-checked entry by entry against the GGUF vocabulary.
- Stop token ids are the GGUF EOS token plus the ChatML token `<|im_end|>`.

### 3.3 Device selection

- Device selection (`src/device.rs`) is explicit.
- Requesting Metal or CUDA without the corresponding feature, or without the device, is an error. There is no silent fallback to CPU.

### 3.4 Forward pass

`LlamaModel::forward` performs, in order:

1. Token embedding lookup.
2. For each layer:
   - RMSNorm
   - Q, K, and V projections
   - reshape to heads
   - interleaved RoPE (`rope_i`), using precomputed tables sized to the training context
   - `cache.append`
   - attention
   - output projection and residual addition
   - RMSNorm, SwiGLU MLP, and residual addition
3. Final RMSNorm and `lm_head`, applied to the last position only, or to all positions in tests.

### 3.5 Attention implementations

- Metal, when eligible: Candle's fused SDPA kernels are used for both decode and prefill. A documented workaround, `in_kernel_causal_is_safe`, avoids a Candle 0.11.1 bug in in-kernel causal masking.
- Otherwise: grouped-query matmul without replicating K and V. The query heads of each group are reshaped into one matmul. An additive causal mask is applied.

### 3.6 Sampling

- Greedy: argmax, with the lowest index chosen on ties.
- Temperature and top-p sampling, driven by a seeded xorshift PRNG.

### 3.7 Session

`generate.rs` implements:

- chunked prefill
- in-session longest-common-prefix reuse, or reuse through the cache's own prefix index
- decode loop
- stopping on EOS, token budget, or full context
- timing statistics

---

## 4. KV cache implementations at baseline

### 4.1 ContiguousKvCache

- Preallocated per layer for the maximum context length.
- On CPU, K is stored transposed, with shape `(h, d, L)`.
- Appends are in-place `slice_set` writes.
- Views are returned without copying.

### 4.2 ConcatKvCache

- Uses `Tensor::cat`, which copies the full history on every step.

### 4.3 KvxCache (feature `kvcachex`, `src/kvx_adapter.rs`)

- CPU and `f32` only. Other devices and dtypes are rejected.
- One `PagedKvCache` per session. No pool is shared between sequences.
- Two modes:
  - `mirror` (default): keeps a full dense `ContiguousKvCache` of the active sequence. Attention always reads the mirror. KVCacheX receives only writes and serves prefix hits, which are gathered into the mirror once per request.
  - `gather`: calls `read_range_into` for all positions on every layer and every decode step, then performs a second copy to re-lay out the data into Candle tensors.

---

## 5. Confirmed findings

Severity scale: High, Medium, Low. Each finding cites the file where the behaviour occurs.

### F1 (High): the default KVCacheX mode is a dense mirror

- Attention never reads KVCacheX blocks. The K and V of the active sequence exist twice: once in KVCacheX blocks and once in the mirror.
- The concern raised in the earlier audit is confirmed.
- Location: `src/kvx_adapter.rs`.

### F2 (High): gather mode copies the full sequence twice per layer per decode step

- The first copy is the block gather; the second is the re-layout into Candle tensors.
- The earlier measurement in `docs/kvcachex-evaluation.md` reported a decode throughput reduction of 60 to 70 percent. This figure is quoted from that document and was not re-measured in this audit.
- Location: `src/kvx_adapter.rs`.

### F3 (High): no multi-sequence support

- `LlamaModel::forward` takes a single cache.
- There is no batched decode and no scheduler.
- One KVCacheX pool exists per session. Cross-sequence sharing, fork, and copy-on-write are therefore never used by MiniInfer.
- Location: `src/model.rs`, `src/kvx_adapter.rs`, `src/generate.rs`.

### F4 (High): no CUDA path for the KV cache

- The adapter rejects all non-CPU devices, although KVCacheX provides CUDA storage on a caller-provided stream and a paged-attention kernel. The kernel is on KVCacheX's unmerged branch.
- The `cuda` feature of MiniInfer had never been compiled.
- Location: `src/kvx_adapter.rs`, `Cargo.toml`.

### F5 (Medium): NaN and Inf logits are not detected

- `argmax` compares with `>`. A NaN at index 0 makes the function return 0. NaN values at other indices are skipped.
- Generation continues silently in both cases.
- Location: `src/sampling.rs`.

### F6 (Medium): token ids are not range-checked before the embedding lookup

- Token ids are not checked against the vocabulary size before the embedding lookup in `forward`. Out-of-range behaviour is left to Candle.
- Location: `src/model.rs` (`forward`).

### F7 (Low): KVCacheX errors are misclassified

- KVCacheX errors are mapped to `MiError::Config`, which is the wrong category.
- `OutOfBlocks` is mapped to `OutOfMemory` only in `start_request`. Other call sites do not perform this mapping.
- Location: `src/kvx_adapter.rs`, `start_request`.

### F8 (Medium): no CI of any kind

- The repository has no continuous integration. The `.github/` directory does not exist.
- Location: repository root.

### F9 (Medium): weak equivalence check for the quantized KVCacheX path

- In quantized (Q8_0) mode, the KVCacheX equivalence test accepts any free-running divergence after 8 identical greedy tokens.
- The test does not check whether the divergence occurs at a near-tie in the logits.
- Location: `tests/kvcachex.rs`.

### F10 (Medium): dependency on an unmerged KVCacheX state

- MiniInfer pins KVCacheX `main` at `3ad9f1e`.
- The device-to-device interoperation and the paged-attention kernel that MiniInfer would need are on the unmerged branch at `d873ebb`.
- Location: `Cargo.toml`.

---

## 6. What is correct and kept

The following properties were verified at baseline and are kept as they are:

- Model configuration validation (section 3.1).
- Grouped-query attention without K and V replication produces the same result as the replicated reference (unit test).
- Fused RoPE, RMSNorm, and softmax match the unfused references.
- Chunked prefill produces the same result as single-shot prefill.
- Incremental decode with the cache produces the same result as the uncached full-sequence reference.
- Logits match Candle's `quantized_llama` reference.
- Explicit device selection (section 3.3).
- Errors propagate through `Result`. There are no `unwrap` or `expect` calls in production paths, except two `expect("built above")` calls on a mask that was just built in `model.rs`.
- Unsafe code is denied at the crate level.

---

## 7. Baseline test results

Platform: Apple M1, macOS. Commands were run before any change was made.

### 7.1 Default features

Command: `cargo test --release --offline --locked`

- 23 unit tests passed.
- `tests/model_correctness.rs`: 9 tests passed. They cover tokenizer round trip, incremental decode against uncached decode, chunked prefill, agreement between cache implementations, a sensible greedy answer, the context limit, prefix reuse, the f16 KV cache, and the Candle `quantized_llama` reference.
- The Metal test files compile and run 0 tests when `--features metal` is not given.

### 7.2 With the `kvcachex` feature

Command: `cargo test --release --offline --locked --features kvcachex`

- The same 23 unit tests and 9 model tests passed.
- `tests/kvcachex.rs`: 2 tests passed:
  - `kvcachex_matches_native_without_reuse`
  - `kvcachex_prefix_hits_are_exact_and_survive_alternation`

### 7.3 Not run

- Metal tests were not run at baseline.
- No CUDA build was run at baseline (see F4).

---

## 8. Plan derived from the findings

This section summarizes the work that follows from the findings. It is a plan, not a record of completed work.

1. Replace the dense mirror (F1, F2) with a shared KVCacheX pool, per-sequence handles, and paged attention that reads blocks in place.
2. Add regression tests for F5 (NaN and Inf logits) and F6 (token range).
3. Add multi-sequence batched decode with a scheduler (F3).
4. Integrate CUDA through KVCacheX `CudaKvStorage` on Candle's stream together with `kvx-paged-attention` (F4, F10). Validate on Kaggle.
5. Add continuous integration (F8).
6. Update documentation.

Outcomes of this plan are recorded in `MINIINFER_IMPLEMENTATION_REPORT.md`, not in this file.
