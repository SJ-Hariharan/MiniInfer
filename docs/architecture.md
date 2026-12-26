# MiniInfer Architecture

This document describes how MiniInfer is structured, which component owns which state, and how
data moves through the runtime. For measured performance, see [BENCHMARKS.md](../BENCHMARKS.md).

## 1. Purpose and scope

MiniInfer is a single-user inference runtime for one dense `llama`, `qwen2` or `qwen3` model stored in GGUF
format. It is a library plus a command-line tool (`mininfer run`, `mininfer info`,
`mininfer bench`).

Candle 0.11.1 supplies tensors, quantized matmul kernels, and fused elementwise and attention
kernels. MiniInfer owns everything above those kernels:

- GGUF loading and validation
- the tokenizer and chat template
- device selection
- the transformer forward pass
- the KV cache
- sessions and generation
- multi-sequence scheduling
- sampling
- memory accounting
- the command-line interface and benchmarks

MiniInfer does not call any Candle model or generation code at runtime. The crate
`candle-transformers` is a dev-dependency, used only as an independent reference in tests.

`unsafe` code is denied by default (`unsafe_code = "deny"` in `Cargo.toml`). The exceptions are local `#[allow]`s: the
SIMD kernels (`src/exact_attention.rs`, `src/packed.rs`, `src/widen.rs`), each compared bit for bit with a portable
version in the tests, CUDA kernel launches, and a few system calls. The optional dependency `kvx-paged-attention`
(KVCacheX's CUDA kernels) has its own.

## 2. Responsibilities

| Area | Owner | Files |
|---|---|---|
| GGUF header parsing, `LlamaConfig`, tensor inventory validation | MiniInfer | `src/config.rs`, `src/model.rs` |
| Tokenizer (built from the GGUF, or HF `tokenizer.json` checked against its vocabulary), ChatML and Llama 3 templates, stop ids, streaming decode | MiniInfer | `src/tokenizer.rs` |
| Device selection, no silent fallback | MiniInfer | `src/device.rs` |
| Transformer forward pass (RMSNorm, interleaved RoPE, grouped-query attention, SwiGLU) | MiniInfer | `src/model.rs` |
| Attention on the CPU (one kernel for all caches and steps) | MiniInfer | `src/exact_attention.rs`, `src/paged_attention.rs` |
| Attention: matmul path, Metal fused SDPA | MiniInfer | `src/model.rs` |
| CPU weight products for Q8_0, Q4_K, Q5_K, Q6_K | MiniInfer | `src/packed.rs`, `src/row_matmul.rs` |
| Check that reusing K/V changes no bit (`mininfer verify-reuse`) | MiniInfer | `src/reuse.rs` |
| KV cache trait and built-in caches | MiniInfer | `src/kv_cache.rs` |
| KVCacheX adapter (optional) | MiniInfer (adapter only) | `src/kvx_adapter/mod.rs`, `src/kvx_adapter/cuda.rs` |
| Single-request prefill and decode, prefix reuse | MiniInfer | `src/generate.rs` (`Session`) |
| Multi-sequence batched decode and scheduling | MiniInfer | `src/batch.rs` (`BatchEngine`) |
| Sampling (greedy, seeded temperature, top-p) | MiniInfer | `src/sampling.rs` |
| Which tokens keep an answer a JSON object | MiniInfer | `src/json.rs` |
| Guesses for the next tokens, and how many of them to check | MiniInfer | `src/draft.rs` |
| Rotary embedding on the CPU without a second thread pool | MiniInfer | `src/rope.rs` |
| Memory estimate and budget check | MiniInfer | `src/memory.rs` |
| Tensors, GGUF parsing, quantized matmul on GPUs and for other weight formats, elementwise and Metal attention kernels | Candle 0.11.1 | external |
| Block allocation and reclamation, block tables, reference counts, fork and copy-on-write, exact prefix cache with LRU eviction, K/V storage | KVCacheX | external (separate repository) |
| CLI and benchmarks | MiniInfer | `src/main.rs`, `examples/` |

MiniInfer has no block allocator, no block table, and no second copy of the cache state of its
own. When the KVCacheX feature is enabled, KVCacheX is the only owner of cache blocks.

## 3. Component diagram

```
 +-----------------------------------------------------------------------------+
 |  CLI: mininfer run | info | bench          examples/ (margins, attn_bench,  |
 |  src/main.rs                                 mem_phases, kvx_ops_bench)     |
 +------------------------------+----------------------------------+-----------+
                                |                                  |
              +-----------------+----------------+                 |
              |                                  |                 |
 +------------v-----------+        +-------------v--------------+  |
 | batch.rs               |        | generate.rs               |  |
 | BatchEngine            |        | Session                   |  |
 | - request queue        |        | - prefix reuse            |  |
 | - active set           |        | - chunked prefill         |  |
 | - admission, decode,   |        | - decode loop, stops      |  |
 |   completion           |        | - GenStats                |  |
 +------------+-----------+        +-------------+-------------+  |
              |                                  |                 |
              +----------------+-----------------+                 |
                               |                                   |
 +-----------------------------v-------------------------------+   |
 | model.rs  LlamaModel                                       |   |
 |  forward(tokens, &mut dyn KvCache, Logits)                |   |
 |  forward_decode_batch(tokens, caches)                     |   |
 |  forward_uncached()  (reference path for tests)           |   |
 |  - embedding, RMSNorm, QMatMul projections, RoPE          |   |
 |  - GQA attention (matmul | Metal SDPA | CPU paged)        |   |
 |  - SwiGLU MLP, lm_head (tied to token_embd)               |   |
 +----------+----------------------------------+-------------+   |
            |                                  |                 |
            | KvCache trait                    | attention       |
            v                                  v                 |
 +----------------------------+     +---------------------------+ |
 | kv_cache.rs                |     | paged_attention.rs        | |
 | trait KvCache              |     | CPU causal GQA over       | |
 | KvAccess::Dense | Paged    |     | borrowed K/V slices,      | |
 |                            |     | split-K, Candle pool      | |
 | ContiguousKvCache (default)|     +---------------------------+ |
 | ConcatKvCache (baseline)   |                 ^                 |
 | KvxSeq  (feature kvcachex) |-----------------+                 |
 +-------------+--------------+                                   |
               |                                                  |
               | (feature kvcachex only)                          |
               v                                                  |
 +------------------------------------------------------+         |
 | kvx_adapter/mod.rs  KvxPool (Rc<RefCell<Pool>>)      |         |
 |   KvxSeq: one sequence handle                        |         |
 |   translates MiniInfer calls to KVCacheX calls       |         |
 | kvx_adapter/cuda.rs  (feature kvcachex-cuda)         |         |
 +-------------+----------------------------------------+         |
               |                                                  |
               v                                                  |
 +------------------------------------------------------+         |
 | KVCacheX crate (separate repository, pinned rev)     |         |
 |   PagedKvCache<CpuKvStorage | CudaKvStorage>         |         |
 |   block pool, block tables, refcounts, COW,          |         |
 |   exact prefix index with LRU, K/V blocks            |         |
 |   kvx-paged-attention (CUDA kernel, optional)        |         |
 +------------------------------------------------------+         |
                                                                  |
 +----------------------------------------------------------------v-----------+
 | memory.rs (pre-flight estimate)   tokenizer.rs   sampling.rs   device.rs    |
 +-----------------------------------------------------------------------------+
               |
               v
 +-----------------------------------------------------------------------------+
 | candle-core / candle-nn 0.11.1: Tensor, QTensor, QMatMul, Device (CPU,      |
 | Metal, CUDA), fused rms_norm, rope_i, softmax, SDPA kernels                 |
 +-----------------------------------------------------------------------------+
```

The diagram shows the usual call direction: upper layers call lower layers. `paged_attention.rs`
is called from the KVCacheX adapter, and `model.rs` calls the cache trait.

## 4. Module layering rules

These rules are conventions of the current code. They keep the cache implementations
interchangeable.

1. `model.rs` depends only on the `KvCache` trait, never on a concrete cache type. The
   concrete cache is chosen in `kv_cache::build_cache_with`.
2. `generate.rs` and `batch.rs` depend on `model.rs` and on the cache trait. They do not know
   which cache is in use, except through the optional `start_request` hook.
3. `kv_cache.rs` does not depend on the KVCacheX crate. Only `kvx_adapter` does, and only when
   the `kvcachex` feature is enabled. The default build does not compile or link KVCacheX.
4. `kvx_adapter` never reimplements allocation, block tables, reference counts, or the prefix
   index. It calls the KVCacheX public API.
5. `paged_attention.rs` knows nothing about KVCacheX. It takes slices of K and V and a query
   tensor, and returns an attention output.
6. `tokenizer.rs`, `sampling.rs`, `memory.rs`, and `device.rs` have no dependency on the model
   or cache layers.

## 5. Model loading and validation

`model.rs` reads the GGUF header first. `config.rs` turns the metadata into a `LlamaConfig`
(layer count, head counts, head dimension, context length, RoPE parameters, vocabulary size).
The tensor inventory is then checked against that configuration, so a file with missing or
misshapen tensors fails before any inference starts.

- The token embedding is kept quantized. The embedding lookup reads directly from the
  quantized `token_embd` tensor (`QTensor::embedding`).
- The output projection (`lm_head`) is tied to the same quantized tensor, so no f32 copy of the
  embedding table is made.
- Projection matrices are `QMatMul` over quantized tensors.
- RoPE cos and sin tables are computed once for the training context length. If the file has a
  `rope_freqs.weight` tensor (Llama-3.1/3.2 RoPE scaling as written by llama.cpp), each
  frequency's angle is divided by its factor, as llama.cpp does.
- At load time, a warm-up pass runs one short forward. This moves one-time costs (weight
  repacking, Metal pipeline compilation) out of the first request's time to first token.

## 6. Forward pass

`LlamaModel::forward(tokens, cache, logits_mode)` processes `s` new tokens at positions
`offset .. offset + s`, where `offset = cache.len()`.

1. `cache.begin_step(tokens)`. This is a no-op for the built-in caches. KVCacheX reserves slots
   here.
2. Embedding lookup from the quantized `token_embd`.
3. For each layer:
   1. `rms_norm` of the residual stream.
   2. Q, K, and V projections (`QMatMul`), then reshape into heads.
   3. Interleaved RoPE (`rope_i`, the GGUF llama convention), using the cos and sin tables.
   4. `cache.append(layer, k, v)`, which returns a `KvAccess` describing how attention reads
      positions `0 .. offset + s` (see section 8).
   5. Attention, as described in section 7.
   6. Output projection and residual add.
   7. `rms_norm`, then `silu(gate) * up`, then the down projection and residual add (SwiGLU MLP).
4. `cache.commit(s)`, only after every layer succeeded. A step that fails before this point
   leaves the cache length unchanged.
5. Logits: none for an intermediate prefill chunk, the last position only for generation, or
   all positions for tests.

Token ids at or above the vocabulary size are rejected with a configuration error before the
embedding lookup.

### 6.1 Grouped-query attention without K/V replication

Query head `h` uses KV head `h / g`, where `g = n_head / n_kv_head`. The query tensor is
reshaped from `(n_head, s, d)` to `(n_kv_head, g * s, d)`. Each KV head's queries then form one
batched matmul against that head's K and V. K and V are never copied `g` times. (Candle's own
`quantized_llama` replicates K and V with `repeat_kv`.) The unit test
`grouped_attention_equals_replicated` checks that the two formulations give the same result.

### 6.2 Masking

- Decode (`s = 1`) needs no mask.
- Prefill adds an additive mask of shape `(s, offset + s)`. Query `i` may see keys
  `0 .. = offset + i`. This form also covers chunked prefill and prefix reuse, because the
  offset is simply where the new tokens start.
- On Metal, the fused prefill kernel can apply causality internally, or receive an explicit
  expanded mask (section 7.4).

## 7. Attention

Attention is selected by backend, device, and cache kind. There are three implementations.

### 7.1 CPU attention (`src/exact_attention.rs`, `src/paged_attention.rs`)

One kernel serves prefill, decode and batches, over the contiguous cache and over KVCacheX blocks. The result for a query
row depends only on that row and on the K and V of the positions it may see. It does not depend on how many rows share
the call, how the prompt was chunked, where K and V are stored, or the number of threads.

- Positions are grouped into chunks of 64 by absolute position. Scores, softmax and weighted sums are computed per
  chunk in a fixed order, and chunks are merged in ascending order with a running maximum. The module docs define the
  arithmetic exactly.
- The kernel reads K and V in place through a loader: `head_major_attention_cpu` for the contiguous cache,
  `paged_attention_cpu` for runs of consecutive positions (`KvSpan`; for KVCacheX one per block, from
  `PagedKvCache::read_runs`). `f16`, `bf16` and int8 rows are converted to `f32` one head row at a time.
- With at most 4 query rows, threads split the chunks of each KV head. With more, they split the query rows.
- There are NEON, AVX2+FMA, AVX-512 and portable versions with the same bits. A score is a sum in eight lanes, so a 512-bit register holds the lanes of two keys, not sixteen lanes of one.
- `MININFER_CPU_ISA` selects the kernels of this module and of `src/packed.rs` for tests and comparisons: `scalar`, `neon`, `neon-i8mm`, `avx2`, `avxvnni`, `avx512vnni` (256-bit registers) or `avx512`. `bench --out` records what ran.

`CacheKind::ContiguousMatmul`, `ContiguousRowK`, `Concat` and `KvcachexGather` still use Candle matmuls over dense views.
They are baselines and do not have this property.

### 7.2 CPU weight products (`src/packed.rs`, `src/row_matmul.rs`)

Attention alone is not enough: the products with the weights must not depend on the number of rows either.

- Q8_0, Q4_K, Q5_K and Q6_K weights are repacked at load time and multiplied by integer kernels for NEON, AVX2, AVX-VNNI
  and AVX-512 VNNI. The unpacked copy is dropped.
- There is one packing: groups of eight columns, four consecutive inputs of each column side by side. The wide kernels read it differently: the 512-bit one (Q8_0, Q5_K, Q6_K) puts the lines of two neighbouring groups into
  one register, and the `smmla` one (Q4_K on Arm with i8mm) zips the low and high halves of a line into two columns by eight inputs. A format has a wide kernel only if it read prompts at least 1.10x as fast
  (`results/raw/hosted-kernels-2026-12-26/`).
- Why the width cannot change a result: within a block everything is an exact integer sum. Only the last step of a block rounds, and all kernels do it with the same operations, block after block.
- Other formats use Candle. Where Candle's kernels depend on the row count, `row_matmul` works around it if it can.
- At load time, `is_row_invariant` tests every weight format of the model on the running machine. If one fails, sessions
  and batches refuse to reuse prefixes. `--allow-inexact-reuse` overrides that.

`mininfer verify-reuse` checks the whole path for a given model: it runs the same text with different chunk sizes, forks,
prefix hits, batches and evicted prefixes, and compares K/V, hidden states and logits bit for bit with one cold run.

### 7.3 The rest of a layer on the CPU (`src/cpu_layer.rs`)

Norms, the feed-forward block and the residual additions run on the same threads as the products, a few rows at a time, so that what one step writes is still in the cache of
the core that needs it next. Intermediate results of a layer are not collected into tensors: attention writes its rows straight into its output, and the output matrices add their products to the
residual stream. The norm gives Candle's bits. The activation (`silu`) has an exponential function of its own, written out in plain operations, so it is the same on every machine;
Candle's uses the system's library.

### 7.4 Metal fused SDPA (`--features metal`)

On Metal, attention uses Candle's fused scaled-dot-product attention kernels.

- Single-token decode uses the vector kernel directly on the cache views, without copies.
  `--decode-attention matmul` selects the grouped-matmul path instead. That path is also the
  automatic fallback when the K/V layout does not fit the kernel.
- Multi-token prefill uses the full kernel (`sdpa_full`) on the cache prefix views, with native
  GQA, when the K/V layout fits. Causality is applied inside the kernel when
  `in_kernel_causal_is_safe` holds. Otherwise the kernel receives an explicit expanded causal
  mask. This avoids a causal-masking defect in Candle 0.11.1's in-kernel path (reproduced in
  `examples/sdpa_causal_repro.rs`; docs/upstream-candle.md). The warm-up compiles exactly the
  pipelines this choice uses.
- `--prefill-attention matmul` selects the matmul path for prefill. It is also the automatic
  fallback when the layout does not fit.
- Metal pipelines are compiled on first use. The load-time warm-up absorbs that cost.

The Metal path is validated against the CPU path and against MiniInfer's own uncached reference
path (`tests/metal.rs`, `tests/metal_prefill.rs`).

### 7.5 Attention is not the same for every cache

The attention path is chosen per `KvAccess` value returned by `append`:

- `KvAccess::Dense(KvView)`: MiniInfer runs the matmul path, or the Metal fused kernel, on the
  dense views.
- `KvAccess::Paged`: MiniInfer calls `KvCache::attend`, and the cache computes attention in
  place over its own storage (CPU paged attention or the CUDA kernel).

## 8. The KV cache

### 8.1 The `KvCache` trait (`src/kv_cache.rs`)

Each cache holds the K and V of one request, for every layer.

Geometry and accounting:

- `geometry()`: layer count, KV head count, head dimension, maximum context, element type.
- `len()`: number of committed positions.
- `allocated_bytes()`: bytes reserved by the cache.
- `used_bytes()`: bytes holding committed positions.
- `name()`: short identifier used in reports.
- `stats_json()`: cache-specific counters, reported under the key of the cache's name.

Per-step protocol, for `s` new positions:

1. `begin_step(tokens)`: optional. The default does nothing.
2. For every layer, `append(layer, k, v)`. `k` and `v` have shape `(n_kv_head, s, head_dim)`.
   `append` writes the new K and V at positions `len() .. len() + s`, and returns a `KvAccess`.
3. `attend(layer, q, scale)`: only when `append` returned `KvAccess::Paged`. Called right after
   that `append`. It takes queries of shape `(1, n_head, s, head_dim)` with RoPE applied, and
   returns `(1, s, n_head * head_dim)`.
4. `commit(s)`: after all layers succeeded.

Failure semantics: if the forward pass fails before `commit`, `len()` is unchanged. Slots that
were written for the failed step are overwritten by the next step. `commit` checks that every
layer appended exactly `s` positions, and returns an error otherwise.

Other operations:

- `truncate(len)`: drops positions at or after `len`. Used for in-session prefix reuse. Caches
  that cannot truncate return `Unsupported`.
- `start_request(prompt)`: called once per request before prefill. A cache with its own
  token-level prefix index matches the prompt, positions itself after the reusable prefix, and
  returns `Some(kept)`. The default returns `None`, and the session then applies its own
  longest-common-prefix reuse with `truncate`.

Positions at or beyond `max_ctx` are rejected with `ContextFull` before any write. The generation
loop turns that into a `ContextFull` stop reason rather than an error when the cache fills during
decode.

### 8.2 Built-in caches

**`ContiguousKvCache`** (default, `CacheKind::Contiguous`). Allocates one K buffer and one V
buffer per layer, sized for `max_ctx`, when the session is created. Memory is reserved up front,
so peak usage is predictable. An append copies only the new rows (`slice_set`). Attention reads
prefix views without copying.

K and V are both stored row-major, `(n_kv_head, max_ctx, head_dim)`. On the CPU, every step returns `KvAccess::Paged` and
`attend` runs the kernel of section 7.1 over the buffers in place.

Two variants exist as baselines. `CacheKind::ContiguousMatmul` runs matmul attention over dense views, with K stored
transposed on the CPU, as the default did before 2026-12-22. `CacheKind::ContiguousRowK` does the same with row-major K.

**`ConcatKvCache`** (`CacheKind::Concat`). Grows the history with `Tensor::cat` on every step,
as Candle's `quantized_llama` does. Each step copies the whole history, so decode cost grows with
context length. It is kept only as a comparison baseline for the benchmarks.

**`KvxSeq`** (`CacheKind::Kvcachex` and `CacheKind::KvcachexGather`, feature `kvcachex`). A
handle to one sequence inside a KVCacheX-backed pool. Section 8.3 describes it.

### 8.3 KVCacheX adapter (`src/kvx_adapter/mod.rs`)

KVCacheX is a separate project. MiniInfer depends on it as an optional git dependency, pinned to
a commit of the public repository (`github.com/SJ-Hariharan/KVCacheX`; the revision is in `Cargo.toml`). Both
`kvcachex` and `kvx-paged-attention` use the same revision. The default build does not contain KVCacheX code.

**Ownership.** KVCacheX owns all cache state: block allocation and reclamation, per-sequence
block tables, reference counts, copy-on-write, the exact token-level prefix index, and the K and V
values themselves. MiniInfer owns only the computation of K and V, and the attention. The adapter
translates between the two.

**Pool.** `KvxPool` wraps one `PagedKvCache` and is shared by any number of `KvxSeq` handles
through `Rc<RefCell<Pool>>`. The whole adapter is single-threaded. `KvxPool::for_session` sizes
the pool as `pool_contexts` full contexts of blocks, so that released prompts remain cached for
later requests. Storage is host memory on CPU, and device memory on CUDA. Any other device is
rejected with an explicit error.

**Sequence lifecycle.** A `KvxSeq` has no KVCacheX sequence until one of these happens:

1. `start_request(prompt)` opens a sequence. KVCacheX matches the prompt against the prefix
   index. The adapter always recomputes at least the last prompt token, because its logits choose
   the first output token.
2. If `start_request` was not called, the first forward step opens a sequence for the tokens of
   that step. A prefix hit in that case is safe: those positions already hold the K and V of the
   same tokens at the same positions, and are not rewritten.

Then, for each step:

- `begin_step(tokens)` reserves slots for the new tokens (`append_tokens`). This can trigger
  copy-on-write copies of shared blocks.
- `append(layer, k, v)` writes the new K and V for each layer. Positions already stored (a prefix
  hit or a fork) are skipped. On CPU, the new rows are laid out position-major and stored with
  `write_range`. On CUDA, they are copied device to device with `write_range_device`.
- `attend` or the dense path reads the K and V (section 9).
- `commit(s)` calls `mark_computed`. This makes full blocks visible to later prefix lookups.

The sequence is released when the next request starts, on `truncate(0)`, and on drop. Released
blocks stay in KVCacheX's LRU as reusable prefix blocks until they are evicted.

**Fork.** `KvxPool::fork(parent)` creates a child sequence that shares all of the parent's blocks.
Reference counts increase and nothing is copied. The first append into a shared partial block
copies that block. The parent must have no uncommitted step.

**Errors.** `kvx_err` maps KVCacheX errors:

- `OutOfBlocks` becomes `MiError::OutOfMemory`. The failing operation is atomic, so no state
  changes.
- Any other KVCacheX error becomes `MiError::Cache`.

**Counters.** The adapter keeps `AdapterCounters`, reported under `stats_json()["adapter"]`:

| counter | meaning |
|---|---|
| `paged_attention_calls` | (layer, step) attentions computed in place over the blocks |
| `gather_calls` | (layer, step) attentions that first gathered the sequence into dense tensors |
| `gathered_bytes` | K and V bytes copied out of the blocks by those gathers |
| `written_bytes` | K and V bytes written into the blocks |
| `paged_attention_ns` | wall time in paged attention, including slot lookup and kernel |
| `gather_ns` | wall time in dense gathers (copy and re-layout) |
| `slot_lookup_ns` | part of `paged_attention_ns` spent looking up slot views (host storage) |

KVCacheX's own statistics (block usage, prefix hits, evictions) appear in the same JSON object.

**Block layout.** Each block has the layout `[layer][K | V][slot][kv_head * head_dim]`, with `f32`, `f16` or int8 values
(`--kv-dtype`), on the CPU and on CUDA. Int8 has one `f32` scale per head vector. Values are converted once, when they are
written; forks, evictions and restores move the stored bytes. A value outside the range of the format fails the
write instead of storing infinity.

**Invariants.** `KvxPool::check_invariants()` calls KVCacheX's structural check (block ownership,
reference counts, LRU list, prefix index). Tests use it after sequences of operations.

## 9. Data movement

This section describes what each cache kind copies, by device. Counters in section 8.3 measure
these copies.

### 9.1 Built-in caches

The `ContiguousKvCache` appends only the new rows, and returns views. Attention reads the views.
Nothing else is copied. `ConcatKvCache` copies the whole history on every append.

### 9.2 KVCacheX on CPU

| step | attention path | K and V copied? |
|---|---|---|
| write of new K and V | `write_range` (one copy of the new rows into the blocks) | the new rows only |
| decode, `s = 1` (`CacheKind::Kvcachex`) | CPU attention over borrowed slices of the blocks | no |
| prefill, `s > 1` (`CacheKind::Kvcachex`) | the same kernel over the same slices | no |
| any step with `CacheKind::KvcachexGather` | gather everything, run the matmul path | yes, every step |

`CacheKind::KvcachexGather` is an ablation. It exists to measure what the gather costs, by
making every step use it.

### 9.3 KVCacheX on CUDA (`--features kvcachex-cuda`)

Implemented in `src/kvx_adapter/cuda.rs`. The feature implies `cuda`, `kvcachex`,
`kvcachex/cuda-api`, and `kvx-paged-attention`.

- The KVCacheX `CudaKvStorage` is allocated on Candle's own CUDA stream
  (`CudaKvStorage::on_stream`). KVCacheX copies and Candle kernels therefore run in stream order.
  No extra synchronisation and no second stream are needed.
- Writes are device-to-device copies (`write_range_device`) from Candle tensors.
- Attention for both prefill and decode uses KVCacheX's `kvx-paged-attention` kernel. The kernel
  is compiled with NVRTC when the pool is created. It reads K and V in place through the block
  table. It is launched on Candle's stream from a Candle `CustomOp1`, and returns a Candle tensor.
- No K or V crosses the PCIe bus, and no dense copy is made.

Limits:

- K and V are `f32`, `f16` or int8 (f16/int8 since E46, through fused-dequant split-K decode and
  the paged flash prefill of E48). The default on CUDA is `f16`.
- The reference attention algorithm attends at most `kvx_paged_attention::MAX_CONTEXT` (12288)
  positions per call, and MiniInfer refuses longer calls on it. The default split-K algorithm, which
  f16/int8 pools require, has no such check.
- Gather mode is not implemented on device storage. `KvxSeq` reports `Unsupported` if a dense
  gather is requested on CUDA.

Status: validated on Tesla T4s through the GPU sessions described in `GPU_VALIDATION.md` (Kaggle
and Colab). The CUDA path has not been run on the development machine.

### 9.4 Metal

The model runs on Metal with the native contiguous cache (section 8.2) and the fused SDPA kernels
(section 7.4). KVCacheX has no Metal storage. `KvxPool::new` rejects Metal devices with an
explicit error. There is no fallback to another cache or device.

## 10. Sessions and generation (`src/generate.rs`)

`Session` holds a model reference, one KV cache, and the token history that cache holds. Sessions
do not share caches.

`generate(prompt, max_new, sampler, on_token, is_stop)` runs these phases:

1. **Prefix reuse.**
   - If the cache implements `start_request` (KVCacheX), the cache decides how many prompt
     tokens are already stored.
   - Otherwise, when `reuse_prefix` is enabled, the session keeps the longest common prefix of its
     previous history and the new prompt, and truncates the rest.
   - In both cases at least one prompt token is recomputed, so the logits for the first output
     token exist.
2. **Chunked prefill.** The remaining prompt is processed in chunks of `prefill_chunk` tokens.
   This bounds the transient activation memory, which grows with the chunk size times the
   context length.
3. **Decode.** One token at a time, until a stop token is sampled, `max_new` tokens have been
   produced, the context limit is reached, or the `on_token` callback returns `false`.

`GenStats` reports the prompt, reused, and prefilled token counts, prefill time, time to first
token, decode time and rate, the stop reason, and cache bytes in use and reserved.

## 11. Multi-sequence execution (`src/batch.rs`)

### 11.1 Batched decode step

`LlamaModel::forward_decode_batch(tokens, caches)` runs one decode step for `B` independent
sequences:

- Embedding, the Q, K, and V and output projections, the MLP, and `lm_head` run once over `B`
  rows.
- RoPE is applied per row, at each sequence's own position.
- Attention runs per sequence, against that sequence's own cache. Each cache may be dense or
  paged.
- All caches are validated before any work starts.
- If any layer fails, no cache is committed.

### 11.2 `BatchEngine`

`BatchEngine` keeps a request queue and an active set. Each engine step does three things in
order:

1. **Admission.** While the active set is smaller than `max_batch`, and (for a KVCacheX pool) the
   request fits in the pool, the next request is admitted. By default (`Admission::Shared`) it fits if there is room for
   the blocks in use now (shared ones counted once), what the admitted requests may still add, and what the new request
   adds: its prompt without the blocks already in the pool, and its answer. `Admission::PerRequest` instead reserves
   `ceil(min(prompt + max_new, max_ctx) / block_size)` blocks for each. Admitted requests run
   their chunked prefill, and sample their first token.
2. **Decode.** One batched decode step over all active sequences.
3. **Completion.** A sequence finishes at a stop token, its token budget, or the context limit.
   Its cache is released immediately, so its blocks can be reused.

Requests join and leave between decode iterations. This is iteration-level scheduling.

Requests that are too large for the pool are rejected when they are submitted, not later.

`BatchConfig.schedule` decides how prefill shares time with decode (E29, 2026-12-08):

- `Serial` (default): an admitted request's whole prompt is prefilled before the next decode
  step, so a long prompt stalls every active decoder for its full prefill.
- `Chunked { budget }`: admitted requests wait in a prefilling queue; each iteration prefills at
  most `budget - active` prompt tokens (never fewer than `budget / 8`), head of line first, then
  runs one decode step for the active set.
- `Mixed { budget }`: the same allowance, but decode rows and prompt chunks go through **one**
  forward (`LlamaModel::forward_mixed`: rows of all segments concatenated for the projections and
  MLP, per-row RoPE positions, attention per segment with its own cache and causal mask, logits
  only for rows that need them).

Measured on the M1 CPU (4 decoders with 256-token prompts generating 96 tokens; 4 arrivals of
768 tokens, one every 500 ms): a 128-token budget cuts the decoders' p99 inter-token gap from
about 2.2 s to about 0.5 s at unchanged throughput, and raises arrival time-to-first-token by
about 28%; a 32-token budget gives about 0.19 s p99 but costs about 22% throughput and nearly
doubles TTFT. `Mixed` and `Chunked` were indistinguishable on the CPU (BENCHMARKS.md section 8).

Under `Chunked` and `Mixed`, a waiting request is admitted (and its prefix looked up in the
KVCacheX prefix cache) only while the prompt tokens still queued for prefill are fewer than the
iteration's allowance. Admitting earlier would look the prefix up before an earlier request's
shared blocks were computed, and nothing would be reused.

### 11.3 Not implemented

- Prefill/decode scheduling that adapts the budget to a latency target (the budget is fixed).
- Preemption of active sequences.
- Batched attention kernels. Attention runs once per sequence.
- Multi-threaded serving. The engine is single-threaded, and the KVCacheX pool is not `Send`.

### 11.4 Guessing ahead (`src/draft.rs`)

A decode step can carry more than one row of a sequence: the token that is certain, and guesses for the ones after it. On the CPU a row
gets the same bits in any grouping (section 7.1), so the logits of a right guess are those of the step it saves.

1. **Guess.** `Lookup` finds the longest match (at most 4 tokens, the latest if there are several) of the end of the text in the text before it, and copies what
   followed there. It keeps, per match length, how often its guesses were right.
2. **Choose.** `choose` takes the likeliest guesses of all sequences while they raise the expected tokens per time. The time of a step by its number
   of rows and by context length was measured on an M1 (`examples/guess_cost.rs`). On another machine a poor fit costs speed, never an answer.
3. **Check.** The sampler walks the rows in order and stops at the first token that is not the guess. It draws as many random numbers as without
   guesses, so sampled answers stay the same too.
4. **Commit.** K/V of guesses waits outside the cache. `KvCache::commit_first` stores the rows that turned out right. A KVCacheX pool never holds a
   guess, so no other request can find one.

On the CPU it is refused for caches whose results depend on the step size. `tests/guesses.rs` compares K/V, logits and answers with plain decoding for
three architectures, three K/V formats, both caches, one and several requests, and guesses that are right, wrong or random.

**On CUDA** the ordinary path gives other bits for other step sizes, so guesses are checked by a step made for it (`DeviceStep::with_rows`): greedy answers of one sequence over the contiguous cache with `f32`
or `f16` K/V, and only if every matrix is Q8_0, Q4_K or Q6_K. Attention, norms and activations run row by row with the kernels of the one-row step. The products read each weight once for
all rows (`src/cuda_decode/gemv_rows.cu`) and do for each row what the one-row kernel does, in the same order. A step has a fixed number of rows (4), so that it can be replayed as a CUDA graph. Whether a guess is
worth it is decided from the times of both kinds of step in the same answer, not from the M1's table. `tests/cuda.rs` compares logits, K/V and answers with one-row steps, bit for bit.

## 12. Sampling (`src/sampling.rs`)

Supported strategies are greedy selection, and temperature sampling with top-p filtering. Sampling
can be seeded, so repeated runs with the same seed produce the same tokens. The sampler receives a
logits vector, which must be finite (section 13).

For an answer in JSON (`src/json.rs`), the sampler follows the object byte by byte and makes every token impossible that could not continue it. Once the
object is closed, only a stop token is possible. A guess that would leave the object is never the token chosen, so guessing works as before.

## 13. Errors

Every fallible operation returns `Result<_, MiError>`. The variants are:

| variant | used for |
|---|---|
| `Unsupported` | a feature or combination that this build or device does not provide |
| `Config` | invalid configuration, bad shapes, out-of-range layer or token ids |
| `Weights` | GGUF or tensor problems |
| `Tokenizer` | tokenizer loading or encoding problems |
| `ContextFull` | a position at or beyond `max_ctx` |
| `OutOfMemory` | allocation failure, including exhausted KVCacheX blocks |
| `Cache` | cache state inconsistencies and other KVCacheX errors |
| `Numerical` | non-finite logits |
| `Device` | device creation or selection failures |
| `Candle` | errors from Candle, converted with `?` |
| `Io` | file access |

Two checks are made early on purpose:

- Non-finite logits are reported as `Numerical`, rather than sampled.
- Token ids at or above the vocabulary size are rejected as `Config` before the embedding lookup.

## 14. Device selection and backends (`src/device.rs`)

The backend is chosen from the command line, and the build must contain it. Requesting a backend
that the build lacks is an error. There is no silent fallback to the CPU.

- **CPU** (default build). Validated. The default thread count is the number of performance
  cores. Attention uses the exact kernel (`src/exact_attention.rs`) for prefill and decode, over the contiguous cache and
  over KVCacheX blocks; only the baseline caches use the matmul path. The `metal-sdpa` attention choice is refused on CPU.
- **Metal** (`--features metal`). Described in sections 6, 7.4, and 8.2.
- **CUDA** (`--features cuda`). Candle's CUDA backend, device 0 (`CUDA_VISIBLE_DEVICES` selects
  another). Run and validated on one Kaggle Tesla T4 under Linux; compiled for native Windows in
  CI but not run there (docs/platform-support.md).

## 15. Feature matrix

| feature | enables | notes |
|---|---|---|
| default (no features) | CPU backend, the contiguous cache with exact attention, and the baseline caches (`ContiguousMatmul`, `ContiguousRowK`, `Concat`) with matmul attention | the default build contains no KVCacheX code |
| `metal` | Candle Metal backend and Metal quantized kernels; fused SDPA decode and prefill; `--decode-attention` and `--prefill-attention` choices | cache is contiguous (row-major K); KVCacheX is rejected on Metal |
| `kvcachex` | KVCacheX as the paged cache on the CPU (`CacheKind::Kvcachex`, `KvcachexGather`), with host storage (`f32`, `f16`, int8), forks, the prefix cache, and exact attention over the blocks | adds the pinned KVCacheX git dependency |
| `cuda` | Candle CUDA backend | requires the CUDA toolkit to build and an NVIDIA GPU to run |
| `kvcachex-cuda` | `cuda` + `kvcachex` + KVCacheX device storage on Candle's stream + the `kvx-paged-attention` CUDA kernels for prefill and decode | `f16` (default), `f32` or int8 K and V; at most 12288 attended positions on the reference algorithm only (split-K is the default); no gather mode on device |

Benchmarks and examples that need KVCacheX are gated by `required-features` in `Cargo.toml`
(for example `kvx_ops_bench` requires `kvcachex`).

## 16. Memory accounting (`src/memory.rs`)

Before weights are loaded, the CLI reads only the GGUF header and estimates the peak memory use.
The estimate is the sum of:

- the weights,
- on CPU, a second copy of the weights that Candle repacks (not of those that MiniInfer packs itself),
- the full KV reservation for `max_ctx`,
- transient activations for one prefill chunk at full context,
- the RoPE tables.

The run is refused with an itemised error if the estimate exceeds the budget. The default budget
is half of the physical memory on the CPU, the recommended working set on Metal and the free device memory on CUDA, and `--mem-budget-mb` overrides it. Peak resident memory and CPU time
are read through `peak_rss()` and `cpu_time_s()`: `getrusage` on macOS and Linux,
`K32GetProcessMemoryInfo` (peak working set) and `GetProcessTimes` on Windows.

The estimate is intended to be close to the measured peak. Measured values are in
[BENCHMARKS.md](../BENCHMARKS.md).

## 17. Design decisions

| decision | reason |
|---|---|
| Candle for tensors, GGUF and the GPU matmuls; own CPU kernels | Candle's CPU kernels round differently depending on the number of rows, which would make reuse inexact |
| three close model families (dense `llama`, `qwen2`, `qwen3` GGUF) | small practical instruct models use them; one forward pass serves all three; Q8_0 keeps quantization error low enough for validation |
| contiguous preallocated KV as the default | a single request has no fragmentation to recover across requests, and paging adds indirection on every access |
| guesses are copied from the text, not made by a second model | a second model costs memory and time on every token; a copied guess costs nothing until a step checks it, and most text that is worth guessing (quotes, edits, code) repeats the prompt (section 11.4) |
| `f32` KV by default on the CPU and Metal | the reference for the other formats; `f16` halves the memory at the same perplexity within its uncertainty |
| fixed arithmetic per position on the CPU | a token gets the same bits in a prefill chunk, a decode step, a batch or after a prefix hit, so reuse cannot change the output (sections 7.1, 7.2) |
| warm-up at load | moves one-time repacking and pipeline compilation out of the first request's time to first token |
| KVCacheX as a pinned external dependency, not copied | keeps block management in one project; the default build stays independent of it |
| no silent backend fallback | a run requested on one backend either uses it or fails, so results are attributable to the backend named |

## 18. Known limitations

- Dense `llama`, `qwen2` and `qwen3` GGUF only.
- The server listens on loopback only unless it has an API key, and has no TLS ([server.md](server.md)). Requests are read in parallel, but one thread drives the engine.
- Int8 K and V need the KVCacheX cache on the CPU.
- Results are independent of scheduling on the CPU only, and only on one machine with one version of its system: other CPU families give other bits, and so did an update of macOS (`results/raw/m1-clean-base-2026-12-26/`).
- The batch engine has no preemption.
- Attention for a batch runs once per sequence. There are no batched attention kernels.
- On the CPU, decoding from KVCacheX blocks is slower than from the contiguous cache (0.941x after 512 tokens, 0.872x after 2048 on an M1, `results/raw/m1-clean-base-2026-12-26/`).
- KVCacheX sequences cannot be truncated to a non-zero length. Prefix reuse for them goes through
  `start_request`.
- CUDA paths are compiled in CI only. Runtime validation: a Kaggle Tesla T4 on Linux
  (`GPU_VALIDATION.md`) and an RTX 4070 Laptop GPU on native Windows (experiment log E23; the
  KVCacheX CUDA path was not run there).

## 19. Related documents

- [BENCHMARKS.md](../BENCHMARKS.md): measured performance, with methodology.
- [GPU_VALIDATION.md](../GPU_VALIDATION.md): the Linux CUDA validation procedure.
- [platform-support.md](platform-support.md): platforms, Windows setup.
- KVCacheX repository: `https://github.com/SJ-Hariharan/KVCacheX`, pinned revision in section 8.3.
