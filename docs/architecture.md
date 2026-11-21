# Architecture

MiniInfer is a single-user inference runtime for one dense Llama-family GGUF model. Candle
provides tensors, quantized matmul kernels and fused elementwise ops (RMSNorm, RoPE,
softmax). MiniInfer owns everything above that: weight validation, the forward pass, the
KV cache, sessions, generation, memory accounting and benchmarking. It does not call any
Candle model or generation code at runtime; `candle-transformers` is a dev-dependency used
only as an independent reference in tests.

```
                 mininfer CLI (run / info / bench)            examples/ (margins, attn_bench, mem_phases)
                              |
        +---------------------+----------------------+
        |                     |                      |
   memory.rs             generate.rs            tokenizer.rs / sampling.rs
   pre-flight estimate   Session:               HF tokenizer.json checked against GGUF vocab,
   budget check          - prefix reuse         ChatML template, stop ids, streaming decode;
   peak RSS, CPU time    - chunked prefill      greedy / seeded temperature + top-p
        |                - decode loop, stops
        |                     |
        |                model.rs  LlamaModel::forward(tokens, &mut dyn KvCache, Logits)
        |                - GGUF header -> LlamaConfig (config.rs), tensor inventory validation
        |                - quantized embedding shared with tied lm_head (no f32 copy)
        |                - per layer: RMSNorm, QKV (QMatMul), RoPE (interleaved), GQA attention
        |                  without K/V replication, output proj, SwiGLU MLP, residuals
        |                - forward_uncached(): independent reference path for tests
        |                     |
        |                kv_cache.rs  trait KvCache
        |                +--------------------+----------------------+------------------------+
        |                | ContiguousKvCache  | ConcatKvCache        | KvxCache (feature)     |
        |                | preallocated,      | grow by Tensor::cat  | adapter to the separate|
        |                | K transposed (CPU) | (comparison only)    | KVCacheX project       |
        |                +--------------------+----------------------+------------------------+
        |                     |
        +------------- candle-core / candle-nn 0.11.1 (CPU, Metal; CUDA flag untested)
```

## Forward pass

For `s` new tokens at positions `offset..offset+s` (`offset = cache.len()`):

1. `cache.begin_step(tokens)` (no-op except for KVCacheX, which reserves slots).
2. Embedding lookup directly from the quantized `token_embd` (`QTensor::embedding`).
3. Per layer: `rms_norm`; Q, K, V projections (`QMatMul`); reshape to heads; interleaved RoPE
   (`rope_i`, the GGUF llama convention) using cos/sin tables of the training context;
   `cache.append(layer, k, v)` returns K/V views over `0..offset+s`;
   attention; output projection; residual; `rms_norm`; `silu(gate) * up`; down; residual.
4. `cache.commit(s)` only after every layer succeeded, so a failed step leaves the cache
   consistent.
5. Logits: none (intermediate prefill chunk), last position only (generation), or all
   positions (tests).

**GQA without replication.** Query head `h` uses KV head `h / g` (`g = n_head / n_kv_head`).
Reshaping Q from `(n_head, s, d)` to `(n_kv_head, g*s, d)` groups each KV head's queries into
one batched matmul, so K and V are never copied `g` times (Candle's `quantized_llama` uses
`repeat_kv`). Unit test `grouped_attention_equals_replicated` checks the equivalence.

**Masking.** Decode (`s = 1`) needs no mask. Prefill adds an `(s, offset+s)` additive mask
that allows query `i` to see keys `0..=offset+i`, which also covers chunked prefill and
prefix reuse. On Metal the fused prefill can avoid this mask (in-kernel causal) or pass it
expanded to (1, H, s, L); see Backends.

## KV cache

Interface (`trait KvCache`): `append` / `commit` / `truncate` / `len`, memory accounting
(`allocated_bytes`, `used_bytes`), and two optional hooks: `start_request(prompt)` for
caches with their own prefix index, and `begin_step(tokens)`.

`ContiguousKvCache` is the default. It allocates `n_layer x 2` buffers for `max_ctx`
positions at session creation, so memory is reserved up front and is predictable. An
append copies only the new rows (`slice_set`); attention reads prefix views with no copy.
On CPU, K is stored as `(n_kv_head, head_dim, max_ctx)`: then `q @ K^T` reads a row-major
prefix view, which measured 1.8x faster attention at L = 2048 than the transposed strided
view, and +29% end-to-end decode at 1984 tokens (experiment log E7, E8). On Metal, Candle
0.11.1's matmul rejects that view, so Metal stores K row-major like V (E9).

`ConcatKvCache` reproduces Candle's `quantized_llama` strategy (grow by `Tensor::cat`) as a
measured baseline: −43% decode at 1984 tokens versus the default (E8).

Positions beyond `max_ctx` are rejected with `ContextFull`; the generation loop stops with
`StopReason::ContextFull` instead of failing when the cache fills during decode. A session's
cache is private to it (no sharing between sessions).

## Sessions and generation (`generate.rs`)

`Session` = model reference + one KV cache + the token history that cache holds.
`generate(prompt, max_new, sampler, on_token, is_stop)`:

1. **Prefix reuse.** If the cache implements `start_request` (KVCacheX), it decides how many
   prompt tokens are already stored. Otherwise, with `reuse_prefix`, the session keeps the
   longest common prefix of the previous history and the new prompt and truncates the rest.
   At least one prompt token is always recomputed, because its logits choose the first
   output token.
2. **Chunked prefill** of the remaining prompt in chunks of `prefill_chunk` tokens, which
   bounds transient activation memory (attention scores grow with chunk x context).
3. **Decode** one token at a time until a stop token, `max_new`, the context limit, or the
   callback returns `false`.

`GenStats` reports prompt/reused/prefilled tokens, prefill time, TTFT, decode time and rate,
the stop reason, and cache bytes in use and reserved.

## Memory accounting (`memory.rs`)

Before loading weights, the CLI reads only the GGUF header and estimates the peak:
weights + (CPU only) Candle's repacked weight copy + the full KV reservation + transient
activations for one prefill chunk at full context + RoPE tables. The run is refused with an
itemised error if that exceeds the budget (default: 50% of physical memory, or
`--mem-budget-mb`). Measured: estimate 1104 MiB vs 1138 MiB peak RSS for a 511-token
prefill at `max_ctx` 2048 (E6). `peak_rss()` and `cpu_time_s()` use `getrusage`.

## Backends

- Metal (`--features metal`): attention uses Candle's fused SDPA kernels. Single-token decode
  uses the vector kernel on the cache views in place (E13, E13b); `--decode-attention matmul`
  selects the grouped-matmul path, which is also the automatic fallback when the K/V layout does
  not fit the kernel. Prefill (`PrefillAttention`, E14) with more than one token uses the full
  kernel (`sdpa_full`) on the cache prefix views in place, with native GQA, when the K/V layout
  fits. Causality is in-kernel when `in_kernel_causal_is_safe` holds; otherwise the kernel gets an
  explicit expanded causal mask, which avoids a Candle 0.11.1 in-kernel causal bug.
  `--prefill-attention matmul` selects the matmul path, which is also the automatic fallback when
  the layout does not fit. Pipelines compile on first use; the load-time warm-up absorbs this.
  Validated against CPU and against MiniInfer's own uncached path (tests/metal.rs,
  tests/metal_prefill.rs).
- CPU: default, validated. Default threads = performance cores (E3). Attention is always the
  matmul path; E14 does not change it, and `metal-sdpa` is refused on CPU.
- CUDA (`--features cuda`): an untested flag; never built or run here.
Requesting a backend that the build lacks is an error; there is no silent CPU fallback.

## KVCacheX (optional, separate project)

`--features kvcachex` adds `KvxCache`, which uses the KVCacheX crate as an optional git
dependency pinned to a public commit (github.com/SJ-Hariharan/KVCacheX, `3ad9f1e`; it was a
sibling path dependency during development, E11). KVCacheX's code is not copied or modified. The default build and the
KVCacheX build stay independent. KVCacheX manages blocks and the cross-request exact
prefix index. Attention reads a dense mirror of the active sequence, filled once per
request from KVCacheX and then appended incrementally. The gather-per-step mode is kept as
an ablation. See [kvcachex-evaluation.md](kvcachex-evaluation.md).

## Design decisions and rejected options

| decision | reason |
|---|---|
| Candle for tensors and kernels | mature quantized GGUF matmul on CPU (NEON) and Metal; writing kernels without profiling evidence is out of scope |
| one model family (dense llama GGUF), SmolLM2-360M Q8_0 | smallest practical instruct model; matches Candle's GGUF reader; Q8_0 keeps quantization error small for validation |
| contiguous preallocated KV, no PagedAttention | single request: no fragmentation across requests to recover, while paging costs indirection (research-audit.md) |
| no continuous batching, no speculative decoding | single-user target; published Apple-Silicon evidence shows speculative decoding slowed decode (research-audit.md) |
| f16 KV optional, f32 default | f16 halves KV memory but measured no CPU speed gain (E7); quality checked only by a logit-difference test |
| warm-up at load | moves one-time repacking / pipeline compilation out of the first request's TTFT (E5) |
