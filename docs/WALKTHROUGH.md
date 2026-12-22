# MiniInfer walkthrough (study notes)

Three things to be able to explain without notes: what one decode step does, where KVCacheX
plugs in, and why decode on the T4 is bound by per-kernel latency rather than by memory
bandwidth. Sections 1 and 2 describe the CPU path of 2026-12-22.

## 1. One request, end to end

`Session::generate` (src/generate.rs):
1. **Prefix reuse.** The cache is asked whether it already holds a prefix of the prompt
   (`start_request`; KVCacheX answers from its prefix index). Otherwise, with `reuse_prefix`, the
   session compares the prompt with its own history and keeps at most all but the last prompt
   token, because that token's logits choose the first output token. (A cache-reported prefix is
   trusted as returned; the KVCacheX adapter also leaves at least one token to compute.)
2. **Chunked prefill.** The rest of the prompt runs through `LlamaModel::forward` in chunks of
   `prefill_chunk` (default 512) tokens. Only the final chunk computes logits.
3. **Decode loop.** Sample a token, append it, run `forward` on that single token, repeat until
   EOS, `max_new` or the context is full.

`LlamaModel::forward` (src/model.rs), per layer:
- RMSNorm → Q/K/V projections (quantized matmuls; on the CPU `src/row_matmul.rs` and `src/packed.rs`) → reshape
  to heads → RoPE
  (interleaved, `rope_i`, at absolute positions `offset..offset+s`).
- `attention`: `cache.append(layer, k, v)` writes this step's K/V and returns how to read the
  history: `KvAccess::Dense(views)` (MiniInfer's own matmul/fused attention runs over dense views)
  or `KvAccess::Paged` (the model hands attention to the cache, `cache.attend`; each cache
  implementation brings its own storage and kernel).
- Output projection + residual, RMSNorm, SwiGLU feed-forward + residual.
- After the last layer `cache.commit(s)`; then, only if logits were requested, the final norm
  and LM head.

Attention without copying K/V for grouped-query heads: query head `h` uses KV head `h / g`
(`g = n_head / n_kv_head`), so the queries are reshaped to `(n_kv_head, g * s, d)` and multiplied
by each KV head once. That is the matmul path of the GPU backends and of the comparison baselines.

On the CPU, prefill and decode use one kernel, `src/exact_attention.rs`, which reads K/V in place from the contiguous
cache or from KVCacheX blocks. It walks positions in chunks of 64 counted from position 0 and computes query rows in
groups of four, filling up incomplete groups. A row therefore goes through the same operations in a prefill chunk
and in a decode step, and gets the same bits. `mininfer verify-reuse` (`src/reuse.rs`) checks that.

## 2. Where KVCacheX plugs in

`--cache kvcachex` builds `KvxSeq` (src/kvx_adapter/mod.rs), a `KvCache` backed by a shared
KVCacheX `PagedKvCache`:
- `begin_step` reserves block-table slots for the new tokens in the KVCacheX manager;
  `commit` marks them computed, which publishes completed full blocks to the prefix index.
- `append` writes only positions not already stored (a prefix hit or fork already holds them) and returns
  `Paged`: nothing is gathered. (`--cache kvcachex-gather` is a baseline that copies everything into dense views.)
- `attend` on the CPU borrows the K/V blocks in place with `read_runs` (one block-table walk per layer, no
  copy) and runs the exact kernel over those runs. On CUDA it calls the KVCacheX paged-attention kernel
  (split-K).
- Tests: `tests/reuse.rs` compares blocks, forks, prefix hits, eviction and restore with a cold run, bit for bit, on a
  synthetic model in CI. `tests/kvcachex.rs` compares KVCacheX with the native cache on a real model.

## 3. The CUDA decode step, and why it is latency-bound

On CUDA, greedy decode on the native contiguous cache (the default; other configurations fall
back to `forward`) does not call `forward`. `decode_step_device` (src/model.rs)
runs a fixed sequence of kernels that reads the token and position from device memory
(`DeviceStep`, src/cuda_decode/mod.rs). Because no kernel argument depends on host values, after
two warm-up steps it is captured once as a **CUDA graph** and replayed every token (E31). The host
still reads the sampled token back each step. Per layer: the fused
add + RMSNorm (also writing an int8 copy of its output), the Q8_0 GEMVs for QKV / output /
gate-up / down (E32, own dp4a kernel, for Q8_0 weights outside exact mode), `mi_kv_write` (RoPE applied on write), `mi_attn_part`
(split-K attention over 64-position partitions; with f16 K/V and head size 64 or 128 the
vectorized `mi_attn_part_vec_*` of E36, one 16-byte load per lane) and
`mi_attn_combine`.

What the measurements say (ENGINEERING_LOG E31-E32, nsys on the T4, SmolLM2-360M, 512 tokens):
- Before E31: 920 kernels per token launched one by one from the host, GPU busy ~86% of the
  time. Llama-3.2-1B (3x the weights, half the layers) decoded only 7% slower than SmolLM2,
  which a bandwidth-bound engine could not do: cost followed the number of operations, not bytes.
- After E31/E32: ~450 kernels per token in one graph, but the GPU is still idle ~21% of each
  token's span, and the GEMVs reach ~215 GB/s (67% of the T4's 320 GB/s) while the step as a
  whole moves ~386 MB in ~4 ms (~100 GB/s). Each kernel is small (one layer's matrix, a few
  microseconds), so fixed per-kernel costs (launch latency inside the graph, ramp-up and tail of
  each kernel, dependencies between consecutive kernels) dominate. A faster GEMV mostly turned
  into idle time (E32 notes). The next step would be fewer, larger kernels (fusing a GEMV with
  its producer), not more bandwidth.
- At long context, attention becomes the largest single cost (1.75 ms per token at 2048
  positions, about 15% of bandwidth): also latency-bound. E36 replaced its 2-byte scalar loads
  with coalesced 16-byte loads: decode 1.14-1.30x faster at 2048 tokens on the T4 (s17).

## 4. Probe questions (short answers)

1. *Why recompute at least one prompt token on a prefix hit?* Its logits are needed to sample
   the first output token.
2. *Why chunk the prefill?* To bound activation memory (and score tensors) per forward pass.
3. *How does GQA avoid copying K/V per query head?* Query head `h` maps to KV head `h / g`;
   queries are grouped so each KV head is multiplied once.
4. *What does `KvAccess::Paged` mean?* The model delegates attention to the cache (`attend`)
   instead of receiving dense K/V views; each cache supplies its own storage and kernel
   (KVCacheX is one).
5. *Why can KVCacheX skip writing some positions?* A prefix hit or fork already holds their
   K/V; `append` starts at `max(len, computed_floor)`.
6. *Why must the CUDA graph step read the position from device memory?* A captured graph replays
   fixed launches with fixed arguments; a host-side position would be baked into the capture.
7. *What evidence says decode was host/launch-bound before E31?* 920 kernels per token and a
   3x larger model decoding only 7% slower.
8. *Why did a faster GEMV barely help SmolLM2?* The saved time became idle gaps between small
   kernels: per-kernel latency, not bandwidth, limits the step.

## 5. A change you could make yourself

Add a `--print-kv-bytes` flag to `mininfer run` that prints `KvGeometry::bytes_per_position()`
and `KvGeometry::bytes_full()` for `--max-ctx` (src/kv_cache.rs; `mininfer info` already prints
the per-position figure), then check by hand that for SmolLM2-360M with f32 KV (32 layers, 5 KV
heads, head dim 64) it is 32 × 5 × 64 × 4 × 2 = 81,920 bytes per position (half that with the
f16 KV that CUDA uses by default). Add a CLI test in `tests/cli.rs` that runs it on the synthetic fixture.
