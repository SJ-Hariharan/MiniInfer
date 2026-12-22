# KVCacheX integration evaluation (historical, 2026-11-21)

> **Superseded.** This page evaluates the first adapter (KVCacheX `3ad9f1e`, dense *mirror* and
> *gather* modes). The mirror mode was removed on 2026-11-29: KVCacheX now owns the KV blocks of
> every sequence and decode attention reads them in place. For the current design see
> [ARCHITECTURE.md](../../docs/architecture.md), for current measurements [BENCHMARKS.md](../../BENCHMARKS.md)
> and [MINIINFER_IMPLEMENTATION_REPORT.md](../agent-notes/dev-notes/MINIINFER_IMPLEMENTATION_REPORT.md). The numbers
> below describe the old adapter only.

KVCacheX (a separate project published at github.com/SJ-Hariharan/KVCacheX; evaluated here from
a sibling checkout, and since pinned in `Cargo.toml` to public commit `3ad9f1e`)
is a paged KV block manager with an exact, token-verified prefix cache and CPU/CUDA block
storage. This evaluation asked whether it improves real MiniInfer inference workloads.
KVCacheX was used read-only: no file in it was changed, its tests are untouched, and
MiniInfer builds and tests without it.

## What was inspected

- `CacheManager` / `PagedKvCache<CpuKvStorage>`: `create_sequence(namespace, prompt)` returns
  `cached_tokens` (full-block prefix hits); `append_tokens` reserves slots; `write_range`
  writes K/V for not-yet-computed positions; `read_range_into` gathers positions in order;
  `mark_computed` publishes blocks to the prefix index; `release` returns blocks to an LRU
  free queue from which prefix hits can revive them.
- Storage is f32, block-major, host memory, allocated in full at construction.
- Its own test suites (unit, model-based property tests, invariants) were not run or
  changed here. Its Candle reference integration (`integrations/candle`) was read to follow
  the established usage pattern.

## Adapter boundary (`src/kvx_adapter.rs`, feature `kvcachex`)

MiniInfer's `KvCache` trait needed two optional hooks, which default to no-ops for the
native caches:
- `start_request(prompt)`: the cache matches the whole prompt against its index and positions
  itself after the reusable prefix, always leaving the last prompt token to compute.
- `begin_step(tokens)`: lets KVCacheX reserve slots for decode tokens.

Copies per layer and step:
- write: new K/V `(kv_heads, s, d)` → position-major rows → `write_range` (O(s));
- **gather mode**: `read_range_into` of all L positions, then re-layout into the dense
  tensors attention needs (O(L) per layer per step);
- **mirror mode (default)**: a MiniInfer `ContiguousKvCache` holds the active sequence. The
  reused prefix is gathered from KVCacheX once per request (O(prefix) per layer), and new
  rows are appended to both. Attention reads the mirror.

## Correctness

`tests/kvcachex.rs` (both precision modes, see experiment log E2):
- without reuse, KVCacheX (mirror and gather) gives the same 24 greedy tokens as the native
  cache;
- with prefix hits, across alternating system prompts, every request's output equals a
  fresh session's, and mirror equals gather.

## Results (CPU, M1, 32 generated tokens, 6 runs after 2 warm-up, arms interleaved per request)

Raw: `results/raw/kvx_alternating_cpu.json`, `kvx_prefix-reuse_cpu.json`,
`kvx_alternating_cpu_pool1.json`.

**Alternating prefixes** (A, B, A, B, ...: the workload KVCacheX targets). In-session LCP
reuse cannot help here: it only remembers the previous request.

| prompt | arm | reused | TTFT p50 | decode tok/s | KV reserved |
|---:|---|---:|---:|---:|---:|
| 528 | no reuse | 0 | 2589.8 ms | 60.56 | 160 MiB |
| 528 | LCP reuse | 0 | 2602.7 ms | 60.25 | 160 MiB |
| 528 | KVCacheX mirror | 512 | **162.3 ms** | 59.75 | 800 MiB |
| 528 | KVCacheX gather | 512 | 161.3 ms | 24.70 | 640 MiB |
| 1040 | no reuse | 0 | 5386.3 ms | 47.81 | 160 MiB |
| 1040 | LCP reuse | 0 | 5718.2 ms | 47.54 | 160 MiB |
| 1040 | KVCacheX mirror | 1024 | **220.9 ms** | 46.00 | 800 MiB |
| 1040 | KVCacheX gather | 1024 | 205.1 ms | 12.96 | 640 MiB |

With a pool of 1 context (320 MiB including the mirror), 1040-token prompts: 976 tokens
reused despite 35 evictions; TTFT 479.2 ms vs 5391.0 ms; decode 48.74 vs 49.30 tok/s.

**Single shared prefix** (the case native LCP reuse already covers): LCP reuse TTFT 126.4 /
152.1 ms vs KVCacheX mirror 154.3 / 211.5 ms at 528 / 1040 tokens. KVCacheX is
block-granular (16 tokens) and pays the gather at request start, so it is slightly slower
here.

## Verdict

| metric | finding |
|---|---|
| prefix reuse / recomputed tokens | alternating: 512 / 1024 of 528 / 1040 tokens reused (0 with LCP) |
| TTFT | 16x (528) and 24x (1040) lower than no reuse on alternating prefixes |
| decode throughput | mirror: within noise of native; gather: −59% to −73% |
| memory | pool of N contexts costs N x the native reservation, plus the mirror |
| hit rate | 384 / 520 queried blocks (includes each prefix's cold first occurrence) |
| lookup overhead | not separately timed; included in TTFT (154 vs 126 ms on the shared-prefix case) |

The integration stays, **optional**, in mirror mode. It is worth enabling when a
single-user workload switches between several long, repeated prefixes (several system
prompts or documents), and when the extra memory fits the budget. For one repeated prefix,
the built-in LCP reuse is simpler, uses less memory and is faster.

## Changes KVCacheX would need for a zero-copy path (documented, not made)

1. Contiguous-per-sequence storage, or a dense attention kernel that reads block tables
   directly (a CPU paged-attention kernel). Either would remove the mirror and its memory.
2. Lazy allocation of the block pool (it is allocated in full at construction), so a large
   pool costs only what it holds.
3. Sub-block (token-granular) matching of the last partial block, to close the gap to LCP
   reuse on a single shared prefix.
Each needs its own correctness tests in KVCacheX; its existing suites must stay green.
