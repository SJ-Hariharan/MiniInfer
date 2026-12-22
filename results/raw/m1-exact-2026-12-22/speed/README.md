# Speed of the exact CPU path (M1, 8 GB, 4 threads, SmolLM2-360M Q8_0, f16 K/V unless named)

Idle machine (load average 4-6, mostly the benchmark itself). Commit d560235; llama.cpp 06a0bf6, CPU-only build, flash attention on.

- `g2_accept_smollm2_{a,b}.csv`: `examples/exact_bench.rs`, 5 rounds, arm order alternating. `matmul` is the attention MiniInfer used before
  2026-12-22 (same packed weights), `exact` the path-independent one. Acceptance limit fixed beforehand: at most 15% slower prefill and
  10% slower decode. Median of the paired ratios exact / matmul, with the range:

  | tokens | prefill | decode |
  |---|---|---|
  | 512 | 1.31 (1.28-1.33) | 1.30 (1.28-1.31) |
  | 2048 | 1.40 (1.34-1.40) | 2.12 (1.71-2.34) |
  | 4096 | 1.45 (1.41-1.48) | 2.04 (1.95-2.05) |

- `g2_accept_smollm2_llama.txt`: `llama-bench`, 3 repetitions. Its `tg` rows start from an EMPTY context: do not compare them with decode at depth.
  Only `ub=60` is path-exact.
- `llama_decode_at_depth.txt`: `llama-bench -d`, 32 tokens after 512 / 2048 / 4096. This is the row to compare with MiniInfer's decode.
- The two engines ran one after the other, not interleaved.

## Int8 K/V in block storage (2026-12-22, KVCacheX f47e8c9)

Limits were fixed before measuring: int8 against f16 blocks at least 0.90x in prefill and decode, at most 0.55x of the memory, perplexity
within its uncertainty and 1%, restoring an evicted prefix at least 10x faster than computing it. All were met.

Median of 5 paired ratios int8 / f16 blocks (`g3_smollm2.csv`, `g3_llama1b.csv`; load averages in `g3_load.txt`):

| model | tokens | prefill | decode | K/V memory |
|---|---|---|---|---|
| SmolLM2-360M Q8_0 | 512 | 1.01 | 1.00 | 0.53 |
| SmolLM2-360M Q8_0 | 2048 | 1.01 | 1.04 | 0.53 |
| Llama-3.2-1B Q8_0 | 512 | 1.00 | 1.00 | 0.53 |
| Llama-3.2-1B Q8_0 | 2048 | 1.00 | 1.02 | 0.53 |

- Perplexity (`../ppl/`): SmolLM2 39.704 (f32), 39.685 (f16), 39.694 (int8), each +/- 2.00; Llama-1B 53.884 (f16), 53.908 (int8), +/- 2.93.
- Restore (`g3_restore_smollm2_*.csv`, `examples/restore_bench.rs`): 1.4 ms against 1.0-1.3 s for 512 positions, 4-15 ms against 6.7-8.6 s for
  2048. Both ends are ordinary RAM here, so this is a memory copy: it says nothing about restoring to a GPU. These runs were long and the
  fanless machine slowed down during them, which only affects the compute side.
- **Block storage is slower than the contiguous cache**: f16 blocks reach 0.97 / 0.96 of its prefill and 0.89 / 0.69 of its decode at 512 / 2048
  tokens. Part is looking up blocks (about 1.4 ms of 18.6 ms per token at 2048). Most is that blocks interleave the heads of a position: the
  attention kernel alone takes 1.3x as long on that layout when the data is not in cache, and the same time when it is. Three changes did
  not help and were dropped: visiting all heads of a chunk together, reading each chunk in memory order first, prefetching the next chunk.
- `g3_before_widen_*.csv`: the same comparison before f16 values were widened with an inlined loop (`src/widen.rs`, same bits). Superseded.
