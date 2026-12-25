# Speed of the exact CPU path (M1, 8 GB, 4 threads, SmolLM2-360M Q8_0, f16 K/V unless named)

Idle machine (load average 4-6, mostly the benchmark itself). Commit d560235; llama.cpp 06a0bf6, CPU-only build, flash attention on.

- `g2_accept_smollm2_{a,b}.csv`: `examples/exact_bench.rs`, 5 rounds, arm order alternating. `exact` is the path-independent attention,
  `matmul` the matmul-attention baseline with the same packed weights. **`matmul` is not what MiniInfer did before**: earlier versions used it for
  prefill, but decoded with a faster split-K kernel. These ratios are therefore not a speed-up over an earlier version; for that, see the
  next section. Acceptance limit fixed beforehand: at most 15% slower prefill and 10% slower decode. Median of the paired ratios
  exact / matmul, with the range:

  | tokens | prefill | decode |
  |---|---|---|
  | 512 | 1.31 (1.28-1.33) | 1.30 (1.28-1.31) |
  | 2048 | 1.40 (1.34-1.40) | 2.12 (1.71-2.34) |
  | 4096 | 1.45 (1.41-1.48) | 2.04 (1.95-2.05) |

- `g2_accept_smollm2_llama.txt`: `llama-bench`, 3 repetitions. Its `tg` rows start from an EMPTY context: do not compare them with decode at depth.
  Only `ub=60` is path-exact.
- `llama_decode_at_depth.txt`: `llama-bench -d`, 32 tokens after 512 / 2048 / 4096. This is the row to compare with MiniInfer's decode.
- The two engines ran one after the other, not interleaved.

## Against the version before this work

`baseline_0f916ba_smollm2.csv`: `exact_bench` built from 0f916ba and from the current code, each with its own default CPU cache, 4 threads, 5
rounds of alternating processes. The load average was still falling from earlier work: 12.8 at the start, 3.7 at the end
(`baseline_load.txt`). Median of the paired ratios new / old, with the range:

| K/V | tokens | prefill | decode |
|---|---|---|---|
| f16 | 512 | 1.71 (1.69-1.75) | 1.05 (1.03-1.06) |
| f16 | 2048 | 1.64 (1.55-1.69) | 1.29 (1.17-1.30) |
| f16 | 4096 | 1.62 (1.48-1.66) | 1.45 (1.37-1.63) |
| f32 | 512 | 1.66 (1.56-1.69) | 1.05 (1.04-1.07) |
| f32 | 2048 | 1.63 (1.42-1.66) | 1.22 (1.12-1.23) |
| f32 | 4096 | 1.59 (1.53-1.61) | 1.31 (1.27-1.34) |

`finite_check_smollm2.csv`: f06a472 against the same code with checks for infinite K/V values and the other audit fixes, 8 rounds. Ratios new / old:
prefill 1.01 (0.97-1.04) and 1.00 (0.94-1.03), decode 1.00 (0.99-1.02) and 1.00 (0.99-1.01), at 512 and 2048 tokens.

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

- Perplexity (`../ppl/`) against f16 blocks: +0.02% on SmolLM2 (39.694 against 39.685; f32 gives 39.704), +0.05% on Llama-1B (53.908 against
  53.884). The same text is scored each time, so compare the values, not their uncertainties (+/- 2.00 and 2.93), which say how
  well this small text estimates a model's perplexity.
- Restore (`g3_restore_smollm2_*.csv`, `examples/restore_bench.rs`), median and range of 5:

  | K/V | positions | restore, ms | compute, s |
  |---|---|---|---|
  | f16 | 512 | 1.4 (1.4-1.5) | 1.05 (0.98-1.09) |
  | f16 | 2048 | 15.5 (12.5-23.4) | 6.7 (6.6-8.7) |
  | int8 | 512 | 1.4 (0.8-2.7) | 1.26 (1.22-1.31) |
  | int8 | 2048 | 3.9 (3.5-8.8) | 8.6 (7.8-11.3) |

  Both ends are ordinary RAM here, so this is a memory copy: it says nothing about restoring to a GPU. These runs were long and the
  fanless machine slowed down during them, which mostly affects the compute side.
- **Block storage is slower than the contiguous cache.** (Corrected on 25 December: in the real program much less so, see `../../m1-cache-ab-2026-12-25/`.) SmolLM2, f16 blocks / contiguous: prefill 0.97 (0.91-0.98) and 0.96 (0.95-1.06), decode
  0.89 (0.88-0.91) and 0.69 (0.68-0.81), at 512 and 2048 tokens. The likely main reason is that blocks interleave the heads of a
  position, which costs time when the data is not in cache. That comes from timings of the kernel alone that were not
  kept, so take it as an explanation, not a measurement.
- `g3_before_widen_*.csv`: the same comparison before f16 values were widened with an inlined loop (`src/widen.rs`, same bits). Superseded.
