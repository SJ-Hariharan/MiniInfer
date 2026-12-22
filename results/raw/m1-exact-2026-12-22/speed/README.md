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
