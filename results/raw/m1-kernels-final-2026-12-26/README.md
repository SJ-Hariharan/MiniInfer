# The M1 with the new kernel code (26 December 2026)

Did the work on AVX-512 and `smmla` make the M1 slower? It has neither, but the code around the kernels changed. Rule and expectation: [part A](../../../studies/kernels-final-2026-12-26/PREDICTIONS.md).

Apple M1 (8 GB), macOS 27.3.1, 4 threads, 512 prompt tokens, 64 generated tokens, `f16` K/V, 5 rounds of 3 requests with `scripts/eng/bench_env_ab.sh`. `old` = 0f86585 (engine code of feef5c4), `new` = 19aa664.

| model | prompt, new / old | decode, new / old |
|---|---|---|
| SmolLM2-360M Q8_0 | 1.003 (0.974-1.038) | 0.999 (0.998-1.011) |
| Llama-3.2-1B Q4_K | 0.994 (0.976-1.015) | 0.999 (0.995-1.008) |

All medians are above 0.98, as expected: no change. The first-run tokens are the same in every process, and `verify-reuse` over 1100 tokens of SmolLM2 still gives the digest bdb131c5….

Other programs used 0.06 cores in the median (`others.txt`, every 5 seconds). macOS's `mediaanalysisd` took between half a core and 1.4 cores for part of the last three minutes.
