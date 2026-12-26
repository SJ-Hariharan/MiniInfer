# Predictions for the finished kernels, written before these runs (26 December 2026)

## A. The M1 must not get slower

Nothing was meant to change there: the M1 has neither AVX-512 nor i8mm. But the code around the kernels did (tiles of several groups, work items, an extra argument).

`scripts/eng/bench_env_ab.sh`, `old` = 0f86585 (the engine code of feef5c4) against `new` = the current code, both with `--features kvcachex`, 512 prompt tokens, 64 generated tokens, `f16` K/V, 4 threads, 5 rounds of 3 requests:
SmolLM2-360M Q8_0 and Llama-3.2-1B Q4_K (pure). `verify-reuse` on SmolLM2, 1100 tokens, has to give the digest of the morning, bdb131c5….

**Rule:** median of `new / old` at least 0.98 for the prompt and for decoding, for both models. Below that I look for the cause and fix it before going on. **Expected:** 1.00 everywhere.

## B. Against llama.cpp on hosted machines

`cpu-compare.yml` as on 23 December: llama.cpp 06a0bf6 against `examples/exact_bench.rs`, 4 threads, `f16` K/V in both, arms in turn, SmolLM2 Q8_0 (5 rounds), Llama-3.2-1B Q8_0 and Llama-3.2-3B Q4_K_M (3 rounds; 3B at 512 tokens only). New: on Arm,
llama.cpp is built without SVE, which is its fast build there. Three rounds are fewer than the five our own claims need, so the 1B and 3B rows are reported as "3 rounds".

An x86 machine without AVX-512 VNNI stops at once, at most 5 tries. The first complete run on each architecture is the one that is reported, whatever it shows, and every row we lose is listed in the README.

Expected, MiniInfer / llama.cpp with its defaults (flash attention):

| | x86 prompt | x86 decode | Arm prompt | Arm decode |
|---|---|---|---|---|
| SmolLM2 Q8_0, 512 | 1.40 | 1.08 | 0.65 | 1.10 |
| SmolLM2 Q8_0, 2048 | 1.30 | 1.10 | 0.68 | 1.10 |
| Llama-3.2-1B Q8_0, 512 | 1.60 | 1.05 | 0.65 | 1.10 |
| Llama-3.2-1B Q8_0, 2048 | 1.60 | 1.10 | 0.70 | 1.10 |
| Llama-3.2-3B Q4_K_M, 512 | 1.10 | 1.03 | 0.80 | 1.10 |

So on Arm I expect to lose every prompt row.
