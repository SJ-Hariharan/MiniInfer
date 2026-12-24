# MiniInfer against llama.cpp on the CPU, second measurement (M1, 8 GB, 2026-12-23)

> **Correction, 2026-12-24.** This file calls `-ub 60` an exact setting of llama.cpp. That holds only together with `--kv-unified` (or `q8_0` K/V, or one
> thread). Without it, one-token steps over `f16` K/V split the attention sum across threads once the cache holds more than 256 tokens, and the
> numbers change. `llama-bench` cannot switch the unified cache on, so the **decode** numbers of `llama-exact` below come from that split sum and are withdrawn as
> "exact"; its prefill numbers never use it (no micro-batch of one token at 512 or 2048 tokens). See [`studies/llama-cpp-cpu-reuse`](../../../../studies/llama-cpp-cpu-reuse/README.md).

This replaces the numbers of `../compare/`, which were taken on a warm laptop. Same script (`scripts/eng/cpu_compare.py run`), same models
and settings, with three differences: 12 seconds between runs instead of 3, more rounds, and a fourth arm, `llama-fa-off`.

- `mi`: MiniInfer, built from the code of 16bbba6; contiguous cache (the default), 512-token chunks.
- `llama`: llama.cpp 06a0bf6, CPU-only build, default settings (flash attention on). Its results depend on the chunk size.
- `llama-fa-off`: the same with `-fa off`. On this machine it reads prompts more slowly and decodes faster, so neither of the two is
  llama.cpp's best for both.
- `llama-exact`: the fastest setting we found whose results do not depend on the chunk size: `-ub 60`, for Q4_K_M also `--repack 0`.
  Checked on texts of up to 200 tokens (`../strict/kv_llamacpp_master_best_exact.txt`), not at the lengths timed here.
- 4 threads, f16 K/V in both engines. SmolLM2: 6 rounds, 1B: 5, 3B: 4. Every measurement is its own process, the arms take turns within
  each round, and their order rotates. Prefill: N tokens into an empty cache. Decode: 32 tokens after those N.
- Memory: peak footprint (without the mapped model file) and peak resident set (with it), from `/usr/bin/time -l`.

Medians; ratios are medians of the paired ratios, with their range. Above 1 means that MiniInfer is faster. The table is the output of
`python3 scripts/eng/cpu_compare.py table results/raw/m1-exact-2026-12-22/compare2/*.jsonl`.

| model | tokens | arm | prefill tok/s | decode tok/s | peak footprint / resident MiB | MiniInfer / arm, prefill | decode |
|---|---|---|---|---|---|---|---|
| Llama-3.2-1B-Q8_0 | 512 | mi | 303.5 | 38.7 | 605 / 1620 |  |  |
| Llama-3.2-1B-Q8_0 | 512 | llama | 363.1 | 39.4 | 1409 / 2683 | 0.83 (0.81-0.90) | 0.98 (0.90-0.99) |
| Llama-3.2-1B-Q8_0 | 512 | llama-fa-off | 274.4 | 40.4 | 1412 / 2685 | 1.07 (1.04-1.16) | 0.96 (0.86-0.97) |
| Llama-3.2-1B-Q8_0 | 512 | llama-exact | 275.9 | 39.6 | 1352 / 2626 | 1.12 (1.02-1.13) | 0.98 (0.88-1.00) |
| Llama-3.2-1B-Q8_0 | 2048 | mi | 223.8 | 34.8 | 679 / 1693 |  |  |
| Llama-3.2-1B-Q8_0 | 2048 | llama | 274.2 | 31.5 | 1508 / 2782 | 0.85 (0.81-0.88) | 1.11 (1.10-1.12) |
| Llama-3.2-1B-Q8_0 | 2048 | llama-fa-off | 175.9 | 33.4 | 1588 / 2862 | 1.30 (1.22-1.39) | 1.05 (1.02-1.07) |
| Llama-3.2-1B-Q8_0 | 2048 | llama-exact | 138.8 | 31.0 | 1447 / 2721 | 1.62 (1.55-1.76) | 1.12 (1.11-1.14) |
| Llama-3.2-3B-Q4_K_M | 512 | mi | 84.9 | 22.5 | 2413 / 2634 |  |  |
| Llama-3.2-3B-Q4_K_M | 512 | llama | 90.1 | 19.8 | 2190 / 3902 | 0.94 (0.92-0.99) | 1.14 (1.00-1.21) |
| Llama-3.2-3B-Q4_K_M | 512 | llama-fa-off | 77.0 | 22.8 | 2197 / 3932 | 1.10 (1.08-1.13) | 0.99 (0.94-1.05) |
| Llama-3.2-3B-Q4_K_M | 512 | llama-exact | 34.3 | 21.1 | 197 / 2137 | 2.48 (2.44-2.53) | 1.07 (1.05-1.08) |
| Llama-3.2-3B-Q4_K_M | 2048 | mi | 68.8 | 18.6 | 2606 / 2774 |  |  |
| Llama-3.2-3B-Q4_K_M | 2048 | llama | 73.9 | 14.2 | 2529 / 3933 | 0.94 (0.91-0.95) | 1.31 (1.29-1.32) |
| Llama-3.2-3B-Q4_K_M | 2048 | llama-fa-off | 55.8 | 17.2 | 2586 / 3995 | 1.23 (1.21-1.26) | 1.08 (1.01-1.15) |
| Llama-3.2-3B-Q4_K_M | 2048 | llama-exact | 25.4 | 13.7 | 534 / 2474 | 2.71 (2.70-2.76) | 1.35 (1.35-1.36) |
| SmolLM2-360M-Q8_0 | 512 | mi | 703.6 | 106.3 | 403 / 636 |  |  |
| SmolLM2-360M-Q8_0 | 512 | llama | 925.7 | 103.0 | 462 / 833 | 0.75 (0.72-0.81) | 1.03 (1.03-1.04) |
| SmolLM2-360M-Q8_0 | 512 | llama-fa-off | 550.0 | 105.3 | 465 / 835 | 1.26 (1.19-1.55) | 1.01 (1.00-1.01) |
| SmolLM2-360M-Q8_0 | 512 | llama-exact | 589.9 | 102.4 | 444 / 814 | 1.20 (1.15-1.22) | 1.03 (1.03-1.06) |
| SmolLM2-360M-Q8_0 | 2048 | mi | 448.8 | 78.6 | 473 / 709 |  |  |
| SmolLM2-360M-Q8_0 | 2048 | llama | 574.7 | 63.1 | 585 / 956 | 0.81 (0.74-0.83) | 1.25 (1.22-1.28) |
| SmolLM2-360M-Q8_0 | 2048 | llama-fa-off | 293.2 | 69.0 | 635 / 1005 | 1.55 (1.46-1.86) | 1.14 (1.12-1.17) |
| SmolLM2-360M-Q8_0 | 2048 | llama-exact | 200.0 | 59.8 | 564 / 935 | 2.21 (2.13-2.42) | 1.31 (1.25-1.34) |

Against the faster of the two llama.cpp arms that are not exact, MiniInfer's prefill is at 0.75x to 0.94x. Its decode is at 0.96x to 1.01x after 512
tokens and at 1.05x to 1.14x after 2048. The laptop was in light use (load average in each line), and the values of one arm vary by up to 1.33x between
rounds, so read a ratio whose range includes 1 as "no difference shown". One machine, one CPU family.

## Are 4 threads fair?

The M1 has 4 fast and 4 slow cores. With 8 threads both engines read prompts somewhat faster and decode more slowly, so 4 threads are the better
choice for both when one setting has to do. 512 prompt tokens, prefill / decode (`threads/`, short runs, not interleaved between the engines):

| model | threads | MiniInfer | llama.cpp, default |
|---|---|---|---|
| SmolLM2-360M Q8_0 | 4 | 716 / 105 | 932 / 132 |
| SmolLM2-360M Q8_0 | 8 | 753 / 81 | 967 / 92 |
| Llama-3.2-1B Q8_0 | 4 | 319 / 38 | 367 / 42 |
| Llama-3.2-1B Q8_0 | 8 | 374 / 33 | 401 / 33 |

`llama-bench` measured decode here from an **empty** cache (`-n 32` without `-d`), MiniInfer after the 512 tokens. So the decode columns of this
table compare thread counts within one engine, not the engines with each other.
