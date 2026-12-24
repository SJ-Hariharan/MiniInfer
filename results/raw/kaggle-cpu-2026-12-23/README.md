# x86 CPUs: MiniInfer against llama.cpp, tests and exactness (Kaggle, 2026-12-23)

> **Correction, 2026-12-24.** This file calls `-ub 60` an exact setting of llama.cpp. That holds only together with `--kv-unified` (or `q8_0` K/V, or one
> thread). Without it, one-token steps over `f16` K/V split the attention sum across threads once the cache holds more than 256 tokens, and the
> numbers change. `llama-bench` cannot switch the unified cache on, so the **decode** numbers of `llama-exact` below come from that split sum and are withdrawn as
> "exact"; its prefill numbers never use it (no micro-batch of one token at 512 or 2048 tokens). See [`studies/llama-cpp-cpu-reuse`](../../../studies/llama-cpp-cpu-reuse/README.md).

Three Kaggle CPU sessions with `scripts/kaggle/cpu_session.sh`. Each machine has 2 cores with 4 threads, and 31 GB RAM. All three have AVX2 and neither VNNI nor AVX-512.

| run | CPU | MiniInfer | KVCacheX | stages |
|---|---|---|---|---|
| `c34` | AMD EPYC 7B12 (Zen 2) | c79570c | 306619c | tests, `verify-reuse`, comparison |
| `c36`, `c37` | Intel Xeon 2.20 GHz (family 6, model 79: Broadwell), the CPU type of c2b on 2026-12-12 | 3d6fec4 | 16aed11 | comparison, with a run without flash attention and without the search for an exact setting (`COMPARE_EXACT=none`) |

The CPU kernels of c79570c and 3d6fec4 are the same. llama.cpp is 06a0bf6, built on each machine with `-march=native` and OpenMP (`llama_cmake.log`).
4 threads, `f16` K/V in both engines; every measurement is its own process, the arms take turns within each round and their order rotates, with 3 seconds
between runs. SmolLM2: 5 rounds per run, 1B and 3B: 3. Prefill: N tokens into an empty cache. Decode: 32 tokens after those N. 3B was timed at 512 tokens only.
In the tables a ratio above 1 means that MiniInfer is faster. Ratios are medians of the paired ratios, with their range.

## Speed on the Intel Xeon (c36 and c37 together)

| model | tokens | arm | prefill tok/s | decode tok/s | peak footprint / resident MiB | MiniInfer / arm, prefill | decode |
|---|---|---|---|---|---|---|---|
| SmolLM2-360M-Q8_0 | 512 | mi | 126.9 | 36.1 | 463 / 463 |  |  |
| SmolLM2-360M-Q8_0 | 512 | llama | 116.6 | 31.8 | 476 / 476 | 1.08 (0.95-1.12) | 1.17 (1.12-1.19) |
| SmolLM2-360M-Q8_0 | 512 | llama-fa-off | 96.8 | 34.2 | 479 / 479 | 1.30 (1.17-1.35) | 1.08 (1.03-1.11) |
| SmolLM2-360M-Q8_0 | 2048 | mi | 100.8 | 25.2 | 524 / 524 |  |  |
| SmolLM2-360M-Q8_0 | 2048 | llama | 98.3 | 19.5 | 599 / 599 | 1.00 (1.00-1.06) | 1.29 (1.25-1.33) |
| SmolLM2-360M-Q8_0 | 2048 | llama-fa-off | 72.2 | 23.9 | 648 / 648 | 1.37 (1.36-1.49) | 1.06 (1.02-1.15) |
| Llama-3.2-1B-Q8_0 | 512 | mi | 57.0 | 14.6 | 1504 / 1504 |  |  |
| Llama-3.2-1B-Q8_0 | 512 | llama | 41.5 | 12.9 | 1436 / 1436 | 1.34 (1.25-2.26) | 1.09 (1.04-1.17) |
| Llama-3.2-1B-Q8_0 | 512 | llama-fa-off | 40.1 | 14.0 | 1439 / 1439 | 1.43 (1.32-1.53) | 1.05 (0.94-1.07) |
| Llama-3.2-1B-Q8_0 | 2048 | mi | 50.8 | 12.7 | 1556 / 1556 |  |  |
| Llama-3.2-1B-Q8_0 | 2048 | llama | 40.2 | 9.1 | 1535 / 1535 | 1.27 (1.25-1.32) | 1.38 (1.25-1.43) |
| Llama-3.2-1B-Q8_0 | 2048 | llama-fa-off | 33.8 | 11.5 | 1619 / 1619 | 1.49 (1.46-1.55) | 1.07 (1.04-1.53) |
| Llama-3.2-3B-Q4_K_M | 512 | mi | 25.3 | 8.2 | 2455 / 2455 |  |  |
| Llama-3.2-3B-Q4_K_M | 512 | llama | 19.0 | 6.6 | 3510 / 3510 | 1.33 (1.17-1.34) | 1.24 (1.20-1.28) |
| Llama-3.2-3B-Q4_K_M | 512 | llama-fa-off | 17.9 | 7.2 | 3517 / 3517 | 1.41 (1.21-1.46) | 1.14 (1.08-1.18) |

- 4 threads are llama.cpp's best setting here: it is slower with 1, 2 and 3, with and without flash attention, except that 3B prefill gains little
  after 2 (first tables in each `compare.log`).
- c37 was the noisier machine: single values vary by up to 1.6x within an arm there, by up to 1.08x in c36.
- **Against December's kernels, on the same CPU type:** c2b measured MiniInfer at 46.1 / 19.5 tokens per second (SmolLM2, 512 tokens, prefill / decode) and
  33.2 / 12.8 (2048). Now it is 126.9 / 36.1 and 100.8 / 25.2. llama.cpp was at 130.6 / 32.9 and 106.2 / 20.4 then (b12918) and is at 116.6 / 31.8 and 98.3 / 19.5
  now, so the change is MiniInfer's and not the machine's. Method and sessions differ, so read these as sizes, not as exact factors.

## Speed on the AMD EPYC (c34)

| model | tokens | arm | prefill tok/s | decode tok/s | peak footprint / resident MiB | MiniInfer / arm, prefill | decode |
|---|---|---|---|---|---|---|---|
| SmolLM2-360M-Q8_0 | 512 | mi | 205.7 | 53.1 | 463 / 463 |  |  |
| SmolLM2-360M-Q8_0 | 512 | llama | 182.7 | 46.7 | 476 / 476 | 1.15 (1.09-1.16) | 1.16 (1.09-1.17) |
| SmolLM2-360M-Q8_0 | 512 | llama-exact | 150.9 | 45.6 | 457 / 457 | 1.34 (1.32-1.40) | 1.15 (1.12-1.18) |
| SmolLM2-360M-Q8_0 | 2048 | mi | 163.4 | 34.2 | 524 / 524 |  |  |
| SmolLM2-360M-Q8_0 | 2048 | llama | 149.4 | 23.8 | 599 / 599 | 1.09 (0.83-1.15) | 1.42 (0.78-1.53) |
| SmolLM2-360M-Q8_0 | 2048 | llama-exact | 90.7 | 25.3 | 579 / 579 | 1.81 (1.37-1.90) | 1.35 (0.78-1.62) |
| Llama-3.2-1B-Q8_0 | 512 | mi | 94.3 | 23.3 | 1504 / 1504 |  |  |
| Llama-3.2-1B-Q8_0 | 512 | llama | 66.6 | 21.4 | 1436 / 1436 | 1.42 (1.42-1.83) | 1.11 (1.04-1.12) |
| Llama-3.2-1B-Q8_0 | 512 | llama-exact | 62.4 | 21.7 | 1379 / 1379 | 1.51 (1.48-1.52) | 1.07 (1.05-1.12) |
| Llama-3.2-1B-Q8_0 | 2048 | mi | 84.1 | 21.2 | 1557 / 1557 |  |  |
| Llama-3.2-1B-Q8_0 | 2048 | llama | 60.8 | 15.5 | 1535 / 1535 | 1.38 (1.36-1.40) | 1.37 (1.35-1.37) |
| Llama-3.2-1B-Q8_0 | 2048 | llama-exact | 45.9 | 14.9 | 1477 / 1477 | 1.83 (1.81-1.85) | 1.41 (1.34-1.51) |
| Llama-3.2-3B-Q4_K_M | 512 | mi | 44.8 | 12.5 | 2455 / 2455 |  |  |
| Llama-3.2-3B-Q4_K_M | 512 | llama | 33.5 | 12.1 | 3510 / 3510 | 1.34 (1.30-1.35) | 1.02 (1.00-1.06) |

llama.cpp without flash attention was not timed in this run. On the other two machine types it decodes long prompts faster than the default, so the decode ratios
at 2048 tokens probably overstate the lead over llama.cpp's best setting. Round 2 of SmolLM2 at 2048 tokens was disturbed (lowest values of the ranges).

`llama-exact` is the fastest setting of the eight tried whose results do not depend on the chunk size or batch.

| model | exact among the 8 settings (default, `-ub 63`, `60`, `32`, each with and without `--repack 0`) |
|---|---|
| SmolLM2-360M Q8_0, Llama-3.2-1B Q8_0 | all with `-ub`; not the default, and not `--repack 0` alone |
| Llama-3.2-3B Q4_K_M | **none**: up to 14 of 200 most likely tokens changed (`c34/exact_settings_Llama-3.2-3B-Q4_K_M.txt`) |

On the M1, `-ub 60 --repack 0` is exact for that 3B file. Other settings may exist on x86; we tried these eight, on 200 tokens.

## Tests and exactness (c34)

- `test_summary.log`: all tests pass with `CANDLE_DEQUANTIZE_ALL=0` and `=1`, with the real models present.
- `verify.log`: `mininfer verify-reuse` finds no differing bit on any path: SmolLM2 `f16` (600 tokens) and int8 (300), Llama-3.2-1B `f16` (200),
  Llama-3.2-3B Q4_K_M `f16` (100).

## How the files were saved

The logs were read from the notebook's output through Kaggle's web page and written here by a script. Left out: download progress, lists of compiled
crates and compiler warnings, and of `test.log` all lines but the headers and results. The `.jsonl` files could not be read that way, so the tables are made from the
rounded values that the script prints: `python3 scripts/eng/cpu_compare.py table c36/compare.log c37/compare.log`. The tables inside the logs come from
the unrounded values and differ by at most 0.01.

## What this does not show

No CPU with AVX-512 or VNNI and no machine with more than two cores was measured with these kernels.
