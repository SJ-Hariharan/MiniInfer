# GitHub's hosted CPUs: MiniInfer against llama.cpp, and `verify-reuse` (2026-12-23)

Workflow `cpu-compare.yml`, [run 51226178338](https://github.com/SJ-Hariharan/MiniInfer/actions/runs/51226178338): `scripts/kaggle/cpu_session.sh --stages
env,setup,compare,build,verify` with `COMPARE_EXACT=none`. MiniInfer 0044f1d (its CPU kernels are those of 3d6fec4), llama.cpp 06a0bf6 built on each machine with
`-march=native` and OpenMP (`llama_cmake.log`). These are shared virtual machines with 4 hardware threads and 16 GB of memory.

| folder | CPU | instruction sets that matter here |
|---|---|---|
| `ubuntu-24.04-arm` | Arm Neoverse V3, 4 cores | i8mm, SVE2 |
| `ubuntu-latest` | Intel Xeon Platinum 8573C, 2 cores with 4 threads | AVX2, AVX-512 with VNNI |

4 threads, `f16` K/V in both engines, MiniInfer's plain (contiguous) cache. Every measurement is its own process, the arms take turns within each round and their order
rotates. SmolLM2: 5 rounds, the others: 3; 3B was timed at 512 tokens only. Prefill: N tokens into an empty cache. Decode: 32 tokens after those N.
`llama` is `llama-bench` with flash attention and otherwise its defaults, `llama-fa-off` the same with `-fa off`. Above 1 means that MiniInfer is faster; ratios are medians of the paired
ratios, with their range. Tables: `python3 scripts/eng/cpu_compare.py table results/raw/hosted-cpu-2026-12-23/<folder>/*.jsonl`.

## Arm Neoverse V3

| model | tokens | arm | prefill tok/s | decode tok/s | peak footprint / resident MiB | MiniInfer / arm, prefill | decode |
|---|---|---|---|---|---|---|---|
| Llama-3.2-1B-Q8_0 | 512 | mi | 166.7 | 54.5 | 1502 / 1502 |  |  |
| Llama-3.2-1B-Q8_0 | 512 | llama | 166.1 | 42.0 | 2696 / 2696 | 1.00 (1.00-1.00) | 1.33 (1.30-1.37) |
| Llama-3.2-1B-Q8_0 | 512 | llama-fa-off | 147.8 | 39.6 | 2699 / 2699 | 1.13 (1.13-1.13) | 1.38 (1.37-1.40) |
| Llama-3.2-1B-Q8_0 | 2048 | mi | 137.5 | 42.5 | 1555 / 1555 |  |  |
| Llama-3.2-1B-Q8_0 | 2048 | llama | 84.5 | 29.0 | 2794 / 2794 | 1.63 (1.63-1.63) | 1.52 (1.46-1.60) |
| Llama-3.2-1B-Q8_0 | 2048 | llama-fa-off | 88.3 | 26.4 | 2879 / 2879 | 1.56 (1.56-1.56) | 1.66 (1.56-1.78) |
| Llama-3.2-3B-Q4_K_M | 512 | mi | 52.7 | 20.7 | 2453 / 2453 |  |  |
| Llama-3.2-3B-Q4_K_M | 512 | llama | 40.6 | 15.2 | 4134 / 4134 | 1.30 (1.29-1.30) | 1.32 (1.14-1.36) |
| Llama-3.2-3B-Q4_K_M | 512 | llama-fa-off | 39.2 | 14.8 | 4141 / 4141 | 1.34 (1.34-1.35) | 1.40 (1.18-1.42) |
| SmolLM2-360M-Q8_0 | 512 | mi | 368.2 | 124.5 | 462 / 462 |  |  |
| SmolLM2-360M-Q8_0 | 512 | llama | 286.0 | 94.5 | 841 / 841 | 1.29 (1.28-1.30) | 1.33 (1.28-1.36) |
| SmolLM2-360M-Q8_0 | 512 | llama-fa-off | 243.9 | 84.1 | 844 / 844 | 1.51 (1.50-1.52) | 1.48 (1.43-1.52) |
| SmolLM2-360M-Q8_0 | 2048 | mi | 260.9 | 71.7 | 523 / 523 |  |  |
| SmolLM2-360M-Q8_0 | 2048 | llama | 112.4 | 52.0 | 964 / 964 | 2.32 (2.32-2.39) | 1.37 (1.27-1.43) |
| SmolLM2-360M-Q8_0 | 2048 | llama-fa-off | 119.6 | 43.1 | 1013 / 1013 | 2.18 (2.17-2.25) | 1.67 (1.53-1.73) |

**Correction, 24 December 2026: do not quote any ratio of this Arm table.** The native build of llama.cpp used here is slow on this CPU. Built without SVE
(`-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+i8mm+fp16`), the same commit reads SmolLM2 prompts at 600 tokens per second (512 tokens) and 398 (2048), against 287 and 112 for the
native build in the same job, and against 368 and 261 for MiniInfer here ([data](../llama-cpp-reuse-2026-12-24/hosted/README.md)). Decoding was not compared with that build. The text before the correction:

llama.cpp's prefill falls from 286 to 112 tokens per second between 512 and 2048 tokens on SmolLM2, much more than on the other
machines (926 to 575 on the M1, 225 to 186 on the Xeon below). It is stable over the 5 rounds and similar without flash attention. We have not explained it, so it may be
a problem of this build on this CPU and not a strength of MiniInfer.

## Intel Xeon Platinum 8573C

| model | tokens | arm | prefill tok/s | decode tok/s | peak footprint / resident MiB | MiniInfer / arm, prefill | decode |
|---|---|---|---|---|---|---|---|
| Llama-3.2-1B-Q8_0 | 512 | mi | 116.8 | 18.8 | 1504 / 1504 |  |  |
| Llama-3.2-1B-Q8_0 | 512 | llama | 82.9 | 16.9 | 1441 / 1441 | 1.41 (1.39-1.41) | 1.12 (1.10-1.14) |
| Llama-3.2-1B-Q8_0 | 512 | llama-fa-off | 77.2 | 17.0 | 1444 / 1444 | 1.51 (1.50-1.53) | 1.11 (1.09-1.15) |
| Llama-3.2-1B-Q8_0 | 2048 | mi | 99.6 | 16.7 | 1550 / 1550 |  |  |
| Llama-3.2-1B-Q8_0 | 2048 | llama | 75.8 | 13.9 | 1539 / 1539 | 1.32 (1.31-1.32) | 1.19 (1.18-1.21) |
| Llama-3.2-1B-Q8_0 | 2048 | llama-fa-off | 68.1 | 15.1 | 1623 / 1623 | 1.46 (1.45-1.47) | 1.11 (1.08-1.11) |
| Llama-3.2-3B-Q4_K_M | 512 | mi | 55.5 | 10.4 | 2451 / 2451 |  |  |
| Llama-3.2-3B-Q4_K_M | 512 | llama | 50.4 | 9.8 | 3515 / 3515 | 1.10 (1.10-1.11) | 1.06 (1.02-1.06) |
| Llama-3.2-3B-Q4_K_M | 512 | llama-fa-off | 47.0 | 10.3 | 3522 / 3522 | 1.19 (1.17-1.19) | 1.01 (0.97-1.03) |
| SmolLM2-360M-Q8_0 | 512 | mi | 254.8 | 51.2 | 464 / 464 |  |  |
| SmolLM2-360M-Q8_0 | 512 | llama | 224.5 | 47.8 | 477 / 477 | 1.13 (1.12-1.14) | 1.08 (1.00-1.15) |
| SmolLM2-360M-Q8_0 | 512 | llama-fa-off | 190.8 | 47.9 | 479 / 479 | 1.33 (1.32-1.34) | 1.07 (1.01-1.08) |
| SmolLM2-360M-Q8_0 | 2048 | mi | 186.0 | 36.6 | 524 / 524 |  |  |
| SmolLM2-360M-Q8_0 | 2048 | llama | 185.9 | 32.7 | 600 / 600 | 1.00 (0.98-1.01) | 1.13 (1.11-1.15) |
| SmolLM2-360M-Q8_0 | 2048 | llama-fa-off | 145.5 | 36.0 | 648 / 648 | 1.27 (1.25-1.30) | 1.03 (1.01-1.06) |

## Exactness

`verify.log` on both machines: `mininfer verify-reuse` finds no differing bit on any path for SmolLM2 `f16` (600 tokens) and int8 (300), Llama-3.2-1B `f16` (200) and
Llama-3.2-3B Q4_K_M `f16` (100). llama.cpp was not checked for exactness in this run.

## Threads

`llama_threads_*.md`: 4 threads are the fastest of 1 to 4 for llama.cpp on both machines, for prefill and decode, with and without flash attention. The decode
columns there start from an empty cache, so do not compare them with the tables above.
