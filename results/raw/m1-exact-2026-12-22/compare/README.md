# MiniInfer against llama.cpp on the CPU (M1, 8 GB, 2026-12-22)

> **Correction, 2026-12-24.** This file calls `-ub 60` an exact setting of llama.cpp. That holds only together with `--kv-unified` (or `q8_0` K/V, or one
> thread). Without it, one-token steps over `f16` K/V split the attention sum across threads once the cache holds more than 256 tokens, and the
> numbers change. `llama-bench` cannot switch the unified cache on, so the **decode** numbers of `llama-exact` below come from that split sum and are withdrawn as
> "exact"; its prefill numbers never use it (no micro-batch of one token at 512 or 2048 tokens). See [`studies/llama-cpp-cpu-reuse`](../../../../studies/llama-cpp-cpu-reuse/README.md).

**Superseded by [`../compare2/`](../compare2/README.md)**, measured with longer pauses, more rounds and a run without flash attention. These
runs were taken on a warm laptop; they are kept as a record.

`scripts/eng/cpu_compare.py run`, one JSON line per measurement. Every measurement is its own process, the arms take turns within
each round, and their order rotates. 5 rounds (Llama-3B: 3), 4 threads, f16 K/V in both engines, 3 seconds between runs.

- `mi`: MiniInfer, built from the code of f06a472; contiguous cache (the default), 512-token chunks. The checks for
  infinite values added later cost nothing measurable (`../speed/finite_check_smollm2.csv`).
  Block storage is slower: see `../speed/`.
- `llama`: llama.cpp 06a0bf6, CPU-only build, default settings, flash attention on. Its results depend on the chunk size.
- `llama-exact`: the fastest setting we found whose results do not: `-ub 60`, for Q4_K_M also `--repack 0`. This was checked on texts of up to 200
  tokens (`../strict/kv_llamacpp_master_best_exact.txt`), not at the lengths timed here.
- Prefill: N tokens into an empty cache. Decode: 32 tokens after those N. Memory: peak footprint (without the mapped model file)
  and peak resident set (with it), from `/usr/bin/time -l`.

The laptop has no fan and slows down when warm, so single values vary by up to 2x. Compare the paired ratios, and read a ratio whose range
includes 1 as "no difference shown". Table: `python3 scripts/eng/cpu_compare.py table results/raw/m1-exact-2026-12-22/compare/*.jsonl`.

One machine and one CPU family. Nothing here says how the engines compare on x86, or on a server with many cores.
