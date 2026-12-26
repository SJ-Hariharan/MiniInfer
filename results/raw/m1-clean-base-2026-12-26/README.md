# Two repeats on an idle Apple M1 (26 December 2026)

M1, 8 GB, no fan, 4 threads, macOS 27.3.1 (`cache-ab/machine.txt`). MiniInfer 0f86585 with `--features kvcachex` (KVCacheX 16aed11), one binary for everything here. llama.cpp 06a0bf6, CPU only, no BLAS.
The expected results and the rules were committed before the runs: [PREDICTIONS.md](../../../studies/clean-base-2026-12-26/PREDICTIONS.md) (6a581c9). The commands are in
[run.sh](../../../studies/clean-base-2026-12-26/run.sh) next to it. In these files `MODELS` stands for the local folder of the models.

## A. Decoding from KVCacheX blocks against the contiguous cache

SmolLM2-360M Q8_0, `f16` K/V, 200 written tokens, arms in turns within one process, two minutes of rest before each process. Medians of the paired ratios blocks / contiguous, with the range of all
rounds (`cache-ab/summary.txt`, made by [summarize.py](../../../studies/clean-base-2026-12-26/summarize.py)):

| file | prompt tokens | rounds | prefill | decode |
|---|---|---|---|---|
| `512_a.json` | 512 | 5 | 0.933 (0.896-0.982) | 0.941 (0.939-0.948) |
| `512_b.json` | 512 | 7 | 0.942 (0.896-0.977) | 0.940 (0.938-0.964) |
| **both** | 512 | 12 | **0.939** (0.896-0.982) | **0.941** (0.938-0.964) |
| `2048_a.json` | 2048 | 5 | 0.951 (0.919-1.018) | 0.872 (0.865-0.891) |
| `2048_b.json` | 2048 | 5 | 0.954 (0.918-1.016) | 0.872 (0.867-0.896) |
| **both** | 2048 | 10 | **0.952** (0.918-1.018) | **0.872** (0.865-0.896) |

Median speeds, prefill / decode in tokens per second: contiguous 849 / 107.2 and blocks 808 / 101.4 at 512 tokens, 508 / 76.4 and 475 / 66.6 at 2048.

No process was disturbed: other programs used 0.01 to 0.10 cores in the median (`cache-ab/*.others`, limit 0.5; the highest single sample was 1.83).

- **These numbers replace** those of `../m1-cache-ab-2026-12-25/` (0.98, 1.02 and 0.88, on a busy machine) and, with them, 0.79x-0.89x and 0.69x of 22 December. The attention code and macOS
  also changed since then, so how much of the difference comes from the quiet machine alone is not measured.
- **The order within a round matters for the prefill.** The laptop slows down while a round runs, and blocks ran after the contiguous cache in 13 of 22 rounds. Median prefill ratio when blocks ran before it / after it: 0.967 / 0.917
  at 512 tokens, 0.990 / 0.929 at 2048. For decoding it is 0.948 / 0.940 and 0.883 / 0.870. So trust the prefill ratios to a few percent only.
- One model on one computer. Why blocks are slower is not measured here.

## B. Llama-3.2-3B Q4_K_M: perplexity on the long text

The text of `../m1-qwen-2026-12-25/long/`, its first 24 blocks of 2048 tokens (24,552 scored), `f16` K/V in both engines. Limit: 0.15%.

| | MiniInfer | llama.cpp | difference | per token, in nats | |
|---|---|---|---|---|---|
| against the defaults | 5.7041 | 5.7033 | **+0.014%** | +0.00014 +/- 0.00052 | within the limit |
| against `-fa off` (for information) | 5.7041 | 5.7006 | +0.061% | +0.00061 +/- 0.00054 | |

The +/- is the standard error of the paired difference of the blocks. **The miss on the short text stays:** +0.17% (`../m1-speed-2026-12-25/`). Here the difference is smaller than its standard error, so this run shows no offset,
but an offset below about 0.1% could hide in it. Do not use the running times.

## Predictions

| | predicted | measured | |
|---|---|---|---|
| A1: decode, 512 tokens | 0.98 (0.93-1.03) | 0.941 | **too high**, inside the range |
| A2: decode, 2048 tokens | 0.88 (0.82-0.95) | 0.872 | right |
| A3: prefill, 512 tokens | 0.97 (0.93-1.02) | 0.939 | **too high**, inside the range |
| A4: prefill, 2048 tokens | 0.96 (0.92-1.02) | 0.952 | right |
| B1: 3B on the long text | within the limit, about +0.05% | +0.014% | within the limit; smaller than predicted |

A1 trusted the busy runs, which called the two caches equal at 512 tokens. They are not.

## Checks of 0f86585

`checks/summary.txt`: the commands of CONTRIBUTING.md on this machine. Everything passed but one test in the Metal build, `several_requests_are_answered_at_the_same_time` (`checks/metal_failure.txt`). It asked for a short answer 5 ms
after a long one, and the long one now takes about 4.8 ms. Run alone it failed every time, in the ordinary build too. The server was right and the test was not; bafd461 corrects the test. `metal_rest` and
`serve_after_fix` are the runs after that. The corrected test passed 300 of 300 runs, and 818 of 818 with eight busy loops beside it; with a server that answers one request at a time it failed 50 of 50. An earlier version of the correction,
with one race where there are now five, failed once in its first 40 runs. The message of that failure was not kept, and it did not come back in 928 more runs, so its cause is unknown. `checks/verify_smol_1100_*.txt`: `mininfer verify-reuse` is exact with both caches, and both give the same digest.

## C. Not planned: an update of macOS changed the bits

That digest is not the one of 25 and 26 December. The laptop was updated from macOS 15.5 to 27.3.1 in between. The program in `os-update/binary.txt` is byte for byte the one of
`../m1-speed-2026-12-25/checks/final/` (SHA-256 `3ed0e029...`), so only the system differs:

| `verify-reuse`, `f16` K/V | digest on macOS 15.5 | the same program on 27.3.1 | reuse on 27.3.1 |
|---|---|---|---|
| SmolLM2-360M Q8_0, 1100 tokens, plain cache | `f1c2a3f4be9ad905...` | `bdb131c5559420c4...` | exact |
| Llama-3.2-1B Q8_0, 1000 tokens, KVCacheX blocks (the plain cache gives the same) | `eacfda33b8849fc1...` | `b6c8599c27cbb27b...` | exact |

**Probable cause:** the table of the rotary embedding (`src/model.rs`) is computed with `powf`, `cos` and `sin` of the system's library, which the program loads when it starts. Such functions need not return the correctly rounded value, so another version may return another one: on 27.3.1, `cosf` and
`sinf` differ from the rounded `double` result for 533 and 2592 of 65,536 entries of SmolLM2's table (`os-update/rope_table.txt`). We could not run macOS 15.5 any more, so that its functions gave other values is **not measured**.

What it means: within one system, a cached prompt still gives the bits of a fresh one. K/V that is kept across an update of the system would not. The perplexities in part B are from 27.3.1, the +0.17% on the short text is from 15.5.
