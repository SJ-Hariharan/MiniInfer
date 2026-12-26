# New weight kernels on GitHub's hosted CPUs (26 December 2026)

Do 512-bit registers (x86) and `smmla` (Arm) make the packed weight products faster without changing a bit? Predictions and rules, written before the first timing:
[AVX-512](../../../studies/avx512-kernels-2026-12-26/PREDICTIONS.md), [i8mm](../../../studies/i8mm-kernels-2026-12-26/PREDICTIONS.md). Script: `studies/avx512-kernels-2026-12-26/run.sh`.

| folder | CPU | GitHub run | new code |
|---|---|---|---|
| `epyc-9v74` | AMD EPYC 9V74 (Zen 4), 2 cores with 4 threads | [51963604244](https://github.com/SJ-Hariharan/MiniInfer/actions/runs/51963604244) | df3eab6 |
| `neoverse-n2` | Arm Neoverse N2, 4 cores | [51964041101](https://github.com/SJ-Hariharan/MiniInfer/actions/runs/51964041101) | 7dcc1f1 |

Each is the first run of its kind, and the one that decides. `old` is feef5c4. Llama-3.2-1B, prompts of 512 tokens, 64 generated tokens, `f16` K/V, 4 threads, 5 rounds of 3 requests, the arms in turn. A ratio compares the medians of one round;
the tables give the median of the five ratios and their range. Shared virtual machines: read the ratios, not the speeds. Every number: `python3 studies/avx512-kernels-2026-12-26/judge.py <folder>`.

## AMD EPYC 9V74

| format | prompt, old → 512-bit, tok/s | prompt, 512-bit / old | decode, 512-bit / old | verdict |
|---|---|---|---|---|
| Q8_0 | 156.2 → 248.3 | **1.592** (1.584-1.600) | 1.014 (0.965-1.046) | kept |
| Q6_K | 204.9 → 259.9 | **1.266** (1.258-1.279) | 1.005 (0.929-1.012) | kept |
| Q5_K | 216.9 → 245.4 | **1.130** (1.126-1.141) | 0.993 (0.947-0.993) | kept |
| Q4_K | 233.8 → 255.0 | 1.089 (1.074-1.105) | 0.990 (0.930-1.020) | **dropped**, below 1.10 |

Q8_0 without the sign step, still in 256-bit registers: prompt 1.352 (1.340-1.356), decode 1.010 (0.997-1.046), kept. So most of the gain of Q8_0 is the sign step and not the width of the registers. For the K-quants the
256-bit code did not change; their ratios (prompt 1.005, 1.005 and 1.011, decode 1.002, 0.993 and 0.991 for Q4_K, Q5_K and Q6_K) show how much this machine wavers.

## Arm Neoverse N2

| format | prompt, old → `smmla`, tok/s | prompt, `smmla` / old | decode, `smmla` / old | verdict |
|---|---|---|---|---|
| Q4_K | 165.1 → 198.5 | **1.203** (1.199-1.207) | 1.001 (0.992-1.005) | kept |
| Q5_K | 188.9 → 204.0 | 1.074 (1.072-1.084) | 0.993 (0.972-1.014) | **dropped**, below 1.10 |
| Q8_0 | 208.5 → 217.0 | 1.038 (1.036-1.052) | 0.982 (0.939-0.997) | **dropped**, below 1.10 |
| Q6_K | 173.2 → 172.8 | 0.999 (0.997-1.003) | 0.994 (0.962-1.013) | **dropped**, no gain |

## Same bits

`digests.txt`: for each format, `verify-reuse` gives one digest for the old binary and for the new one at every level (`avx2`, `avx512vnni`, `avx512`; `neon`, `neon-i8mm`), over 100 tokens. The Q8_0 file is the same on both machines, and so is its
digest, ffbd1410…. The K-quant files are made on the machine and differ between the two (`models.sha256`), so their digests cannot be compared across machines.

The unit tests compare every kernel with a portable definition; `isa.log` lists the instruction sets they ran on.

## Predictions

| prompt, new / old | Q8_0 | Q4_K | Q5_K | Q6_K |
|---|---|---|---|---|
| 512-bit: expected | 1.30 | 1.25 | 1.25 | 1.25 |
| 512-bit: measured | 1.592 | 1.089 | 1.130 | 1.266 |
| `smmla`: expected | 1.30 | 1.35 | 1.35 | 1.30 |
| `smmla`: measured | 1.038 | 1.203 | 1.074 | 0.999 |

For Q8_0 without the sign step in 256-bit registers I expected 1.08 and measured 1.352. I expected to keep all eight new kernels and kept four. Right were the digests, the unchanged decoding and Q6_K on x86. The Arm prediction named its own risk: a CPU that executes fewer `smmla` than `sdot` per cycle gains close to nothing. Whether that is
the reason here was not checked.

## One product (`weight_bench.txt`)

`examples/weight_bench.rs`, a 2560 x 1024 matrix, billions of multiply-adds per second, the best of several repetitions and **one run per level only**. 128 rows of Q8_0 on the EPYC: Candle's kernel 221 and 225 in the two runs, ours 221 in 256-bit registers and 283 in 512-bit ones. One row
of Q8_0: Candle 112, ours 105, so **Candle's kernel is still faster there**.

## Where the time goes at 2048 tokens

`profile_*.report.txt` (`perf`, CPU clock, loading included): attention takes 32.0% of the samples with Q8_0 in 512-bit registers and 30.8% with Q4_K in 256-bit ones on the EPYC. The `profile_*.txt` next to them say 0%: the script read `perf`'s output
in the wrong format, which is fixed.

## Not measured

- An Intel CPU, or any other x86 CPU with AVX-512 VNNI than this one; AVX-VNNI without AVX-512 (its kernel is tested for bits, not for speed).
- Arm CPUs with i8mm other than the Neoverse N2.
- The kernels as they are now: after these runs Q4_K was taken out of the AVX-512 code and the other three formats out of the `smmla` code. The remaining steps are the same.
