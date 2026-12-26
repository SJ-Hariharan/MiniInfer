# Predictions, written before the first timing run (26 December 2026)

Question: does `smmla` (Arm's i8mm extension, eight products per 32-bit sum instead of four) make reading a prompt faster on a server CPU, without changing a bit?

The brief for this work expected that `smmla` needs another packing of the weights, and says to stop if decoding a single row then falls below 0.98x or if the weights would be stored twice. It does not need
one: a line of `src/packed.rs` holds eight columns by four consecutive inputs, and zipping two neighbouring lines gives two columns by eight inputs, which is the operand of `smmla`. The zips cost four
instructions per 64 bytes of weights, shared by up to eight rows. A single row still uses the dot product kernel, so decoding runs the same code as before.

`smmla` is written as inline assembly, because `vmmlaq_s32` is not stable in our version of Rust.

## Setup

The script, the models, the lengths and the rounds of `studies/avx512-kernels-2026-12-26/`, on GitHub's `ubuntu-24.04-arm`. Arms: `old` (feef5c4, dot product), `new-dot` (this branch, `MININFER_CPU_ISA=neon`) and
`new-i8mm` (`MININFER_CPU_ISA=neon-i8mm`).

## Rule for each weight format

The rule of the AVX-512 study with `new-i8mm / old`: the same digest at every level, reading the prompt at least 1.10 in the median and no round below 1.00, decoding at least 0.98 in the median. Otherwise the
format goes back to the dot product. The first complete run on a CPU with i8mm decides; no run is repeated for a nicer result, and all are published. There is no permitted correction here: decoding runs
unchanged code, so a value below 0.98 would be noise or an effect of code layout, and it counts all the same.

## Expected

| | prompt, `new-i8mm` | decode, `new-i8mm` | prompt, `new-dot` |
|---|---|---|---|
| Q8_0 | 1.30 | 1.00 | 1.00 |
| Q4_K | 1.35 | 1.00 | 1.00 |
| Q5_K | 1.35 | 1.00 | 1.00 |
| Q6_K | 1.30 | 1.00 | 1.00 |

- All four are kept; one in five that a format fails.
- Q8_0 gains less than the K-quants, because its dot product kernel already computes six rows at a time.
- If the CPU executes fewer `smmla` than `sdot` per cycle, the gain is close to nothing and the whole item is dropped.
