# Predictions, written before the first timing run (26 December 2026)

Attention takes 32.0% of all samples (Q8_0, 512-bit weight kernels) and 30.8% (Q4_K, 256-bit) while MiniInfer reads 2048 tokens of Llama-3.2-1B on an EPYC 9V74
(`results/raw/hosted-kernels-2026-12-26/epyc-9v74/profile_*_avx512.report.txt` and `profile_Q4_K_avx512vnni.report.txt`: `chunk_state_avx2` + `dots` + `fold_avx2`). The samples include loading the model, so the
share of prompt time is a little higher. It is above the limit of 25%, so 512-bit kernels in `src/exact_attention.rs` are worth a try. (The script printed 0%, because it read `perf`'s output in the wrong format. That is fixed.)

## What changes

The order of additions of every sum stays: eight lanes per score, one chain per output value.

- **Scores:** one register holds the eight lanes of two keys. Four rows and six keys at a time instead of three. The lanes of eight sums are reduced together, in the same order.
- **Weights:** the exponential of sixteen values at a time, the same operations.
- **Weighted sum of the values:** sixteen lanes per register and up to four registers per row, so one pass over the keys does 64 dimensions instead of 16.

## Setup

Hosted `ubuntu-latest`, Llama-3.2-1B, Q8_0 and Q4_K (pure, made as in `studies/avx512-kernels-2026-12-26/`), prompts of 2048 tokens and 64 generated tokens, 5 rounds of 3 requests, the arms in turn:

- `base`: feef5c4, before all of this work
- `old`: the commit before the attention kernels
- `new`: the commit with them

`old` and `new` run at their best level.

## Rule

Keep the kernels only if, for **both** formats, the digest is the same for all arms and levels, `new / old` for reading the prompt is at least 1.10 in the median with no round below 1.00, and `new / old` for decoding
is at least 0.98 in the median. Otherwise they are removed. The first complete run on a CPU with AVX-512 VNNI decides; it is not repeated for a nicer result.

`base` is for the README only (what the whole stage brought at 2048 tokens). If the machine is another CPU family than the EPYC, `old / base` below 1.00 for Q8_0 also means that the 512-bit weight kernel of Q8_0 goes (the
rule for a second kind of CPU in the weight study).

## Expected

| `new / old` | prompt | decode |
|---|---|---|
| Q8_0 | 1.09 | 1.02 |
| Q4_K | 1.08 | 1.02 |

To reach 1.10 in total, attention itself has to become 1.4x as fast. This EPYC computes 512-bit multiply-adds in two halves, so only the saved loads, broadcasts and reductions help there. **On an EPYC I expect a miss, on a Xeon a
hit at about 1.13.** Overall I give it 40%.
