# Predictions, written before the first timing run (26 December 2026)

Question: does computing the packed weight products (`src/packed.rs`) in 512-bit registers, two groups of columns and up to eight rows at a time, make MiniInfer faster on a CPU with
AVX-512 VNNI, without changing a bit? And does Q8_0 gain from dropping the sign step (`code ^ 0x80`, then minus 128 times the sum of the activations) in 256-bit registers too?

No timing of this code exists yet. I do know the outcome of an earlier trial of the same idea outside this repository, so these are not blind guesses. That trial is not evidence and is not quoted
here. The outcomes go into a README in `results/raw/`; this file is not edited after the first timing run.

## Setup

GitHub's hosted `ubuntu-latest` machines, started by pushing a branch `bench/isa-*`. `run.sh` does everything on one machine in one job:

- `old`: MiniInfer at feef5c4, before this work, at its best level (256-bit registers on AVX-512 VNNI)
- `new256`: this branch with `MININFER_CPU_ISA=avx512vnni`
- `new512`: this branch with `MININFER_CPU_ISA=avx512`

Model: Llama-3.2-1B. SmolLM2 cannot stand for the K-quants, because its width of 960 is not a multiple of 256 and part of such a file falls back to other formats. The Q8_0 file is the published
one. The Q4_K, Q5_K and Q6_K files are made from it on the machine with llama.cpp's `llama-quantize --pure --allow-requantize`, so every matrix has the format under test. They are for speed and
digests only; their answers are not judged.

Speed: `scripts/eng/bench_env_ab.sh`, 5 rounds, the three arms in turn (the order rotates), one process each with one warm-up and 3 requests of 512 prompt tokens and 64 generated tokens, `f16` K/V, all
hardware threads. One round gives one ratio per arm: median of its 3 requests divided by the median of `old` in the same round.

Same bits: `mininfer verify-reuse` prints a digest of K/V, hidden states and logits. It has to be the same for `old` and for the new binary at `avx2`, `avx512vnni` and `avx512`. At `scalar` the packed
weights are not used at all and Candle computes the product, so that level is no part of the comparison; the unit tests compare every kernel with a portable definition instead.

## Rule for each weight format (from the brief)

Keep the 512-bit kernel for a format only if

1. the digests are the same at every level on that machine,
2. `new512 / old` for reading the prompt is at least 1.10 in the median, and no round is below 1.00, and
3. `new512 / old` for decoding is at least 0.98 in the median.

Otherwise the format goes back to 256-bit registers.

- **Which run decides:** the first complete run on a CPU with AVX-512 VNNI. A machine without it stops after a few seconds, and I try at most 5 times. All complete runs are published. A run is not
  repeated for a nicer result.
- **A second kind of CPU:** if a later hosted run lands on another CPU family with AVX-512 VNNI and the median for reading the prompt is below 1.00 there, the format is dropped as well.
- **One permitted correction:** if only rule 3 fails, single rows may go to the 256-bit kernel (same bits), and the format is measured once more. Both runs are published.
- **The 256-bit change for Q8_0** stays if `new256 / old` is at least 1.00 for the prompt and at least 0.98 for decoding, both in the median. Otherwise AVX-VNNI and 256-bit AVX-512 VNNI get the sign step
  back.

## Expected

Median of the paired ratios against `old`:

| | prompt, `new512` | decode, `new512` | prompt, `new256` |
|---|---|---|---|
| Q8_0 | 1.30 | 1.03 | 1.08 |
| Q4_K | 1.25 | 1.05 | 1.00 |
| Q5_K | 1.25 | 1.04 | 1.00 |
| Q6_K | 1.25 | 1.03 | 1.00 |

- All four formats are kept. I give each a chance of about one in five to fail, mostly because of a round below 1.00: these are shared virtual machines.
- Decoding gains little, because one row at a time is limited by memory. The prompt gains less than 2x, because attention, the normalization and the activation function do not change.
- `new256` differs from `old` only for Q8_0, so for the K-quants its ratio shows the noise of the machine.
- All digests agree. If one does not, that is a bug in the kernel and not a rounding question, since all changed steps are integer sums.

## Where the time goes at 2048 tokens

After the decision, in the same job: `perf record` (CPU clock) while the new binary reads 2048 tokens several times, Q8_0 and Q4_K. **Share of attention** = samples in functions of
`src/exact_attention.rs` / all samples of the process in the second half of the recording, when loading is over. Only if it is 25% or more do I try 512-bit kernels there.

I expect 30% for Q8_0 and 25% for Q4_K, so a close call.
