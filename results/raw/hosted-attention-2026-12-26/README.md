# 512-bit attention kernels on a hosted AMD EPYC 9V74 (26 December 2026)

Predictions and rule: [studies/avx512-attention-2026-12-26](../../../studies/avx512-attention-2026-12-26/PREDICTIONS.md). GitHub run [51969776924](https://github.com/SJ-Hariharan/MiniInfer/actions/runs/51969776924), attempt 2. Attempt 1 got an
EPYC 7763, which has no AVX-512, and stopped at once. 2 cores with 4 threads, Llama-3.2-1B, prompts of 2048 tokens, 64 generated tokens, `f16` K/V, 5 rounds of 3 requests, the arms in turn. Median of the ratios of the five rounds, with range.

`base` = feef5c4 (before this work), `old` = b67aa7e (new weight kernels), `new` = 7cc9b25 (and new attention kernels). `summary.md` is the output of the study's `judge.py`.

| format | ratio | prompt | decode |
|---|---|---|---|
| Q8_0 | **new / old** | **1.178** (1.169-1.190) | 1.028 (1.012-1.049) |
| Q4_K | **new / old** | **1.178** (1.163-1.183) | 1.063 (1.041-1.087) |
| Q8_0 | old / base | 1.445 (1.425-1.455) | 0.998 (0.991-1.025) |
| Q4_K | old / base | 0.997 (0.994-1.004) | 0.999 (0.981-1.009) |
| Q8_0 | new / base | 1.701 (1.679-1.703) | 1.032 (1.006-1.075) |
| Q4_K | new / base | 1.179 (1.156-1.182) | 1.061 (1.038-1.088) |

**Kept.** In tokens per second, Q8_0 went from 128.2 to 184.3 to 217.6 and Q4_K from 176.3 to 175.9 to 207.6. Q4_K has no new weight kernel on x86, so its `old / base` shows how much the machine wavers.

**Same bits:** one digest per format over 200 tokens for `base`, `old`, `new` and `new` at `avx2` and `avx512vnni` (`digests.txt`).

**Share of attention** (Q8_0, second half of the profile, so without loading): 34.4% before, 21.4% after (`profile_old.txt`, `profile_new.txt`).

**Predictions:** I expected 1.09 and 1.08, and a miss on an EPYC because it computes 512-bit multiply-adds in two halves. Both were wrong: it is a clear hit. Decoding was expected at 1.02 and came out at 1.028 and 1.063.
Which of the three changes (scores, exponentials, weighted sums) brought how much was not measured.

**Not measured:** any CPU but this one. It is the same model as in the [weight study](../hosted-kernels-2026-12-26/README.md), so the rule for a second kind of CPU was not tested.
