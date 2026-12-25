# Guessing tokens ahead: speed and answers (Apple M1, 8 GB, 4 threads, 2026-12-25)

A decode step also checks up to 7 tokens copied from an earlier place in the text ([architecture, section 11.4](../../../docs/architecture.md)). MiniInfer 0f50e97 with work that was then
uncommitted; llama.cpp 06a0bf6, CPU only, no BLAS. Q8_0 files, `f16` K/V, context 1024.

**Rule, fixed before the first measurement:** four kinds of work with three prompts each, two models, up to 128 tokens, greedy, 5 rounds in turns, median of the paired ratios of the writing
speed. On by default only if every kind reaches 0.97x on both models, the whole is above 1.0x, and no answer changes. **Met.**

`run.sh` starts two servers, one that guesses and one that does not; `scripts/guess_bench.py` holds the prompts and asks both in turn.

| | MiniInfer, SmolLM2-360M | MiniInfer, Qwen2.5-0.5B | llama.cpp `ngram-simple`, SmolLM2-360M | llama.cpp `ngram-simple`, Qwen2.5-0.5B |
|---|---|---|---|---|
| quote: repeat a passage | **3.20x** (2.88-4.05) | **1.77x** (1.27-2.43) | 1.90x (1.19-3.13) | 0.89x (0.78-0.98) |
| edit: a function with one change | **3.26x** (2.62-5.39) | **2.78x** (1.67-3.51) | 2.00x (1.59-2.50) | 1.66x (0.88-2.00) |
| chat: a question about a text | 1.09x (0.86-1.84) | 1.07x (0.84-1.22) | 1.00x (0.87-1.11) | 0.92x (0.71-1.27) |
| free: something new | 1.03x (0.82-1.20) | 1.03x (0.91-1.28) | 0.99x (0.91-1.09) | 0.99x (0.84-1.27) |
| tokens/s without guessing, by kind | 73-78 | 61-64 | 85-88 | 78-83 |
| tokens/s with guessing: quote / edit | 241 / 247 | 112 / 174 | 162 / 171 | 66 / 131 |
| answers changed | 0 of 12 | 0 of 12 | 0 of 12 | 0 of 12 |

Each ratio compares an engine with itself. In brackets: the range over 15 pairs; the machine was in normal use, so single pairs are noisy, and chat and free text are "no difference seen",
not a gain.

- **Without guessing, llama.cpp writes faster here** (85-88 against 73-78 tokens/s with SmolLM2). The engines ran one after the other, not in turns, so take that as approximate.
- llama.cpp's guessing is off by default. We used its `ngram-simple` with its own settings (12 tokens must match, up to 48 guesses), not tuned; other settings may do better.
- **llama.cpp's guessing changed no answer in this test either.** Checking several tokens at once uses another code path there
  ([the study](../../../studies/llama-cpp-cpu-reuse/README.md)), so answers could change, but in these 24 they did not.

## What a wider step costs (`step_cost.csv`)

`examples/guess_cost.rs`, SmolLM2-360M, two runs each before and after `src/rope.rs`. Milliseconds per step, mean of the two runs:

| context | tokens in the step | before | after |
|---|---|---|---|
| 128 | 1 | 11.2 | 10.7 |
| 128 | 2 | 17.0 | 13.0 |
| 128 | 4 | 19.3 | 14.8 |
| 1024 | 1 | 14.8 | 13.6 |
| 1024 | 2 | 21.8 | 16.5 |
| 1024 | 4 | 26.5 | 20.4 |
| 3072 | 2 | 30.9 | 26.5 |
| 3072 | 4 | 37.9 | 36.9 |

Candle's rotary embedding splits steps of two or more tokens over rayon's threads, while the threads of Candle's other pool are still spinning after the last matrix product. MiniInfer now
does small steps on the calling thread and large ones on the pool that is awake. The arithmetic is the same (`rope::tests::gives_candles_bits`).
