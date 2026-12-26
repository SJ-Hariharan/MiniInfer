# Speed, exactness and perplexity of the current CPU code (Apple M1, 25 December 2026)

MacBook Air M1 (no fan), 8 GB, macOS 15.5, 4 threads, `f16` K/V. MiniInfer: 2d011f5 plus nearly all the changes this folder was committed with (`checks/binary.txt`; what came later is under [Exactness](#exactness)). llama.cpp: 06a0bf6, CPU only, built without Metal, BLAS and
Accelerate. (With Accelerate's BLAS it read prompts at less than half the speed in a quick test whose output was not kept.) In the scripts and logs, `WORK`, `REPO` and `MODELS` stand for local folders.

## The table at the top of the front page

`front_page.jsonl`: SmolLM2-360M Q8_0, 512-token prompts, 6 rounds in rotating order, 15 seconds apart. Medians, and medians of the ratios within a round (range):

| setting | prompt tokens/s | written tokens/s | prompt / default | writing / default |
|---|---|---|---|---|
| llama.cpp, default server | 1008 | 103 | 1.00 | 1.00 |
| llama.cpp, `-ub 60 -kvu` | 626 | 103 | 0.62 (0.62–0.63) | 1.00 (0.99–1.02) |
| MiniInfer, plain cache | 1007 | 113 | 1.00 (1.00–1.01) | 1.10 (1.09–1.12) |
| MiniInfer, shared cache (KVCacheX blocks) | 943 | 99 | 0.94 (0.93–0.95) | 0.97 (0.95–0.99) |

`front_page_disturbed.jsonl` is the first attempt. Other work on the laptop slowed rounds 3 to 6 (llama.cpp fell to 706), which would have flattered MiniInfer: 1.10x for prompts. It is not used.
Command: `studies/llama-cpp-cpu-reuse/run.py speed 'default server' '-ub 60 -kvu' 'MiniInfer' 'MiniInfer, KVCacheX blocks' --tokens 512 --rounds 6 --pause 15 --exact-bench ...` (the second name is written with backticks).

`checks/demo.txt`: the 100 questions of `scripts/demo.sh --all`, MiniInfer with the shared cache: **0 of 100** answers changed by the cache hit. llama.cpp's 52 of 100 is from
[24 December](../llama-cpp-reuse-2026-12-24/README.md) and was not repeated, because llama.cpp is the same.

## Three models, two prompt lengths

`table.jsonl` (made by `table.sh`) and `table_2048_repeat.jsonl` (`table2.sh`). The programs take turns in changing order; each run is the best of 2 at 512 tokens with SmolLM2 and Llama-1B, else a single one.
MiniInfer runs through `prof.rs.txt`, a small example that is not in the repository. Medians of the ratios within a round (range), against llama.cpp's defaults and against `-fa off`:

| model | prompt tokens | n | prompt / default | writing / default | prompt / `-fa off` | writing / `-fa off` |
|---|---|---|---|---|---|---|
| SmolLM2-360M Q8_0 | 512 | 5 | 0.98 (0.93–1.03) | 1.09 (1.00–1.10) | 1.66 (1.57–1.74) | 1.06 (0.98–1.21) |
| SmolLM2-360M Q8_0 | 2048 | 5 | 1.00 (0.96–1.04) | 1.37 (1.32–1.73) | 1.93 (1.87–1.99) | 1.23 (1.17–1.42) |
| Llama-3.2-1B Q8_0 | 512 | 5 | 0.95 (0.91–0.99) | 1.00 (0.95–1.03) | 1.25 (1.20–1.33) | 0.98 (0.96–1.01) |
| Llama-3.2-1B Q8_0 | 2048, repeat | 3 | 0.99 (0.85–1.01) | 1.08 (0.99–1.20) | 1.47 (1.41–1.54) | 1.09 (1.00–1.26) |
| Llama-3.2-3B Q4_K_M | 512 | 3 | 0.95 (0.63–0.95) | 1.11 (0.85–1.11) | 1.09 (0.78–1.12) | 1.14 (1.10–1.19) |
| Llama-3.2-3B Q4_K_M | 2048, repeat | 3 | 0.96 (0.86–1.12) | 1.34 (0.93–1.69) | 1.95 (1.82–2.61) | 1.30 (1.03–1.33) |

**The two repeats.** In `table.jsonl` the laptop was hot by the time of the last two cells: Llama-1B read 119 to 182 tokens/s with llama.cpp and 120 to 181 with MiniInfer, Llama-3B 24 to 47 and 33 to 54. The ratios of
that attempt are 1.07 (0.84–1.21) and 1.37 (1.14–1.38) for prompts, 1.27 (0.93–1.64) and 0.84 (0.70–2.24) for writing. Before looking at any new number we decided to repeat both cells once with 40 seconds of rest between runs and
to use that. The speeds rose to 283 and 75 tokens/s (llama.cpp) and 274 and 72 (MiniInfer).

## Against MiniInfer 2d011f5

`old_new.jsonl` (`ab.py`, 8 seconds of rest between runs, 512-token prompts), medians and medians of the ratios within a round (range):

| model | n | prompt, before | prompt, now | ratio | writing, ratio |
|---|---|---|---|---|---|
| SmolLM2-360M Q8_0 | 5 | 765 | 1008 tokens/s | 1.32 (1.30–1.33) | 1.06 (1.01–1.07) |
| Llama-3.2-1B Q8_0 | 4 | 345 | 401 tokens/s | 1.16 (1.15–1.17) | 1.03 (1.00–1.03) |

Other programs used 1.2 to 2.9 cores during these runs (`other_programs_cores`), about the same for both. Llama-1B is faster here than in the table above, probably because of more rest.

## Exactness

`checks/verify_*.txt`: `mininfer verify-reuse` on SmolLM2 (1100 tokens; 600 with int8), Llama-1B (600) and Llama-3B (200), with the plain cache and with KVCacheX blocks. Every comparison is exact, and both caches give the same digest.

`checks/final/` (26 December) has the last checks of the code that this folder was committed with. The speeds above are from shortly before; after them the CPU path gained only one test, that the last hidden state is finite, and a step is added to the cache after its logits and not before them.
`binary.txt` has the digests of the program and of its source changes.

- `verify_*.txt`: exact on longer texts: SmolLM2 with 1100 and 2200 tokens, Llama-1B with 1000, Llama-3B with 300. With 2200 tokens both caches give the same digest.
- `kvx.log`: 149 passed, 0 failed; 35 need a model file and are in `real_models.log`: 35 passed. `plain.log` (without KVCacheX): 123 passed, 0 failed, 26 not run. `metal.log`: 10 passed.
- `f32.log`, `f32_kvx.log`: SmolLM2's tests with the weights expanded to `f32`, as in CI: 19 and 5 passed, 0 failed.
- With 1100 tokens of SmolLM2 the digest is the same as in `checks/verify_smol_plain.txt`, so the arithmetic is the one that the perplexity and the demo were measured with. The other models were checked with other lengths, so their digests cannot be compared.

In all these files the paths of the project's folders were replaced by `REPO` and `MININFER`.

## Perplexity

`checks/ppl_*.txt`, `eval/ppl_corpus_v1.txt`, 512 tokens per block, both engines with `f16` K/V:

| model | MiniInfer now | MiniInfer 41ba0d8 | llama.cpp | difference now |
|---|---|---|---|---|
| SmolLM2-360M Q8_0 | 39.7147 | 39.6850 | 39.6791 | +0.09% |
| Llama-3.2-1B Q8_0 | 53.9036 | 53.8836 | 53.8741 | +0.05% |
| Llama-3.2-3B Q4_K_M | 41.6145 | 41.5951 | 41.5450 | **+0.17%, past our limit of 0.15%** |

The only change to the CPU's arithmetic since 41ba0d8 is the activation function. The new one is written out in our code, so that every machine computes the same, and is accurate to 4e-7. To see what its last digit alone can do,
`nudge.patch.txt` moves each of its results by -1, 0 or +1 unit in the last digit, chosen by a hash of the input (`NUDGE=1`, `2`, ...). `nudge.txt`:

| model | nudged values | against llama.cpp |
|---|---|---|
| SmolLM2-360M Q8_0 | 39.657, 39.666, 39.681, 39.683, 39.704, 39.711 | -0.06% to +0.08% |
| Llama-3.2-3B Q4_K_M | 41.549, 41.621, 41.640, 41.649 | +0.01% to +0.25% |

With the old function (`NUDGE=100`) SmolLM2 gives the old value again, 39.6850. So rounding alone moves the 3B model by more than our limit, because the products round to 8 bits after it. The limit stays, and the miss is a miss.
All six values for the 3B model are above llama.cpp's one value, so these numbers do not rule out a small real offset.
