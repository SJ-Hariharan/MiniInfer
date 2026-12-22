# Perplexity against llama.cpp (M1 CPU, 2026-12-23)

Same GGUF file, same text (`eval/ppl_corpus_v1.txt`, the project's own docs), chunks of 512 tokens, second half of each chunk scored: `mininfer perplexity`
against `llama-perplexity` (06a0bf6, CPU, flash attention on, `-ctk`/`-ctv` as named). The text is short, so the uncertainty of each value is large, but both
engines score the same tokens: compare the values with each other.

- `compare_{smollm2,llama1b,llama3b}.txt`: MiniInfer 41ba0d8, contiguous `f16` and block int8, and llama.cpp `f16` and `q8_0`.
- `*_blocks_*.txt`: MiniInfer over KVCacheX blocks, f06a472 (2026-12-22).

On Llama-3B, MiniInfer is 0.12% above llama.cpp with `f16` K/V. For scale: changing llama.cpp's own K/V from `f16` to `q8_0` moves its value by 0.25%.
