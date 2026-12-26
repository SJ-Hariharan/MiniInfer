# Qwen2.5 and Qwen3 against llama.cpp (Apple M1, 8 GB, 4 threads, 2026-12-25)

MiniInfer: 0f50e97 with the Qwen support that was then uncommitted. llama.cpp: 06a0bf6, CPU only, no BLAS. Files: `qwen2.5-0.5b-instruct-q8_0.gguf` (`ca59ca7f…`) and
`Qwen3-0.6B-Q8_0.gguf` (`9465e63a…`), `scripts/fetch_model.sh qwen2.5` and `qwen3`. `f16` K/V in both engines. Do not use the running times in these files: other work ran at the same time.

```
mininfer perplexity --threads 4 --model M --tokenizer T --file TEXT --ctx C --kv-dtype f16 --out X.json
llama-perplexity -t 4 -m M -f TEXT -c C -ngl 0 -dev none -ctk f16 -ctv f16
python3 scripts/ppl_blocks.py X.json llama-perplexity.txt
```

**Limit, fixed before the first run: 0.15%.**

## Short text (`eval/ppl_corpus_v1.txt`): two of four missed

| model | context | blocks | MiniInfer | llama.cpp | difference | |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 512 | 15 | 50.9268 | 50.9454 | -0.04% | |
| Qwen2.5-0.5B | 2048 | 3 | 42.6210 | 42.5244 | **+0.23%** | missed |
| Qwen3-0.6B | 512 | 15 | 58.2118 | 58.2664 | -0.09% | |
| Qwen3-0.6B | 2048 | 3 | 47.3276 | 47.2197 | **+0.23%** | missed |

At 2048 tokens this text has three blocks. On them, llama.cpp also differs from itself: 42.5244 by default, 42.5885 with `-ub 60 -b 60`, 42.6206 with
`--no-repack` and 42.6286 with `-fa off`: a spread of 0.25% (`qwen2.5_llamacpp_2048*.txt`). `-ctk f32 -ctv f32` printed the same digits as `f16`; we did not look into why.

## Long text (`long/`): all within the limit

The rule was written down after the misses and before this run: at least 20 blocks of 2048 tokens, the same limit, and a Llama-type model as a control. The text is the
Markdown documentation of llama.cpp 06a0bf6, reduced to ASCII and cut at 420,000 bytes (`long/text.txt`; MIT licence, `long/text.LICENSE`). 24 blocks, 24,552 scored tokens
(added on 26 December: the text is longer than that; both engines ran with `--chunks 24`, which the commands above do not show):

| model | MiniInfer | llama.cpp | difference | per token, in nats | llama.cpp with `-fa off` |
|---|---|---|---|---|---|
| SmolLM2-360M (control) | 4.3253 | 4.3262 | -0.020% | -0.00020 +/- 0.00034 | 4.3272 |
| Qwen2.5-0.5B | 3.9013 | 3.8999 | +0.035% | +0.00035 +/- 0.00029 | 3.8996 |
| Qwen3-0.6B | 4.1002 | 4.0988 | +0.035% | +0.00035 +/- 0.00035 | 4.0978 |

The +/- is the standard error of the paired difference of the blocks. This text is much easier for the models than the short one, so the two tables cannot be mixed.
