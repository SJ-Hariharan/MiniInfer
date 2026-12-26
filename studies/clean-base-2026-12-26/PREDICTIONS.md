# Predictions, written before the runs (26 December 2026)

Two measurements on an Apple M1 (8 GB, 4 threads, no fan) with one MiniInfer binary, built from 0f86585 with `--features kvcachex` (KVCacheX 16aed11,
whose code is the same as on KVCacheX's `main`, 64c7682). No engine code changes. The outcomes go into `results/raw/m1-clean-base-2026-12-26/README.md`; this file is not edited after the
first run.

## A. Decoding from KVCacheX blocks against the contiguous cache

A repeat of `results/raw/m1-cache-ab-2026-12-25/` with its commands, on an idle machine and with the attention code of 0f86585, which is newer. So it is a new measurement of the same
question, not a replication. SmolLM2-360M Q8_0, `f16` K/V, 200 written tokens, the arms take turns within one process:

```
mininfer bench --scenario cache-ab --model M --tokenizer T --prompt-tokens N --gen-tokens 200 --runs R --warmup 1 --kv-dtype f16 --threads 4 --max-ctx C --out X.json
```

Four processes in this order, two minutes of rest before each: 512 tokens (R 5, C 800), 2048 (R 5, C 2300), 512 (R 7, C 800), 2048 (R 5, C 2300).

What we know disagrees: `cache-ab` gave 0.98 and 1.02 at 512 tokens on a busy machine, `examples/exact_bench.rs` gave 0.88 (99 against 113 tokens/s) on a quiet one.
I expect that `cache-ab` is right again.

| | blocks / contiguous, median of all paired rounds | I would be surprised outside |
|---|---|---|
| A1: decode, 512 tokens | 0.98 | 0.93-1.03 |
| A2: decode, 2048 tokens | 0.88 | 0.82-0.95 |
| A3: prefill, 512 tokens | 0.97 | 0.93-1.02 |
| A4: prefill, 2048 tokens | 0.96 | 0.92-1.02 |

**Rules.** The number that goes into the READMEs is the median of the paired ratios of all rounds of a length (12 and 10), with the full range, whatever it is. While a process runs, the CPU use of
all other programs is sampled every 5 seconds. A process is *disturbed* if the median of its samples is above 0.5 cores. It is then repeated once, at the end, and the repeat replaces it in the
median; the disturbed file is published too. If the repeat is disturbed as well, both stay out of the headline, and it says so.

## B. Llama-3.2-3B Q4_K_M: perplexity against llama.cpp on the long text

It misses our limit of 0.15% on the short text (+0.17%, `results/raw/m1-speed-2026-12-25/`). The method is that of `results/raw/m1-qwen-2026-12-25/long/`: the same text, the first 24 blocks
of 2048 tokens (`--chunks 24` in both engines, which the README there does not mention), `f16` K/V, llama.cpp 06a0bf6 without BLAS.

```
mininfer perplexity --threads 4 --model M --tokenizer T --file long/text.txt --ctx 2048 --chunks 24 --kv-dtype f16 --out X.json
llama-perplexity -t 4 -m M -f long/text.txt -c 2048 --chunks 24 -ngl 0 -dev none -ctk f16 -ctv f16
```

**Rule.** Hit if the difference of the two perplexities is at most 0.15% either way against llama.cpp's defaults, else miss. `-fa off` is run too, for information only. The limit does not
move, and a hit here does not remove the miss on the short text.

**B1:** a hit, at about +0.05%. I give a miss a chance of one in four: all earlier values of this model were above llama.cpp's.
