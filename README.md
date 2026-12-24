# MiniInfer

[![ci](https://github.com/SJ-Hariharan/MiniInfer/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/SJ-Hariharan/MiniInfer/actions/workflows/ci.yml)

A small LLM inference engine in Rust for Llama-family GGUF models. On the CPU, **reusing work never changes the output**: a
token gets the same bits whether its prompt was processed in one piece or in chunks, alone or in a batch, from scratch or
from a cached prefix, and with one thread or several. One command checks this for your model on your machine.

**Status:** a research prototype by one developer. It is not a server. llama.cpp supports far more models and hardware, and
on an Apple M1 it also reads prompts faster.

## Why this matters

Engines save time by splitting prompts, batching requests and reusing cached prefixes. That can slightly change the
arithmetic, because kernels are often chosen by the shape of the input. The same prompt can then produce different
text depending on what the cache held. That makes bugs hard to reproduce, tests flaky, and a cache hit something you can
observe. llama.cpp's CPU backend behaves this way with its default settings. With `-ub 60 --kv-unified`, and also `--repack 0` for Q4_K_M,
we found no difference on an M1 ([study](studies/llama-cpp-cpu-reuse/README.md)).

This goal is not new. On GPUs, [Vosti](https://arxiv.org/abs/2609.38981) proves it formally, and
[SamePath](https://arxiv.org/abs/2612.11575) aims for equal results across GPU generations and vendors. MiniInfer does it for
quantized models on ordinary CPUs. It has tests, not a proof.

## Try it

You need [Rust](https://rustup.rs); the right version is installed on first use.

```bash
git clone https://github.com/SJ-Hariharan/MiniInfer && cd MiniInfer
./scripts/fetch_model.sh          # SmolLM2-360M, 390 MB, checked against its SHA-256
cargo build --release --locked --features kvcachex
```

```bash
./target/release/mininfer run --model models/smollm2-360m-instruct-q8_0.gguf \
  --tokenizer models/tokenizer.json --prompt "What is a KV cache?"
```

```bash
./target/release/mininfer verify-reuse --model models/smollm2-360m-instruct-q8_0.gguf \
  --tokenizer models/tokenizer.json --cache kvcachex
```

The last command runs the same text many ways and compares the stored K/V, the hidden states and the logits with one cold
run, bit for bit. It then repeats the cold run with one and with three threads. It exits with an error if anything
differs.

To run a file of prompts, one per line, that share cached prefixes and a batch:

```bash
./target/release/mininfer batch --model models/smollm2-360m-instruct-q8_0.gguf \
  --tokenizer models/tokenizer.json --prompts-file prompts.txt --cache kvcachex --prefix-caching
```

Windows, Metal and CUDA: [docs/platform-support.md](docs/platform-support.md).

## What is exact, and where

| | exact under reuse |
|---|---|
| CPU, Q8_0 / Q4_K / Q5_K / Q6_K weights, f32 / f16 / int8 K/V | yes |
| CPU, other weight formats | tested when the model loads. If the test fails, you get a warning, and prefix reuse is refused unless you pass `--allow-inexact-reuse` |
| CPU, the baseline caches kept for comparison (`contiguous-matmul`, `concat`, …) | **no**; prefix reuse is refused in the same way |
| Metal, CUDA | **no**; reuse works, but can change the output slightly |
| between different machines | **no**: results repeat on one machine, and CPU families differ |

- Checked bit for bit on an M1 with SmolLM2-360M Q8_0, Llama-3.2-1B Q8_0 and Llama-3.2-3B Q4_K_M
  ([data](results/raw/m1-exact-2026-12-22/strict/README.md)), on texts of up to 2200, 1000 and 300 tokens, and on an x86 CPU (AMD, AVX2) on up to 600, 200 and 100
  ([data](results/raw/kaggle-cpu-2026-12-23/README.md)). CI checks a small synthetic model on x86 and Arm, on Linux, macOS and
  Windows; block storage, forks and int8 only on Linux x86.
- **How:** attention sums positions in fixed groups by absolute position, weight products are integer sums per block, and
  K/V is converted once, when it is stored ([architecture](docs/architecture.md)).
- **Block storage:** shared prefixes, forks and int8 K/V come from [KVCacheX](https://github.com/SJ-Hariharan/KVCacheX), an optional feature.

## Speed against llama.cpp

Median tokens per second, prefill / decode, with `f16` K/V, 4 threads and MiniInfer's default cache. llama.cpp is 06a0bf6 (December 2026).

**M1 MacBook Air:**

| model | prompt tokens | MiniInfer | llama.cpp, default | llama.cpp, `-fa off` |
|---|---|---|---|---|
| SmolLM2-360M Q8_0 | 512 | 704 / 106 | 926 / 103 | 550 / 105 |
| SmolLM2-360M Q8_0 | 2048 | 449 / 79 | 575 / 63 | 293 / 69 |
| Llama-3.2-1B Q8_0 | 512 | 304 / 39 | 363 / 39 | 274 / 40 |
| Llama-3.2-1B Q8_0 | 2048 | 224 / 35 | 274 / 32 | 176 / 33 |
| Llama-3.2-3B Q4_K_M | 512 | 85 / 23 | 90 / 20 | 77 / 23 |
| Llama-3.2-3B Q4_K_M | 2048 | 69 / 19 | 74 / 14 | 56 / 17 |

- **llama.cpp's defaults read prompts faster**: MiniInfer reaches 0.75x to 0.94x of their speed. The defaults are not exact.
- **Decoding** is about even after 512 tokens. After 2048, MiniInfer is 1.11x to 1.31x as fast as the defaults, and 1.05x to 1.14x as fast as llama.cpp without
  flash attention, which decodes faster here but reads prompts more slowly.
- **With the small batches that llama.cpp needs for exact results** (`-ub 60`, and `--repack 0` for Q4_K_M), MiniInfer reads prompts 1.12x to 2.7x as fast.

**x86, Intel Xeon 2.2 GHz** (Broadwell, AVX2, 2 cores with 4 threads, on Kaggle):

| model | prompt tokens | MiniInfer | llama.cpp, default | llama.cpp, `-fa off` |
|---|---|---|---|---|
| SmolLM2-360M Q8_0 | 512 | 127 / 36 | 117 / 32 | 97 / 34 |
| SmolLM2-360M Q8_0 | 2048 | 101 / 25 | 98 / 20 | 72 / 24 |
| Llama-3.2-1B Q8_0 | 512 | 57 / 15 | 42 / 13 | 40 / 14 |
| Llama-3.2-1B Q8_0 | 2048 | 51 / 13 | 40 / 9 | 34 / 12 |
| Llama-3.2-3B Q4_K_M | 512 | 25 / 8 | 19 / 7 | 18 / 7 |

- MiniInfer reads prompts 1.00x to 1.34x as fast as the defaults and decodes 1.09x to 1.38x as fast; against `-fa off`, it decodes 1.05x to 1.14x as fast.
- On an AMD EPYC (Zen 2) it was 1.09x to 1.42x and 1.03x to 1.42x against the defaults; `-fa off` was not timed there.
- For Llama-3.2-3B Q4_K_M on that AMD CPU, none of eight llama.cpp settings we tried was exact on 200 tokens.
- **Not measured:** more than two x86 cores. On an i9-14900HX with 24 threads, llama.cpp was 4x to 5x ahead at reading prompts and
  2x to 2.6x at decoding with our earlier kernels ([BENCHMARKS.md](BENCHMARKS.md)).

**Newer server CPUs** (GitHub's hosted machines, 4 threads, against the defaults, [data](results/raw/hosted-cpu-2026-12-23/README.md)):

| CPU | reading prompts | decoding |
|---|---|---|
| Intel Xeon 8573C (AVX-512, VNNI), 2 cores | 1.00x to 1.41x | 1.06x to 1.19x |
| Arm Neoverse V3, 4 cores | 1.00x to 1.63x, and one 2.32x | 1.32x to 1.52x |

The 2.32x (SmolLM2, 2048 tokens) is suspicious: llama.cpp itself falls from 286 to 112 tokens per second between 512 and 2048 tokens there, and we have not explained why.

"llama.cpp, default" is `llama-bench` with flash attention. `llama-server` uses another cache layout by default, which we did not time here.

The numbers are medians of alternating runs. The ratios in the text are medians of paired ratios, whose ranges include 1 in some cases. Ranges, memory use and settings:
[M1](results/raw/m1-exact-2026-12-22/compare2/README.md), [x86](results/raw/kaggle-cpu-2026-12-23/README.md).

## Is the output right?

Being repeatable is not the same as being correct. The default test suite compares every position of a synthetic model
with Candle's independent Llama implementation. On real models, perplexity on the CPU is
close to that of `llama-perplexity` for the same file and text ([data](results/raw/m1-exact-2026-12-22/ppl/README.md)):

| model | MiniInfer | llama.cpp | difference |
|---|---|---|---|
| SmolLM2-360M Q8_0 | 39.685 | 39.679 | +0.01% |
| Llama-3.2-1B Q8_0 | 53.884 | 53.874 | +0.02% |
| Llama-3.2-3B Q4_K_M | 41.595 | 41.545 | +0.12% |

The text is the project's own docs, so this shows that the implementations agree, not how good a model is. Results on Metal and CUDA:
[BENCHMARKS.md](BENCHMARKS.md#perplexity-agreement-with-llamacpp).

## Limits

- One architecture: dense `llama` GGUF. ChatML is the only chat template; use `--raw` for other models.
- No real server, and one thread drives the engine. `mininfer batch` runs several prompts at once. `mininfer serve` answers one chat request at a time on
  127.0.0.1, without streaming; it exists so that cache checkers can test MiniInfer.
- Decoding from KVCacheX blocks is slower than from the default cache: 0.89x at 512 tokens and 0.69x at 2048 on an M1.
- Int8 K/V is an approximation, and so is `f16`. In passages of plain text, compared with `f32` K/V, the most likely token stayed the same in 94-97% of the
  steps with int8 and in 95-99% with `f16`. The largest change of any logit was 1.4 on SmolLM2-360M and 1.6 on Llama-3.2-1B (`f16`: 1.3 and 1.7). By KL
  divergence, int8's average error was 1.3 to 2.6 times that of `f16`. **Very short prompts are worse:** after SmolLM2's start token alone, int8 moved a logit
  by 4.4 and `f16` by 2.0; with whole chat prompts it was 1.5 and 1.1 ([data](results/raw/m1-exact-2026-12-22/kv_error/README.md)).
- **On GPUs, llama.cpp is usually faster.** On a Tesla T4 with Llama-3.1-8B, MiniInfer decodes at 0.84x to 1.01x of its speed (`f16` K/V, 4K to 64K tokens), and
  llama.cpp finishes 8 or 16 sessions that share a prefix 1.4x and 1.5x sooner ([BENCHMARKS.md](BENCHMARKS.md),
  [details](archive/reports/phase4/BENCHMARK_RESULTS.md)). These are results from before the current branch.
- One GPU test fails: batched decoding over `f16` K/V is up to 4.5e-3 logits off single sequences, and the bound is 1e-3
  ([record](results/raw/kaggle-t4-2026-12-22/s35/README.md)).

More: [docs/known-limitations.md](docs/known-limitations.md).

## Documentation

- [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md): a two-page tour of the code; [docs/architecture.md](docs/architecture.md): the design
- [BENCHMARKS.md](BENCHMARKS.md): all measurements, with [the method](docs/benchmark-methodology.md)
- [docs/upstream-candle.md](docs/upstream-candle.md): problems found in Candle 0.11.1, which provides tensors, GGUF parsing and the GPU matmuls
- [CONTRIBUTING.md](CONTRIBUTING.md): correctness tests before optimization, paired measurements, no claim without raw data

## How this was built

This project was developed with AI coding agents (Claude Code and OpenAI Codex) under my direction. CI runs the
correctness tests on Linux, Windows and macOS, and speed and memory claims link to raw files in `results/raw/`. The
agents' working notes are kept in [archive/agent-notes/](archive/agent-notes/).

## License

MIT OR Apache-2.0, at your option ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).
Model weights are not part of this repository and keep their own licenses.
