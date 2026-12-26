# MiniInfer

[![ci](https://github.com/SJ-Hariharan/MiniInfer/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/SJ-Hariharan/MiniInfer/actions/workflows/ci.yml)

**A small LLM engine in Rust, built so that on a CPU a cached prompt gives the same answer as a fresh one.** With llama.cpp's default settings, a cache hit can change the answer.

We asked 100 questions about one text, each one cold and again after a cache hit (Apple M1, SmolLM2-360M Q8_0, greedy):

| | answers changed by the cache hit | reading a prompt | writing |
|---|---|---|---|
| llama.cpp, default settings | **52 of 100** | 1008 tokens/s | 103 tokens/s |
| llama.cpp, small batches and one shared cache (`-ub 60 -kvu`) | 0 of 100 | 626 tokens/s | 103 tokens/s |
| MiniInfer, shared cache | 0 of 100 | 943 tokens/s | 99 tokens/s |

<sub>Answers of up to 64 tokens each: [llama.cpp](results/raw/llama-cpp-reuse-2026-12-24/m1_demo_all.json), [MiniInfer](results/raw/m1-speed-2026-12-25/README.md). [Speed](results/raw/m1-speed-2026-12-25/README.md):
the same settings, 512-token prompts, medians of 6 rounds.
MiniInfer's plain cache, which can only reuse the previous request, reads 1007 and writes 113 tokens/s. The 99 is probably too low: within MiniInfer itself, the shared cache writes at 0.941x of the plain cache's speed ([a day later](results/raw/m1-clean-base-2026-12-26/README.md)), but the benchmark program behind this table gives 99 against 113. llama.cpp 06a0bf6. "Default" means one slot with the cache layout that llama-server uses without `-np`: `-np 1 -kvu -c 2048 -t 4 --cache-ram 0`,
flash attention on, `f16` K/V. The settings that llama.cpp needs depend on the CPU and the model.</sub>

**Why:** llama.cpp's CPU attention has three code paths that round differently. Which one runs mostly depends on how many tokens a call has, and a cache hit changes that number.
MiniInfer is built to add up in the same order however the prompt is split, and we found no difference on any path we test ([the study](studies/llama-cpp-cpu-reuse/README.md)).

**See it:** `./scripts/demo.sh` builds both engines and prints the first three questions side by side, about a minute after the build. From
[its output](results/raw/llama-cpp-reuse-2026-12-24/m1_demo_3.txt):

```
llama.cpp, default server
  What was the building used for before it became a library?  [425 of 443 prompt tokens from the cache]
    cold       The notes state that the town library of Marrow >>Hill,<< which opened in 1908, was originally used as a wool mill before ...
    cache hit  The notes state that the town library of Marrow >>Hill<< opened in 1908 in a former wool mill beside the river. ...

  llama.cpp, default server    1 of 3 answers changed
  llama.cpp, -ub 60 -kvu       0 of 3 answers changed
  MiniInfer                    0 of 3 answers changed
```

**Checked by a tool we did not write:** [llm-cachecheck](https://pypi.org/project/llm-cachecheck/) asked 100 other conversations on an Arm server. With llama.cpp's defaults, 85 of 99 answers changed;
with `-ub 60 -kvu` and with MiniInfer, none did. On x86 it was 89 of 100 against 0 and 0, but on different AMD CPUs ([data](results/raw/llama-cpp-reuse-2026-12-24/judge/README.md)).

**Faster on repeated text, with the same answer.** MiniInfer copies its next words from earlier in the text when that looks promising and checks several at once. A right guess has the bits of the
step it saves, so the answer cannot depend on the guessing, and it is on by default. On an M1, answers that repeat a passage or edit code are written 1.8x to 3.3x as fast; chat and new text
stay as they are ([data](results/raw/m1-guessing-2026-12-25/README.md), next to llama.cpp's own version of this, which is off by default). It also works on NVIDIA GPUs, for one request at a time: on a T4, repeating
a passage was 1.8x to 2.4x as fast with Llama models and 1.1x with Qwen3; chat was 0.98x to 1.27x ([data](results/raw/colab-t4-2026-12-25b/README.md)).

**What it is bad at:** it is a research prototype by one developer. It runs three model families (Llama, Qwen2.5, Qwen3) in dense form only, its server has one key at most and no
TLS, it is slower than a well-built llama.cpp on an Arm server, has no kernels for Intel's AMX, and is usually slower on GPUs, where its results are **not** exact. For most uses, take llama.cpp.

In every test so far, cached, chunked and batched runs gave the same bits as a cold run on the same CPU. That is tested, not proven. One command checks it for your model:
`mininfer verify-reuse`.

## Why this matters

Engines save time by splitting prompts, batching requests and reusing cached prefixes. If that changes the arithmetic, bugs are hard to reproduce, tests become flaky,
and a cache hit is something you can observe. We did not measure whether the changed answers are better or worse, only that they are different.

This goal is not new. [CacheCheck](https://arxiv.org/abs/2609.04748) measured how often caches change answers on NVIDIA GPUs. [Vosti](https://arxiv.org/abs/2609.38981) proves
equal results formally for parts of a GPU engine and tests the rest, and [SamePath](https://arxiv.org/abs/2612.11575) aims for them across GPU generations and vendors. MiniInfer does it for quantized models on ordinary CPUs.

## Try it

You need [Rust](https://rustup.rs); the right version is installed on first use.

```bash
git clone https://github.com/SJ-Hariharan/MiniInfer && cd MiniInfer
./scripts/fetch_model.sh          # SmolLM2-360M, 390 MB, checked against its SHA-256
cargo build --release --locked --features kvcachex
```

```bash
./target/release/mininfer run --model models/smollm2-360m-instruct-q8_0.gguf \
  --prompt "What is a KV cache?"
```

```bash
./target/release/mininfer verify-reuse --model models/smollm2-360m-instruct-q8_0.gguf \
  --cache kvcachex
```

The last command runs the same text many ways and compares the stored K/V, the hidden states and the logits with one cold
run, bit for bit. It then repeats the cold run with one and with three threads. It exits with an error if anything
differs.

To use it from programs that speak the OpenAI chat API, start the server and point them to `http://127.0.0.1:8080/v1`:

```bash
./target/release/mininfer serve --model models/smollm2-360m-instruct-q8_0.gguf \
  --cache kvcachex --parallel 4
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -d '{"stream": true, "messages": [{"role": "user", "content": "What is a KV cache?"}]}'
```

It can answer in JSON, also in the form of a JSON schema, and with an API key it can listen to other machines ([docs/server.md](docs/server.md)). It answers several requests at once, and refuses by name what it does not support. With 8 requests at once on
a cloud x86 CPU, `--parallel 8` finished in 1.5 s, against 2.5 s one at a time, the longest wait for the first word fell from 2.3 s to 0.4 s, and no answer changed
([data](results/raw/colab-t4-qwen-2026-12-25/README.md)).

To run a file of prompts, one per line, that share cached prefixes and a batch:

```bash
./target/release/mininfer batch --model models/smollm2-360m-instruct-q8_0.gguf \
  --prompts-file prompts.txt --cache kvcachex --prefix-caching
```

Windows, Metal and CUDA: [docs/platform-support.md](docs/platform-support.md).

## What is exact, and where

| | exact under reuse |
|---|---|
| CPU, Q8_0 / Q4_K / Q5_K / Q6_K weights, f32 / f16 / int8 K/V | yes |
| CPU, other weight formats | tested when the model loads. If the test fails, you get a warning, and prefix reuse is refused unless you pass `--allow-inexact-reuse` |
| CPU, the baseline caches kept for comparison (`contiguous-matmul`, `concat`, …) | **no**; prefix reuse is refused in the same way |
| Metal, CUDA | **no**; reuse works, but can change the output slightly |
| between different machines, or before and after an update of the operating system | **no**: CPU families differ, and an update of macOS changed the last digits on the same laptop ([data](results/raw/m1-clean-base-2026-12-26/README.md)) |

- Checked bit for bit on an M1 with SmolLM2-360M Q8_0, Llama-3.2-1B Q8_0 and Llama-3.2-3B Q4_K_M
  ([data](results/raw/m1-speed-2026-12-25/README.md#exactness)), on texts of up to 2200, 1000 and 300 tokens, and on an x86 CPU (AMD, AVX2) on up to 600, 200 and 100
  ([data](results/raw/kaggle-cpu-2026-12-23/README.md)). The x86 check used the kernels of 23 December; the current ones were tested on x86 with the test suite only. CI checks a small synthetic model on x86 and Arm, on Linux, macOS and
  Windows; block storage, forks and int8 only on Linux x86.
- **How:** attention sums positions in fixed groups by absolute position, weight products are integer sums per block, and
  K/V is converted once, when it is stored ([architecture](docs/architecture.md)).
- **Block storage:** shared prefixes, forks and int8 K/V come from [KVCacheX](https://github.com/SJ-Hariharan/KVCacheX), an optional feature.

## Speed against llama.cpp

Median tokens per second, prefill / decode, with `f16` K/V, 4 threads and MiniInfer's default cache. llama.cpp is 06a0bf6 (December 2026).

**M1 MacBook Air:**

| model | prompt tokens | MiniInfer | llama.cpp, default | llama.cpp, `-fa off` |
|---|---|---|---|---|
| SmolLM2-360M Q8_0 | 512 | 924 / 110 | 966 / 102 | 570 / 105 |
| SmolLM2-360M Q8_0 | 2048 | 475 / 77 | 470 / 56 | 243 / 63 |
| Llama-3.2-1B Q8_0 | 512 | 310 / 39 | 320 / 39 | 246 / 40 |
| Llama-3.2-1B Q8_0 | 2048 | 274 / 34 | 283 / 31 | 185 / 33 |
| Llama-3.2-3B Q4_K_M | 512 | 72 / 21 | 82 / 20 | 67 / 18 |
| Llama-3.2-3B Q4_K_M | 2048 | 72 / 19 | 75 / 14 | 38 / 14 |

- **Reading prompts is about level with llama.cpp's defaults**: 0.95x to 1.00x, medians of 3 to 5 paired rounds. The weakest case is Llama-3B with 512 tokens: 0.95x in the median
  of three pairs, but 0.63x in the worst one, and 0.88x if you divide the two medians in the table. Before December's last changes it was 0.71x to 0.94x. The defaults are not exact.
- **Writing** is about even or a little faster after 512 tokens (1.00x to 1.11x) and faster after 2048 (1.08x to 1.37x). llama.cpp without flash attention often writes faster than its defaults but reads prompts
  more slowly; against it, MiniInfer writes 0.98x to 1.30x as fast.
- **This laptop has no fan, and single rounds vary a lot**, most of all with 2048 tokens. The two larger models were measured again there with pauses, because both engines had slowed down by 40% to 60%. Both attempts
  and all ranges are in the [data](results/raw/m1-speed-2026-12-25/README.md).
- **llama.cpp can also be repeatable here.** We found no differences with `-ub 60` and a unified cache (`-kvu`), plus `--repack 0` for Q4_K_M at the cost of speed in
  reading prompts (table at the top). For one conversation at a time and Q8_0 weights, `-fa off` alone was enough on this M1, but not on x86 ([study](studies/llama-cpp-cpu-reuse/README.md)).

**x86, Intel Xeon 2.2 GHz** (Broadwell, AVX2, 2 cores with 4 threads, on Kaggle):

| model | prompt tokens | MiniInfer | llama.cpp, default | llama.cpp, `-fa off` |
|---|---|---|---|---|
| SmolLM2-360M Q8_0 | 512 | 127 / 36 | 117 / 32 | 97 / 34 |
| SmolLM2-360M Q8_0 | 2048 | 101 / 25 | 98 / 20 | 72 / 24 |
| Llama-3.2-1B Q8_0 | 512 | 57 / 15 | 42 / 13 | 40 / 14 |
| Llama-3.2-1B Q8_0 | 2048 | 51 / 13 | 40 / 9 | 34 / 12 |
| Llama-3.2-3B Q4_K_M | 512 | 25 / 8 | 19 / 7 | 18 / 7 |

- MiniInfer reads prompts 1.00x to 1.34x as fast as the defaults and decodes 1.09x to 1.38x as fast; against `-fa off`, it decodes 1.05x to 1.14x as fast.
- These are the kernels of 23 December. The later ones read SmolLM2 prompts 1.25x (1.07x to 1.28x) as fast as before on another Xeon with 8 virtual cores
  ([data](results/raw/colab-t4-2026-12-25b/README.md)); we did not time llama.cpp there.
- On an AMD EPYC (Zen 2) it was 1.09x to 1.42x and 1.03x to 1.42x against the defaults; `-fa off` was not timed there.
- For Llama-3.2-3B Q4_K_M on that AMD CPU, none of eight llama.cpp settings we tried was exact on 200 tokens.
- **Not measured:** more than two x86 cores. On an i9-14900HX with 24 threads, llama.cpp was 4x to 5x ahead at reading prompts and
  2x to 2.6x at decoding with our earlier kernels ([BENCHMARKS.md](BENCHMARKS.md)).

**Newer server CPUs** (GitHub's hosted machines, 4 threads):

- **Intel Xeon 8573C** (AVX-512, no AMX visible), 2 cores: 1.00x to 1.41x the defaults for reading prompts, 1.06x to 1.19x for decoding ([data](results/raw/hosted-cpu-2026-12-23/README.md)).
- **Intel with AMX:** we did not time MiniInfer there, and it has no AMX kernels. llama.cpp read 793 tokens per second on a Xeon 6975P-C with SmolLM2, so expect it to be far ahead.
- **Arm Neoverse V3: no claim.** We measured MiniInfer ahead, but against a llama.cpp build that is slow on that CPU. Built without SVE, llama.cpp reads SmolLM2 prompts at 600 tokens
  per second (512 tokens) and 398 (2048); MiniInfer reached 368 and 261 ([data](results/raw/llama-cpp-reuse-2026-12-24/hosted/README.md)).

"llama.cpp, default" is `llama-bench` with flash attention. `llama-server` uses another cache layout by default. We did not time it in these tables; in the
[study](studies/llama-cpp-cpu-reuse/README.md), it decoded 0.99x to 1.10x as fast as this layout, so the decoding ratios here may flatter MiniInfer by up to about 10%.

The numbers are medians of alternating runs. The ratios in the text are medians of paired ratios, whose ranges include 1 in some cases. Ranges and settings:
[M1](results/raw/m1-speed-2026-12-25/README.md), [x86](results/raw/kaggle-cpu-2026-12-23/README.md).

## Is the output right?

Being repeatable is not the same as being correct. The default test suite compares every position of a synthetic model
with Candle's independent Llama implementation. On real models, perplexity on the CPU is
close to that of `llama-perplexity` for the same file and text ([data](results/raw/m1-speed-2026-12-25/README.md)):

| model | MiniInfer | llama.cpp | difference |
|---|---|---|---|
| SmolLM2-360M Q8_0 | 39.715 | 39.679 | +0.09% |
| Llama-3.2-1B Q8_0 | 53.904 | 53.874 | +0.05% |
| Llama-3.2-3B Q4_K_M | 41.615 | 41.545 | **+0.17%** |

**The 3B model misses our limit of 0.15%.** It was +0.12% before we wrote our own activation function, whose last digit differs. Rounding alone explains such a step: moving that last digit at random gave +0.01% to +0.25%
in four tries. All our values on this text are above llama.cpp's, though. On the longer text of the next table the same model is within the limit: 5.7041 against 5.7033, +0.014% ([data](results/raw/m1-clean-base-2026-12-26/README.md)). That does not undo the miss.

Qwen was compared on a longer text, before the new activation function (24 blocks of 2048 tokens, Apple M1, [data](results/raw/m1-qwen-2026-12-25/README.md)):

| model | MiniInfer | llama.cpp | difference |
|---|---|---|---|
| Qwen2.5-0.5B Q8_0 | 3.9013 | 3.8999 | +0.04% |
| Qwen3-0.6B Q8_0 | 4.1002 | 4.0988 | +0.03% |
| SmolLM2-360M Q8_0, as a control | 4.3253 | 4.3262 | -0.02% |

On the short text of the first table, both Qwen models missed that limit at 2048 tokens (+0.23% each). On an x86 cloud machine Qwen3 missed it at 512 tokens (-0.27%), and both
were within it on the long text ([data](results/raw/colab-t4-qwen-2026-12-25/README.md)). We then ran three of these cases with the weights expanded to `f32`: there the engines agree to 0.002%. With
the 8-bit weights and their usual settings each is up to 0.4% away from that, in either direction. So the misses come from rounding in both and not from the Qwen code. This was checked on the M1 only
([data](results/raw/m1-qwen-f32-2026-12-25/README.md)).

The first text is the project's own docs, the longer one llama.cpp's, so this shows that the implementations agree, not how good a model is. Results on Metal and CUDA:
[BENCHMARKS.md](BENCHMARKS.md#perplexity-agreement-with-llamacpp).

## Limits

- Dense `llama`, `qwen2` (Qwen2.5) and `qwen3` GGUF files only: no mixture of experts, no other families. ChatML and Llama 3 chat formats; use `--raw` for others.
- `mininfer serve` has no TLS, and other machines can reach it only with an API key ([docs/server.md](docs/server.md)). It streams, samples, takes stop strings and can answer in JSON;
  tools, log probabilities, penalties and the parts of JSON Schema that it does not know are refused by name. `--parallel N` answers N requests at once, but one thread drives the engine and attention runs per request.
- Decoding from KVCacheX blocks is slower than from the default cache: 0.941x (0.938-0.964) after 512 tokens and 0.872x (0.865-0.896) after 2048, on an idle M1 with SmolLM2-360M
  ([data](results/raw/m1-clean-base-2026-12-26/README.md)). Earlier versions of this page said "about equal" at 512 tokens, from a run with earlier code on a busy machine, and before that 0.79x-0.89x and 0.69x, from a benchmark program that is slower than MiniInfer itself.
- Int8 K/V is an approximation, and so is `f16`. In passages of plain text, compared with `f32` K/V, the most likely token stayed the same in 94-97% of the
  steps with int8 and in 95-99% with `f16`. The largest change of any logit was 1.4 on SmolLM2-360M and 1.6 on Llama-3.2-1B (`f16`: 1.3 and 1.7). By KL
  divergence, int8's average error was 1.3 to 2.6 times that of `f16`. **Very short prompts are worse:** after SmolLM2's start token alone, int8 moved a logit
  by 4.4 and `f16` by 2.0; with whole chat prompts it was 1.5 and 1.1 ([data](results/raw/m1-exact-2026-12-22/kv_error/README.md)).
- **On GPUs, llama.cpp is usually faster.** On a Tesla T4 with Llama-3.1-8B, MiniInfer decodes at 0.84x to 1.01x of its speed (`f16` K/V, 4K to 64K tokens), and
  llama.cpp finishes 8 or 16 sessions that share a prefix 1.4x and 1.5x sooner ([BENCHMARKS.md](BENCHMARKS.md),
  [details](archive/reports/phase4/BENCHMARK_RESULTS.md)). These are results from before the current branch.
- One GPU test fails when the weights are expanded to `f32`: batched decoding over `f16` K/V is up to 4.5e-3 logits off single sequences, and the bound is 1e-3
  ([record](results/raw/colab-t4-2026-12-25b/README.md)). With quantized weights all pass.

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
