# MiniInfer

[![ci](https://github.com/SJ-Hariharan/MiniInfer/actions/workflows/ci.yml/badge.svg?branch=eng%2Frelease-v0.2)](https://github.com/SJ-Hariharan/MiniInfer/actions/workflows/ci.yml)

A small, single-user LLM inference runtime in Rust for dense Llama-family GGUF models, built to
study memory-aware inference on consumer hardware (developed on an 8 GB Apple M1).
**Status: v0.2 research prototype** (release candidate), not a production server. Tested on CPU and
Metal on an Apple M1, and on CUDA on a Kaggle Tesla T4 (Linux) and an RTX 4070 Laptop GPU (Windows,
before the 2026-12-09 CUDA defaults). llama.cpp is faster on most configurations measured; the
ratios are below.

## What it is

MiniInfer loads a GGUF file, validates it, and runs the transformer itself:

| MiniInfer implements | Candle 0.11.1 provides |
|---|---|
| GGUF config and tensor validation (rejects any variant it would mis-run) | tensors, GGUF parsing |
| Llama forward pass: RMSNorm, interleaved RoPE (with Llama-3 `rope_freqs`), grouped-query attention without K/V replication, SwiGLU | quantized matmul kernels (CPU NEON/AVX, Metal, CUDA) |
| preallocated KV cache (f32/f16), sessions with prefix reuse, chunked prefill | fused Metal SDPA kernels (used where provably correct) |
| greedy and seeded sampling, EOS/context handling | |
| pre-flight memory estimate and budget check | |
| llama-perplexity-compatible evaluation, benchmark harness | |

It does not call Candle's model or generation code, and does not wrap llama.cpp or Ollama.
Optional extras (feature flags): the [KVCacheX](https://github.com/SJ-Hariharan/KVCacheX) paged
KV cache and an iteration-level batched-decode engine. Design: [docs/architecture.md](docs/architecture.md).
New to the code? [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md) is a two-page tour with questions and an exercise.

## Platform support

Verified means MiniInfer built **and ran inference** there. Details and setup:
[docs/platform-support.md](docs/platform-support.md).

| platform | CPU | GPU |
|---|---|---|
| macOS arm64 (M1, 8 GB) | verified, benchmarked | Metal: verified, benchmarked |
| Windows x86_64 (native, MSVC) | verified and benchmarked (i9-14900HX laptop); tested in CI | CUDA: verified and benchmarked (RTX 4070 Laptop GPU; one quantized-mode test over its bound, see below) before the 2026-12-09 CUDA defaults; **not yet re-run with them** |
| Linux x86_64 | built and tested in CI | CUDA: verified on one Kaggle Tesla T4; formal record of the release head (s18, 2026-12-11): `tests/cuda.rs` 16/16 in both numeric modes, KVCacheX subsets 3/3, benchmarks, raw files in [`results/raw/kaggle-t4-2026-12-11/`](results/raw/kaggle-t4-2026-12-11/TRANSFER.md) |
| Windows + WSL2 | not tested | not tested (fallback only) |

## Correctness evidence

- **Default test suite, no download** (`cargo test`): a deterministic synthetic GGUF goes through
  the real loader and forward pass and is compared with Candle's independent `quantized_llama`
  (f32 and Q8_0 weights, GQA and MHA, tied and untied output, every position of a 45-token
  prefill and 20 decode steps, max |dlogit| < 1e-4), plus cached vs uncached decode, chunked vs
  single-shot prefill for every cache, prefix reuse, f16 KV, seeded sampling, EOS, context limits,
  and the CLI (`info`, `run`, `bench`, `perplexity`). Runs on Linux, Windows and macOS in CI.
- **Real-model tests** (`#[ignore]`d, `-- --ignored`; they fail, never skip, without the model):
  the same properties on SmolLM2-360M, in quantized and exact f32 modes, on CPU and Metal.
- **KVCacheX vs native cache parity** on the real model (`tests/kvcachex.rs`, `--features kvcachex`):
  greedy tokens identical, logits within stated tolerances, prefix hits and context limits, in both
  numeric modes. Runs in CI on Linux.
- **Perplexity agreement with llama.cpp** (`llama-perplexity`, same GGUF and text, n_ctx 512):

| model | backend | KV | MiniInfer | llama.cpp | difference |
|---|---|---|---:|---:|---:|
| SmolLM2-360M Q8_0 (E17) | CPU | f32 | 39.72 | 39.68 | 0.10% |
| SmolLM2-360M Q8_0 (E17) | Metal | f32 | 39.587 | 39.588 | 0.004% |
| Llama-3.2-1B Q8_0 (E19) | CPU | f32 | 53.884 | 53.874 | 0.017% |
| Llama-3.2-1B Q8_0 (E19) | Metal | f32 | 53.848 | 53.846 | 0.002% |
| Llama-3.2-1B Q8_0 (E19) | CPU | f16 | 53.814 | 53.874 | 0.11% |
| Llama-3.2-1B Q8_0 (E19) | Metal | f16 | 53.849 | 53.846 | 0.005% |
| SmolLM2-360M Q8_0 (E23) | CUDA (Windows) | f16 | 39.718 | 39.703 | 0.038% |

The corpus is the project's own docs, so this shows implementation agreement, not model quality.

## Performance (Apple M1, 8 GB; same GGUF, f16 KV in both engines)

Median of 10 measured runs per cell (5 runs x 2 rounds, engine order rotated), min-max in
parentheses; 64 generated tokens; CPU uses 4 performance cores in both engines; llama.cpp build
11669 (`llama-bench`, flash attention at its default). Raw data: [`results/raw/macos_m1/fair_20261201T064853Z/`](results/raw/macos_m1/fair_20261201T064853Z/).

| backend | prompt | MiniInfer prefill / decode tok/s | llama.cpp prefill / decode tok/s | peak RSS MiniInfer / llama.cpp |
|---|---:|---|---|---|
| CPU | 128 | 423 (299-475) / 89.5 (51.4-96.2) | 506 (478-541) / 102.9 (86.9-110.8) | 994 / 1014 MiB |
| CPU | 512 | 326 (290-338) / 77.1 (59.6-80.6) | 373 (346-393) / 65.4 (40.1-69.0) | |
| CPU | 1024 | 278 (258-297) / 66.0 (55.6-69.4) | 254 (229-273) / 49.1 (44.4-51.4) | |
| CPU | 2048 | 220 (209-228) / 48.9 (40.2-53.0) | 161 (146-168) / 33.2 (31.6-34.3) | |
| Metal | 128 | 1545 (1521-1558) / 93.4 (77.1-94.9) | 2155 (2093-2195) / 85.7 (83.4-90.3) | 502 / 685 MiB |
| Metal | 512 | 1584 (1526-1594) / 89.6 (88.5-91.4) | 2222 (1989-2257) / 84.7 (82.7-87.1) | |
| Metal | 1024 | 1558 (1515-1564) / 81.1 (80.5-81.4) | 2115 (2106-2137) / 82.3 (80.3-84.8) | |
| Metal | 2048 | 1471 (1463-1476) / 75.9 (75.2-79.4) | 1890 (1769-1899) / 79.0 (58.4-81.0) | |

What this supports (E22): on Metal, llama.cpp's prefill is 1.29-1.40x faster at every length;
decode is within about 10% either way (MiniInfer ahead at 128 and 512, llama.cpp ahead at 1024
and 2048 by 1-4%), and MiniInfer uses 27% less peak memory. On CPU, llama.cpp is ahead at 128
tokens (prefill +20%, decode +15%); MiniInfer's decode is ahead from 512 tokens (ranges disjoint
from 1024), and at 2048 tokens both its prefill (+37%) and decode (+48%) are ahead with disjoint
ranges: llama.cpp's CPU path slows more with context in this configuration. One machine, not idle (2.8 GB swap
in use, other applications open); not a claim about other hardware.

**Since this table (2026-12-08, E27):** CPU decode on the default cache reads K/V in place with a
split-K kernel instead of Candle's matmul attention. In a separate paired A/B on the same M1,
decode was 1.19x faster at 128 tokens (89.0 -> 105.6 tok/s), 1.12x at 512, 1.09x at 1024 and
1.06x at 1984, with identical tokens ([BENCHMARKS.md section 8](BENCHMARKS.md)). The llama.cpp
comparison above has not been re-run with it.

Earlier README tables compared MiniInfer's **f32** KV cache with llama.cpp's f16 one; they are
superseded by these like-for-like runs ([methodology](docs/benchmark-methodology.md)).

**Windows laptop (i9-14900HX, RTX 4070 Laptop GPU; E23):** same method, llama.cpp b12918.
llama.cpp is much faster there. On CUDA, it decodes 3.6-4.1x faster (MiniInfer ~90 tok/s at
every length, llama.cpp 327-376) and prefills 1.6-4.5x faster. On CPU with 24 threads, it
prefills 4-5x and decodes 2-2.6x faster. MiniInfer's CPU result on this machine is worse than on
the M1, and the cause has not been isolated. Raw data:
[`results/raw/windows_cpu/`](results/raw/windows_cpu/),
[`results/raw/windows_cuda/`](results/raw/windows_cuda/). These Windows numbers predate the CUDA
graph decode below and have not been re-measured.

**Linux, Kaggle Tesla T4 (2026-12-11, s18, the formal record of the release head `aac1c28`):** same
method, llama.cpp b12918 (`509468d`), f16 KV in both engines, MiniInfer with its CUDA defaults (graph
decode, fused projections, q8r GEMV, flash-attention prefill, vectorized decode attention). Ratios are
llama.cpp / MiniInfer, so below 1 means MiniInfer is faster.

| model | prompt | MiniInfer prefill / decode tok/s | llama.cpp prefill / decode tok/s | prefill ratio | decode ratio |
|---|---:|---|---|---:|---:|
| SmolLM2-360M | 128 | 8306 / 282.7 | 5388 / 279.1 | 0.65 | 0.99 |
| SmolLM2-360M | 512 | 12366 / 276.6 | 8774 / 272.9 | 0.71 | 0.99 |
| SmolLM2-360M | 1024 | 11412 / 268.2 | 13730 / 264.9 | 1.20 | 0.99 |
| SmolLM2-360M | 2048 | 10527 / 254.8 | 20791 / 250.3 | 1.98 | 0.98 |
| Llama-3.2-1B | 128 | 5885 / 157.8 | 3987 / 165.8 | 0.68 | 1.05 |
| Llama-3.2-1B | 1024 | 6086 / 154.1 | 9237 / 161.6 | 1.52 | 1.05 |

- Decode: on SmolLM2-360M MiniInfer is level with llama.cpp in this session (1–2% ahead, ranges do not
  overlap at 512–2048 tokens); llama.cpp is 1.05× faster on Llama-3.2-1B. Before the graph decode
  llama.cpp was 1.8–1.9× faster.
- Prefill: MiniInfer is faster up to 512 tokens; llama.cpp is 1.2–2.0× faster at 1024–2048 tokens.
- **Correction (2026-12-12, E38):** this session ran on a two-T4 VM where `llama-bench` split the
  model across both GPUs (`split_mode: layer`, `gpu_info "Tesla T4, Tesla T4"`) while MiniInfer used
  one, and the VRAM sampler read GPU 0 only. The llama.cpp VRAM figures recorded here (397 / 821 MiB,
  against MiniInfer's 1063 / 2887) therefore miss part of llama.cpp's memory and are withdrawn, and
  the 1024–2048-token prefill ratios may include two-GPU pipelining. Peak RSS: MiniInfer 456 / 663
  MiB, llama.cpp 745 / 1691.
- One session, medians of 6 runs (SmolLM2) and 3 runs (Llama-3.2-1B); raw files:
  [`results/raw/kaggle-t4-2026-12-11/s18/`](results/raw/kaggle-t4-2026-12-11/TRANSFER.md) (`fair_bench*/`).
  Earlier sessions (s16 and before) are kept as history and were transcribed from the notebook:
  [s16](results/raw/kaggle-t4-2026-12-10/s16/README.md), [s13](results/raw/kaggle-t4-2026-12-09/s13/README.md).

**Linux, Kaggle CPU (2026-12-11, c1, the release head `aac1c28`):** 4 vCPUs (Intel Xeon 2.20 GHz,
AVX2), 31 GB RAM; same method and llama.cpp build, SmolLM2-360M Q8_0, f16 KV, 6 runs per engine.
llama.cpp is 4.7–4.8× faster at prefill and 1.9–2.2× faster at decode here; MiniInfer uses less
peak RSS (563 vs 639 MiB).

| prompt | MiniInfer prefill / decode tok/s | llama.cpp prefill / decode tok/s |
|---:|---|---|
| 128 | 24.7 / 18.19 | 117.6 / 40.86 |
| 512 | 23.3 / 16.20 | 111.2 / 33.55 |
| 1024 | 21.8 / 14.24 | 103.8 / 27.95 |
| 2048 | 19.6 / 11.13 | 91.9 / 21.00 |

The same session repeated the E37 memory A/B on Linux (3 interleaved rounds, untiled
`MININFER_CPU_PREFILL_TILE_MB=0` vs the tiled default): peak RSS with the default is 0.81× / 0.71×
of untiled at 2048 / 4096 tokens on SmolLM2-360M (634.8 vs 784.0, 803.3 vs 1127.9 MiB) and 0.83× /
0.71× on Llama-3.2-1B (1625 vs 1949, 1759 vs 2470 MiB), no change at 512, speed within 1.5%, tokens
identical. Raw files: [`results/raw/kaggle-cpu-2026-12-11/`](results/raw/kaggle-cpu-2026-12-11/TRANSFER.md).

## Known limitations

- One architecture family (dense `llama` GGUF); ChatML is the only chat template rendered.
- Candle 0.11.1 issues, reproduced and documented in
  [docs/upstream-candle.md](docs/upstream-candle.md): the Metal SDPA in-kernel causal mask leaks
  future keys on some shapes (MiniInfer passes an explicit mask instead; fix pending upstream in
  huggingface/candle#4062), and CPU repacking keeps a second copy of the weights (+314 MiB on the
  360M model; no safe workaround).
- On CPU with quantized weights Candle quantizes activations to int8, so different evaluation
  shapes differ slightly; exact agreement is checked in f32 mode.
- On the RTX 4070, one CUDA-vs-CPU test with quantized weights exceeds its pre-set bound (3.32
  vs 3.0 logits); with f32 weights all CUDA tests pass at 3e-4. The bound was not loosened.
- Performance:
  - Competitive with llama.cpp on the M1.
  - On a T4 (s18): decode level with llama.cpp on SmolLM2-360M, 1.05× slower on Llama-3.2-1B;
    llama.cpp prefills 1024–2048-token prompts 1.2–2.0× faster. Those llama.cpp runs used two GPUs
    (E38); the single-GPU re-run is s19.
  - 2-5x slower on the Windows laptop (CPU and CUDA, measured before the CUDA graph decode). Full list: [docs/known-limitations.md](docs/known-limitations.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Rules: correctness tests before optimisation, never
loosen a tolerance to pass, paired and like-for-like measurements for any speed claim, and no
claim beyond the raw results in `results/`. Older design notes and plans are in
[archive/agent-notes/dev-notes/](archive/agent-notes/dev-notes/).

## How this was built

<!-- DRAFT: edit before release. Describe your own role in your own words. -->
This project was developed with AI coding agents (Claude Code and OpenAI Codex) under my direction.
[EDIT: describe your role — e.g. what you specified, decided, reviewed, and measured yourself.]
Every change passes the same gates: correctness tests in both numeric modes with no tolerance
loosened, CI on Linux, Windows and macOS, and same-session A/B measurements for any speed or memory
claim, with the raw files in `results/raw/`. The agents' working notes are kept in
[archive/agent-notes/](archive/agent-notes/).

## License

MIT OR Apache-2.0, at your option ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).
Model weights are not part of this repository and keep their own licenses.
