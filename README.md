# MiniInfer

[![ci](https://github.com/SJ-Hariharan/MiniInfer/actions/workflows/ci.yml/badge.svg?branch=eng%2Frelease-v0.2)](https://github.com/SJ-Hariharan/MiniInfer/actions/workflows/ci.yml)

A small, single-user LLM inference runtime in Rust for dense Llama-family GGUF models, built to
study memory-aware inference on consumer hardware (developed on an 8 GB Apple M1).
**Status: research prototype**, not a production server. `main` holds v0.2. Long-context work (to
128K tokens on a 15 GiB T4, int8 KV cache) is on the unmerged branch `eng/v0.5-phase3`; see
"Long context on a T4" below. Tested on CPU and Metal on an Apple M1, on CUDA on Tesla T4s (Kaggle
and Colab, Linux), and on an RTX 4070 Laptop GPU (Windows, before the 2026-12-09 CUDA defaults).
llama.cpp is faster on most configurations measured; the ratios are below.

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
With a KVCacheX CUDA pool (`--features kvcachex-cuda`), `MININFER_KVX_BATCH=on` runs each decode
step's attention for all sequences in one batched paged kernel per layer (Phase IV; off by default).
New to the code? [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md) is a two-page tour with questions and an exercise.

## Platform support

Verified means MiniInfer built **and ran inference** there. Details and setup:
[docs/platform-support.md](docs/platform-support.md).

| platform | CPU | GPU |
|---|---|---|
| macOS arm64 (M1, 8 GB) | verified, benchmarked | Metal: verified, benchmarked |
| Windows x86_64 (native, MSVC) | verified and benchmarked (i9-14900HX laptop); tested in CI | CUDA: verified and benchmarked (RTX 4070 Laptop GPU; one quantized-mode test over its bound, see below) before the 2026-12-09 CUDA defaults; **not yet re-run with them** |
| Linux x86_64 | built and tested in CI; CPU verified and benchmarked on a Kaggle Xeon (AVX2, record c2b, 2026-12-12: all tests incl. model tests in both numeric modes, E41 kernel engaged; [`results/raw/kaggle-cpu-2026-12-12/`](results/raw/kaggle-cpu-2026-12-12/TRANSFER.md)) | CUDA: verified on Tesla T4 (Kaggle and Colab). v0.2 record s19 (2026-12-12, `6945525`): `tests/cuda.rs` 17/17 and KVCacheX subsets 3/3 in both numeric modes, KVCacheX `--full` validation PASS ([`results/raw/kaggle-t4-2026-12-12/`](results/raw/kaggle-t4-2026-12-12/TRANSFER.md)). Branch `eng/v0.5-phase3`, s27 (2026-12-17): 23/23 in both modes, KVCacheX 4/4 ([`results/raw/colab-t4-2026-12-17/s27/`](results/raw/colab-t4-2026-12-17/s27/README.md)) |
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

**Linux, Kaggle Tesla T4 (2026-12-12, s19, one GPU per engine):** MiniInfer `6945525`, llama.cpp
b12918 (`509468d`), f16 KV in both engines, both pinned to GPU 0 (`CUDA_VISIBLE_DEVICES=0`; llama.cpp
reports one device). MiniInfer ran its CUDA defaults as recorded in each run's `settings.cuda_modes`:
graph decode, vectorized decode attention, flash-attention prefill, GEMV `auto` (which chose the q8r
copy on this 15 GB GPU). Ratios are llama.cpp / MiniInfer, so below 1 means MiniInfer is faster.

| model | prompt | MiniInfer prefill / decode tok/s | llama.cpp prefill / decode tok/s | prefill ratio | decode ratio |
|---|---:|---|---|---:|---:|
| SmolLM2-360M | 128 | 8286 / 283.4 | 5460 / 282.8 | 0.66 | 1.00 |
| SmolLM2-360M | 512 | 12268 / 276.9 | 12316 / 276.5 | 1.00 | 1.00 |
| SmolLM2-360M | 1024 | 11303 / 268.7 | 14385 / 267.9 | 1.27 | 1.00 |
| SmolLM2-360M | 2048 | 10384 / 254.7 | 13418 / 251.3 | 1.29 | 0.99 |
| Llama-3.2-1B | 128 | 5745 / 157.2 | 3722 / 154.1 | 0.65 | 0.98 |
| Llama-3.2-1B | 1024 | 6070 / 153.7 | 7768 / 150.6 | 1.28 | 0.98 |

- Decode: level on SmolLM2-360M (within 1.3%); MiniInfer 2% faster on Llama-3.2-1B in this session.
- Prefill: MiniInfer is 1.5× faster at 128 tokens, level at 512; llama.cpp is 1.27–1.29× faster at
  1024–2048 tokens.
- GPU memory (each engine's own process, nvidia-smi): MiniInfer 1060 / 2884 MiB, llama.cpp 688 /
  1686 MiB (SmolLM2 / Llama-3.2-1B). Most of the difference is the repacked q8r weight copy that
  `auto` makes when memory is spare (367 / 1252 MiB, recorded as `cuda_q8_repacked_bytes`). In the same
  session `MININFER_CUDA_GEMV=q8` (no copy) used 0.56–0.69× of `auto`'s GPU memory at 2.5–5.4% lower decode
  speed with identical tokens (E39, [BENCHMARKS.md](BENCHMARKS.md)); that mode was not run head-to-head
  with llama.cpp. Peak RSS: MiniInfer 455 / 662 MiB, llama.cpp 657 / 1602 MiB.
- Against s18 (2026-12-11, where `llama-bench` split the model over both T4s; E38), llama.cpp's
  one-GPU prefill is lower at long prompts (SmolLM2 2048: 13418 vs 20791 tok/s; Llama-3.2-1B 1024:
  7768 vs 9237), so the s18 "1.2–2.0× faster at 1024–2048 tokens" becomes 1.27–1.29×. This compares two
  sessions. The s18 llama.cpp VRAM figures (397 / 821 MiB, GPU 0 only) are withdrawn.
- One session, medians of 6 runs over 2 rounds (SmolLM2) and 3 runs in 1 round (Llama-3.2-1B);
  llama.cpp's TTFT is derived from its prefill rate, not measured. Raw files:
  [`results/raw/kaggle-t4-2026-12-12/s19/`](results/raw/kaggle-t4-2026-12-12/TRANSFER.md) (`fair_bench*/`).
  Earlier sessions are kept as history: [s18](results/raw/kaggle-t4-2026-12-11/TRANSFER.md) (two
  GPUs for llama.cpp), [s16](results/raw/kaggle-t4-2026-12-10/s16/README.md),
  [s13](results/raw/kaggle-t4-2026-12-09/s13/README.md).

**Long context on a T4 (branch `eng/v0.5-phase3`, s27, 2026-12-17/19).** Colab Tesla T4,
Llama-3.1-8B / 3.2-3B Q4_K_M, 5 repetitions per side, engine order rotated, llama.cpp `-fa 1`. Ratios
are MiniInfer / llama.cpp; above 1 means MiniInfer is faster.

| KV cache | model | 4K | 16K | 32K | 64K | 128K |
|---|---|---|---|---|---|---|
| f16, decode | 8B | 1.01 (no difference established) | 0.90 | 0.87 | 0.84 | does not fit |
| f16, decode | 3B | 0.90 | 0.81 | 0.94 | 0.84 | — |
| f16, prefill | 8B / 3B | 0.89 / 0.86 | 0.87 / 0.88 | 0.89 / 0.89 | 0.94 / 0.92 | — |
| int8 vs llama.cpp q8_0, decode | 8B | — | — | **1.62** | **2.14** | 2.90 (3 reps) |
| int8 vs llama.cpp q8_0, prefill | 8B | — | — | 0.90 | 0.92 | 0.98 (3 reps) |

- **The int8 decode advantage is against llama.cpp's quantized KV path only.** Where llama.cpp's f16
  cache fits, it decodes slightly faster than MiniInfer's int8 (0.94–0.96x).
- **Both engines fit 8B at 128K** with 8-bit KV.
- **Retrieval** (passkey in prose with 4 decoys) with int8 KV: 12/12 at 64K and 128K.
- **Perplexity at long context has not been measured.**
- **KVCacheX, concurrent sessions sharing a long prefix (8B, T4, 49152-token KV budget):**
  - Against llama.cpp **b12918** it finishes in 0.61–0.71x of llama-server's time (s27). That build
    has no cross-slot prefix sharing, so its unified-KV mode could not run the workload.
  - Current llama.cpp (**b13552**, with `--kv-unified` and cross-slot prefix copy) is **faster**:
    paired in one session (s31), it finishes 8 / 16 sessions 1.40x / 1.53x faster than MiniInfer's
    Phase IV batched decode, and 1.84x / 2.30x faster than its per-sequence decode.
    Details: `docs/phase4/BENCHMARK_RESULTS.md`.
  - It is slower in sequential repeated-context workloads.

Full results, caveats and release blockers: [docs/phase3-report.md](docs/phase3-report.md),
[docs/competitive-analysis.md](docs/competitive-analysis.md).

**Linux, Kaggle CPU (2026-12-12, c2b, `41df248`, with the E41 x86 kernel):** 4 vCPUs (Intel Xeon
2.20 GHz, Broadwell: AVX2 + FMA, no VNNI), 31 GB RAM; same method and llama.cpp build, SmolLM2-360M
Q8_0, f16 KV, 6 runs per engine. llama.cpp is 2.6–3.2× faster at prefill and 1.6–1.8× faster at
decode here; MiniInfer uses less peak RSS (560 vs 639 MiB).

| prompt | MiniInfer prefill / decode tok/s | llama.cpp prefill / decode tok/s |
|---:|---|---|
| 128 | 52.9 / 22.84 | 137.8 / 40.91 |
| 512 | 46.1 / 19.48 | 130.6 / 32.92 |
| 1024 | 40.6 / 16.50 | 120.8 / 28.39 |
| 2048 | 33.2 / 12.76 | 106.2 / 20.35 |

- **The kernel's own effect** (same session, 2 interleaved rounds, kernel off = Candle's fallback):
  prefill 1.43–1.56× faster on SmolLM2-360M and 1.54–1.66× on Llama-3.2-1B at 128–2048 tokens,
  identical tokens, peak RSS unchanged (within 0.7%). Using it for decode too (`MININFER_CPU_Q8_GEMM=all`)
  makes decode 6–15% slower than Candle, so the default uses it for prefill only.
- The narrower gap than c1's (4.7–4.8× / 1.9–2.2×, table below) is not all the kernel: with the kernel
  off, MiniInfer also ran 1.2–1.4× faster than in c1 on the same instance type, and llama.cpp's
  prefill 1.17× faster, so part of the change is session-to-session variance. Raw files:
  [`results/raw/kaggle-cpu-2026-12-12/`](results/raw/kaggle-cpu-2026-12-12/TRANSFER.md).

**Earlier: Kaggle CPU (2026-12-11, c1, the release head `aac1c28`, before E41):** 4 vCPUs (Intel Xeon 2.20 GHz,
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
  - On a T4 at long context (s27, branch `eng/v0.5-phase3`): f16 decode 0.81–1.01x of llama.cpp,
    lower at 32K–64K than at 4K; prefill 0.86–0.94x. The 8-bit KV path decodes 1.6–2.9x faster than
    llama.cpp's q8_0 at 32K–128K.
  - On a T4, one GPU per engine (s19): decode level with llama.cpp (MiniInfer 0–2% ahead);
    llama.cpp prefills 1024–2048-token prompts 1.27–1.29× faster; MiniInfer's default GEMV mode uses
    1.5–1.7× llama.cpp's GPU memory when the GPU has room for its repacked copy (E39).
  - On a 4-vCPU Kaggle Xeon (c2b, with the E41 kernel): llama.cpp prefills 2.6–3.2× and decodes
    1.6–1.8× faster.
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
