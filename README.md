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
| Linux x86_64 | built and tested in CI | CUDA: verified on one Kaggle Tesla T4 (formal record 2026-11-30, [GPU_VALIDATION.md](GPU_VALIDATION.md)); the current defaults passed 10/10 CUDA tests and were benchmarked in transcribed T4 runs on 2026-12-09 |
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

**Linux, Kaggle Tesla T4 (2026-12-10, s16, after E32–E34):** same method, llama.cpp b12918, f16
KV in both engines, MiniInfer with its CUDA defaults (graph decode, fused projections, q8r GEMV,
flash-attention prefill, which runs because the KV cache is f16).
- SmolLM2-360M decode: MiniInfer 252 / 238 / 220 / 195 tok/s at 128 / 512 / 1024 / 2048 tokens,
  llama.cpp 280 / 274 / 266 / 251. llama.cpp is 1.11–1.28× faster. Before the graph decode it was
  1.8–1.9× faster.
- Llama-3.2-1B decode: MiniInfer 151 / 142 tok/s at 128 / 1024 tokens, llama.cpp 166 / 162
  (1.10–1.14×).
- Prefill: MiniInfer is faster at 128 tokens (1.75×, 1.62×) and at 512 tokens on SmolLM2 (1.41×).
  llama.cpp is 1.14× faster at 1024 tokens on SmolLM2 and 1.56–1.99× at 1024–2048 elsewhere
  (before E34, s13: 1.8–3.3×).
- Peak VRAM: MiniInfer 1063 / 2887 MiB, llama.cpp 397 / 821.
- Raw notes: [`results/raw/kaggle-t4-2026-12-10/s16/`](results/raw/kaggle-t4-2026-12-10/s16/README.md);
  E34 same-session A/B: [s15](results/raw/kaggle-t4-2026-12-10/s15/README.md).
  Earlier runs: [s13](results/raw/kaggle-t4-2026-12-09/s13/README.md), [s7](results/raw/kaggle-t4-2026-12-08/s7/README.md) and
  [s9b](results/raw/kaggle-t4-2026-12-09/s9/README.md).

## Install

Rust via [rustup](https://rustup.rs) (the toolchain is pinned in `rust-toolchain.toml`).

**macOS / Linux**

```bash
cargo build --release --locked                                               # CPU
cargo build --release --locked --features metal --target-dir target/metal    # Apple GPU (macOS)
./scripts/fetch_model.sh                                                     # 390 MB, sha256-verified
```

**Windows** (native; needs Visual Studio 2022 Build Tools with the C++ workload). In a
"Developer PowerShell for VS 2022":

```powershell
powershell -ExecutionPolicy Bypass -File scripts\windows\env_info.ps1      # what is installed
powershell -ExecutionPolicy Bypass -File scripts\windows\build_test.ps1    # build + tests
powershell -ExecutionPolicy Bypass -File scripts\windows\fetch_model.ps1
```

**NVIDIA CUDA** (`--features cuda`, experimental): run on Linux (Kaggle T4) and native Windows
(RTX 4070 Laptop GPU, CUDA 12.8). `scripts\windows\build_test.ps1 -Cuda` builds it, runs the
CUDA tests in both numeric modes and checks GPU utilisation; requirements (CUDA
12.4-12.6/12.8/12.9, MSVC) are in [docs/platform-support.md](docs/platform-support.md).

CUDA defaults, each measured on the T4 and each with an off switch:
- Greedy single-sequence decode runs as a device-resident step captured in a CUDA graph
  (`MININFER_CUDA_DECODE=off` turns it off).
- Q/K/V and gate/up projections are fused (`MININFER_FUSED_PROJ=0` turns this off).
- Inside that step, the Q8_0 matrix-vector products use MiniInfer's own dp4a kernel over a repacked
  copy of the weights (E32 on the T4: Llama-3.2-1B decode 1.04-1.10x, SmolLM2-360M 0.99-1.02x).
  The copy costs as much device memory again as the Q8_0 matrices; `MININFER_CUDA_GEMV=candle`
  turns it off.
- With f16 K/V (the CUDA default) and head size 64 or 128, decode attention reads each K/V row with
  coalesced 16-byte loads (E36 on the T4, same session as the scalar kernel: decode 1.03-1.04x at 128
  tokens up to 1.23-1.25x at 4096 on Llama-3.2-1B, 1.12x up to 1.44-1.48x on SmolLM2-360M, peak memory
  unchanged; `MININFER_CUDA_DECODE_ATTN=scalar` restores the scalar kernel;
  [raw record](results/raw/kaggle-t4-2026-12-11/TRANSFER.md)).
- The KVCacheX paged path uses the split-K attention kernel (`MININFER_KVX_ATTN=reference` restores
  the reference kernel).
- Prefill attention scales, masks and normalises its scores in one kernel (E33 on the T4: prefill
  1.32-1.72x faster on SmolLM2-360M and 1.16-1.51x on Llama-3.2-1B at 512-2048 tokens, 1.01-1.06x at
  128; `MININFER_CUDA_PREFILL_SOFTMAX=candle` restores Candle's ops).
- The KV cache is f16 on CUDA by default (`--kv-dtype f32` overrides; CPU, Metal and the KVCacheX
  caches default to f32). With f16 K/V, head size 64 or 128 and an sm_75+ GPU, prefill attention
  is one flash-attention kernel on the tensor cores, which never materialises the score matrix (E34 on
  the T4, against the fused-softmax path in the same session: prefill 1.33-1.97x on SmolLM2-360M and
  1.17-1.60x on Llama-3.2-1B at 512-4096 tokens, 1.05-1.09x at 128; peak VRAM 290 / 578 MiB lower;
  `MININFER_CUDA_PREFILL_ATTN=matmul` restores the fused-softmax path; so does `--kv-dtype f32`).

## Usage

```bash
./target/release/mininfer run --model models/smollm2-360m-instruct-q8_0.gguf \
  --tokenizer models/tokenizer.json --prompt "Explain how a CPU cache works" --max-tokens 128
./target/metal/release/mininfer run --backend metal ...       # Apple GPU
./target/release/mininfer info --model models/smollm2-360m-instruct-q8_0.gguf   # config + memory estimate, no weights loaded
./target/release/mininfer bench --model ... --prompt-tokens 128,512 --gen-tokens 64 --kv-dtype f16 --out results/raw/run.json
./target/release/mininfer perplexity --model ... --file eval/ppl_corpus_v1.txt --ctx 512
```

On CPU, prefill attention runs in query-row tiles so one score tensor stays under 16 MiB (E37: peak
memory footprint 0.79-0.90x at 2048-4096 tokens on the M1, same tokens;
`MININFER_CPU_PREFILL_TILE_MB=0` restores the single-tile path).

On Windows use `.\target\release\mininfer.exe` with the same arguments. Options include
`--max-ctx`, `--kv-dtype f16|f32` (default f16 on CUDA, f32 elsewhere), `--prefill-chunk`, `--threads`, `--mem-budget-mb` (the run is
refused before loading if the estimate exceeds it), `--temperature/--top-p/--seed`, `--raw`
(models without a ChatML template, e.g. Llama 3.2: `scripts/fetch_model.sh llama32`), `--json`.

## Models

Two models are validated ([docs/model-support.md](docs/model-support.md)):
SmolLM2-360M-Instruct (Q8_0, and a Q4_K_M requantization) and Llama-3.2-1B-Instruct (Q8_0).
Other dense `llama` GGUFs pass the validator but are untested. Models are never committed.

## Tests and CI

```bash
cargo test --release --locked                                   # no download
cargo test --release --locked -- --ignored --skip llama32_ --test-threads 1     # real model (fetch first)
CANDLE_DEQUANTIZE_ALL=1 cargo test --release --locked -- --ignored --skip llama32_ --test-threads 1   # exact f32 mode
cargo test --release --locked --features metal -- --include-ignored --skip llama32_ --test-threads 1  # Apple Silicon
```

CI (`.github/workflows/ci.yml`) runs fmt, clippy, build and the default tests on Linux, Windows
and macOS, then the real-model tests on all three, and on Linux the KVCacheX-vs-native parity tests
(`--features kvcachex --test kvcachex -- --include-ignored`) in both numeric modes. It does not run Metal or CUDA: Metal is
validated on the M1, CUDA on a Kaggle T4 and an RTX 4070 Laptop GPU. `cuda-windows.yml` compiles the CUDA build with
MSVC on Windows (compile only). Commands for every platform: [CONTRIBUTING.md](CONTRIBUTING.md).

## Benchmark reproduction

```bash
python3 scripts/fair_bench.py --env macos_m1 --threads 4 --llama-cpu-dev-none \
  --engine mininfer:cpu:target/release/mininfer --engine llamacpp:cpu:llama-bench \
  --engine mininfer:metal:target/metal/release/mininfer --engine llamacpp:metal:llama-bench
```

Windows: `scripts\windows\bench.ps1 [-Cuda] -LlamaBench <llama-bench.exe>`. Raw JSON goes to
`results/raw/<environment>/`; method in
[docs/benchmark-methodology.md](docs/benchmark-methodology.md), history in
[docs/experiment-log.md](docs/experiment-log.md).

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
  - On a T4, llama.cpp decodes 1.15–1.40× faster and prefills long prompts 2.7–5.7× faster.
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
