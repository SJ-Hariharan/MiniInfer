# MiniInfer

A compact, memory-aware LLM inference runtime in Rust, for small quantized
models on consumer hardware (developed on an Apple M1 with 8 GB of unified memory).

MiniInfer loads a dense Llama-family GGUF model and runs the transformer itself: weight
validation, the forward pass (RMSNorm, interleaved RoPE, grouped-query attention without K/V
replication, SwiGLU), its own preallocated KV cache, sessions with prefix reuse, chunked
prefill, greedy and seeded sampling, pre-flight memory estimation and a reproducible
benchmark harness. [Candle](https://github.com/huggingface/candle) 0.11.1 supplies tensors and
the quantized matmul kernels (CPU NEON, Metal). MiniInfer does not wrap Ollama or llama.cpp,
and does not call Candle's model or generation code.

Status: **research prototype**. The runtime has CPU and Metal backends and one validated model
family (SmolLM2-360M-Instruct: the reference Q8_0 file and a local Q4_K_M requantization). It
also has an optional KVCacheX paged KV cache and iteration-level batched decode, on the branch
`miniinfer/integrate-kvcachex`, which is not yet merged to `main`. All measurements were made on
**one Apple M1 (8 GB)**. It is a focused study of memory-aware inference, not a general-purpose
or high-throughput server. See [known limitations](docs/known-limitations.md) and the
[capability status](#capability-status) table.

**Help wanted:** benchmark results from other machines. See
[benchmarking with friends](docs/benchmarking-with-friends.md): one consent-based script, your
results stay on your machine until you choose to send them.

| platform | status |
|---|---|
| macOS, Apple Silicon: CPU and Metal | verified and benchmarked on one M1 (8 GB) |
| Linux CPU | built and tested in CI (Ubuntu runner); not benchmarked |
| Linux + NVIDIA (CUDA) | validated on one Kaggle Tesla T4 (CUDA 13.0): all CUDA tests pass, STATUS: PASS on 2026-11-30; compiled in CI. See [GPU_VALIDATION.md](GPU_VALIDATION.md) |
| Windows | not supported (Bash scripts); WSL2 untested |

## Capability status

| capability | status |
|---|---|
| CPU inference, Q8_0 and f32-dequantized weights (SmolLM2-360M-Instruct) | Implemented and tested |
| Metal inference with native cache, including batched decode | Implemented and tested |
| KVCacheX CPU integration: shared pool, paged decode attention, prefix reuse, fork/copy-on-write at adapter level, reclamation, allocation failure | Implemented and tested |
| Batched decode and iteration-level scheduling on CPU (native and KVCacheX) and Metal (native) | Implemented and tested |
| NaN/Inf logit rejection, token-range validation, `batch` CLI command, benchmarks, CI | Implemented and tested |
| CUDA model path (`cuda` feature) | Implemented and tested (one Tesla T4) |
| KVCacheX CUDA integration (`kvcachex-cuda` feature) | Implemented and tested (one Tesla T4) |
| Kaggle CUDA notebook | Implemented and tested (one Tesla T4) |
| Zero-copy paged attention on CPU: decode only; prefill gathers | Partially implemented |
| Multi-sequence scheduling without mixed prefill/decode batches or preemption | Partially implemented |
| fork/copy-on-write not exposed in the CLI | Partially implemented |
| Continuous batching with chunked prefill mixed into decode batches | Not implemented |
| KVCacheX on Metal | Not implemented |
| f16/bf16 KV cache in KVCacheX | Not implemented |
| Batched attention kernels | Not implemented |
| Server | Not implemented |
| Model architectures other than dense Llama GGUF (only SmolLM2-360M tested) | Not implemented |
| CUDA on other NVIDIA GPUs | Implemented but not tested on target hardware |

## Results (Apple M1, 8 GB, macOS 15.5; same GGUF file for MiniInfer and llama.cpp)

Median over rounds with the engine order rotated (min–max over rounds); 64 generated
tokens; greedy. CPU rows: 3 rounds (E12). Metal rows: 6 rounds from a different run (E14b, same GGUF).
Full tables, raw JSON and method: [docs/experiment-log.md](docs/experiment-log.md) E12, E14b,
[results/raw/competitors/](results/raw/competitors/), [results/raw/metal_final/](results/raw/metal_final/),
[docs/benchmark-methodology.md](docs/benchmark-methodology.md).

| backend | prompt | MiniInfer prefill / decode tok/s | llama.cpp prefill / decode tok/s |
|---|---:|---|---|
| CPU, 4 P-cores | 128 | 236 (224–245) / 69.9 (63.9–73.5) | 211 (202–212) / 72.5 (52.7–73.2) |
| CPU, 4 P-cores | 512 | 198 (197–211) / 55.5 (54.0–59.3) | 166 (161–181) / 42.2 (38.9–44.9) |
| CPU, 4 P-cores | 1024 | 172 (166–183) / 43.0 (42.4–45.7) | 126 (116–131) / 31.6 (26.3–33.4) |
| Metal | 128 | 947 (704–1566) / 81.9 (74.5–97.6) | 1230 (1194–2156) / 63.9 (63.7–83.1) |
| Metal | 512 | 939 (866–1600) / 78.3 (72.2–90.9) | 1340 (1302–2236) / 61.4 (60.6–82.8) |
| Metal | 1024 | 950 (948–1557) / 64.7 (63.7–83.1) | 1282 (1238–2113) / 59.4 (59.0–80.5) |
| Metal | 1984 | 906 (892–1456) / 57.8 (57.1–74.9) | 1160 (1150–1912) / 56.6 (55.9–76.2) |

**Metal attention paths (E14b)**: MiniInfer default (fused prefill and decode) vs the explicit
matmul baseline, same runs.

| prompt | MiniInfer default prefill / decode tok/s | matmul baseline prefill / decode tok/s |
|---:|---|---|
| 128 | 947 (704–1566) / 81.9 (74.5–97.6) | 784 (757–1260) / 79.4 (78.6–92.6) |
| 512 | 939 (866–1600) / 78.3 (72.2–90.9) | 551 (549–820) / 72.2 (71.8–84.1) |
| 1024 | 950 (948–1557) / 64.7 (63.7–83.1) | 455 (452–662) / 63.8 (63.4–74.3) |
| 1984 | 906 (892–1456) / 57.8 (57.1–74.9) | 333 (331–476) / 53.2 (53.1–62.7) |

What the numbers support, and what they don't:
- CPU: in E12, MiniInfer's prefill and decode were higher than llama.cpp's (llama-bench 0.7.0,
  build 11669) at 512 and 1024 tokens, with non-overlapping ranges, and decode tied at 128. **This
  did not hold up**: a later single pass under lighter load (E18) was faster for both engines, with
  llama.cpp ahead on CPU prefill at 128 and 512 and on decode at 128, MiniInfer ahead on prefill
  at 1024 (+9%), and decode at 512 and 1024 within 5%.
  Treat the CPU comparison as unsettled.
- Metal prefill uses Candle's fused SDPA kernel by default (E14). In a paired in-process A/B on this
  M1, prefill is 1.13x, 1.94x, 2.33x and 2.91x faster than with matmul attention at 64, 512, 1024 and
  1984 tokens. Metal decode uses the fused kernel too (E13b: +4.9% to +21.0% from 64 to 1984 tokens).
- On Metal, llama.cpp's prefill is still 1.28–1.43x faster than MiniInfer's default in this run (E14b).
- MiniInfer's Metal decode median is above llama.cpp's at all four lengths in this run, and close at
  1984 (57.8 vs 56.6 tok/s).
- The attention implementations differ: llama.cpp uses flash attention (auto) with an f16 KV cache;
  MiniInfer uses Candle's fused SDPA kernels with an f32 KV cache.
- Each Metal process ran in one of two GPU performance states about 1.6x apart, affecting all engines
  alike (E14b). Rounds 3–6 were all in the slower state; the upper ends of the ranges come from the
  faster state (rounds 1–2; MiniInfer default: round 1 only).
- MLX-LM (8-bit conversion, a different file) had the best Metal decode at 128 and 512 tokens
  (99.6 and 75.5 tok/s) in E12; it was not re-run for E14b, so it is not comparable with the Metal rows above.
- Peak RSS: 1201 MiB on CPU, of which ~312 MiB is a second copy of the weights that Candle
  keeps after repacking; 525 MiB on Metal (default; 548 MiB with matmul attention; E14b).
- Repeated-prompt workloads: in-session prefix reuse cuts TTFT from 5848 ms to 145 ms for a
  1040-token prompt sharing a 1024-token prefix (CPU). With two alternating long prefixes,
  the optional KVCacheX adapter cuts TTFT from 5386 ms to 221 ms at unchanged decode speed,
  for 5x the KV memory ([evaluation](docs/kvcachex-evaluation.md)).
- Output quality (E17): perplexity agrees with llama.cpp's `llama-perplexity` on the same GGUF and
  text to <= 0.10% on CPU and <= 0.004% on Metal (Q8_0: 39.72 vs 39.68 CPU, 39.587 vs 39.588 Metal;
  Q4_K_M similar); f16 KV is within 0.13% of f32 KV. The corpus is the project's own docs, so this
  shows implementation agreement, not general model quality.
- Q4_K_M (requantized locally, mostly Q5_0 tensors, E16) is correct on CPU and Metal but slow:
  Candle has no repacked Q5_0 CPU kernel, and llama.cpp was about 2x (Metal) to 6x (CPU prefill)
  faster on that file in an indicative single-round run.
- This was a single non-idle machine (1.5 GB of swap in use in E12, 2.3–2.8 GB in E14/E14b). The results are not a claim
  about other hardware.

## Install and build

Requirements: Rust (the toolchain is pinned to 1.99.1 in `rust-toolchain.toml`), macOS or
Linux. For Metal: macOS on Apple Silicon. For CUDA: a CUDA toolkit with `nvcc` (CI uses 12.4);
the CUDA build has been validated on one Tesla T4 through the Kaggle notebook.

Setup steps and the checks CI runs are in [CONTRIBUTING.md](CONTRIBUTING.md).

```bash
source ./env.sh                                                       # optional: Homebrew rustup + project-local CARGO_HOME
cargo build --release --locked
cargo build --release --locked --features metal --target-dir target/metal        # Apple GPU
cargo build --release --locked --features kvcachex --target-dir target/kvx       # optional KVCacheX adapter
cargo build --release --locked --features kvcachex-cuda --target-dir target/cuda # CUDA (compile only; see GPU_VALIDATION.md)
```

The first build downloads crates.io dependencies and the pinned public
[KVCacheX](https://github.com/SJ-Hariharan/KVCacheX) repository (Cargo resolves the optional
dependency even when the feature is off; it is compiled only with `--features kvcachex`).

## Model

```bash
./scripts/fetch_model.sh
```

This downloads the SmolLM2-360M-Instruct Q8_0 GGUF and its `tokenizer.json` into `models/`,
checks both sha256 sums, and skips files that are already correct. The GGUF is about 390 MB. The
expected sha256 of the GGUF starts with `48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201`.
Models are git-ignored and must not be committed.

Other dense Llama GGUFs pass the validator but are untested. See [model support](docs/model-support.md).

## Usage

```bash
./target/release/mininfer run --model models/smollm2-360m-instruct-q8_0.gguf \
  --tokenizer models/tokenizer.json --prompt "Explain how CPU cache works" --max-tokens 128
```

The answer streams to stdout. Statistics go to stderr:
`--- load 352 ms (+ warm-up 650 ms) | prompt 37 tok, prefill 124.3 ms (297.7 tok/s) | TTFT 124.3 ms | decode 17 tok at 89.88 tok/s | stop: Eos`.

Useful options: `--backend metal` (needs the metal build; prefill and decode use Candle's fused SDPA kernels by default; `--prefill-attention matmul` and `--decode-attention matmul` select the older matmul paths), `--max-ctx` (KV positions,
reserved up front), `--kv-dtype f16`, `--prefill-chunk`, `--threads`,
`--mem-budget-mb`, `--temperature/--top-p/--seed`, `--raw` (skip the chat template),
`--json`.

```bash
./target/release/mininfer info --model models/smollm2-360m-instruct-q8_0.gguf   # config, tensors, memory estimate
./target/release/mininfer bench --model models/smollm2-360m-instruct-q8_0.gguf \
  --prompt-tokens 128,512,1024 --gen-tokens 64 --runs 5 --out results/raw/run.json
./target/release/mininfer bench ... --scenario prefix-reuse     # or: alternating [--with-kvcachex]
scripts/bench_competitors.sh 128,512,1024 64 5 3                # llama.cpp / MLX-LM comparison
scripts/cross_hardware_bench.sh                                 # another machine, owner consent, local only
./target/release/mininfer perplexity --model models/smollm2-360m-instruct-q8_0.gguf \
  --file eval/ppl_corpus_v1.txt --ctx 512                       # llama-perplexity-compatible PPL
scripts/eval_perplexity.sh                                      # MiniInfer vs llama.cpp perplexity
```

If the estimated peak memory exceeds the budget, the run is refused before loading:
`memory budget exceeded: estimated peak 1104.3 MiB (weights 366.8 MiB, CPU repack copy 366.6 MiB, KV cache 160.0 MiB, activations 208.9 MiB) exceeds the budget 900.0 MiB; ...`

## KVCacheX integration

[KVCacheX](https://github.com/SJ-Hariharan/KVCacheX) is a separate Rust crate. It owns the paged
KV storage: the block pool, per-sequence block tables, prefix sharing with copy-on-write on forks,
reclamation, and allocation failure. MiniInfer owns the model, the forward pass, the scheduler and
the attention call sites. The adapter (`src/kvx_adapter.rs`, feature `kvcachex`) connects the two.
KVCacheX is a pinned git dependency; no KVCacheX source is copied into MiniInfer.

- **CPU decode** reads K/V blocks in place: the paged attention kernel works directly on the pool.
- **CPU prefill** gathers the prompt's blocks into a dense buffer before attention. This is the
  weakest part of the path.
- **CUDA** (`kvcachex-cuda`) keeps K/V in KVCacheX's CUDA storage on Candle's stream, writes
  device to device, and uses the paged attention kernel for prefill and decode, so K/V do not cross
  PCIe. The design is implemented and compiles in CI. It has not been run on a GPU.
- **Metal** does not use KVCacheX; Metal runs use the native cache.

Headline CPU numbers (Apple M1, 4 threads, 64 generated tokens, median decode tok/s; full
method and ranges in [BENCHMARKS.md](BENCHMARKS.md)):

| prompt tokens | native contiguous | KVCacheX paged | paged vs native | KVCacheX gather every step | gather vs native |
|---:|---:|---:|---:|---:|---:|
| 128 | 88.9 | 88.0 | -1% | 54.1 | -39% |
| 512 | 74.8 | 65.0 | -13% | 26.6 | -64% |
| 1024 | 58.7 | 47.5 | -19% | 16.2 | -72% |
| 1984 | 42.9 | 31.4 | -27% | 9.2 | -79% |

The paged path is much closer to native than the gather path, but at long context it is still
slower on CPU. The cause is not yet identified; see the bottlenecks in BENCHMARKS.md.

## Multi-sequence decode

`mininfer batch` decodes several prompts in one engine. Scheduling is iteration-level: the
scheduler makes its decisions between decode steps, and each step advances every active sequence
by one token. It is not continuous batching with mixed prefill and decode: a new request's prefill
runs alone and stalls decode for the others. There is no preemption.

Build with KVCacheX and run with the KVCacheX cache. The prompts are read from a file given with
`--prompts-file`: one prompt per line, blank lines skipped, the model's chat template applied
unless `--raw` is given. Each finished request is printed as one JSON line (`mininfer batch --help`
lists all options):

```bash
cargo build --release --locked --features kvcachex --target-dir target/kvx
./target/kvx/release/mininfer batch --model models/smollm2-360m-instruct-q8_0.gguf \
  --prompts-file prompts.txt --max-batch 8 --cache kvcachex
```

`--cache kvcachex` requires the `kvcachex` feature. Headline numbers (eight requests with
128-token prompts, 64 generated tokens each, aggregate decode tok/s, median of five rounds):

| arm | batch 1 | batch 8 | batch 8 / batch 1 |
|---|---:|---:|---:|
| CPU, native contiguous cache | 92.2 | 169.4 | 1.84x |
| CPU, KVCacheX paged cache | 91.9 | 168.2 | 1.83x |
| Metal, native cache | 101.4 | 244.6 | 2.41x |

Metal batch 2 is slower than batch 1 in this run, and its cause is not investigated. Wall-clock
throughput is lower than aggregate decode throughput because prefills run alone. Details are in
[BENCHMARKS.md](BENCHMARKS.md).

## Tests

These are the commands CI runs (see [CONTRIBUTING.md](CONTRIBUTING.md) for the full list and
the project rules). Fetch the model first with `./scripts/fetch_model.sh`.

```bash
cargo fmt --all -- --check
cargo clippy --locked --all-targets --features "" -- -D warnings
cargo clippy --locked --all-targets --features "kvcachex" -- -D warnings
cargo test --release --locked --features kvcachex
CANDLE_DEQUANTIZE_ALL=1 cargo test --release --locked --features kvcachex   # f32-weights mode
cargo test --release --locked --features metal,kvcachex                     # Apple Silicon only; fails without a Metal device
```

The Metal tests fail, rather than skip, when no Metal device is present. The CUDA build is
checked by CI with `cargo build --release --locked --features kvcachex-cuda --all-targets`, which
compiles only; CUDA tests are not run in CI (see [GPU_VALIDATION.md](GPU_VALIDATION.md)).

The model tests compare incremental decoding against an uncached full-sequence path, and
chunked against single prefill. They compare the cache implementations, check prefix
reuse against a fresh session, and check EOS and context limits. They also check logits and
greedy tokens against Candle's independent `quantized_llama`. With Q8_0 weights, Candle
quantizes activations to int8, so different evaluation shapes differ slightly. Exact
agreement (to ~1e-4) is asserted in f32 mode
([why](docs/known-limitations.md#numerics)).

## Layout

```
src/config.rs      GGUF metadata -> LlamaConfig, validation
src/model.rs       loader + tensor validation, forward pass, uncached reference, warm-up
src/kv_cache.rs    KvCache trait, ContiguousKvCache (default), ConcatKvCache (baseline)
src/kvx_adapter.rs optional KVCacheX adapter (feature `kvcachex`)
src/generate.rs    Session: prefix reuse, chunked prefill, decode loop, stats
src/tokenizer.rs   tokenizer.json checked against the GGUF vocab, ChatML, streaming decode
src/sampling.rs    greedy, seeded temperature/top-p
src/memory.rs      estimate, budget check, peak RSS, CPU time
src/sysinfo.rs     host metadata, sha256
src/eval.rs        perplexity (llama-perplexity method)
src/main.rs        CLI: run / info / bench / perplexity
eval/              frozen perplexity corpus (project docs snapshot)
examples/          attn_bench, mem_phases, margins (profiling and diagnostics)
tests/             model_correctness, metal, metal_sdpa, metal_prefill, kvcachex, cuda
scripts/           competitor and cross-hardware benchmarks, summariser, MLX harness
docs/              architecture, research, methodology, experiment log, limitations, plan
```

## Documentation

[ARCHITECTURE.md](ARCHITECTURE.md) · [BENCHMARKS.md](BENCHMARKS.md) ·
[GPU_VALIDATION.md](GPU_VALIDATION.md) · [CONTRIBUTING.md](CONTRIBUTING.md) ·
[implementation report](MINIINFER_IMPLEMENTATION_REPORT.md) ·
[initial audit](MINIINFER_INITIAL_AUDIT.md) · [known limitations](docs/known-limitations.md)

More: [architecture (docs)](docs/architecture.md) · [model support](docs/model-support.md) ·
[benchmark methodology](docs/benchmark-methodology.md) · [experiment log](docs/experiment-log.md) ·
[research audit](docs/research-audit.md) · [competitor analysis](docs/competitor-analysis.md) ·
[papers](docs/research-papers.md) · [developer discussions](docs/research-notes-discussions.md) ·
[KVCacheX evaluation](docs/kvcachex-evaluation.md) · [cross-hardware](docs/cross-hardware.md) ·
[known limitations](docs/known-limitations.md) · [plan and roadmap](docs/implementation-plan.md) ·
[benchmarking with friends](docs/benchmarking-with-friends.md) · [findings template](docs/findings-template.md)

## Contributing

Setup, required checks and project rules are in [CONTRIBUTING.md](CONTRIBUTING.md).

The most useful contribution right now is a benchmark run on a machine other than the M1:
follow [docs/benchmarking-with-friends.md](docs/benchmarking-with-friends.md) and send the
reviewed results and a [findings document](docs/findings-template.md) to the project owner.
No pull request is needed. Code changes should keep the project's rules: correctness tests
before optimisation, paired measurements for performance claims, and no claims beyond what
the raw results in `results/` show.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option, as declared in `Cargo.toml` (`MIT OR Apache-2.0`).

The model weights are not part of this repository. SmolLM2 is published by Hugging Face under
its own license; see the model card on Hugging Face.
