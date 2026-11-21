# MiniInfer

A compact, memory-aware, single-user LLM inference runtime in Rust, for small quantized
models on consumer hardware (developed on an Apple M1 with 8 GB of unified memory).

MiniInfer loads a dense Llama-family GGUF model and runs the transformer itself: weight
validation, the forward pass (RMSNorm, interleaved RoPE, grouped-query attention without K/V
replication, SwiGLU), its own preallocated KV cache, sessions with prefix reuse, chunked
prefill, greedy and seeded sampling, pre-flight memory estimation and a reproducible
benchmark harness. [Candle](https://github.com/huggingface/candle) 0.11.1 supplies tensors and
the quantized matmul kernels (CPU NEON, Metal). MiniInfer does not wrap Ollama or llama.cpp,
and does not call Candle's model or generation code.

Status: **v0.1**. One validated model (SmolLM2-360M-Instruct Q8_0), CPU and Metal backends.
See [known limitations](docs/known-limitations.md).

## Results (Apple M1, 8 GB, macOS 15.5; same GGUF file for MiniInfer and llama.cpp)

Median over 3 rounds with the engine order rotated (min–max over rounds); 64 generated
tokens; greedy. Full table, raw JSON and method: [docs/experiment-log.md](docs/experiment-log.md) E12,
[results/raw/competitors/](results/raw/competitors/), [docs/benchmark-methodology.md](docs/benchmark-methodology.md).

| backend | prompt | MiniInfer prefill / decode tok/s | llama.cpp prefill / decode tok/s |
|---|---:|---|---|
| CPU, 4 P-cores | 128 | 236 (224–245) / 69.9 (63.9–73.5) | 211 (202–212) / 72.5 (52.7–73.2) |
| CPU, 4 P-cores | 512 | 198 (197–211) / 55.5 (54.0–59.3) | 166 (161–181) / 42.2 (38.9–44.9) |
| CPU, 4 P-cores | 1024 | 172 (166–183) / 43.0 (42.4–45.7) | 126 (116–131) / 31.6 (26.3–33.4) |
| Metal* | 128 | 748 (496–777) / 78.4 (55.7–80.4) | 1172 (1158–1877) / 63.3 (57.4–63.5) |
| Metal | 512 | 540 (456–545) / 70.5 (62.9–71.6) | 1287 (1161–1335) / 61.0 (58.1–61.3) |
| Metal | 1024 | 441 (411–450) / 62.3 (56.0–63.5) | 1254 (1117–1258) / 59.2 (51.8–59.4) |

What the numbers support, and what they don't:
- On CPU at 512 and 1024 tokens, MiniInfer's prefill and decode are higher than llama.cpp's
  (llama-bench 0.7.0, build 11669) on this machine. The ranges do not overlap. At 128 tokens,
  decode is a tie.
- \*Metal rows were measured before the fused SDPA decode default (E12, matmul decode); in a later
  paired A/B the fused kernel decodes +4.9% to +21.0% faster (64 to 1984 tokens, E13b); the table
  has not been re-run. On Metal, llama.cpp's prefill is 1.6–2.8x faster. MiniInfer has no fused attention.
- MLX-LM (8-bit conversion, a different file) had the best Metal decode at 128 and 512 tokens
  (99.6 and 75.5 tok/s).
- Peak RSS: 1201 MiB on CPU, of which ~312 MiB is a second copy of the weights that Candle
  keeps after repacking; 514 MiB on Metal.
- Repeated-prompt workloads: in-session prefix reuse cuts TTFT from 5848 ms to 145 ms for a
  1040-token prompt sharing a 1024-token prefix (CPU). With two alternating long prefixes,
  the optional KVCacheX adapter cuts TTFT from 5386 ms to 221 ms at unchanged decode speed,
  for 5x the KV memory ([evaluation](docs/kvcachex-evaluation.md)).
- This was a single non-idle machine (1.5 GB of swap in use). The results are not a claim
  about other hardware.

## Install and build

Requirements: Rust (the toolchain is pinned to 1.99.1 in `rust-toolchain.toml`), macOS or
Linux. For Metal: macOS on Apple Silicon.

```bash
source ./env.sh            # optional: Homebrew rustup + project-local CARGO_HOME
cargo build --release
cargo build --release --features metal --target-dir target/metal     # Apple GPU
cargo build --release --features kvcachex --target-dir target/kvx    # needs ../kvcachex checked out
```

## Model

```bash
mkdir -p models
curl -L -o models/smollm2-360m-instruct-q8_0.gguf \
  https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/main/smollm2-360m-instruct-q8_0.gguf
curl -L -o models/tokenizer.json \
  https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/tokenizer.json
shasum -a 256 models/smollm2-360m-instruct-q8_0.gguf
# 48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201
```

Other dense Llama GGUFs pass the validator but are untested. See [model support](docs/model-support.md).

## Usage

```bash
./target/release/mininfer run --model models/smollm2-360m-instruct-q8_0.gguf \
  --tokenizer models/tokenizer.json --prompt "Explain how CPU cache works" --max-tokens 128
```

The answer streams to stdout. Statistics go to stderr:
`--- load 352 ms (+ warm-up 650 ms) | prompt 37 tok, prefill 124.3 ms (297.7 tok/s) | TTFT 124.3 ms | decode 17 tok at 89.88 tok/s | stop: Eos`.

Useful options: `--backend metal` (needs the metal build; decode uses Candle's fused SDPA kernel by default, `--decode-attention matmul` selects the older path), `--max-ctx` (KV positions,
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
```

If the estimated peak memory exceeds the budget, the run is refused before loading:
`memory budget exceeded: estimated peak 1104.3 MiB (weights 366.8 MiB, CPU repack copy 366.6 MiB, KV cache 160.0 MiB, activations 208.9 MiB) exceeds the budget 900.0 MiB; ...`

## Tests

```bash
cargo test --release                              # unit + model tests (model tests SKIP without the files)
CANDLE_DEQUANTIZE_ALL=1 cargo test --release      # exact mode: f32 weights, tight tolerances
cargo test --release --features metal --target-dir target/metal --test metal
cargo test --release --features kvcachex --target-dir target/kvx --test kvcachex
```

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
src/main.rs        CLI: run / info / bench
examples/          attn_bench, mem_phases, margins (profiling and diagnostics)
tests/             model_correctness, metal, kvcachex
scripts/           competitor and cross-hardware benchmarks, summariser, MLX harness
docs/              architecture, research, methodology, experiment log, limitations, plan
```

## Documentation

[architecture](docs/architecture.md) · [model support](docs/model-support.md) ·
[benchmark methodology](docs/benchmark-methodology.md) · [experiment log](docs/experiment-log.md) ·
[research audit](docs/research-audit.md) · [competitor analysis](docs/competitor-analysis.md) ·
[papers](docs/research-papers.md) · [developer discussions](docs/research-notes-discussions.md) ·
[KVCacheX evaluation](docs/kvcachex-evaluation.md) · [cross-hardware](docs/cross-hardware.md) ·
[known limitations](docs/known-limitations.md) · [plan and roadmap](docs/implementation-plan.md)

## License

MIT OR Apache-2.0 (as declared in Cargo.toml; license files are not yet added).
