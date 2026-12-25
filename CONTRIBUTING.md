# Contributing to MiniInfer

MiniInfer is a single-user local inference runtime for Llama-family GGUF models. This document covers
setup, the checks CI runs, and the project rules. CUDA validation is described separately in
[GPU_VALIDATION.md](GPU_VALIDATION.md).

## Setup

1. Install [rustup](https://rustup.rs). The toolchain is pinned in `rust-toolchain.toml` (1.99.1).
   Install it with:

   ```
   rustup show active-toolchain || rustup toolchain install
   ```

   This is the same command CI uses.

2. Optional, macOS/Linux developer convenience only: `source ./env.sh`. It only sets `PATH` and `CARGO_HOME`:
   - on macOS, it puts Homebrew's rustup (`/opt/homebrew/opt/rustup/bin`) first on `PATH` when that
     directory exists;
   - it sets `CARGO_HOME` to `.cargo-home/` in the repository only when that directory exists.

3. Fetch the model:

   ```
   ./scripts/fetch_model.sh
   ```

   (Windows: `powershell -ExecutionPolicy Bypass -File scripts\windows\fetch_model.ps1`.)
   This downloads the SmolLM2-360M-Instruct Q8_0 GGUF and its `tokenizer.json` into `models/`, checks
   both sha256 sums, and skips files that are already correct. The model is about 390 MB.
   The CUDA tests read `models/smollm2-360m-instruct-q8_0.gguf` and `models/tokenizer.json`; the
   environment variables `MININFER_MODEL` and `MININFER_TOKENIZER` override those paths.

Never commit models. `models/` is git-ignored.

## Checks to run before opening a pull request

These are the commands CI runs. Run them locally from the repository root.

Formatting:

```
cargo fmt --all -- --check
```

Clippy, once per feature set (CI runs all three; the Metal set is on macOS only):

```
cargo clippy --locked --all-targets --features "" -- -D warnings
cargo clippy --locked --all-targets --features "kvcachex" -- -D warnings
cargo clippy --locked --all-targets --features "metal,kvcachex" -- -D warnings
```

Tests. The default run needs no download: unit tests, the synthetic-GGUF fixture tests
(`tests/fixture_model.rs`: the full forward pass, caches, chunked prefill, prefix reuse, f16 KV,
sampling and EOS against Candle's independent `quantized_llama`) and CLI smoke tests
(`tests/cli.rs`):

```
cargo test --release --locked
cargo test --release --locked --features kvcachex
```

Tests that need the real model are `#[ignore]`d (a fresh clone reports them as ignored, never
as passed) and **fail** if run without the files. Run them in both numeric modes:

```
./scripts/fetch_model.sh
cargo test --release --locked --features kvcachex -- --ignored --skip llama32_ --skip qwen25_ --skip qwen3_ --test-threads 1
CANDLE_DEQUANTIZE_ALL=1 cargo test --release --locked --features kvcachex -- --ignored --skip llama32_ --skip qwen25_ --skip qwen3_ --test-threads 1
```

The second command is the f32-weights mode. Second model (1.3 GB download):

```
./scripts/fetch_model.sh llama32
cargo test --release --locked --test second_model -- --ignored --test-threads 1
```

The tokenizer built from a GGUF against the official one, for four models (1.3 GB for the two Qwen models; CI runs only SmolLM2):

```
./scripts/fetch_model.sh qwen2.5 && ./scripts/fetch_model.sh qwen3
cargo test --release --locked --test tokenizer -- --ignored --test-threads 1
```

Metal tests, on Apple Silicon only (they fail rather than skip without a Metal device):

```
cargo test --release --locked --features metal,kvcachex -- --include-ignored --skip llama32_ --skip qwen25_ --skip qwen3_ --test-threads 1
```

On Windows, `scripts\windows\build_test.ps1 [-WithModel] [-Cuda]` runs the same steps
(docs/platform-support.md).

CUDA: CI only compiles the CUDA build (Linux container, and native Windows in
`cuda-windows.yml`); it never runs CUDA tests. Run CUDA validation as described in
[GPU_VALIDATION.md](GPU_VALIDATION.md) (Linux) or with `scripts\windows\build_test.ps1 -Cuda`.

## Project rules

- **Never weaken a test or a tolerance to make it pass.** The CUDA tolerances in `tests/cuda.rs` were
  fixed before any GPU run. If a change needs a different tolerance, justify it in the pull request
  with measurements.
- **Add a regression test for every bug fixed.**
- **No `unsafe` code** outside the OS process-metric calls in `src/memory.rs` and `src/sysinfo.rs`
  (getrusage/sysctl, and their Windows equivalents). The crate denies it
  (`[lints.rust] unsafe_code = "deny"`); each exception is a local `#[allow]` with a SAFETY comment.
- **No `unwrap()` or `expect()` in production paths without a stated invariant.** If one is needed,
  write the invariant in a comment next to it.
- **Benchmarks:**
  - interleave the arms being compared in one process, as the `cache-ab` scenario does;
  - report medians with min-max ranges;
  - run on an idle machine;
  - label every number with its backend. Never present simulated numbers, or CPU or Metal numbers, as
    CUDA results.
  - Local CPU and Metal benchmarks: `./scripts/bench_kvcachex_integration.sh`. It writes raw JSON and
    logs to `results/raw/kvcachex-integration/<timestamp>/`.
- **KVCacheX changes belong in the KVCacheX repository**, `https://github.com/SJ-Hariharan/KVCacheX`.
  Do not patch KVCacheX code inside MiniInfer.
  - The `kvcachex` and `kvx-paged-attention` entries in `Cargo.toml` must use the same `rev`.
  - That commit must be reachable on GitHub, because a plain clone has to build without a local copy.
  - A unit test in `src/main.rs` checks that both revisions match `KVCACHEX_REV`.
- **Keep commits focused.** One logical change per commit, with a message that says what changed and
  why.

## Commits and pull requests

- Run the checks above before pushing.
- Do not commit `models/`, `.env` files or tokens.
- CUDA run directories are committed only as described in
  [GPU_VALIDATION.md](GPU_VALIDATION.md#submitting-results).
- Describe in the pull request which checks you ran, on which machine, and the result. If a check
  could not run locally, say so.

## Licence

The crate is licensed under MIT OR Apache-2.0 (`license` in `Cargo.toml`). Contributions are made under
the same licence.
