# Apple M1 test logs, 2026-11-29

Machine: Apple M1 (4 performance + 4 efficiency cores), 8 GB, macOS 15.5. Toolchain 1.99.1.
Model: SmolLM2-360M-Instruct Q8_0 GGUF, sha256 48ab3034...0201.

| file | what |
|---|---|
| baseline-main-5c0d5e4-kvcachex.log | `cargo test --release --features kvcachex` on the original `main` (5c0d5e4), before any change |
| test-matrix.log | default (Q8 and f32 modes), `kvcachex` Q8, `kvcachex` f32 (stopped at a test bug, fixed afterwards), `metal,kvcachex` |
| kvcachex-f32-rerun-and-measurements.log | full `kvcachex` f32 run after that fix, then the KVCacheX/batch tests in Q8 mode with their printed measurements |
| kvcachex-integration-exact-mode.log | tests/kvcachex.rs in f32 mode with per-prompt-length logit errors |

Local paths were replaced by `<repo>` / `~`; linker warnings about `xcrun` cache files come from
the development sandbox and are harmless.
