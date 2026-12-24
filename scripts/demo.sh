#!/usr/bin/env bash
# Does a cache hit change the answer? Shows it for llama.cpp and MiniInfer, side by side, on 3 fixed prompts.
#   ./scripts/demo.sh          3 prompts, about a minute after the build
#   ./scripts/demo.sh --all    100 prompts and the rate, about 20 minutes
# The first run downloads a 390 MB model and builds both engines (5 to 20 minutes). It needs Rust, git, cmake, Python 3 and a C++ compiler.
set -euo pipefail
cd "$(dirname "$0")/.."
study=studies/llama-cpp-cpu-reuse
llama="${LLAMA_DIR:-$study/work}/llama.cpp/build/bin/llama-server"
[ -f models/smollm2-360m-instruct-q8_0.gguf ] && [ -f models/tokenizer.json ] || ./scripts/fetch_model.sh
[ -x "$llama" ] || python3 "$study/run.py" build --dir "$(dirname "$(dirname "$(dirname "$(dirname "$llama")")")")"
cargo build --release --locked --features kvcachex
exec python3 scripts/demo.py --model models/smollm2-360m-instruct-q8_0.gguf --tokenizer models/tokenizer.json \
  --mininfer "${CARGO_TARGET_DIR:-target}/release/mininfer" --llama-server "$llama" "$@"
