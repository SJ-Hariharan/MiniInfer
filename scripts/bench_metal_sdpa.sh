#!/usr/bin/env bash
# A/B: Metal decode attention, matmul (baseline) vs metal-sdpa (candidate), same binary.
# Settings follow experiment log E9 (contexts 64/1024/1984, 32 generated tokens, max-ctx 2048),
# with 1 warm-up + 3 measured runs per process. ROUNDS rounds; the arm order alternates each
# round (A,B then B,A), with a cool-down between processes. Raw JSON: results/raw/metal_sdpa/.
# Needs target/metal/release/mininfer (cargo build --release --features metal --target-dir target/metal)
# and must run where Metal is available (not inside a restrictive sandbox).
# Usage: scripts/bench_metal_sdpa.sh [rounds=4] [cooldown_s=20]
set -euo pipefail
cd "$(dirname "$0")/.."
ROUNDS=${1:-4}
COOLDOWN=${2:-20}
OUT=results/raw/metal_sdpa
B=./target/metal/release/mininfer
mkdir -p "$OUT"
for ((r = 1; r <= ROUNDS; r++)); do
  if ((r % 2 == 1)); then arms=(matmul metal-sdpa); else arms=(metal-sdpa matmul); fi
  for a in "${arms[@]}"; do
    echo "== round $r: $a"
    $B bench --backend metal --decode-attention "$a" \
      --model models/smollm2-360m-instruct-q8_0.gguf --tokenizer models/tokenizer.json \
      --prompt-tokens 64,1024,1984 --gen-tokens 32 --runs 3 --warmup 1 --max-ctx 2048 \
      --out "$OUT/round${r}_${a}.json" --label "metal sdpa A/B round $r $a" | grep -v "^wrote"
    sleep "$COOLDOWN"
  done
done
python3 scripts/summarize_metal_sdpa.py "$OUT"
