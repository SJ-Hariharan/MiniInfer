#!/usr/bin/env bash
# Paired in-process A/B of Metal single-token decode attention (matmul vs metal-sdpa), see
# `--scenario decode-ab` in src/main.rs. One process per repetition; inside it, both arms
# alternate request by request on the same loaded model, same prompt and same cache state.
# Machine conditions are recorded before and after each repetition.
# Raw: results/raw/decode_ab/rep<k>.json, conditions_rep<k>.txt; summary: summary.md.
# Usage: scripts/bench_decode_ab.sh [pairs=40] [reps=2] [warmup_pairs=2]
set -euo pipefail
cd "$(dirname "$0")/.."
PAIRS=${1:-40}
REPS=${2:-2}
WARM=${3:-2}
OUT=results/raw/decode_ab
mkdir -p "$OUT"
# Each probe ends in `|| true`: `cmd | head` can raise SIGPIPE, which `set -o pipefail` would
# otherwise turn into a script exit before the benchmark runs.
conditions() {
  echo "## $1 $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  uptime
  sysctl vm.swapusage vm.loadavg
  vm_stat | head -6 || true
  pmset -g therm 2>&1 | head -3 || true
  pmset -g batt 2>&1 | head -2 || true
  echo "top processes by CPU:"
  ps -Ao %cpu,rss,comm -r | head -8 | sed -E 's#/Users/[^/]+#~#' || true
}
for ((r = 1; r <= REPS; r++)); do
  conditions "before rep $r" > "$OUT/conditions_rep$r.txt"
  ./target/metal/release/mininfer bench --backend metal --scenario decode-ab \
    --model models/smollm2-360m-instruct-q8_0.gguf --tokenizer models/tokenizer.json \
    --prompt-tokens 64,1024,1500,1984 --gen-tokens 32 --runs "$PAIRS" --warmup "$WARM" --max-ctx 2048 \
    --out "$OUT/rep$r.json" --label "decode A/B in-process rep $r"
  conditions "after rep $r" >> "$OUT/conditions_rep$r.txt"
  sleep 20
done
python3 scripts/summarize_decode_ab.py "$OUT"
