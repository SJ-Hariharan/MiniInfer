#!/usr/bin/env bash
# Focused Metal comparison on ONE machine, same GGUF file: MiniInfer with its actual Metal
# defaults, MiniInfer with both attention paths forced to the matmul baseline, and llama.cpp
# (llama-bench, Metal, -ngl 99; its attention implementation differs from both).
# Engines never run concurrently; ROUNDS rounds with the engine order rotated each round and a
# cool-down between engines; each engine does 1 warm-up (MiniInfer --warmup 1; llama-bench runs
# its own warm-up) + RUNS measured runs. Generation length matched (GEN tokens). Before each
# round the 1-minute load must be <= 3.0 (waits up to MAXWAIT s, never stops other processes).
# Raw: results/raw/metal_final/round<k>/; summary via scripts/summarize_competitors.py.
# Usage: [START=k] scripts/bench_metal_final.sh [prompts=128,512,1024,1984] [gen=64] [runs=5] [rounds=3]
set -euo pipefail
cd "$(dirname "$0")/.."
P=${1:-128,512,1024,1984}
G=${2:-64}
R=${3:-5}
ROUNDS=${4:-3}
M=models/smollm2-360m-instruct-q8_0.gguf
T=models/tokenizer.json
B=./target/metal/release/mininfer
BASE=results/raw/metal_final
COOLDOWN=${COOLDOWN:-20}
MAXWAIT=${MAXWAIT:-1800}
START=${START:-1} # first round index (to append rounds to an earlier run)
echo "prompts=$P gen=$G runs=$R rounds=$ROUNDS model=$M cooldown=${COOLDOWN}s"

wait_for_load() {
  local waited=0 l1
  while :; do
    l1=$(sysctl -n vm.loadavg | awk '{print $2}')
    if awk -v l="$l1" 'BEGIN{exit !(l <= 3.0)}'; then echo "load $l1 after ${waited}s"; return 0; fi
    if ((waited >= MAXWAIT)); then echo "BLOCKED: 1-min load still $l1 after ${waited}s" >&2; return 1; fi
    sleep 30; waited=$((waited + 30))
  done
}
mininfer_default() {
  $B bench --backend metal --model $M --tokenizer $T --prompt-tokens "$P" --gen-tokens "$G" \
    --runs "$R" --warmup 1 --max-ctx 2048 --prefill-chunk 512 --out "$OUT/mininfer_metal.json" \
    --label "metal final: mininfer default attention"
}
mininfer_matmul() {
  $B bench --backend metal --prefill-attention matmul --decode-attention matmul --model $M --tokenizer $T \
    --prompt-tokens "$P" --gen-tokens "$G" --runs "$R" --warmup 1 --max-ctx 2048 --prefill-chunk 512 \
    --out "$OUT/mininfer_metal_matmul.json" --label "metal final: mininfer matmul attention baseline"
}
# prefill: ppN at depth 0; decode: tgG at depth N (decode after an N-token context), matching MiniInfer.
llamacpp_metal() {
  llama-bench -m $M -ngl 99 -p "$P" -n 0 -r "$R" -o json 2>/dev/null > "$OUT/llamacpp_metal_pp.json"
  llama-bench -m $M -ngl 99 -p 0 -n "$G" -d "$P" -r "$R" -o json 2>/dev/null > "$OUT/llamacpp_metal_tg.json"
}
ENGINES=(mininfer_default mininfer_matmul llamacpp_metal)
n=${#ENGINES[@]}
for ((round = START; round < START + ROUNDS; round++)); do
  OUT=$BASE/round$round
  mkdir -p "$OUT"
  wait_for_load
  {
    echo "## round $round $(date -u +%Y-%m-%dT%H:%M:%SZ)"; uptime; sysctl vm.swapusage
    pmset -g therm 2>&1 | head -3 || true; pmset -g batt 2>&1 | head -2 || true
    ps -Ao %cpu,rss,comm -r | head -8 | sed -E 's#/Users/[^/]+#~#' || true
  } > "$OUT/conditions.txt"
  for ((i = 0; i < n; i++)); do
    e=${ENGINES[$(((i + round - 1) % n))]}
    echo "== round $round: $e"
    $e | grep -vE "^wrote" || true
    sleep "$COOLDOWN"
  done
  llama-bench --version 2>&1 | grep -i version | head -1 > "$OUT/llamacpp_version.txt" || true
  $B --version > "$OUT/mininfer_version.txt" || true
done
python3 scripts/summarize_competitors.py "$BASE"
