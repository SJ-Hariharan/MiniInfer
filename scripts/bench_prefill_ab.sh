#!/usr/bin/env bash
# Paired in-process A/B of Metal multi-token prefill attention (matmul vs metal-sdpa), see
# `--scenario prefill-ab` in src/main.rs. One process per repetition; inside it both arms
# alternate request by request on the same loaded model, same prompt, same cache settings and
# chunk size, each request on a fresh preallocated cache. Machine conditions are recorded
# before and after each repetition. Afterwards, one short single-arm process per arm records
# peak RSS (peak memory cannot be separated per arm inside one process).
# Raw: results/raw/prefill_ab/rep<k>.json, conditions_rep<k>.txt, mem_<arm>.json;
# summary: summary.md (scripts/summarize_prefill_ab.py).
# Usage: scripts/bench_prefill_ab.sh [pairs=20] [reps=2] [warmup_pairs=2] [max_wait_s=1800]
set -euo pipefail
cd "$(dirname "$0")/.."
PAIRS=${1:-20}
REPS=${2:-2}
WARM=${3:-2}
MAXWAIT=${4:-1800}
OUT=results/raw/prefill_ab
B=./target/metal/release/mininfer
M=models/smollm2-360m-instruct-q8_0.gguf
T=models/tokenizer.json
mkdir -p "$OUT"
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
# Wait (up to MAXWAIT s) for the 1-minute load average to drop to <= 3.0; never kill anything.
wait_for_load() {
  local waited=0
  while :; do
    local l1
    l1=$(sysctl -n vm.loadavg | awk '{print $2}')
    if awk -v l="$l1" 'BEGIN{exit !(l <= 3.0)}'; then
      echo "load $l1 <= 3.0 after ${waited}s"
      return 0
    fi
    if ((waited >= MAXWAIT)); then
      echo "BLOCKED: 1-min load still $l1 after ${waited}s" >&2
      return 1
    fi
    sleep 30
    waited=$((waited + 30))
  done
}
for ((r = 1; r <= REPS; r++)); do
  wait_for_load
  conditions "before rep $r" > "$OUT/conditions_rep$r.txt"
  $B bench --backend metal --scenario prefill-ab --model $M --tokenizer $T \
    --prompt-tokens 64,512,1024,1984 --runs "$PAIRS" --warmup "$WARM" --max-ctx 2048 \
    --prefill-chunk 512 --out "$OUT/rep$r.json" --label "prefill A/B in-process rep $r"
  conditions "after rep $r" >> "$OUT/conditions_rep$r.txt"
  sleep 20
done
for arm in matmul metal-sdpa; do
  wait_for_load
  $B bench --backend metal --prefill-attention "$arm" --model $M --tokenizer $T \
    --prompt-tokens 1984 --gen-tokens 1 --runs 3 --warmup 1 --max-ctx 2048 --prefill-chunk 512 \
    --out "$OUT/mem_${arm/metal-/}.json" --label "prefill peak RSS, $arm only"
  sleep 20
done
python3 scripts/summarize_prefill_ab.py "$OUT"
