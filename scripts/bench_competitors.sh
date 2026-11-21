#!/usr/bin/env bash
# Sequential comparison on ONE machine: MiniInfer (CPU, Metal), llama.cpp (CPU, Metal) on the
# same GGUF file, and MLX-LM (Metal) on equivalent 8-bit MLX weights.
#
# Engines never run concurrently. The whole set is repeated ROUNDS times with the engine
# order rotated each round, because on the 8 GB M1 single passes varied up to 4x (thermal and
# GPU clock state, swap); the summary reports the median over rounds and the min-max range.
# Raw outputs: results/raw/competitors/round<k>/.
#
# Requirements: target/release/mininfer, target/metal/release/mininfer (optional),
# llama-bench on PATH (optional), .venv-bench with mlx-lm + models/mlx-smollm2-360m-instruct-q8
# (optional). Metal needs to run outside restrictive sandboxes.
#
# Usage: scripts/bench_competitors.sh [prompt_lengths=128,512,1024] [gen=64] [runs=5] [rounds=3]
set -euo pipefail
cd "$(dirname "$0")/.."
P=${1:-128,512,1024}
G=${2:-64}
R=${3:-5}
ROUNDS=${4:-3}
M=models/smollm2-360m-instruct-q8_0.gguf
T=models/tokenizer.json
BASE=results/raw/competitors
THREADS=${THREADS:-4}
COOLDOWN=${COOLDOWN:-20}
echo "prompts=$P gen=$G runs=$R rounds=$ROUNDS threads=$THREADS model=$M cooldown=${COOLDOWN}s"

mininfer_cpu() {
  ./target/release/mininfer bench --model $M --tokenizer $T --threads "$THREADS" --prompt-tokens "$P" \
    --gen-tokens "$G" --runs "$R" --warmup 1 --max-ctx 2048 --out "$OUT/mininfer_cpu.json" --label "competitors: mininfer cpu"
}
mininfer_metal() {
  [ -x ./target/metal/release/mininfer ] || return 0
  ./target/metal/release/mininfer bench --backend metal --model $M --tokenizer $T --prompt-tokens "$P" \
    --gen-tokens "$G" --runs "$R" --warmup 1 --max-ctx 2048 --out "$OUT/mininfer_metal.json" --label "competitors: mininfer metal"
}
# prefill: ppN at depth 0; decode: tgG at depth N (decode after an N-token context), matching MiniInfer.
llamacpp_cpu() {
  command -v llama-bench >/dev/null || return 0
  llama-bench -m $M -t "$THREADS" -ngl 0 -dev none -p "$P" -n 0 -r "$R" -o json 2>/dev/null > "$OUT/llamacpp_cpu_pp.json"
  llama-bench -m $M -t "$THREADS" -ngl 0 -dev none -p 0 -n "$G" -d "$P" -r "$R" -o json 2>/dev/null > "$OUT/llamacpp_cpu_tg.json"
}
llamacpp_metal() {
  command -v llama-bench >/dev/null || return 0
  llama-bench -m $M -ngl 99 -p "$P" -n 0 -r "$R" -o json 2>/dev/null > "$OUT/llamacpp_metal_pp.json"
  llama-bench -m $M -ngl 99 -p 0 -n "$G" -d "$P" -r "$R" -o json 2>/dev/null > "$OUT/llamacpp_metal_tg.json"
}
mlx_metal() {
  [ -x .venv-bench/bin/python ] && [ -d models/mlx-smollm2-360m-instruct-q8 ] || return 0
  .venv-bench/bin/python scripts/bench_mlx.py models/mlx-smollm2-360m-instruct-q8 "$OUT/mlx_metal.json" "$P" "$G" "$R"
}

ENGINES=(mininfer_cpu llamacpp_cpu mininfer_metal llamacpp_metal mlx_metal)
n=${#ENGINES[@]}
for ((round = 1; round <= ROUNDS; round++)); do
  OUT=$BASE/round$round
  mkdir -p "$OUT"
  for ((i = 0; i < n; i++)); do
    e=${ENGINES[$(((i + round - 1) % n))]}
    echo "== round $round: $e"
    $e | grep -vE "^wrote" || true
    sleep "$COOLDOWN"
  done
  llama-bench --version 2>&1 | grep -i version | head -1 > "$OUT/llamacpp_version.txt" || true
done
python3 scripts/summarize_competitors.py "$BASE"
