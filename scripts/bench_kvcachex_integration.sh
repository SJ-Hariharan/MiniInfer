#!/usr/bin/env bash
# Benchmarks for the KVCacheX integration and multi-sequence decode on the local machine.
# Writes raw JSON + logs to results/raw/kvcachex-integration/<timestamp>/. Run on an idle machine
# (no other benchmark, no build): the harness interleaves arms within a process, but background
# load still adds noise.
#
#   ./scripts/bench_kvcachex_integration.sh            # CPU (+ Metal batch if built with metal)
#   QUICK=1 ./scripts/bench_kvcachex_integration.sh    # 2 rounds instead of 5
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f env.sh ] && source ./env.sh
MODEL=models/smollm2-360m-instruct-q8_0.gguf
[ -f "$MODEL" ] || ./scripts/fetch_model.sh
RUNS=5; [ "${QUICK:-0}" = 1 ] && RUNS=2
OUT=results/raw/kvcachex-integration/$(date +%Y%m%d-%H%M%S)
mkdir -p "$OUT"
TD=target/kvx
cargo build --release --locked --features kvcachex --target-dir $TD --bin mininfer --example kvx_ops_bench
BIN=$TD/release/mininfer
git rev-parse HEAD > "$OUT/commit.txt"

echo "== per-layer adapter operations (cold caches, 32-layer storage)"
$TD/release/examples/kvx_ops_bench --reps 100 --layers 32 --cold --out "$OUT/kvx_ops_cold.json" | tee "$OUT/kvx_ops_cold.txt"

echo "== single sequence: native vs KVCacheX paged vs KVCacheX gather (CPU)"
$BIN bench --model $MODEL --scenario cache-ab --prompt-tokens 128,512,1024,1984 --gen-tokens 64 \
  --runs $RUNS --warmup 1 --max-ctx 2048 --label kvcachex-integration \
  --out "$OUT/cache_ab_cpu.json" | tee "$OUT/cache_ab_cpu.txt"

for cache in contiguous kvcachex; do
  echo "== multi-sequence decode, $cache cache (CPU)"
  $BIN bench --model $MODEL --scenario batch --cache $cache --batch-sizes 1,2,4,8 --batch-requests 8 \
    --prompt-tokens 128 --gen-tokens 64 --runs $RUNS --warmup 1 --max-ctx 256 \
    --out "$OUT/batch_${cache}_cpu.json" | tee "$OUT/batch_${cache}_cpu.txt"
done

if [ "${WITH_METAL:-1}" = 1 ]; then
  cargo build --release --locked --features metal --target-dir target/metal --bin mininfer
  echo "== multi-sequence decode, contiguous cache (Metal)"
  target/metal/release/mininfer bench --backend metal --model $MODEL --scenario batch --cache contiguous \
    --batch-sizes 1,2,4,8 --batch-requests 8 --prompt-tokens 128 --gen-tokens 64 --runs $RUNS --warmup 1 \
    --max-ctx 256 --out "$OUT/batch_contiguous_metal.json" | tee "$OUT/batch_contiguous_metal.txt"
fi
echo "wrote $OUT"
