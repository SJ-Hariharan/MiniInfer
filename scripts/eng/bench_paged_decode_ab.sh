#!/usr/bin/env bash
# Interleaved A/B of CPU paged decode variants (ENGINEERING_LOG.md E24-E26).
# Each configuration is one process running `--scenario cache-decode-ab` (native contiguous vs
# KVCacheX paged, alternating per round inside the process); configurations rotate per round so
# slow background drift hits all of them. The decision metric is the paged/native decode ratio
# measured inside one process.
#
#   ROUNDS=3 GEN=32 CTX=513,1025,1985 KV=f32 scripts/eng/bench_paged_decode_ab.sh OUTDIR CONFIG...
#   CONFIG = label=binary[:ENV=VALUE[:KVDTYPE]]   e.g. f16=target/kvx/release/mininfer:CANDLE_BARRIER_POOL_SPIN_LIMIT=25000:f16
set -euo pipefail
out=$1; shift
mkdir -p "$out"
ROUNDS=${ROUNDS:-3}; GEN=${GEN:-32}; CTX=${CTX:-513,1025,1985}; KV=${KV:-f32}; RUNS=${RUNS:-3}
MODEL=models/smollm2-360m-instruct-q8_0.gguf
maxctx=$(( $(echo "$CTX" | tr ',' '\n' | sort -n | tail -1) + GEN + 16 ))
configs=("$@")
n=${#configs[@]}
for r in $(seq 0 $((ROUNDS - 1))); do
  for j in $(seq 0 $((n - 1))); do
    c=${configs[$(( (j + r) % n ))]}
    label=${c%%=*}; rest=${c#*=}; bin=${rest%%:*}; envset=""; kv=$KV
    [[ "$rest" == *:* ]] && envset=${rest#*:}
    if [[ "$envset" == *:* ]]; then kv=${envset#*:}; envset=${envset%%:*}; fi
    echo "== round $r config $label ($(date +%H:%M:%S))"
    env $envset "$bin" bench --model $MODEL --scenario cache-decode-ab --prompt-tokens "$CTX" \
      --gen-tokens "$GEN" --runs "$RUNS" --warmup 1 --max-ctx $maxctx --kv-dtype "$kv" \
      --label "$label" --out "$out/${label}_r$r.json" > "$out/${label}_r$r.txt" 2>&1
    grep -E "^ +[0-9]+ (contiguous|kvcachex)|tokens equal" "$out/${label}_r$r.txt" || true
  done
done
