#!/usr/bin/env bash
# Process-level A/B of configurations that differ in environment and/or binary, for settings
# chosen at model load (e.g. MININFER_FUSED_PROJ). Each configuration is one process running
# `bench --scenario single`; configurations rotate per round so background drift hits all.
#   ROUNDS=4 CTX=128,512,1024 GEN=64 RUNS=4 BACKEND=cpu scripts/eng/bench_env_ab.sh OUTDIR CONFIG...
#   CONFIG = label=binary[:ENV=VALUE[,ENV2=VALUE2]]; EXTRA="--threads 4" adds arguments to every run
# Summarise with scripts/eng/summarize_env_ab.py OUTDIR [baseline-label].
set -euo pipefail
out=$1; shift
mkdir -p "$out"
ROUNDS=${ROUNDS:-4}; CTX=${CTX:-128,512,1024}; GEN=${GEN:-64}; RUNS=${RUNS:-4}; BACKEND=${BACKEND:-cpu}
KV=${KV:-f16}; MODEL=${MODEL:-models/smollm2-360m-instruct-q8_0.gguf}
maxctx=$(( $(echo "$CTX" | tr ',' '\n' | sort -n | tail -1) + GEN + 16 ))
configs=("$@"); n=${#configs[@]}
{ date; uptime; sysctl vm.swapusage 2>/dev/null || true; } > "$out/machine_before.txt" 2>&1
for r in $(seq 0 $((ROUNDS - 1))); do
  for j in $(seq 0 $((n - 1))); do
    c=${configs[$(( (j + r) % n ))]}
    label=${c%%=*}; rest=${c#*=}; bin=${rest%%:*}; envset=""
    [[ "$rest" == *:* ]] && envset=$(echo "${rest#*:}" | tr ',' ' ')
    echo "== round $r config $label ($(date +%H:%M:%S))"
    env $envset "$bin" bench --model "$MODEL" --backend "$BACKEND" --scenario single \
      --prompt-tokens "$CTX" --gen-tokens "$GEN" --runs "$RUNS" --warmup 1 --max-ctx $maxctx \
      --kv-dtype "$KV" ${EXTRA:-} --label "$label" --out "$out/${label}_r$r.json" > "$out/${label}_r$r.txt" 2>&1
  done
done
{ date; uptime; sysctl vm.swapusage 2>/dev/null || true; } > "$out/machine_after.txt" 2>&1
