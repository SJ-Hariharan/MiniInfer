#!/usr/bin/env bash
# Peak-memory and speed A/B, one process per (context length, configuration), so that each
# process's peak RSS belongs to one context length. Configurations rotate per round and per
# context so background drift hits every arm. Peak RSS comes from `/usr/bin/time -l` (macOS:
# also "peak memory footprint", which counts compressed pages) or `/usr/bin/time -v` (Linux);
# without /usr/bin/time, from the bench JSON (`peak_rss_bytes`, getrusage). With BACKEND=cuda,
# nvidia-smi samples the GPU's used memory every 100 ms per process (<label>_c<ctx>_r<r>.vram).
#   ROUNDS=3 CTX=512,2048,4096 GEN=32 RUNS=2 BACKEND=cpu MODEL=... TOKENIZER=... \
#     scripts/eng/bench_mem_ab.sh OUTDIR CONFIG...
#   CONFIG = label=binary[:ENV=VALUE[,ENV2=VALUE2]]
# Summarise with scripts/eng/summarize_mem_ab.py OUTDIR [baseline-label].
set -euo pipefail
out=$1; shift
mkdir -p "$out"
ROUNDS=${ROUNDS:-3}; CTX=${CTX:-512,2048,4096}; GEN=${GEN:-32}; RUNS=${RUNS:-2}
BACKEND=${BACKEND:-cpu}; MODEL=${MODEL:-models/smollm2-360m-instruct-q8_0.gguf}
TOKENIZER=${TOKENIZER:-models/tokenizer.json}; EXTRA=${EXTRA:-}
case "$(uname)" in Darwin) tflag=-l ;; *) tflag=-v ;; esac
timer=(/usr/bin/time "$tflag"); [ -x /usr/bin/time ] || timer=()
configs=("$@"); n=${#configs[@]}
IFS=',' read -r -a ctxs <<< "$CTX"
{ date; uname -srvm; uptime; sysctl vm.swapusage 2>/dev/null || free -m 2>/dev/null || true; } \
  > "$out/machine_before.txt" 2>&1
k=0
for r in $(seq 0 $((ROUNDS - 1))); do
  for c in "${ctxs[@]}"; do
    for j in $(seq 0 $((n - 1))); do
      cfg=${configs[$(( (j + k) % n ))]}
      label=${cfg%%=*}; rest=${cfg#*=}; bin=${rest%%:*}; envset=""
      [[ "$rest" == *:* ]] && envset=$(echo "${rest#*:}" | tr ',' ' ')
      echo "== round $r ctx $c config $label ($(date +%H:%M:%S))"
      vp=""
      if [ "$BACKEND" = cuda ]; then
        nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=memory.used --format=csv,noheader,nounits \
          -lms 100 > "$out/${label}_c${c}_r$r.vram" 2>/dev/null & vp=$!
      fi
      # shellcheck disable=SC2086
      env $envset "${timer[@]}" "$bin" bench --model "$MODEL" --tokenizer "$TOKENIZER" \
        --backend "$BACKEND" --scenario single --prompt-tokens "$c" --gen-tokens "$GEN" \
        --runs "$RUNS" --warmup 1 --max-ctx $(( c + GEN + 16 )) $EXTRA --label "$label" \
        --out "$out/${label}_c${c}_r$r.json" > "$out/${label}_c${c}_r$r.txt" 2>&1 || echo "exit $? ($label ctx $c)"
      [ -n "$vp" ] && { kill "$vp" 2>/dev/null; wait "$vp" 2>/dev/null; }
    done
    k=$((k + 1))
  done
done
{ date; uptime; sysctl vm.swapusage 2>/dev/null || free -m 2>/dev/null || true; } \
  > "$out/machine_after.txt" 2>&1
