#!/usr/bin/env bash
# Context-length ladder, MiniInfer vs llama.cpp (Phase III protocol, docs/benchmark-methodology.md).
# One process per (engine, model, context[, pp/tg for llama-bench]); each process's own GPU memory,
# clocks, power, temperature and throttle reasons are sampled by scripts/eng/measured_run.py.
# Resumable: a point whose result file exists is skipped, so a killed run (Kaggle idle timeout,
# OOM-killed VM) continues where it stopped.
#
#   OUT=dir BACKEND=cuda|metal|cpu MINIINFER=path LLAMA_BENCH=path \
#   MODELS="a.gguf:tok.json b.gguf:tok.json" CTXS="4096 8192 16384 32768 65536" \
#   [GEN=32] [KV=f16] [MI_ENV="VAR=VAL ..."] [MI_ARGS="--cache kvcachex"] [ENGINES="mininfer llamacpp"] \
#   [REPS=5] [WARMUP=1] [COOLDOWN=20] [THREADS=$(nproc)] [REPS_OVERRIDE="131072:3"] [DRY_RUN=1] \
#   scripts/eng/longctx_ladder.sh
#
# Protocol knobs (all recorded in every point's JSON):
#   REPS      measured repetitions per (engine, model, ctx), default 5. MiniInfer: `bench --runs REPS
#             --warmup WARMUP` in ONE process, every run's numbers kept. llama.cpp: `llama-bench -r REPS
#             -o json` (the depth is prefilled once and restored for later reps; raw per-rep samples_ts
#             and samples_ns are kept). REPS_OVERRIDE="ctx:reps ..." lowers it for the longest points
#             (a 128K 8B prefill is about 12 min per rep); such a point has n < 5 and the summariser
#             flags it as not primary.
#   WARMUP    unmeasured runs, default 1. MiniInfer discards them. llama-bench always does exactly one
#             warm-up pass of its own (`--no-warmup` turns it off when the build has it): the effective
#             value is recorded as warmup_effective.
#   COOLDOWN  seconds of sleep before every engine process but the first, default 20.
#   Engine order rotates per context (A,B then B,A), so drift does not favour one engine.
# Equal work: same GGUF (sha256 recorded, computed once per model), same prompt/depth (at the
# training-context cap both engines get ctx - GEN - 1), MiniInfer `--gen-tokens GEN+1` (it counts tokens
# after the first, so GEN decode steps are timed, as in llama-bench `-n GEN`), `--prefill-chunk 512`
# against llama-bench `-b 512 -ub 512`, the same thread count (`--threads` / `-t`, default nproc), f16
# KV by default, flash attention on in llama.cpp (-fa 1), full offload (-ngl 99), one GPU.
# KV=int8 is MiniInfer's int8-absmax-token-head (one f32 scale per head_dim vector: 8.25 bits per
# value at d = 128). llama.cpp has no such format; LLAMA_KV=q8_0 (blocks of 32 with an f16 scale,
# 8.5 bits per value) is its nearest one. Such rows are a NEAREST-FORMAT comparison, not an
# identical one, and the result JSON records both formats.
#
# A point that fails is not retried at a smaller size and not hidden: its JSON records the exit
# code and the stderr tail (OOM, context limit, kernel error) so the failure mechanism is kept.
# DRY_RUN=1 prints the commands (for a sample config, TRAIN_CTX_FORCE=131072 stands in for the
# model's training context) and runs nothing.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${OUT:?OUT=dir}"; BACKEND="${BACKEND:-cuda}"; GEN="${GEN:-32}"; KV="${KV:-f16}"; export KV
REPS="${REPS:-5}"; WARMUP="${WARMUP:-1}"; COOLDOWN="${COOLDOWN:-20}"; UB=512; DRY_RUN="${DRY_RUN:-0}"
MINIINFER="${MINIINFER:-target/cuda/release/mininfer}"; LLAMA_BENCH="${LLAMA_BENCH:-llama-bench}"
CTXS="${CTXS:-4096 8192 16384 32768}"; ENGINES="${ENGINES:-mininfer llamacpp}"
THREADS="${THREADS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"
LLAMA_KV="${LLAMA_KV:-$KV}"
# One GPU, and nvidia-smi's index equals CUDA's.
GPU_ID=""
if [ "$BACKEND" = cuda ]; then
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
  if [ "${CUDA_VISIBLE_DEVICES:-}" = all ]; then unset CUDA_VISIBLE_DEVICES; else export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"; fi
  GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"; GPU_ID="${GPU_ID%%,*}"
fi
[ "$DRY_RUN" = 1 ] || mkdir -p "$OUT"

q() { printf '%q ' "$@"; }  # exact command line, shell-quoted

MEAS_GPU=(); [ "$BACKEND" = cuda ] && MEAS_GPU=(--gpu-index "$GPU_ID") || MEAS_GPU=(--no-gpu)
PROC_COUNT=0
cooldown() { # sleep COOLDOWN before every process but the first
  if [ "$PROC_COUNT" -gt 0 ] && [ "$COOLDOWN" -gt 0 ] && [ "$DRY_RUN" != 1 ]; then sleep "$COOLDOWN"; fi
  PROC_COUNT=$((PROC_COUNT + 1))
}

reps_for() { # ctx -> repetitions (REPS_OVERRIDE="ctx:reps ...")
  local o
  for o in ${REPS_OVERRIDE:-}; do [ "${o%%:*}" = "$1" ] && { echo "${o#*:}"; return; }; done
  echo "$REPS"
}

MI_COMMIT="$(git -C "$HERE/../.." rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
[ -n "$(git -C "$HERE/../.." status --porcelain 2>/dev/null)" ] && MI_COMMIT="$MI_COMMIT+dirty"
MI_VERSION="$("$MINIINFER" --version 2>/dev/null | head -1 || true)"
LLAMA_NOWARM=unknown
if [ "$DRY_RUN" != 1 ] && command -v "$LLAMA_BENCH" >/dev/null 2>&1; then
  if "$LLAMA_BENCH" --help 2>&1 | grep -- '--no-warmup' > /dev/null; then LLAMA_NOWARM=yes; else LLAMA_NOWARM=no; fi
fi

# $1 = engine, $2 = model, $3 = tokenizer, $4 = ctx, $5 = index of this context, $6 = order, $7 = position
run_point() {
  local eng=$1 model=$2 tok=$3 ctx=$4 order=$6 pos=$7 tag base res log reps train prompt maxc sha
  tag="$(basename "$model" .gguf)_${eng}_${ctx}"
  base="$OUT/$tag"; res="$base.json"; log="$base.log"
  reps=$(reps_for "$ctx"); train="${TRAIN_CTX:-}"
  # Same prompt/depth for both engines. At the training-context cap (s20: 128K points asked for
  # 131168 > 131072 and failed) both get ctx - GEN - 1: MiniInfer runs GEN + 1 tokens (the first
  # comes from prefill) and checks prompt + gen <= max-ctx, so ctx - GEN overflowed by one (s27).
  # Its max-ctx is capped at the training context.
  prompt=$ctx
  if [ -n "$train" ] && [ $((ctx + GEN)) -gt "$train" ]; then prompt=$((ctx - GEN - 1)); fi
  maxc=$((prompt + GEN + 64)); if [ -n "$train" ] && [ "$maxc" -gt "$train" ]; then maxc=$train; fi
  if [ "$DRY_RUN" = 1 ]; then
    sha=dry-run
  else
    [ -s "$res" ] && { echo "skip $tag (done)"; return 0; }
    sha=$(python3 -c "import sys; sys.path.insert(0, sys.argv[1]); import harness_lib as H; print(H.sha256_file(sys.argv[2], sys.argv[3]))" "$HERE" "$model" "$OUT") || sha=""
  fi
  local meas=() cmds=() rc=0 warm_eff="$WARMUP"
  if [ "$eng" = mininfer ]; then
    local tokarg=() envarg=() kv
    [ -n "$tok" ] && tokarg=(--tokenizer "$tok")
    for kv in ${MI_ENV:-}; do envarg+=(--env "$kv"); done
    # shellcheck disable=SC2206
    local mi=("$MINIINFER" bench --model "$model" ${tokarg[@]+"${tokarg[@]}"} --backend "$BACKEND" --max-ctx "$maxc"
      --kv-dtype "$KV" --prompt-tokens "$prompt" --gen-tokens "$((GEN + 1))" --prefill-chunk 512
      --threads "$THREADS" ${MI_ARGS:-} --runs "$reps" --warmup "$WARMUP" --out "$base.bench.json")
    if [ "$DRY_RUN" = 1 ]; then
      echo "[dry-run] $tag (order $order, position $pos, cooldown ${COOLDOWN}s before it, prompt $prompt, reps $reps, warmup $WARMUP)"
      echo "  env: ${MI_ENV:-} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
      echo "  $(q "${mi[@]}")"
      return 0
    fi
    cooldown
    python3 "$HERE/measured_run.py" --out "$base.mi.meas.json" --log "$log" "${MEAS_GPU[@]}" ${envarg[@]+"${envarg[@]}"} -- "${mi[@]}" || rc=$?
    meas=(--meas "mi=$base.mi.meas.json"); cmds=(--cmd "mi=$(q "${mi[@]}")")
  else
    local ngl=99; [ "$BACKEND" = cpu ] && ngl=0
    local common=(-m "$model" -r "$reps" -ngl "$ngl" -fa 1 -ctk "$LLAMA_KV" -ctv "$LLAMA_KV" -b "$UB" -ub "$UB" -t "$THREADS" -o json)
    # llama-bench always warms up once; --no-warmup (when the build has it) honours WARMUP=0.
    if [ "$WARMUP" = 0 ] && [ "$LLAMA_NOWARM" = yes ]; then common+=(--no-warmup); warm_eff=0
    elif [ "$WARMUP" = 0 ]; then warm_eff="1 (llama-bench cannot disable its warm-up in this build)"
    elif [ "$WARMUP" != 1 ]; then warm_eff="1 (llama-bench warms up once; WARMUP=$WARMUP not honoured)"; fi
    local pp=("$LLAMA_BENCH" "${common[@]}" -p "$prompt" -n 0)
    local tg=("$LLAMA_BENCH" "${common[@]}" -p 0 -n "$GEN" -d "$prompt")
    if [ "$DRY_RUN" = 1 ]; then
      echo "[dry-run] $tag (order $order, position $pos, cooldown ${COOLDOWN}s before each process, prompt/depth $prompt, reps $reps, warmup $warm_eff)"
      echo "  env: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
      echo "  $(q "${pp[@]}")"
      echo "  $(q "${tg[@]}")"
      return 0
    fi
    cooldown
    python3 "$HERE/measured_run.py" --out "$base.pp.meas.json" --log "$log" --stdout "$base.pp.json" "${MEAS_GPU[@]}" -- "${pp[@]}" || rc=$?
    meas=(--meas "pp=$base.pp.meas.json"); cmds=(--cmd "pp=$(q "${pp[@]}")")
    if [ "$rc" = 0 ]; then
      cooldown
      python3 "$HERE/measured_run.py" --out "$base.tg.meas.json" --log "$base.tg.log" --stdout "$base.tg.json" "${MEAS_GPU[@]}" -- "${tg[@]}" || rc=$?
      cat "$base.tg.log" >>"$log" 2>/dev/null
      meas+=(--meas "tg=$base.tg.meas.json"); cmds+=(--cmd "tg=$(q "${tg[@]}")")
    fi
  fi
  local build
  if [ "$eng" = mininfer ]; then build="mininfer $MI_COMMIT ${MI_VERSION:+($MI_VERSION)}"; else build=""; fi
  python3 "$HERE/ladder_point.py" --out "$res" --engine "$eng" --model "$model" --model-sha "$sha" --ctx "$ctx" \
    --prompt-tokens "$prompt" --gen "$GEN" --reps "$reps" --warmup "$WARMUP" --warmup-effective "$warm_eff" \
    --kv "$([ "$eng" = llamacpp ] && echo "$LLAMA_KV" || echo "$KV")" --kv-requested "$KV" \
    --threads "$THREADS" --batch "$UB" --ubatch "$UB" --backend "$BACKEND" \
    --cooldown "$COOLDOWN" --order "$order" --position "$pos" --build "$build" \
    --mi-args "$([ "$eng" = mininfer ] && echo "${MI_ARGS:-}")" --mi-env "$([ "$eng" = mininfer ] && echo "${MI_ENV:-}")" \
    --train-ctx "${train:-0}" --base "$base" --log "$log" ${GPU_ID:+--gpu-id "$GPU_ID"} \
    "${meas[@]}" "${cmds[@]}"
}

rotate() { # rotate the ENGINES list left by $1; prints a comma separated list
  local n=$1 arr=($ENGINES) out=() i len=${#arr[@]}
  for ((i = 0; i < len; i++)); do out+=("${arr[$(((i + n) % len))]}"); done
  local IFS=,; echo "${out[*]}"
}

for mt in $MODELS; do
  model="${mt%%:*}"; tok="${mt#*:}"; [ "$tok" = "$mt" ] && tok=""
  if [ "$DRY_RUN" != 1 ] && [ ! -f "$model" ]; then echo "missing $model"; continue; fi
  TRAIN_CTX="${TRAIN_CTX_FORCE:-}"
  if [ -z "$TRAIN_CTX" ] && [[ " $ENGINES " == *" mininfer "* ]] && [ -x "$MINIINFER" ]; then
    TRAIN_CTX=$("$MINIINFER" info --model "$model" 2>/dev/null |
      python3 -c "import json,sys; print(json.load(sys.stdin)['config']['train_ctx'])" 2>/dev/null || true)
  fi
  if [ "$DRY_RUN" != 1 ] && [[ " $ENGINES " == *" mininfer "* ]]; then
    # Prime once per model (s20's first point ran while kernels JIT-compiled: 44.7 ms/token
    # decode against 8 ms at the next point). Not measured, not recorded as a point.
    tokarg=(); [ -n "$tok" ] && tokarg=(--tokenizer "$tok")
    cooldown
    # shellcheck disable=SC2086
    python3 "$HERE/measured_run.py" --out "$OUT/.prime.meas.json" --log "$OUT/.prime_$(basename "$model" .gguf).log" "${MEAS_GPU[@]}" -- \
      "$MINIINFER" bench --model "$model" ${tokarg[@]+"${tokarg[@]}"} --backend "$BACKEND" --max-ctx 1024 \
      --kv-dtype "$KV" --prompt-tokens 512 --gen-tokens 8 --threads "$THREADS" ${MI_ARGS:-} --runs 1 --warmup 0 \
      --out "$OUT/.prime.json" || true
  fi
  ci=0
  for ctx in $CTXS; do
    order="$(rotate "$ci")"
    pos=0
    for eng in ${order//,/ }; do
      run_point "$eng" "$model" "$tok" "$ctx" "$ci" "$order" "$pos"
      pos=$((pos + 1))
    done
    ci=$((ci + 1))
  done
done
