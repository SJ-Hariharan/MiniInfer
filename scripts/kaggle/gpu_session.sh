#!/usr/bin/env bash
# One-command NVIDIA session for MiniInfer + KVCacheX on a fresh Linux GPU VM (Kaggle, Colab, any
# Ubuntu box with the CUDA toolkit). Run from a MiniInfer checkout:
#
#   bash scripts/kaggle/gpu_session.sh [--stages LIST] [--kvx-ref REF] [--out DIR]
#
# In a notebook cell, do not pipe this through a plain `grep`/`sed` (they buffer until the end);
# each stage prints progress lines while it runs, then its last 25 lines (and, if it failed, a
# digest of failure lines) when it ends. Stages have time limits (STAGE_LIMIT*, SESSION_BUDGET).
#
# Stages (default: all, in this order; each runs even if an earlier one failed):
#   env       GPU / driver / toolkit / CPU facts, source revisions
#   setup     rustup + pinned toolchain, CUDA link/run-time library paths, models
#   build     MiniInfer --features kvcachex-cuda (release)
#   test      MiniInfer CUDA tests, Q8_0 mode and CANDLE_DEQUANTIZE_ALL=1 mode (serial)
#   probe     decode host/device split: SmolLM2-360M (32 layers) and Llama-3.2-1B (16 layers),
#             several cache/attention variants (see "probe" below)
#   llamacpp  build llama.cpp (pinned tag) with CUDA, then scripts/fair_bench.py MiniInfer vs llama.cpp
#   nsys      Nsight Systems decode capture + per-kernel breakdown, only if `nsys` exists
#   kvx       KVCacheX scripts/run_gpu_validation.sh $KVX_VALIDATION (default --full) at --kvx-ref
#   nsysll    (not in the default list) llama.cpp decode kernel breakdown at depth by DIFFERENCE of two
#             nsys captures (`llama-bench -p 0 -n 1 -d CTX` and `-n 33`), grouped like the MiniInfer
#             table: NSYSLL_MODEL (default 8b), NSYSLL_CTX (32768), NSYSLL_KV (f16)
#   ncu       (not in the default list) Nsight Compute on a few launches (NCU_SKIP 200, 3 launches) of
#             MiniInfer's decode attention partition kernel, Candle's mul_mat_vec_q4_K/q6_K and
#             llama.cpp's decode attention + mul_mat_vec_q, 8B at NCU_CTX (default 32768); only if
#             `ncu` exists and the GPU counters are accessible
#   prefill   (not in the default list) nsys kernel summary of SmolLM2 prefill at
#             PREFILL_PROMPTS (default "1024 2048") tokens, with PREFILL_ENV for A/Bs
#   prefillab (not in the default list) E33 same-session A/B of the prefill softmax
#             (MININFER_CUDA_PREFILL_SOFTMAX=candle|fused; fused is the default), both models, PREFILLAB_ROUNDS rounds
#             (default 3) with the arm order reversed every round
#   flashab   (not in the default list) E34 same-session A/B of CUDA prefill attention with f16 KV
#             (MININFER_CUDA_PREFILL_ATTN=matmul|flash), both models, FLASHAB_PROMPTS (default
#             128,512,1024,2048,4096), FLASHAB_ROUNDS rounds (default 3), arm order reversed every
#             round; peak VRAM per arm sampled with nvidia-smi every 100 ms
#   decattnab (not in the default list) E36 same-session A/B of the decode attention kernel with f16
#             KV (MININFER_CUDA_DECODE_ATTN=scalar|vec), both models, DECATTNAB_PROMPTS (default
#             128,1024,2048,4096), 64 decoded tokens, DECATTNAB_ROUNDS rounds (default 3)
#   decsplitab (not in the default list) E53 decode attention grid A/B (bench --scenario
#             decode-split-ab, f16 KV): DECSPLIT_MODELS (default 8b 3b) at DECSPLIT_PROMPTS (default
#             4096,16384,32768,65536), arms DECSPLIT_ARMS (default tiles,auto,32,128), one prefill per
#             context, DECSPLIT_ROUNDS (default 3) rotated rounds, max-ctx DECSPLIT_MAXCTX (65664)
#   ladder    (not in the default list) E44 context/model ladder, MiniInfer vs llama.cpp, one process
#             per point, per-process GPU memory: LADDER_MODELS (default 1b 3b 8b) at LADDER_CTX
#             (default "4096 8192 16384 32768 65536 131072"); resumable (scripts/eng/longctx_ladder.sh);
#             fetches the 3B/8B Q4_K_M GGUFs and builds llama-bench if needed. Phase III protocol:
#             REPS (default 5) measured repetitions + WARMUP (1) per engine, engine order rotated per
#             context, COOLDOWN (20 s) between processes, equal work (see the script's header);
#             REPS_OVERRIDE="131072:3" lowers the repetitions of the longest points
#   passkey   (not in the default list) passkey retrieval (scripts/eval/passkey.py) with MiniInfer on
#             CUDA (E62): PASSKEY_MODELS (default 8b) x PASSKEY_KV (int8 f16) x PASSKEY_VARIANTS
#             (filler:distractors, default corpus:4) at PASSKEY_CTX (default 65536,131072; f16 only
#             up to PASSKEY_F16_MAX 65536), PASSKEY_DEPTHS (0.1,0.5,0.9), PASSKEY_SEEDS (2);
#             PASSKEY_LLAMA=1 adds llama.cpp on the same prompts (q8_0 KV for int8)
#   repctx    (not in the default list) repeated-context workloads, MiniInfer arms (no-reuse, lcp,
#             kvcachex) vs llama-server (np1, np4, np3-pinned = -np 3 --cache-ram 0 with id_slot pinned
#             per session, np1-ram = -np 1 --cache-ram 16384 -sps 0), same token files, ROUNDS (default 3)
#             rounds with the arm order rotated and COOLDOWN between arms; every request kept, summaries
#             for warmup=0 and warmup=1 (scripts/eng/repeated_context.py)
#   sharedpfx (not in the default list) E61 concurrent shared-prefix workload under one KV budget
#             (scripts/eng/shared_prefix.py): SHAREDPFX_SESSIONS (default 4,8,16) sessions sharing a
#             SHAREDPFX_PREFIX (8192) token prefix + 256 own + 128 generated, all submitted at t=0, model
#             SHAREDPFX_MODEL (default 8b), KV budget SHAREDPFX_BUDGET_TOKENS (default 49152 = 6 GiB of f16
#             KV on Llama-3.1-8B). MiniInfer `bench --scenario concurrent` arms kvcachex, kvcachex-noshare,
#             contiguous (one process per arm, exact-PID VRAM) vs llama-server np-fit (-np floor(T/S)),
#             kvu (-np N --kv-unified -c T) and kvu-ram (kvu + --cache-ram 16384); SHAREDPFX_ROUNDS (3)
#             rounds with the arm order rotated and COOLDOWN between processes; the distinct-prefix control
#             runs at SHAREDPFX_CONTROL (default: the largest session count; `none` to skip)
#   p3ab      (not in the default list) Phase III same-session A/Bs, P3AB_MODELS (default 8b 3b),
#             P3AB_ROUNDS (default 3) rounds after one priming run, arm order rotated per round:
#             int8pf  MININFER_CUDA_FLASH=v1|v2 with --kv-dtype int8 (E60) at P3AB_PF_PROMPTS
#                     (default 4096,16384,32768), 8 decoded tokens;
#             int8dec MININFER_CUDA_DECODE_INT8=off|on with --kv-dtype int8 (E59) at
#                     P3AB_DEC_PROMPTS (default 4096,32768), 64 decoded tokens;
#             gemvk   MININFER_CUDA_GEMV_K=candle|nw1|nw2|nw4 with f16 KV (E57) at P3AB_DEC_PROMPTS.
#             P3AB_PARTS (default "int8pf int8dec gemvk") selects parts. Summary: median and range
#             of the per-round medians per arm, and each arm's ratio to the first arm.
#   kvxbatch  (not in the default list) Phase IV: KVCacheX batched paged decode at --kvx-ref (default: the
#             Cargo.toml pin): the batch_gpu tests (batched vs single-sequence kernels, f32/f16/int8) and
#             kvx-batch-bench (attention part of a decode step, per-sequence vs batched, host cost included)
#   lcppl     (not in the default list) long-context perplexity and int8-vs-f16 token agreement on
#             a pinned public-domain book (War and Peace), 32K/64K/128K, plus llama.cpp perplexity at 32K
#   memab     (not in the default list) peak VRAM (nvidia-smi, 100 ms) and peak RSS per context
#             length, one process per (length, arm): scripts/eng/bench_mem_ab.sh at MEMAB_CTX
#             (default 512,2048,4096) for both models; MEMAB_ARMS (default "default=") is a list
#             of label=ENV=VALUE[,ENV=VALUE] arms on this build
#
# Every stage writes <out>/<stage>.log and <out>/<stage>.status (exit code). Nothing is skipped
# silently: a stage that cannot run records why. The final lines print a compact summary and write
# <out>.tgz; with EXPORT_PRINT=1 also its base64 (EXPORT-BEGIN/EXPORT-END) so results survive the VM.
# <out>/manifest.json (every file, size, sha256) is rewritten after every stage and before the archive.
# Result tables are printed whole in the final summary (no tail/head cuts).
set -uo pipefail

STAGES="env setup build test probe llamacpp nsys kvx"
# KVCacheX revision for the kvx/kvxbatch stages: by default the SAME commit MiniInfer's Cargo.toml pins
# (Phase IV audit: the old default, kvx/release-v0.2, was not what the MiniInfer build linked).
KVX_REF="$(grep -m1 -o 'KVCacheX", rev = "[0-9a-f]*"' "$(dirname "$0")/../../Cargo.toml" | grep -o '[0-9a-f]\{40\}')"
KVX_REF="${KVX_REF:-kvx/release-v0.2}"
LLAMA_TAG="${LLAMA_TAG:-b12918}"  # Phase IV: LLAMA_TAG=b13552 (contains #32358, #33562) for the current-llama.cpp arm
OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --stages) STAGES="${2//,/ }"; shift ;;
    --kvx-ref) KVX_REF="$2"; shift ;;
    --llama-tag) LLAMA_TAG="$2"; shift ;;
    --out) OUT="$2"; shift ;;
    -h|--help) sed -n '2,40p' "$0"; exit 0 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done

# One GPU for every engine and test (2026-12-12). On a two-GPU VM (Kaggle "T4 x2") llama.cpp
# otherwise splits the model over both GPUs (layer split, pipelined prefill) while MiniInfer uses
# one; set CUDA_VISIBLE_DEVICES yourself to override, `all` to unset it.
if [ "${CUDA_VISIBLE_DEVICES:-}" = all ]; then unset CUDA_VISIBLE_DEVICES; else export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"; fi

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
WORK="${WORK:-$(dirname "$ROOT")}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="${OUT:-$WORK/gpu-session-$STAMP}"
mkdir -p "$OUT"
export CARGO_TERM_COLOR=never
export PATH="$HOME/.cargo/bin:$PATH"
TD="$ROOT/target/cuda"
BIN="${MI_BIN:-$TD/release/mininfer}"
SMOL="models/smollm2-360m-instruct-q8_0.gguf"
LLAMA1B="models/Llama-3.2-1B-Instruct-Q8_0.gguf"
LLAMA3B="models/Llama-3.2-3B-Instruct-Q4_K_M.gguf"
LLAMA8B="models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"

# Stage time limits (2026-12-16, after s21/s22 each hung for 9-10 h in the kvx stage and lost
# their output to a cancel). A stage runs in the background; past its limit its whole
# process tree is stopped (SIGTERM, SIGKILL 30 s later), it is recorded as exit 124, and the
# session moves on. STAGE_LIMIT_<stage> sets one stage's limit in seconds, STAGE_LIMIT every
# stage's default. SESSION_BUDGET (default 39600 s = 11 h, under Kaggle's 12 h) bounds the whole
# session: no stage may run past it minus 10 minutes, and stages that would start with less than
# 10 minutes left are recorded as skipped, so the run always ends and saves its output.
SESSION_T0=$(date +%s)
SESSION_BUDGET="${SESSION_BUDGET:-39600}"
stage_limit() {
  local v="STAGE_LIMIT_$1" d left
  case "$1" in
    ladder|kvxladder|int8ladder|repctx|passkey|sharedpfx|lcppl) d=14400 ;;
    build|setup|flash2ab|kvx) d=3600 ;;
    *) d=5400 ;;
  esac
  d="${!v:-${STAGE_LIMIT:-$d}}"
  left=$(budget_left)
  [ "$left" -lt "$d" ] && d=$left
  echo "$d"
}
budget_left() { echo $(( SESSION_T0 + SESSION_BUDGET - 600 - $(date +%s) )); }
kill_tree() { # pid signal: children first, so none is re-parented before it is signalled
  local c
  for c in $(pgrep -P "$1" 2>/dev/null); do kill_tree "$c" "$2"; done
  kill "-$2" "$1" 2>/dev/null
}
# Lines a notebook log shows live while a stage runs; <out>/<stage>.log has everything.
progress() {
  grep --line-buffered -E '^(==>|    (ok|FAILED|TIMED OUT) |STATUS|---|wrote |test result|running [0-9]+ test|step )|\.\.\. FAILED$|panicked at|^error' || true
}
stage() { # name, function
  local name=$1 fn=$2 t0 rc pid lim timed_out=0
  lim=$(stage_limit "$name")
  t0=$(date +%s)
  if [ "$(budget_left)" -lt 600 ]; then
    echo "skipped: session budget (${SESSION_BUDGET}s) nearly used" > "$OUT/$name.log"
    echo "125 0s skipped (session budget)" > "$OUT/$name.status"
    echo "=== stage $name SKIPPED: session budget nearly used"
    return
  fi
  echo "=== stage $name ($(date -u +%H:%M:%S), limit ${lim}s)"
  ( set -o pipefail; "$fn" 2>&1 | tee "$OUT/$name.log" | progress ) &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    if [ $(( $(date +%s) - t0 )) -ge "$lim" ]; then
      timed_out=1
      echo "=== stage $name TIMEOUT: limit ${lim}s reached; stopping it"
      echo "TIMED OUT: stage $name stopped at its ${lim}s limit" >> "$OUT/$name.log"
      kill_tree "$pid" TERM
      sleep 30
      kill_tree "$pid" KILL
      break
    fi
    sleep 5
  done
  wait "$pid"
  rc=$?
  [ "$timed_out" = 1 ] && rc=124
  echo "$rc $(( $(date +%s) - t0 ))s" > "$OUT/$name.status"
  python3 scripts/eng/manifest.py "$OUT" >/dev/null 2>&1 || echo "manifest.json: not written"
  echo "--- $name: last lines"
  tail -n 25 "$OUT/$name.log"
  if [ "$rc" != 0 ]; then
    echo "--- $name: failure digest"
    # A Rust panic's message is on the line after "panicked at"; print it too (cut to 300 chars).
    grep -n -A1 -E 'FAILED|TIMED OUT|panicked at|^error|STATUS: FAIL|out of memory|Killed' "$OUT/$name.log" \
      | grep -v -E '^[0-9]+-(test |$)' | cut -c1-300 | head -n 60
  fi
  echo "=== stage $name exit $rc after $(( $(date +%s) - t0 ))s"
}

cuda_env() {
  local d
  # Kaggle: /usr/local/nvidia/lib64; Colab: /usr/lib64-nvidia; plain Ubuntu: /usr/lib/x86_64-linux-gnu.
  for d in /usr/local/cuda/compat /usr/local/cuda/lib64/stubs /usr/local/nvidia/lib64 /usr/lib64-nvidia /usr/lib/x86_64-linux-gnu; do
    [ -e "$d/libcuda.so" ] && { export LIBRARY_PATH="$d${LIBRARY_PATH:+:$LIBRARY_PATH}"; break; }
  done
  for d in /usr/local/nvidia/lib64 /usr/lib64-nvidia /usr/lib/x86_64-linux-gnu; do
    [ -e "$d/libcuda.so.1" ] && { export LD_LIBRARY_PATH="$d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; break; }
  done
  [ -d /usr/local/cuda/bin ] && export PATH="/usr/local/cuda/bin:$PATH"
  [ -d /usr/local/cuda/lib64 ] && export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:/usr/local/cuda/lib64"
  CUDA_COMPUTE_CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')"
  export CUDA_COMPUTE_CAP
}

s_env() {
  nvidia-smi
  nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.total,clocks.max.sm,clocks.max.mem --format=csv
  # Clock/power state at session start (the ladder and A/B stages run warm, after the build).
  nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.limit,power.draw,temperature.gpu,pstate,persistence_mode --format=csv
  if [ -d /kaggle ]; then echo "platform=kaggle"; elif [ -d /content ]; then echo "platform=colab"; else echo "platform=other"; fi
  echo "session_budget_s=$SESSION_BUDGET"
  nvcc --version || /usr/local/cuda/bin/nvcc --version
  lscpu | sed -n '1,20p'; free -g; df -h "$WORK" | tail -1
  echo "mininfer $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
  grep -A2 'name = "kvcachex"' Cargo.lock | head -3
}

s_setup() {
  if ! command -v rustup >/dev/null; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o /tmp/rustup-init.sh &&
      sh /tmp/rustup-init.sh -y --profile minimal --default-toolchain none || return 1
  fi
  rustup toolchain install || rustup show || return 1
  rustc --version; cargo --version
  ./scripts/fetch_model.sh || return 1
  ./scripts/fetch_model.sh llama32 || echo "llama32 fetch failed (probe will skip that model)"
  echo "LIBRARY_PATH=$LIBRARY_PATH"; echo "LD_LIBRARY_PATH=$LD_LIBRARY_PATH"; echo "CUDA_COMPUTE_CAP=$CUDA_COMPUTE_CAP"
}

s_build() {
  cargo build --release --locked --features kvcachex-cuda --target-dir "$TD" || return 1
  cargo test --release --locked --features kvcachex-cuda --target-dir "$TD" --no-run || return 1
  ldd "$BIN" | grep -i cuda
}

s_test() {
  local rc=0
  # E57's end-to-end k-quant GEMV test needs a Q4_K_M model (SmolLM2's only exercises the fallback).
  if [ -z "${MININFER_KQ_MODEL:-}" ] && ./scripts/fetch_model.sh llama32-3b; then export MININFER_KQ_MODEL="$LLAMA3B"; fi
  [ -n "${MININFER_KQ_MODEL:-}" ] || echo "no Q4_K_M model: failures of cuda_kquant_gemv_* below say nothing about the kernels"
  echo "MININFER_KQ_MODEL=${MININFER_KQ_MODEL:-unset}"
  for mode in 0 1; do
    echo "--- CANDLE_DEQUANTIZE_ALL=$mode"
    CANDLE_DEQUANTIZE_ALL=$mode cargo test --release --locked --features kvcachex-cuda --target-dir "$TD" \
      --test cuda -- --include-ignored --test-threads=1 || rc=1
    CANDLE_DEQUANTIZE_ALL=$mode MININFER_KVX_ATTN=reference cargo test --release --locked --features kvcachex-cuda \
      --target-dir "$TD" --test cuda -- --include-ignored --test-threads=1 kvcachex || rc=1
  done
  echo "--- env switches (E36/E37 parsers, CUDA build)"
  cargo test --release --locked --features kvcachex-cuda --target-dir "$TD" --test env_switches || rc=1
  return $rc
}

# dbg (Phase IV, s29 follow-up): (a) the batched KVCacheX test alone in each weight/attention mode,
# under a timeout, with GPU memory sampled and every thread's stack dumped by gdb if it is still
# running at DBG_TIMEOUT (s29: one invocation hung 1.5 h with no output); (b) with
# CANDLE_DEQUANTIZE_ALL=1, every tests/cuda.rs test in its OWN process with peak device memory, to
# find what fills the T4 (s29: the k-quant test and the batched test failed with OOM in that mode).
dbg_run() { # label timeout cmd... : runs cmd, samples memory, dumps stacks on timeout
  local label=$1 lim=$2; shift 2
  local D="$OUT/dbg" log="$OUT/dbg/$label.log" t=0 pid tp
  mkdir -p "$D"
  "$@" > "$log" 2>&1 & pid=$!
  while kill -0 "$pid" 2>/dev/null && [ "$t" -lt "$lim" ]; do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 >> "$D/$label.mem" 2>/dev/null
    sleep 5; t=$((t + 5))
  done
  if kill -0 "$pid" 2>/dev/null; then
    echo "$label: still running after ${lim}s: stacks -> dbg/$label.bt"
    for tp in $(pgrep -f 'deps/cuda-[0-9a-f]*'); do
      echo "=== pid $tp: $(tr '\0' ' ' < /proc/$tp/cmdline | cut -c1-200)" >> "$D/$label.bt"
      timeout 120 gdb -batch -p "$tp" -ex "thread apply all bt 30" >> "$D/$label.bt" 2>&1
    done
    nvidia-smi >> "$D/$label.bt" 2>&1
    pkill -f 'deps/cuda-[0-9a-f]*'; kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    echo "TIMEOUT" >> "$log"; return 124
  fi
  wait "$pid"; local rc=$?
  echo "$label: exit $rc, peak MiB $(sort -n "$D/$label.mem" 2>/dev/null | tail -n 1)"
  return $rc
}
s_dbg() {
  local rc=0 spec mode attn t lim="${DBG_TIMEOUT:-900}" T="kvx::cuda_kvcachex_batched_decode_matches_per_sequence"
  command -v gdb >/dev/null || { apt-get install -y -qq gdb > /dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq gdb) > /dev/null 2>&1; }
  command -v gdb >/dev/null || echo "gdb unavailable: no stack dumps"
  if [ -z "${MININFER_KQ_MODEL:-}" ] && ./scripts/fetch_model.sh llama32-3b; then export MININFER_KQ_MODEL="$LLAMA3B"; fi
  cargo test --release --locked --features kvcachex-cuda --target-dir "$TD" --test cuda --no-run > "$OUT/dbg_build.log" 2>&1 || { tail -n 20 "$OUT/dbg_build.log"; return 1; }
  for spec in ${DBG_SPECS:-1:default 1:reference 0:default 0:reference}; do
    mode=${spec%%:*}; attn=${spec#*:}
    dbg_run "batched_m${mode}_${attn}" "$lim" env CANDLE_DEQUANTIZE_ALL="$mode" RUST_BACKTRACE=1 \
      $([ "$attn" = reference ] && echo MININFER_KVX_ATTN=reference) \
      cargo test --release --locked --features kvcachex-cuda --target-dir "$TD" --test cuda -- \
      --include-ignored --exact "$T" --nocapture --test-threads=1 || rc=1
    tail -n 4 "$OUT/dbg/batched_m${mode}_${attn}.log"
  done
  if [ "${DBG_MEM:-1}" = 1 ]; then
    for t in $(CANDLE_DEQUANTIZE_ALL=1 cargo test --release --locked --features kvcachex-cuda --target-dir "$TD" \
               --test cuda -- --include-ignored --list 2>/dev/null | sed -n 's/: test$//p'); do
      dbg_run "m1_$(echo "$t" | tr ':' '_')" "$lim" env CANDLE_DEQUANTIZE_ALL=1 \
        cargo test --release --locked --features kvcachex-cuda --target-dir "$TD" --test cuda -- \
        --include-ignored --exact "$t" --test-threads=1 || rc=1
    done
  fi
  return $rc
}

# probe: decode host/device split. decode_forward_ms ~= decode_ms means the host (graph
# construction, launches, allocation) is the bottleneck; Llama-3.2-1B has half the layers of
# SmolLM2-360M but 3x the weights, so a launch-bound engine decodes the 1B model FASTER.
probe_one() { # label model cache kv_dtype [env...]; PROBE_FILTER=<regex> runs matching labels only
  local label=$1 model=$2 cache=$3 kv=$4; shift 4
  [[ -n "${PROBE_FILTER:-}" && ! "$label" =~ $PROBE_FILTER ]] && return 0
  env "$@" "$BIN" bench --backend cuda --model "$model" --tokenizer "$(tok_for "$model")" \
    --cache "$cache" --kv-dtype "$kv" --prompt-tokens 128,1024 --gen-tokens 64 --runs 3 --warmup 1 \
    --label "$label" --out "$OUT/probe_$label.json" | tail -n 3
}
tok_for() { case "$1" in *Llama-3.*|*llama-3.*) echo models/llama-3.2-tokenizer.json ;; *) echo models/tokenizer.json ;; esac; }
model_path() { case "$1" in 1b) echo "$LLAMA1B" ;; 3b) echo "$LLAMA3B" ;; 8b) echo "$LLAMA8B" ;; smol) echo "$SMOL" ;; *) echo "$1" ;; esac; }
s_probe() {
  # KVCacheX CUDA storage is f32-only, so the paged arms are compared with contig_f32kv.
  # Since 2026-12-09 CUDA defaults to the graph decode with fused projections, so every arm
  # but *_default pins both switches; *_default is what a user gets (f32 KV is the CLI default).
  local O="MININFER_CUDA_DECODE=off" U="MININFER_FUSED_PROJ=0" G="MININFER_CUDA_DECODE=graph"
  probe_one smol_default "$SMOL" contiguous f32
  probe_one smol_contig "$SMOL" contiguous f16 $O $U
  probe_one smol_contig_f32kv "$SMOL" contiguous f32 $O $U
  probe_one smol_paged "$SMOL" kvcachex f32 $U MININFER_KVX_ATTN=reference
  probe_one smol_paged_splitk "$SMOL" kvcachex f32 $U MININFER_KVX_ATTN=splitk
  probe_one smol_contig_fused "$SMOL" contiguous f16 $O MININFER_FUSED_PROJ=1
  probe_one smol_contig_f32w "$SMOL" contiguous f16 $O $U CANDLE_DEQUANTIZE_ALL=1
  probe_one smol_contig_eager "$SMOL" contiguous f16 $U MININFER_CUDA_DECODE=eager
  probe_one smol_contig_graph "$SMOL" contiguous f16 $U $G
  probe_one smol_contig_graph_f32kv "$SMOL" contiguous f32 $U $G
  probe_one smol_contig_graph_cnorm "$SMOL" contiguous f16 $U $G MININFER_CUDA_DECODE_NORM=candle
  probe_one smol_contig_graph_fused "$SMOL" contiguous f16 $G MININFER_FUSED_PROJ=1
  # E32 GEMV A/B (same session, defaults otherwise). GEMV_ARMS (default "candle q8r"; s8 also ran
  # q8 = Candle's blocks in place) over GEMV_ROUNDS rounds; the arm order reverses every round so a
  # drift over the session cannot favour one arm.
  local r g order
  for r in $(seq 1 "${GEMV_ROUNDS:-3}"); do
    order="${GEMV_ARMS:-candle q8r}"
    [ $((r % 2)) -eq 0 ] && order="$(echo $order | tr ' ' '\n' | tac | tr '\n' ' ')"
    for g in $order; do probe_one smol_gemv_${g}_r$r "$SMOL" contiguous f32 MININFER_CUDA_GEMV=$g; done
    if [ -f "$LLAMA1B" ]; then
      for g in $order; do probe_one llama1b_gemv_${g}_r$r "$LLAMA1B" contiguous f32 MININFER_CUDA_GEMV=$g; done
    fi
  done
  if [ -f "$LLAMA1B" ]; then
    probe_one llama1b_default "$LLAMA1B" contiguous f32
    probe_one llama1b_contig "$LLAMA1B" contiguous f16 $O $U
    probe_one llama1b_contig_f32kv "$LLAMA1B" contiguous f32 $O $U
    probe_one llama1b_paged "$LLAMA1B" kvcachex f32 $U MININFER_KVX_ATTN=reference
    probe_one llama1b_paged_splitk "$LLAMA1B" kvcachex f32 $U MININFER_KVX_ATTN=splitk
    probe_one llama1b_contig_eager "$LLAMA1B" contiguous f16 $U MININFER_CUDA_DECODE=eager
    probe_one llama1b_contig_graph "$LLAMA1B" contiguous f16 $U $G
    probe_one llama1b_contig_graph_f32kv "$LLAMA1B" contiguous f32 $U $G
    probe_one llama1b_contig_graph_fused "$LLAMA1B" contiguous f16 $G MININFER_FUSED_PROJ=1
  fi
  python3 - "$OUT" <<'EOF'
import json, glob, os, statistics, sys
print(f"{'label':22} {'ctx':>5} {'decode tok/s':>12} {'min-max':>13} {'host fwd %':>10} {'prefill tok/s':>13}")
for f in sorted(glob.glob(os.path.join(sys.argv[1], "probe_*.json"))):
    d = json.load(open(f))
    for c in d.get("cases", []):
        runs = c.get("runs", [])
        if not runs: continue
        host = statistics.median(r["decode_forward_ms"] / r["decode_ms"] for r in runs if r["decode_ms"] > 0)
        dt = c['decode_tok_s']
        print(f"{os.path.basename(f)[6:-5]:22} {c['prompt_tokens']:>5} {dt['median']:>12.1f} "
              f"{dt['min']:>6.1f}-{dt['max']:<6.1f} {100*host:>9.0f}% {c['prefill_tok_s']['median']:>13.0f}")
EOF
}

build_llamacpp() {
  local L="$WORK/llama.cpp"
  if [ ! -x "$L/build/bin/llama-bench" ]; then
    rm -rf "$L"
    git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$L" || return 1
    # Kaggle's CUDA 13 image: CMake's FindCUDAToolkit does not find libcuda, so the
    # CUDA::cuda_driver target ggml-cuda links is missing. Point it at the stub or the driver.
    # On Kaggle the driver's libcuda is in /usr/local/nvidia/lib64 (on LD_LIBRARY_PATH; the
    # toolkit's compat/ copy is an older driver version, so it is not used).
    local drv="" dir
    for dir in ${LD_LIBRARY_PATH//:/ } /usr/local/nvidia/lib64 /usr/lib/x86_64-linux-gnu; do
      case "$dir" in *compat*) continue ;; esac
      [ -e "$dir/libcuda.so" ] && { drv="$dir/libcuda.so"; break; }
    done
    [ -n "$drv" ] || drv=$(ls "${CUDA_HOME:-/usr/local/cuda}"/lib64/stubs/libcuda.so \
      "${CUDA_HOME:-/usr/local/cuda}"/targets/*/lib/stubs/libcuda.so 2>/dev/null | head -n 1)
    echo "libcuda for CMake: ${drv:-not found}"
    cmake -S "$L" -B "$L/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$CUDA_COMPUTE_CAP" \
      ${drv:+-DCUDA_cuda_driver_LIBRARY="$drv"} -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release || return 1
    cmake --build "$L/build" --target llama-bench -j "$(nproc)" || return 1
  fi
}
s_llamacpp() {
  local L="$WORK/llama.cpp"
  build_llamacpp || return 1
  (cd "$L" && git rev-parse HEAD)
  python3 scripts/fair_bench.py --env "kaggle_cuda_$STAMP" --engine "mininfer:cuda:$BIN" \
    --engine "llamacpp:cuda:$L/build/bin/llama-bench" --prompts 128,512,1024,2048 --gen 64 \
    --runs 3 --rounds 2 --cooldown 5 || return 1
  cp -r "results/raw/kaggle_cuda_$STAMP" "$OUT/fair_bench" 2>/dev/null
  [ -f "$LLAMA1B" ] && python3 scripts/fair_bench.py --env "kaggle_cuda_llama1b_$STAMP" \
    --model "$LLAMA1B" --tokenizer models/llama-3.2-tokenizer.json \
    --engine "mininfer:cuda:$BIN" --engine "llamacpp:cuda:$L/build/bin/llama-bench" \
    --prompts 128,1024 --gen 64 --runs 3 --rounds 1 --cooldown 5 &&
    cp -r "results/raw/kaggle_cuda_llama1b_$STAMP" "$OUT/fair_bench_llama1b"
  return 0
}

s_nsys() {
  local N
  N="$(command -v nsys || ls /usr/local/cuda/bin/nsys /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | head -1)"
  if [ -z "$N" ]; then echo "nsys not available on this VM: no kernel breakdown"; return 3; fi
  # The default (graph decode, fused projections) is profiled; NSYS_ENV="MININFER_CUDA_DECODE=off"
  # profiles the ordinary path. Graph nodes are traced per kernel. NSYS_PROMPT (default 512) sets
  # the context the 64 decoded tokens start from; NSYS_ARGS adds bench flags (e.g. --kv-dtype f16);
  # NSYS_MODEL (smol|1b|3b|8b|path, default smol) and NSYS_MAXCTX pick the model and cache size.
  # s23 ran nsys before any stage had downloaded the 8B model; fetch what NSYS_MODEL names.
  case "${NSYS_MODEL:-smol}" in
    1b) ./scripts/fetch_model.sh llama32 || return 1 ;;
    3b) ./scripts/fetch_model.sh llama32-3b || return 1 ;;
    8b) ./scripts/fetch_model.sh llama31-8b || return 1 ;;
  esac
  # Phase IV (B5): NSYS_PROMPTS="4096 32768" profiles several depths in ONE session (same clocks and
  # power state), each to decode_<prompt>.*; a single NSYS_PROMPT keeps the old names (decode.*).
  local pr o rc=0 smi=""
  for pr in ${NSYS_PROMPTS:-${NSYS_PROMPT:-512}}; do
    o="$OUT/decode"; [ -n "${NSYS_PROMPTS:-}" ] && o="$OUT/decode_$pr"
    command -v nvidia-smi >/dev/null && { nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_throttle_reasons.active \
      --format=csv -lms 500 > "$o.smi.csv" 2>/dev/null & smi=$!; }
    env ${NSYS_ENV:-} "$N" profile -t cuda --cuda-graph-trace=node --export=sqlite -o "$o" -f true \
      "$BIN" bench --backend cuda \
      --model "$(model_path "${NSYS_MODEL:-smol}")" --tokenizer "$(tok_for "$(model_path "${NSYS_MODEL:-smol}")")" \
      --prompt-tokens "$pr" --gen-tokens 64 --runs 1 \
      --warmup 1 --max-ctx "${NSYS_MAXCTX:-$(( pr + 128 > 4096 ? pr + 128 : 4096 ))}" ${NSYS_ARGS:-} || rc=1
    [ -n "$smi" ] && { kill "$smi" 2>/dev/null; wait "$smi" 2>/dev/null; smi=""; }
    # --warmup 1 = the capture's `bench --warmup 1`: that request's decode steps are left out (audit s1).
    python3 scripts/eng/nsys_decode_breakdown.py "$o.sqlite" --gen-tokens 64 --runs 2 --warmup 1 \
      --json "${o/decode/nsys_breakdown}.json" || rc=1
    rm -f "$o.nsys-rep"
  done
  return $rc
}

find_nsys() { command -v nsys || ls /usr/local/cuda/bin/nsys /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | head -1; }
find_ncu() { command -v ncu || ls /usr/local/cuda/bin/ncu /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | head -1; }
fetch_for() { # model key: make sure its GGUF exists
  case "$1" in
    1b) ./scripts/fetch_model.sh llama32 ;; 3b) ./scripts/fetch_model.sh llama32-3b ;; 8b) ./scripts/fetch_model.sh llama31-8b ;; *) true ;;
  esac
}

# nsysll: llama.cpp decode kernel breakdown at depth by difference (scripts/eng/nsys_llamacpp_decode.py).
# Two captures with the same flags as the ladder: `llama-bench -p 0 -n 1 -d CTX -r 1` and `-n 33`; the
# kernel time of the extra 32 decode steps is the difference, per kernel name.
s_nsysll() {
  local N L="$WORK/llama.cpp" m="${NSYSLL_MODEL:-8b}" ctx="${NSYSLL_CTX:-32768}" kv="${NSYSLL_KV:-f16}" model n
  N="$(find_nsys)"
  if [ -z "$N" ]; then echo "nsys not available on this VM: no kernel breakdown"; return 3; fi
  fetch_for "$m" || return 1
  build_llamacpp || return 1
  model="$(model_path "$m")"
  for n in 1 33; do
    echo "==> nsys llama-bench -p 0 -n $n -d $ctx ($m, KV $kv)"
    "$N" profile -t cuda --cuda-graph-trace=node --export=sqlite -o "$OUT/nsysll_n$n" -f true \
      "$L/build/bin/llama-bench" -m "$model" -p 0 -n "$n" -d "$ctx" -r 1 -ngl 99 -fa 1 -ctk "$kv" -ctv "$kv" \
      -b 512 -ub 512 -t "$(nproc)" -o json >"$OUT/nsysll_n$n.llama.json" || return 1
    rm -f "$OUT/nsysll_n$n.nsys-rep"
  done
  python3 scripts/eng/nsys_llamacpp_decode.py --short "$OUT/nsysll_n1.sqlite" --long "$OUT/nsysll_n33.sqlite" \
    --steps 32 --bench-long "$OUT/nsysll_n33.llama.json" --json "$OUT/nsysll_breakdown.json" \
    --label "llama.cpp $(basename "$model" .gguf) ctx $ctx KV $kv" | tee "$OUT/nsysll_table.txt"
}

# ncu: Nsight Compute on a FEW launches of the hot decode kernels (8B at NCU_CTX). ncu replays each
# profiled kernel, so MiniInfer runs with MININFER_CUDA_DECODE=eager (src/cuda_decode/mod.rs: off |
# eager | graph): the same device-resident kernels (mi_attn_part*, ...), launched one by one instead
# of from a CUDA graph; `off` would be the ordinary Candle path, which has no mi_attn_part. Kernels
# that do not match the regex are not profiled and run at normal speed.
# llama.cpp: on sm_75 f16 GQA decode runs the MMA flash-attention kernel (the vec kernel only for
# quantized K/V; research-upstream.md section 1.1), and the depth prefill launches the same kernel
# family ((ctx / 512) * n_layer launches, possibly twice with llama-bench's warmup). So attention
# is profiled with a skip past two full depth prefills and enough decode tokens (-n 160) that the
# skip lands in the decode either way; GEMV (mul_mat_vec_q*, decode only) with the plain skip.
# NCU_LLAMA_ATTN_REGEX / NCU_LLAMA_ATTN_SKIP / NCU_LLAMA_GEMV_REGEX override.
s_ncu() {
  local C D="$OUT/ncu" ctx="${NCU_CTX:-32768}" skip="${NCU_SKIP:-200}" L="$WORK/llama.cpp" p tok rc=0
  C="$(find_ncu)"
  if [ -z "$C" ]; then echo "ncu not available on this VM: no kernel counters"; return 3; fi
  mkdir -p "$D"
  fetch_for 8b || return 1
  p="$(model_path 8b)"; tok="$(tok_for "$p")"
  local la="${NCU_LLAMA_ATTN_REGEX:-flash_attn}" lg="${NCU_LLAMA_GEMV_REGEX:-mul_mat_vec_q}"
  local lskip="${NCU_LLAMA_ATTN_SKIP:-$((2 * (ctx / 512) * 32 + 200))}"
  build_llamacpp || echo "llama.cpp build failed: ncu profiles MiniInfer only"
  ncu_one() { # label regex skip -- command...
    local label=$1 rx=$2 sk=$3; shift 4
    echo "==> ncu $label: /$rx/, skip $sk, 3 launches"
    "$C" -f --kernel-name "regex:$rx" --launch-skip "$sk" --launch-count 3 \
      --section SpeedOfLight --section Occupancy --section LaunchStats --section MemoryWorkloadAnalysis \
      --section WarpStateStats --metrics 'regex:smsp__average_warps_issue_stalled_.*_per_issue_active.*' \
      --csv --page details --log-file "$D/$label.csv" "$@" >"$D/$label.app.log" 2>&1
    local r=$?
    if [ $r != 0 ] || ! grep -q '^"ID"' "$D/$label.csv" 2>/dev/null; then
      echo "ncu $label: no profile (exit $r): $(grep -h -m1 -E 'ERR_NVGPUCTRPERM|Error|error' "$D/$label.csv" "$D/$label.app.log" 2>/dev/null | head -1)"
      return 1
    fi
  }
  ncu_one mininfer_attn 'mi_attn_part' "$skip" -- env MININFER_CUDA_DECODE=eager "$BIN" bench --backend cuda \
    --model "$p" --tokenizer "$tok" --prompt-tokens "$ctx" --gen-tokens 16 --runs 1 --warmup 0 \
    --max-ctx $((ctx + 128)) --kv-dtype f16 || rc=1
  ncu_one candle_gemv 'mul_mat_vec_q4_K|mul_mat_vec_q6_K' "$skip" -- env MININFER_CUDA_DECODE=eager "$BIN" bench \
    --backend cuda --model "$p" --tokenizer "$tok" --prompt-tokens "$ctx" --gen-tokens 16 --runs 1 --warmup 0 \
    --max-ctx $((ctx + 128)) --kv-dtype f16 || rc=1
  if [ -x "$L/build/bin/llama-bench" ]; then
    ncu_one llamacpp_attn "$la" "$lskip" -- "$L/build/bin/llama-bench" -m "$p" -p 0 -n 160 -d "$ctx" -r 1 \
      -ngl 99 -fa 1 -ctk f16 -ctv f16 -b 512 -ub 512 -t "$(nproc)" || rc=1
    ncu_one llamacpp_gemv "$lg" "$skip" -- "$L/build/bin/llama-bench" -m "$p" -p 0 -n 16 -d "$ctx" -r 1 \
      -ngl 99 -fa 1 -ctk f16 -ctv f16 -b 512 -ub 512 -t "$(nproc)" || rc=1
    # The quantized-K/V decode kernel (vec), for the int8-vs-q8_0 comparison.
    ncu_one llamacpp_attn_q8 "flash_attn_ext_vec" "$skip" -- "$L/build/bin/llama-bench" -m "$p" -p 0 -n 16 -d "$ctx" \
      -r 1 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -b 512 -ub 512 -t "$(nproc)" || rc=1
  fi
  local specs=() f
  for f in mininfer_attn candle_gemv llamacpp_attn llamacpp_gemv llamacpp_attn_q8; do [ -s "$D/$f.csv" ] && specs+=("$f=$D/$f.csv"); done
  [ "${#specs[@]}" -gt 0 ] || { echo "ncu produced no usable CSV (GPU counters usually need root or a driver option on shared VMs)"; return 3; }
  python3 scripts/eng/ncu_summary.py "${specs[@]}" --json "$D/summary.json" | tee "$OUT/ncu_table.txt"
  return $rc
}

# prefill: where long-prompt CUDA prefill time goes (E33). One request per prompt length with 2
# generated tokens, profiled by nsys; `nsys stats` sums GPU time per kernel over the capture.
s_prefill() {
  local N p
  N="$(command -v nsys || ls /usr/local/cuda/bin/nsys /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | head -1)"
  if [ -z "$N" ]; then echo "nsys not available on this VM"; return 3; fi
  for p in ${PREFILL_PROMPTS:-1024 2048}; do
    echo "--- prefill $p tokens (${PREFILL_ENV:-defaults})"
    env ${PREFILL_ENV:-} "$N" profile -t cuda --export=sqlite -o "$OUT/prefill_$p" -f true \
      "$BIN" bench --backend cuda --model "$SMOL" --tokenizer models/tokenizer.json \
      --prompt-tokens "$p" --gen-tokens 2 --runs 1 --warmup 1 --max-ctx 4096 ${PREFILL_ARGS:-} | tail -n 2 || return 1
    "$N" stats -q -r cuda_gpu_kern_sum -f csv "$OUT/prefill_$p.sqlite" 2>/dev/null | python3 -c '
import csv, sys
rows = [r for r in csv.reader(sys.stdin) if len(r) > 8]
hdr, rows = rows[0], rows[1:]
ti, ni, nm = hdr.index("Total Time (ns)"), hdr.index("Instances"), hdr.index("Name")
tot = sum(float(r[ti]) for r in rows)
print(f"total GPU kernel time {tot/1e6:.1f} ms over 2 requests")
for r in rows[:14]:
    print(f"{float(r[ti])/tot*100:5.1f}% {float(r[ti])/1e6:8.2f} ms {int(r[ni]):6d}x {r[nm][:70]}")'
    rm -f "$OUT/prefill_$p.nsys-rep" "$OUT/prefill_$p.sqlite"
  done
}

# prefillab: E33 A/B. Defaults otherwise (contiguous f32 KV, 512-token prefill chunks).
s_prefillab() {
  local r a order m n
  for r in $(seq 1 "${PREFILLAB_ROUNDS:-3}"); do
    order="candle fused"; [ $((r % 2)) -eq 0 ] && order="fused candle"
    for m in "$SMOL" "$LLAMA1B"; do
      [ -f "$m" ] || continue
      n="$(basename "$m" .gguf | cut -c1-12)"
      for a in $order; do
        MININFER_CUDA_PREFILL_SOFTMAX=$a "$BIN" bench --backend cuda --model "$m" --tokenizer "$(tok_for "$m")" \
          --prompt-tokens 128,512,1024,2048 --gen-tokens 16 --runs 3 --warmup 1 --max-ctx 4096 \
          --label "pab_${n}_${a}_r$r" --out "$OUT/pab_${n}_${a}_r$r.json" | tail -n 1 || return 1
      done
    done
  done
  python3 - "$OUT" <<'EOF'
import json, glob, os, sys
print(f"{'label':34} {'ctx':>5} {'prefill tok/s':>13} {'min-max':>15} {'TTFT ms':>8} {'decode':>7}")
for f in sorted(glob.glob(os.path.join(sys.argv[1], "pab_*.json"))):
    for c in json.load(open(f)).get("cases", []):
        p = c["prefill_tok_s"]
        print(f"{os.path.basename(f)[4:-5]:34} {c['prompt_tokens']:>5} {p['median']:>13.0f} "
              f"{p['min']:>7.0f}-{p['max']:<7.0f} {c['ttft_ms']['median']:>8.1f} {c['decode_tok_s']['median']:>7.1f}")
EOF
}

# Same-session env A/B with f16 KV: env_ab TAG VAR "ARM_A ARM_B" PROMPTS GEN. Both models, ROUNDS
# rounds (AB_ROUNDS, default 3), arm order reversed every round, peak VRAM per arm sampled with
# nvidia-smi every 100 ms. Results: $OUT/TAG_<model>_<arm>_r<round>.json (+ .vram).
env_ab() {
  local tag=$1 var=$2 arms=$3 prompts=$4 gen=$5 r a order m n vp rc
  for r in $(seq 1 "${AB_ROUNDS:-3}"); do
    order="$arms"; [ $((r % 2)) -eq 0 ] && order="$(echo $arms | tr ' ' '\n' | tac | tr '\n' ' ')"
    for m in "$SMOL" "$LLAMA1B"; do
      [ -f "$m" ] || continue
      n="$(basename "$m" .gguf | cut -c1-12)"
      for a in $order; do
        nvidia-smi -i "${CUDA_VISIBLE_DEVICES:-0}" --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 \
          > "$OUT/${tag}_${n}_${a}_r$r.vram" 2>/dev/null & vp=$!
        env "$var=$a" "$BIN" bench --backend cuda --model "$m" --tokenizer "$(tok_for "$m")" \
          --prompt-tokens "$prompts" --gen-tokens "$gen" --runs 3 --warmup 1 --max-ctx 8192 --kv-dtype f16 \
          --label "${tag}_${n}_${a}_r$r" --out "$OUT/${tag}_${n}_${a}_r$r.json" | tail -n 1
        rc=$?
        kill "$vp" 2>/dev/null; wait "$vp" 2>/dev/null
        [ $rc -eq 0 ] || return 1
      done
    done
  done
  python3 - "$OUT" "$tag" <<'EOF'
import json, glob, os, sys
print(f"{'label':34} {'ctx':>5} {'prefill tok/s':>13} {'min-max':>15} {'TTFT ms':>8} {'decode':>7} {'min-max':>13} {'peakMiB':>8}")
for f in sorted(glob.glob(os.path.join(sys.argv[1], sys.argv[2] + "_*.json"))):
    try:
        v = max(int(x) for x in open(f[:-5] + ".vram").read().split() if x.strip().isdigit())
    except Exception:
        v = -1
    for c in json.load(open(f)).get("cases", []):
        p, d = c["prefill_tok_s"], c["decode_tok_s"]
        print(f"{os.path.basename(f)[len(sys.argv[2]) + 1:-5]:34} {c['prompt_tokens']:>5} {p['median']:>13.0f} "
              f"{p['min']:>7.0f}-{p['max']:<7.0f} {c['ttft_ms']['median']:>8.1f} {d['median']:>7.1f} "
              f"{d['min']:>6.1f}-{d['max']:<6.1f} {v:>8}")
EOF
}

# flashab: E34 prefill attention A/B (16 decoded tokens; prefill and TTFT are the point).
s_flashab() {
  AB_ROUNDS="${FLASHAB_ROUNDS:-3}" env_ab fab MININFER_CUDA_PREFILL_ATTN "matmul flash" \
    "${FLASHAB_PROMPTS:-128,512,1024,2048,4096}" 16
}

# flash2ab: E50 flash prefill v1 vs v2 (MININFER_CUDA_FLASH) at long contexts on the Llama-3
# ladder models. One unmeasured priming run fills the JIT cache (see E49); then rounds alternate
# the arm order (v1 v2, v2 v1, ...). 8 decoded tokens: prefill and TTFT are the point.
s_flash2ab() {
  local m p n r a order rc=0 prompts="${FLASH2AB_PROMPTS:-4096,16384,32768}" maxp
  maxp=$(echo "$prompts" | tr ',' '\n' | sort -n | tail -n 1)
  for m in ${FLASH2AB_MODELS:-1b 3b 8b}; do
    case "$m" in 3b) ./scripts/fetch_model.sh llama32-3b || rc=1 ;; 8b) ./scripts/fetch_model.sh llama31-8b || rc=1 ;; esac
  done
  "$BIN" bench --backend cuda --model "$LLAMA1B" --tokenizer "$(tok_for "$LLAMA1B")" --prompt-tokens 512 \
    --gen-tokens 8 --runs 1 --warmup 0 --max-ctx 1024 --kv-dtype f16 --out "$OUT/f2ab_prime.json" | tail -n 1
  for r in $(seq 1 "${FLASH2AB_ROUNDS:-2}"); do
    order="v1 v2"; [ $((r % 2)) -eq 0 ] && order="v2 v1"
    for m in ${FLASH2AB_MODELS:-1b 3b 8b}; do
      p="$(model_path "$m")"; [ -f "$p" ] || { echo "missing $p"; rc=1; continue; }
      n="$(basename "$p" .gguf | cut -c1-14)"
      for a in $order; do
        MININFER_CUDA_FLASH=$a "$BIN" bench --backend cuda --model "$p" --tokenizer "$(tok_for "$p")" \
          --prompt-tokens "$prompts" --gen-tokens 8 --runs 1 --warmup 0 --max-ctx $((maxp + 64)) --kv-dtype f16 \
          --label "f2ab_${n}_${a}_r$r" --out "$OUT/f2ab_${n}_${a}_r$r.json" | tail -n 1 || rc=1
      done
    done
  done
  python3 - "$OUT" <<'EOF2'
import json, glob, os, sys, collections
pts = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(sys.argv[1], "f2ab_*_r*.json"))):
    _, rest = os.path.basename(f)[:-5].split("_", 1)
    model, arm, rnd = rest.rsplit("_", 2)
    b = json.load(open(f))
    for c in b.get("cases", []):
        pts[(model, c["prompt_tokens"], arm)].append(c["prefill_tok_s"]["median"])
    print(os.path.basename(f), "flash_kernel", (b.get("settings") or {}).get("cuda_modes", {}).get("flash_kernel"))
print(f"{'model':16} {'ctx':>6} {'v1 tok/s':>18} {'v2 tok/s':>18} {'v2/v1':>6}")
for (model, ctx) in sorted({(k[0], k[1]) for k in pts}):
    v1, v2 = pts.get((model, ctx, "v1"), []), pts.get((model, ctx, "v2"), [])
    if v1 and v2:
        print(f"{model:16} {ctx:>6} {min(v1):>8.0f}-{max(v1):<9.0f} {min(v2):>8.0f}-{max(v2):<9.0f} "
              f"{(sum(v2)/len(v2))/(sum(v1)/len(v1)):>6.2f}")
EOF2
  return $rc
}

# p3ab: Phase III same-session A/Bs (see the header). One bench process per (part, model, arm,
# round); prompts of one process share one max-ctx.
p3ab_run() { # part model arm round var prompts gen kv
  local part=$1 m=$2 arm=$3 r=$4 var=$5 prompts=$6 gen=$7 kv=$8 p n maxp
  p="$(model_path "$m")"; [ -f "$p" ] || { echo "p3ab: missing $p"; return 1; }
  maxp=$(echo "$prompts" | tr ',' '\n' | sort -n | tail -n 1)
  env "$var=$arm" "$BIN" bench --backend cuda --model "$p" --tokenizer "$(tok_for "$p")" \
    --prompt-tokens "$prompts" --gen-tokens "$gen" --runs 1 --warmup 0 --max-ctx $((maxp + gen + 64)) \
    --kv-dtype "$kv" --label "p3ab_${part}_${m}_${arm}_r$r" --out "$OUT/p3ab/${part}_${m}_${arm}_r$r.json" | tail -n 1
}
s_p3ab() {
  local m part r a arms var prompts gen kv order rc=0
  mkdir -p "$OUT/p3ab"
  for m in ${P3AB_MODELS:-8b 3b}; do
    case "$m" in 1b) ./scripts/fetch_model.sh llama32 || rc=1 ;; 3b) ./scripts/fetch_model.sh llama32-3b || rc=1 ;; 8b) ./scripts/fetch_model.sh llama31-8b || rc=1 ;; esac
  done
  "$BIN" bench --backend cuda --model "$LLAMA1B" --tokenizer "$(tok_for "$LLAMA1B")" --prompt-tokens 512 \
    --gen-tokens 8 --runs 1 --warmup 0 --max-ctx 1024 --kv-dtype int8 --out "$OUT/p3ab/prime.json" | tail -n 1
  for part in ${P3AB_PARTS:-int8pf int8dec gemvk}; do
    case "$part" in
      int8pf) var=MININFER_CUDA_FLASH; arms="v1 v2"; prompts="${P3AB_PF_PROMPTS:-4096,16384,32768}"; gen=8; kv=int8 ;;
      int8dec) var=MININFER_CUDA_DECODE_INT8; arms="off on"; prompts="${P3AB_DEC_PROMPTS:-4096,32768}"; gen=64; kv=int8 ;;
      gemvk) var=MININFER_CUDA_GEMV_K; arms="candle nw1 nw2 nw4"; prompts="${P3AB_DEC_PROMPTS:-4096,32768}"; gen=64; kv=f16 ;;
      *) echo "p3ab: unknown part $part"; rc=1; continue ;;
    esac
    for r in $(seq 1 "${P3AB_ROUNDS:-3}"); do
      # Rotate the arm order by one position per round.
      order=$(echo $arms | awk -v k=$((r - 1)) '{n=NF; for (i=0;i<n;i++) printf "%s ", $(((i+k)%n)+1)}')
      for m in ${P3AB_MODELS:-8b 3b}; do
        for a in $order; do p3ab_run "$part" "$m" "$a" "$r" "$var" "$prompts" "$gen" "$kv" || rc=1; done
      done
    done
  done
  python3 scripts/eng/p3ab_summary.py "$OUT/p3ab" | tee "$OUT/p3ab_summary.txt"
  return $rc
}

# decattnab: E36 decode attention A/B (64 decoded tokens; decode tok/s is the point).
s_decattnab() {
  AB_ROUNDS="${DECATTNAB_ROUNDS:-3}" env_ab dab MININFER_CUDA_DECODE_ATTN "scalar vec" \
    "${DECATTNAB_PROMPTS:-128,1024,2048,4096}" 64
}

# decsplitab: E53 decode attention grid A/B (bench --scenario decode-split-ab): per model and
# context the prompt is prefilled once, then each arm decodes DECSPLIT_GEN tokens from the same
# cache, arm order rotated per round. One max-ctx for all contexts (the graph-captured grid of a
# long-context session serving shorter prompts is part of what is measured).
s_decsplitab() {
  local m rc=0 p
  for m in ${DECSPLIT_MODELS:-8b 3b}; do
    case "$m" in 1b) ./scripts/fetch_model.sh llama32 || rc=1 ;; 3b) ./scripts/fetch_model.sh llama32-3b || rc=1 ;; 8b) ./scripts/fetch_model.sh llama31-8b || rc=1 ;; esac
    p="$(model_path "$m")"
    [ -f "$p" ] || { echo "decsplitab: $m missing"; rc=1; continue; }
    "$BIN" bench --backend cuda --scenario decode-split-ab --model "$p" --tokenizer "$(tok_for "$p")" \
      --prompt-tokens "${DECSPLIT_PROMPTS:-4096,16384,32768,65536}" --gen-tokens "${DECSPLIT_GEN:-64}" \
      --runs "${DECSPLIT_ROUNDS:-3}" --warmup 1 --max-ctx "${DECSPLIT_MAXCTX:-65664}" --kv-dtype f16 \
      --splits "${DECSPLIT_ARMS:-tiles,auto,32,128}" \
      --label "decsplit_$m" --out "$OUT/decsplit_$m.json" || rc=1
  done
  return $rc
}

# ladder: E44 context/model ladder (resumable; points already in $OUT/ladder are skipped).
s_ladder() {
  local L="$WORK/llama.cpp" m models="" rc=0
  for m in ${LADDER_MODELS:-1b 3b 8b}; do
    case "$m" in 3b) ./scripts/fetch_model.sh llama32-3b || rc=1 ;; 8b) ./scripts/fetch_model.sh llama31-8b || rc=1 ;; esac
    models="$models $(model_path "$m"):$(tok_for "$(model_path "$m")")"
  done
  build_llamacpp || echo "llama.cpp build failed: ladder runs MiniInfer only"
  local engines="mininfer"; [ -x "$L/build/bin/llama-bench" ] && engines="mininfer llamacpp"
  OUT="$OUT/ladder" BACKEND=cuda MINIINFER="$BIN" LLAMA_BENCH="$L/build/bin/llama-bench" ENGINES="$engines" \
    MODELS="$models" CTXS="${LADDER_CTX:-4096 8192 16384 32768 65536 131072}" GEN="${LADDER_GEN:-32}" \
    scripts/eng/longctx_ladder.sh || rc=1
  return $rc
}

# kvxladder: E46 MiniInfer on the KVCacheX paged cache at f16 and int8 KV (fused-dequant split-K),
# same points as the ladder (resumable; one directory per KV format).
s_kvxladder() {
  local m models="" kv rc=0
  for m in ${LADDER_MODELS:-1b 3b 8b}; do
    case "$m" in 3b) ./scripts/fetch_model.sh llama32-3b || rc=1 ;; 8b) ./scripts/fetch_model.sh llama31-8b || rc=1 ;; esac
    models="$models $(model_path "$m"):$(tok_for "$(model_path "$m")")"
  done
  # Paged prefill runs the split-K decode kernel per query row (no tensor cores, O(n^2) scalar
  # work), so the default stops at 32K; KVX_LADDER_CTX extends it.
  for kv in ${KVX_FORMATS:-f16 int8}; do
    OUT="$OUT/kvxladder_$kv" BACKEND=cuda MINIINFER="$BIN" ENGINES=mininfer KV="$kv" MI_ARGS="--cache kvcachex --kvx-pool-contexts 1" \
      MODELS="$models" CTXS="${KVX_LADDER_CTX:-4096 8192 16384 32768}" GEN="${LADDER_GEN:-32}" \
      scripts/eng/longctx_ladder.sh || rc=1
  done
  return $rc
}

# int8ladder: E47 MiniInfer's contiguous int8 KV cache (int8 flash prefill + split-K decode) on
# the ladder points, MiniInfer only (llama.cpp's nearest KV format, q8_0, is a different layout).
s_int8ladder() {
  local m models="" rc=0
  for m in ${LADDER_MODELS:-1b 3b 8b}; do
    case "$m" in 3b) ./scripts/fetch_model.sh llama32-3b || rc=1 ;; 8b) ./scripts/fetch_model.sh llama31-8b || rc=1 ;; esac
    models="$models $(model_path "$m"):$(tok_for "$(model_path "$m")")"
  done
  local L="$WORK/llama.cpp" engines=mininfer
  build_llamacpp || echo "llama.cpp build failed: int8ladder runs MiniInfer only"
  [ -x "$L/build/bin/llama-bench" ] && engines="mininfer llamacpp"
  # llama.cpp at q8_0 KV: the nearest format, not an identical one (see longctx_ladder.sh).
  OUT="$OUT/int8ladder" BACKEND=cuda MINIINFER="$BIN" LLAMA_BENCH="$L/build/bin/llama-bench" ENGINES="$engines" \
    KV=int8 LLAMA_KV=q8_0 \
    MODELS="$models" CTXS="${LADDER_CTX:-4096 8192 16384 32768 65536 131072}" GEN="${LADDER_GEN:-32}" \
    scripts/eng/longctx_ladder.sh || rc=1
  return $rc
}

# repctx: repeated-context workloads (scripts/eng/repeated_context.py; E52) on REPCTX_MODELS
# (default 8b). Arms: MiniInfer no-reuse, lcp, kvcachex (pool of 4 contexts), one process per arm with
# peak VRAM sampled and `--warmup 0` (every request kept, the cold first one included), and llama-server
# replaying the same token files: np1 (one slot + the default host-RAM prompt cache), np4 (4 slots, unified
# KV of 4x the context), np3-pinned (-np 3 --cache-ram 0, id_slot = the request's session) and np1-ram
# (-np 1 --cache-ram $REPCTX_CACHE_RAM -sps 0: the RAM cache as the branch store). REPCTX_ROUNDS (else ROUNDS,
# default 3) rounds per workload with the arm order rotated each round, COOLDOWN seconds (default 20)
# between arms. REPCTX_SCALE (default 8192) is the shared context length; REPCTX_KV f16 (default) or
# int8 (llama.cpp q8_0, the nearest format). The summary prints warmup=0 and warmup=1 tables.
repctx_llama_arm() { # model-key workload arm round maxc workload-file
  local m=$1 wl=$2 arm=$3 r=$4 maxc=$5 wf=$6 LS="$WORK/llama.cpp/build/bin/llama-server" D="$OUT/repctx"
  local ctx=$maxc pin=none flags=() out="$D/llama_${m}_${wl}_${arm}_r$r.json" need=""
  case "$arm" in
    np1) flags=(-np 1) ;;
    np4) ctx=$((maxc * 4)); flags=(-np 4 -kvu) ;;
    np3-pinned) ctx=$((maxc * 3)); flags=(-np 3 --cache-ram 0); pin=session; need="--cache-ram" ;;
    np1-ram) flags=(-np 1 --cache-ram "${REPCTX_CACHE_RAM:-16384}" -sps 0); need="--cache-ram" ;;
    *) echo "unknown llama arm $arm"; return 1 ;;
  esac
  if [ -n "$need" ] && ! "$LS" --help 2>&1 | grep -- "$need" > /dev/null; then
    echo "    llama-server in this build has no $need: arm $arm skipped"
    python3 -c "import json,sys; json.dump({'engine':'llama.cpp','arm':sys.argv[1],'workload':sys.argv[2],'round':int(sys.argv[3]),'skipped':'llama-server lacks '+sys.argv[4]}, open(sys.argv[5],'w'))" \
      "$arm" "$wl" "$r" "$need" "$out"
    return 0
  fi
  python3 scripts/eng/repeated_context.py llama --server "$LS" --model "$(model_path "$m")" --workload "$wf" \
    --out "$out" --ctx "$ctx" --label "$arm" --round "$r" --pin "$pin" -- "${flags[@]}" -ngl 99 -fa on ${REPCTX_LKV:-}
}
repctx_mi_arm() { # model-key workload arm round maxc workload-file
  local m=$1 wl=$2 arm=$3 r=$4 maxc=$5 wf=$6 p tok D="$OUT/repctx" kv="${REPCTX_KV:-f16}"
  p="$(model_path "$m")"; tok="$(tok_for "$p")"
  python3 scripts/eng/repeated_context.py measure --json "$D/mi_${m}_${wl}_${arm}_r$r.json" --round "$r" -- \
    "$BIN" bench --backend cuda --model "$p" --tokenizer "$tok" --scenario replay --workload "$wf" --arms "$arm" \
    --kv-dtype "$kv" --max-ctx "$maxc" --kvx-pool-contexts 4 --warmup 0 --label "repctx_${m}_${wl}_$arm" \
    --out "$D/mi_${m}_${wl}_${arm}_r$r.json"
}
s_repctx() {
  local L="$WORK/llama.cpp" m p tok vocab maxc wl rc=0 D="$OUT/repctx" kv="${REPCTX_KV:-f16}"
  local rounds="${REPCTX_ROUNDS:-${ROUNDS:-3}}" cool="${COOLDOWN:-20}" r i n k arm alog first have_server=0
  local arms=(mi:no-reuse mi:lcp mi:kvcachex ll:np1 ll:np4 ll:np3-pinned ll:np1-ram)
  REPCTX_LKV=""; [ "$kv" = int8 ] && REPCTX_LKV="-ctk q8_0 -ctv q8_0"
  mkdir -p "$D"
  build_llamacpp || echo "llama.cpp build failed"
  if [ -d "$L/build" ] && [ ! -x "$L/build/bin/llama-server" ]; then
    cmake --build "$L/build" --target llama-server -j "$(nproc)" || echo "llama-server build failed: MiniInfer only"
  fi
  [ -x "$L/build/bin/llama-server" ] && have_server=1
  [ "$have_server" = 1 ] && { "$L/build/bin/llama-server" --version 2>&1 | head -n 3; "$L/build/bin/llama-server" --help 2>&1 | grep -E -- '--cache-ram|-sps|--slot-prompt-similarity|--cache-reuse' | head -n 8; }
  for m in ${REPCTX_MODELS:-8b}; do
    fetch_for "$m" || rc=1
    p=$(model_path "$m"); tok=$(tok_for "$p")
    vocab=$("$BIN" info --model "$p" 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin)['config']['vocab_size'])") || { rc=1; continue; }
    python3 scripts/eng/repeated_context.py make --vocab "$vocab" --out "$D/wl_$m" --scale "${REPCTX_SCALE:-8192}" || { rc=1; continue; }
    maxc=$(python3 -c "import json,glob,sys; print(-(-max(len(r['tokens'])+r['gen'] for f in glob.glob(sys.argv[1]+'/*.json') for r in json.load(open(f))['requests'])//256)*256)" "$D/wl_$m")
    echo "--- repctx $m: vocab $vocab, max-ctx $maxc, KV $kv, rounds $rounds, cooldown ${cool}s"
    for wl in ${REPCTX_WORKLOADS:-shared-system doc-rotation branching agent}; do
      for r in $(seq 1 "$rounds"); do
        n=${#arms[@]}; first=1
        for ((i = 0; i < n; i++)); do
          k=$(( (i + r - 1) % n )); arm="${arms[$k]}"
          [ "${arm%%:*}" = ll ] && [ "$have_server" != 1 ] && continue
          [ "$first" = 1 ] || sleep "$cool"
          first=0
          echo "==> repctx $m $wl round $r arm ${arm#*:} ($(( i + 1 ))/$n in this round's order)"
          if [ "${arm%%:*}" = mi ]; then
            alog="$D/mi_${m}_${wl}_${arm#*:}_r$r.log"
            repctx_mi_arm "$m" "$wl" "${arm#*:}" "$r" "$maxc" "$D/wl_$m/$wl.json" > "$alog" 2>&1 || { rc=1; echo "    FAILED"; }
          else
            alog="$D/llama_${m}_${wl}_${arm#*:}_r$r.log"
            repctx_llama_arm "$m" "$wl" "${arm#*:}" "$r" "$maxc" "$D/wl_$m/$wl.json" > "$alog" 2>&1 || { rc=1; echo "    FAILED"; }
          fi
          tail -n 3 "$alog" 2>/dev/null
        done
      done
    done
  done
  python3 scripts/eng/repeated_context.py summary "$D" --json "$D/summary.json" | tee "$OUT/repctx_summary.txt"
  return $rc
}

# sharedpfx: E61 concurrent shared-prefix workload (scripts/eng/shared_prefix.py). N sessions share one
# SHAREDPFX_PREFIX-token prefix (+256 own tokens, 128 generated), all submitted at t=0, under ONE KV budget of
# SHAREDPFX_BUDGET_TOKENS cells (default 49152 = 6144 MiB of f16 KV on Llama-3.1-8B at 128 KiB/token).
# MiniInfer: `bench --scenario concurrent` with --kv-budget-mib = budget x bytes/token / 2^20 (SHAREDPFX_BPT
# overrides the per-model table: 8b 131072, 3b 114688, 1b 32768), --max-ctx = prefix+suffix+gen rounded up to
# 16, --batch-sizes = sessions; one process per arm (kvcachex, kvcachex-noshare, contiguous) so VRAM is exact
# per arm; SHAREDPFX_WARMUP (default 1) uncounted rounds inside each process (llama-server gets a priming
# request instead). llama-server: np-fit, kvu, kvu-ram. Arm order rotated per round, COOLDOWN seconds
# (default 20) between processes. The distinct-prefix control (same lengths, no sharing) runs for
# SHAREDPFX_CONTROL (default: the largest session count; `none` skips it, or a list like 4,16).
bpt_for() { case "$1" in 1b) echo 32768 ;; 3b) echo 114688 ;; 8b) echo 131072 ;; *) echo "${SHAREDPFX_BPT:-}" ;; esac; }
sharedpfx_llama_arm() { # model-key workload arm round budget-tokens workload-file
  local m=$1 wl=$2 arm=$3 r=$4 budget=$5 wf=$6 LS="$WORK/llama.cpp/build/bin/llama-server" D="$OUT/sharedpfx"
  python3 scripts/eng/shared_prefix.py llama --server "$LS" --model "$(model_path "$m")" --workload "$wf" \
    --out "$D/llama_${wl}_${arm}_r$r.json" --budget-tokens "$budget" --arm "$arm" --round "$r" \
    --cache-ram-mib "${SHAREDPFX_CACHE_RAM:-16384}" --kv-type "${SHAREDPFX_LKV:-f16}"
}
sharedpfx_mi_arm() { # model-key workload arm round budget-mib workload-file max-ctx sessions
  local m=$1 wl=$2 arm=$3 r=$4 mib=$5 wf=$6 maxc=$7 n=$8 p tok D="$OUT/sharedpfx"
  p="$(model_path "$m")"; tok="$(tok_for "$p")"
  python3 scripts/eng/repeated_context.py measure --json "$D/mi_${wl}_${arm}_r$r.json" --round "$r" -- \
    "$BIN" bench --backend cuda --model "$p" --tokenizer "$tok" --scenario concurrent --workload "$wf" --arms "$arm" \
    --kv-budget-mib "$mib" --batch-sizes "$n" --max-ctx "$maxc" --kv-dtype "${SHAREDPFX_KV:-f16}" --prefill-chunk 512 \
    --runs 1 --warmup "${SHAREDPFX_WARMUP:-1}" --label "sharedpfx_${m}_${wl}_$arm" --out "$D/mi_${wl}_${arm}_r$r.json"
}
sharedpfx_native_arm() { # model-key workload arm round budget-tokens workload-file
  local m=$1 wl=$2 arm=$3 r=$4 budget=$5 wf=$6 D="$OUT/sharedpfx"
  python3 scripts/eng/shared_prefix.py native --binary "$WORK/llama-shared" --model "$(model_path "$m")" \
    --workload "$wf" --out "$D/llama_${wl}_${arm}_r$r.json" --budget-tokens "$budget" --arm "$arm" --round "$r" \
    --kv-type "${SHAREDPFX_LKV:-f16}"
}
# Builds scripts/eng/llama_shared.cpp (native explicit-sharing harness) against the llama.cpp build.
build_llama_shared() {
  local L="$WORK/llama.cpp"
  [ -x "$WORK/llama-shared" ] && return 0
  [ -d "$L/build" ] || return 1
  cmake --build "$L/build" --target llama -j "$(nproc)" || return 1
  g++ -O2 -std=c++17 scripts/eng/llama_shared.cpp -I"$L/include" -I"$L/ggml/include" -L"$L/build/bin" \
    -lllama -lggml -lggml-base -Wl,-rpath,"$L/build/bin" -Wno-deprecated-declarations -o "$WORK/llama-shared"
}
# xInfer (Rust, MIT, github.com/guoqingbao/xinfer): the Rust-native serving competitor (Phase IV).
# Built from a pinned commit with `--features cuda` (its README: drop flashinfer/cutlass on sm_70/75),
# time-boxed by XINFER_BUILD_LIMIT seconds; a failed or timed-out build is recorded, not retried.
XINFER_REV="${XINFER_REV:-e92d65f6d528157ac0d49305c570cdbe694c3766}"
build_xinfer() {
  [ -x "$WORK/xinfer/bin/xinfer" ] && return 0
  [ -f "$WORK/xinfer.failed" ] && return 1
  local X="$WORK/xinfer-src" lg="$OUT/sharedpfx/xinfer_build.log"
  # The VM's rustup has no default toolchain; MiniInfer's comes from its rust-toolchain.toml,
  # which xinfer's checkout does not see (s31: "rustup could not choose a version of cargo").
  local tc; tc=$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$ROOT/rust-toolchain.toml")
  export RUSTUP_TOOLCHAIN="${XINFER_TOOLCHAIN:-$tc}"
  echo "--- building xinfer $XINFER_REV (limit ${XINFER_BUILD_LIMIT:-4500}s, $(date +%T))"
  {
    rm -rf "$X" && git clone -q https://github.com/guoqingbao/xinfer "$X" && git -C "$X" checkout -q "$XINFER_REV" &&
    # Upstream publishes no Cargo.lock; unconstrained resolution (s30) picked toktrie_hf_tokenizers
    # 1.11 (tokenizers 0.23) against xinfer's tokenizers 0.21: E0308. 1.9.1 is the newest release on
    # tokenizers ^0.21.2 and satisfies xinfer's "1.7" requirement. Lockfile pin only; source unchanged.
    (cd "$X" && cargo generate-lockfile && cargo update -p toktrie_hf_tokenizers --precise "${XINFER_TOKTRIE:-1.9.1}" &&
     CUDA_COMPUTE_CAP="$CUDA_COMPUTE_CAP" timeout "${XINFER_BUILD_LIMIT:-4500}" cargo build --release --locked --features cuda) &&
    mkdir -p "$WORK/xinfer/bin" && cp "$X/target/release/xinfer" "$WORK/xinfer/bin/"
  } > "$lg" 2>&1
  [ -x "$WORK/xinfer/bin/xinfer" ] || { echo "xinfer build failed (see sharedpfx/xinfer_build.log):"; grep -E "^error" -A6 "$lg" | head -n 30; : > "$WORK/xinfer.failed"; return 1; }
  echo "--- xinfer built ($(date +%T))"
}
sharedpfx_xinfer_arm() { # model wl arm round workload
  local p; p=$(model_path "$1")
  python3 scripts/eng/shared_prefix.py xinfer --binary "$WORK/xinfer/bin/xinfer" --model "$p" \
    --tokenizer "$(tok_for "$p")" --workload "$5" --out "$OUT/sharedpfx/xinfer_${2}_${3}_r$4.json" \
    --arm "$3" --round "$4" \
    --server-args "${XINFER_ARGS:---kv-fraction 0.6} $([ "$3" = xinfer-noprefix ] && echo --disable-prefix-cache)"
}
s_sharedpfx() {
  local L="$WORK/llama.cpp" m="${SHAREDPFX_MODEL:-8b}" p vocab bpt budget mib maxc n wl rc=0 D="$OUT/sharedpfx"
  local rounds="${SHAREDPFX_ROUNDS:-3}" cool="${COOLDOWN:-20}" prefix="${SHAREDPFX_PREFIX:-8192}" r i k arm alog first have_server=0
  local sessions="${SHAREDPFX_SESSIONS:-4,8,16}" ctl="${SHAREDPFX_CONTROL:-}" wls=() x
  # Phase IV: batched MiniInfer arms and the native llama.cpp explicit-sharing arms (nv:) by default;
  # SHAREDPFX_ARMS overrides (space-separated engine:arm). int8 KV (SHAREDPFX_KV=int8) drops the
  # contiguous arm (no native int8 batch cache); use SHAREDPFX_LKV=q8_0 for llama.cpp's nearest format.
  local arms=(${SHAREDPFX_ARMS:-mi:kvcachex mi:kvcachex-batch mi:kvcachex-noshare mi:kvcachex-noshare-batch mi:contiguous ll:np-fit ll:kvu nv:native-share nv:native-noshare})
  if [ "${SHAREDPFX_KV:-f16}" = int8 ]; then local a2=(); for x in "${arms[@]}"; do [ "$x" = mi:contiguous ] || a2+=("$x"); done; arms=("${a2[@]}"); fi
  budget="${SHAREDPFX_BUDGET_TOKENS:-49152}"
  mkdir -p "$D"
  build_llamacpp || echo "llama.cpp build failed"
  if [ -d "$L/build" ] && [ ! -x "$L/build/bin/llama-server" ]; then
    cmake --build "$L/build" --target llama-server -j "$(nproc)" || echo "llama-server build failed: MiniInfer only"
  fi
  [ -x "$L/build/bin/llama-server" ] && have_server=1
  [ "$have_server" = 1 ] && { "$L/build/bin/llama-server" --version 2>&1 | head -n 3; "$L/build/bin/llama-server" --help 2>&1 | grep -E -- '--kv-unified|-kvu|--cache-ram|--no-warmup|--flash-attn|--threads-http' | head -n 12; }
  # Native explicit-sharing harness (nv: arms). s29/s30 never built it: the call sat in s_repctx.
  local have_native=0
  if printf '%s\n' "${arms[@]}" | grep '^nv:' > /dev/null; then
    build_llama_shared > "$D/llama_shared_build.log" 2>&1 && have_native=1 ||
      { echo "llama-shared build failed: native arms skipped"; tail -n 20 "$D/llama_shared_build.log"; rc=1; }
  fi
  fetch_for "$m" || return 1
  p=$(model_path "$m")
  vocab=$("$BIN" info --model "$p" 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin)['config']['vocab_size'])") || { echo "cannot read vocab"; return 1; }
  bpt=$(bpt_for "$m"); [ -n "$bpt" ] || { echo "no bytes/token for model $m: set SHAREDPFX_BPT"; return 1; }
  mib=$(( budget * bpt / 1048576 ))
  python3 scripts/eng/shared_prefix.py make --vocab "$vocab" --out "$D/wl" --prefix "$prefix" --sessions "$sessions" || return 1
  # Distinct-prefix control FIRST (Phase IV: it was last and got lost when a stage ran out of time);
  # SHAREDPFX_CONTROL_ONLY=1 runs only the control.
  [ -n "$ctl" ] || ctl="${sessions##*,}"
  [ "$ctl" = none ] || for n in ${ctl//,/ }; do wls+=("distinct-$n"); done
  [ "${SHAREDPFX_CONTROL_ONLY:-0}" = 1 ] || for n in ${sessions//,/ }; do wls+=("shared-$n"); done
  echo "--- sharedpfx $m: budget $budget tokens x $bpt B = $mib MiB, workloads ${wls[*]}, rounds $rounds, cooldown ${cool}s"
  for wl in "${wls[@]}"; do
    n=$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))['requests']))" "$D/wl/$wl.json")
    maxc=$(python3 -c "import json,sys; print(-(-max(len(r['tokens'])+r['gen'] for r in json.load(open(sys.argv[1]))['requests'])//16)*16)" "$D/wl/$wl.json")
    for r in $(seq 1 "$rounds"); do
      local na=${#arms[@]}; first=1
      for ((i = 0; i < na; i++)); do
        k=$(( (i + r - 1) % na )); arm="${arms[$k]}"
        [ "${arm%%:*}" = ll ] && [ "$have_server" != 1 ] && continue
        [ "${arm%%:*}" = nv ] && [ "$have_native" != 1 ] && continue
        [ "$first" = 1 ] || sleep "$cool"
        first=0
        echo "==> sharedpfx $m $wl round $r arm ${arm#*:} ($(( i + 1 ))/$na in this round's order)"
        if [ "${arm%%:*}" = mi ]; then
          alog="$D/mi_${wl}_${arm#*:}_r$r.log"
          sharedpfx_mi_arm "$m" "$wl" "${arm#*:}" "$r" "$mib" "$D/wl/$wl.json" "$maxc" "$n" > "$alog" 2>&1 || { rc=1; echo "    FAILED"; }
        elif [ "${arm%%:*}" = xi ]; then
          alog="$D/xinfer_${wl}_${arm#*:}_r$r.log"
          if build_xinfer > "$D/xinfer_build_status.log" 2>&1; then
            sharedpfx_xinfer_arm "$m" "$wl" "${arm#*:}" "$r" "$D/wl/$wl.json" > "$alog" 2>&1 || { rc=1; echo "    FAILED"; }
          else
            cat "$D/xinfer_build_status.log" > "$alog"; echo "    SKIPPED (xinfer build failed)"
          fi
        elif [ "${arm%%:*}" = nv ]; then
          alog="$D/llama_${wl}_${arm#*:}_r$r.log"
          sharedpfx_native_arm "$m" "$wl" "${arm#*:}" "$r" "$budget" "$D/wl/$wl.json" > "$alog" 2>&1 || { rc=1; echo "    FAILED"; }
        else
          alog="$D/llama_${wl}_${arm#*:}_r$r.log"
          sharedpfx_llama_arm "$m" "$wl" "${arm#*:}" "$r" "$budget" "$D/wl/$wl.json" > "$alog" 2>&1 || { rc=1; echo "    FAILED"; }
        fi
        tail -n 3 "$alog" 2>/dev/null
      done
    done
  done
  python3 scripts/eng/shared_prefix.py summary "$D" --json "$D/summary.json" | tee "$OUT/sharedpfx_summary.txt"
  return $rc
}

# kvxquality: E46 quality of KVCacheX f16/int8 KV vs the native f16 cache: perplexity (same text,
# same model) and passkey retrieval with int8 KV.
s_kvxquality() {
  local m p rc=0 kv cache L="$WORK/llama.cpp" lp=""
  mkdir -p "$OUT/kvxquality"
  # llama.cpp's own perplexity at f16 and q8_0 KV (its nearest int8 format: 32-value blocks with an
  # f16 scale, vs MiniInfer/KVCacheX int8-absmax-token-head: one f32 scale per head vector), same
  # corpus, ctx and chunks. KVXQ_LLAMA=0 skips it.
  if [ "${KVXQ_LLAMA:-1}" = 1 ]; then
    build_llamacpp && cmake --build "$L/build" --target llama-perplexity -j "$(nproc)" && lp="$L/build/bin/llama-perplexity"
    [ -x "$lp" ] || { echo "llama-perplexity unavailable: MiniInfer arms only"; lp=""; }
  fi
  for m in ${KVXQ_MODELS:-1b 3b}; do
    case "$m" in 3b) ./scripts/fetch_model.sh llama32-3b || rc=1 ;; 8b) ./scripts/fetch_model.sh llama31-8b || rc=1 ;; esac
    p="$(model_path "$m")"; [ -f "$p" ] || { echo "missing $p"; rc=1; continue; }
    if [ -n "$lp" ]; then
      for kv in f16 q8_0; do
        echo "--- ppl $(basename "$p") llama.cpp kv=$kv"
        "$lp" -m "$p" -f "${KVXQ_TEXT:-eval/ppl_corpus_v1.txt}" -c "${KVXQ_CTX:-512}" --chunks "${KVXQ_CHUNKS:-15}" \
          -ngl 99 -fa on -ctk "$kv" -ctv "$kv" 2>&1 | grep -E "Final estimate|^\[" | tail -n 2 || rc=1
      done
    fi
    for arm in "contiguous f16" "contiguous int8" "kvcachex f16" "kvcachex int8"; do
      set -- $arm; cache=$1; kv=$2
      echo "--- ppl $(basename "$p") cache=$cache kv=$kv"
      "$BIN" perplexity --model "$p" --tokenizer "$(tok_for "$p")" --backend cuda --cache "$cache" --kv-dtype "$kv" \
        --file "${KVXQ_TEXT:-eval/ppl_corpus_v1.txt}" --ctx "${KVXQ_CTX:-512}" --chunks "${KVXQ_CHUNKS:-15}" 2>&1 | tail -n 3 || rc=1
    done
    python3 scripts/eval/passkey.py --bin "$BIN" --model "$p" --tokenizer "$(tok_for "$p")" --backend cuda \
      --contexts "${PASSKEY_CTX:-4096,16384,32768}" --depths "${PASSKEY_DEPTHS:-0.1,0.5,0.9}" \
      --out "$OUT/kvxquality/$(basename "$p" .gguf)_int8.jsonl" --workdir "$OUT/kvxquality" \
      -- --kv-dtype int8 || rc=1
  done
  return $rc
}

# passkey: E44 long-context retrieval accuracy with MiniInfer (resumable JSONL per model).
s_passkey() {
  # E62 (Phase III): every (model, KV format, variant) writes its own resumable JSONL. Variants are
  # filler:distractors (passkey.py --filler/--distractors); f16 is skipped above PASSKEY_F16_MAX
  # (8B f16 KV at 128K does not fit a T4). PASSKEY_LLAMA=1 also runs llama.cpp (llama-completion,
  # KV f16 / q8_0 for int8) on the same prompts, calibrated by MiniInfer's tokenizer count.
  local m p kv v fil dis ctxs c rc=0 L="$WORK/llama.cpp/build/bin/llama-completion" tpf train
  mkdir -p "$OUT/passkey"
  if [ "${PASSKEY_LLAMA:-0}" = 1 ]; then
    build_llamacpp || echo "llama.cpp build failed: MiniInfer only"
    # build_llamacpp makes llama-bench only; s27 skipped every llama.cpp case without a word.
    if [ -d "$WORK/llama.cpp/build" ] && [ ! -x "$L" ]; then
      cmake --build "$WORK/llama.cpp/build" --target llama-completion -j "$(nproc)" ||
        echo "WARNING: llama-completion did not build: llama.cpp passkey cases will not run"
    fi
  fi
  for m in ${PASSKEY_MODELS:-8b}; do
    case "$m" in 1b) ./scripts/fetch_model.sh llama32 || rc=1 ;; 3b) ./scripts/fetch_model.sh llama32-3b || rc=1 ;; 8b) ./scripts/fetch_model.sh llama31-8b || rc=1 ;; esac
    p="$(model_path "$m")"; [ -f "$p" ] || { echo "missing $p"; rc=1; continue; }
    train=$("$BIN" info --model "$p" 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin)['config']['train_ctx'])" 2>/dev/null || echo 0)
    for kv in ${PASSKEY_KV:-int8 f16}; do
      ctxs=""
      for c in $(echo "${PASSKEY_CTX:-65536,131072}" | tr ',' ' '); do
        if [ "$kv" = f16 ] && [ "$c" -gt "${PASSKEY_F16_MAX:-65536}" ]; then continue; fi
        ctxs="${ctxs:+$ctxs,}$c"
      done
      [ -n "$ctxs" ] || continue
      for v in ${PASSKEY_VARIANTS:-corpus:4}; do
        fil="${v%%:*}"; dis="${v#*:}"
        local f="$OUT/passkey/mininfer_${m}_${kv}_${fil}_d${dis}.jsonl"
        python3 scripts/eval/passkey.py --bin "$BIN" --model "$p" --tokenizer "$(tok_for "$p")" --backend cuda \
          --contexts "$ctxs" --depths "${PASSKEY_DEPTHS:-0.1,0.5,0.9}" --seeds "${PASSKEY_SEEDS:-2}" \
          --filler "$fil" --distractors "$dis" --kv "$kv" --max-ctx-cap "$train" --probe-backend cuda \
          --out "$f" --workdir "$OUT/passkey" -- --kv-dtype "$kv" || rc=1
        [ "${PASSKEY_LLAMA:-0}" = 1 ] && [ ! -x "$L" ] && { echo "llama.cpp passkey SKIPPED: no $L"; rc=1; }
        if [ "${PASSKEY_LLAMA:-0}" = 1 ] && [ -x "$L" ]; then
          tpf=$(python3 -c "import json,sys; print(next(json.loads(l)['tokens_per_filler'] for l in open(sys.argv[1]) if '\"calibration\"' in l))" "$f" 2>/dev/null)
          [ -n "$tpf" ] && python3 scripts/eval/passkey.py --engine llamacpp --bin "$L" --model "$p" --backend cuda \
            --contexts "$ctxs" --depths "${PASSKEY_DEPTHS:-0.1,0.5,0.9}" --seeds "${PASSKEY_SEEDS:-2}" \
            --filler "$fil" --distractors "$dis" --kv "$kv" --tokens-per-filler "$tpf" \
            --max-ctx-cap "$train" --prompts-from "$f" \
            --out "$OUT/passkey/llamacpp_${m}_${kv}_${fil}_d${dis}.jsonl" --workdir "$OUT/passkey" \
            -- -ctk "$([ "$kv" = int8 ] && echo q8_0 || echo f16)" -ctv "$([ "$kv" = int8 ] && echo q8_0 || echo f16)" || rc=1
        fi
      done
    done
  done
  cat "$OUT"/passkey/*.jsonl > "$OUT/passkey_all.jsonl" 2>/dev/null
  python3 scripts/eval/passkey.py --bin x --model x --summary --out "$OUT/passkey_all.jsonl" | tee "$OUT/passkey_summary.txt"
  return $rc
}

# memab: per-context peak memory, defaults unless MEMAB_ARMS says otherwise.
s_memab() {
  local m n arms=() a rc=0
  for a in ${MEMAB_ARMS:-default=}; do
    if [ -n "${a#*=}" ]; then arms+=("${a%%=*}=$BIN:${a#*=}"); else arms+=("${a%%=*}=$BIN"); fi
  done
  for m in "$SMOL" "$LLAMA1B"; do
    [ -f "$m" ] || continue
    n="$(basename "$m" .gguf | cut -c1-12)"
    BACKEND=cuda MODEL="$m" TOKENIZER="$(tok_for "$m")" ROUNDS="${MEMAB_ROUNDS:-2}" \
      CTX="${MEMAB_CTX:-512,2048,4096}" GEN=32 RUNS=2 \
      scripts/eng/bench_mem_ab.sh "$OUT/memab_$n" "${arms[@]}" || rc=1
    python3 scripts/eng/summarize_mem_ab.py "$OUT/memab_$n" "${arms[0]%%=*}"
  done
  return $rc
}

# lcppl: long-context perplexity and token agreement (Phase III validation). Text: Project Gutenberg
# "War and Peace" (pg2600, public domain), CRLF -> LF, sha256 pinned below (775,708 Llama-3 tokens).
# MiniInfer `perplexity --dump-scored` for each LCPPL_RUNS entry ctx:kv:chunks (resumable: a run with
# a JSON result is skipped), then scripts/eng/ppl_agree.py int8 vs f16 at every ctx that has both.
# llama.cpp `llama-perplexity` runs LCPPL_LLAMA_RUNS (default 32K f16 and q8_0) on the same text as a
# cross-engine perplexity anchor. It keeps a whole chunk's logits in host RAM (ctx x 128256 x 4 bytes:
# 16.8 GB at 32K, 33.6 GB at 64K), so 64K/128K do not fit a 31 GB Kaggle VM and are not attempted.
LCPPL_URL="${LCPPL_URL:-https://www.gutenberg.org/cache/epub/2600/pg2600.txt}"
LCPPL_SHA_RAW=2d5bb2ad5f422765e714617e21fa31bbaf8958aa79682c86fca6660fcc5d1b2b
LCPPL_SHA_LF=07e7d16c993ab0d37c346e88981748df836a64bb824af5df82fe0cb1c7fc3c74
s_lcppl() {
  local m="${LCPPL_MODEL:-8b}" p tok T D="$OUT/lcppl" spec ctx kv ch cache tag t f rc=0 lp="" L="$WORK/llama.cpp"
  local lab="${LCPPL_LABEL:-$m}" be="${LCPPL_BACKEND:-cuda}" rk="${LCPPL_REF_KV:-f16}" tk="${LCPPL_TEST_KV:-int8}"
  mkdir -p "$D" "$WORK/lctext"
  case "$m" in 3b) ./scripts/fetch_model.sh llama32-3b || return 1 ;; 8b) ./scripts/fetch_model.sh llama31-8b || return 1 ;; esac
  p="$(model_path "$m")"; tok="$(tok_for "$p")"; [ -f "$p" ] || { echo "missing $p"; return 1; }
  T="$WORK/lctext/wp_lf.txt"
  if [ ! -f "$T" ]; then
    curl -fsSL --retry 3 -o "$WORK/lctext/wp.txt" "$LCPPL_URL" || { echo "text download failed"; return 1; }
    echo "$LCPPL_SHA_RAW  $WORK/lctext/wp.txt" | sha256sum -c - || { echo "raw text sha256 differs"; return 1; }
    tr -d '\r' < "$WORK/lctext/wp.txt" > "$T"
  fi
  echo "$LCPPL_SHA_LF  $T" | sha256sum -c - || { echo "LF text sha256 differs"; return 1; }
  for spec in ${LCPPL_RUNS:-32768:f16:6 32768:int8:6 65536:f16:4 65536:int8:4 131072:int8:2}; do
    # Phase IV: optional 4th field = cache (`kvcachex` = KVCacheX paged pool; label suffix -kvx).
    IFS=: read -r ctx kv ch cache <<< "$spec"; cache="${cache:-contiguous}"
    tag="$kv"; [ "$cache" = contiguous ] || tag="${kv}-kvx"; f="$D/mi_${lab}_${tag}_${ctx}"
    if [ -s "$f.json" ]; then echo "--- skip $f (done)"; continue; fi
    echo "--- MiniInfer $m ppl ctx $ctx kv $kv cache $cache chunks $ch ($(date +%T))"
    if "$BIN" perplexity --model "$p" --tokenizer "$tok" --backend "$be" --cache "$cache" --kv-dtype "$kv" --max-ctx "$ctx" \
         --file "$T" --ctx "$ctx" --chunks "$ch" --dump-scored "$f.tsv" --out "$f.json.tmp" > "$f.log" 2>&1; then
      mv "$f.json.tmp" "$f.json"; tail -n 1 "$f.log"; sha256sum "$f.tsv" "$f.json"
    else
      rc=1; echo "FAILED ($f.log):"; tail -n 5 "$f.log"
    fi
    python3 scripts/eng/manifest.py "$OUT" >/dev/null 2>&1
  done
  : > "$D/agree.txt"
  for f in "$D"/mi_"${lab}"_"${rk}"_*.tsv; do
    [ -f "$f" ] || continue; ctx="${f##*_}"; ctx="${ctx%.tsv}"
    for t in $tk; do  # LCPPL_TEST_KV may list several tags, e.g. "int8 int8-kvx f16-kvx"
      [ -f "$D/mi_${lab}_${t}_${ctx}.tsv" ] || continue
      local js="$D/agree_${lab}_${ctx}.json"; [ "$t" = int8 ] || js="$D/agree_${lab}_${ctx}_${t}.json"
      python3 scripts/eng/ppl_agree.py "$f" "$D/mi_${lab}_${t}_${ctx}.tsv" --label "$lab ctx $ctx $rk vs $t" \
        --json "$js" | tee -a "$D/agree.txt" || rc=1
    done
  done
  if [ "${LCPPL_LLAMA:-1}" = 1 ]; then
    build_llamacpp && cmake --build "$L/build" --target llama-perplexity -j "$(nproc)" && lp="$L/build/bin/llama-perplexity"
    [ -x "$lp" ] || { echo "llama-perplexity unavailable"; return 1; }
    for spec in ${LCPPL_LLAMA_RUNS:-32768:f16:6 32768:q8_0:6}; do
      IFS=: read -r ctx kv ch <<< "$spec"; f="$D/ll_${lab}_${kv}_${ctx}"
      if grep -q "Final estimate" "$f.log" 2>/dev/null; then echo "--- skip $f (done)"; continue; fi
      echo "--- llama.cpp $m ppl ctx $ctx kv $kv chunks $ch ($(date +%T))"
      "$lp" -m "$p" -f "$T" -c "$ctx" --chunks "$ch" -b 2048 -ub 512 -ngl 99 -fa on -ctk "$kv" -ctv "$kv" > "$f.log" 2>&1 || rc=1
      grep -E "Final estimate" "$f.log" || { rc=1; echo "FAILED ($f.log):"; tail -n 5 "$f.log"; }
    done
  fi
  echo "== lcppl summary"
  for f in "$D"/mi_*.json; do
    [ -f "$f" ] && python3 -c "import json,sys; r=json.load(open(sys.argv[1]))['report']; print(sys.argv[1].split('/')[-1], 'ppl %.4f +/- %.4f' % (r['ppl'], r['ppl_uncertainty']), r['n_chunks'], 'x', r['n_ctx'], 'scored', r['scored_tokens'], '%.0f s' % r['seconds'])" "$f"
  done
  grep -H "Final estimate" "$D"/ll_*.log 2>/dev/null
  cat "$D/agree.txt" 2>/dev/null
  return $rc
}

s_kvxbatch() {
  local K="$WORK/kvcachex"
  if [ ! -d "$K/.git" ]; then git clone https://github.com/SJ-Hariharan/KVCacheX "$K" || return 1; fi
  (cd "$K" && git fetch origin "$KVX_REF" && git checkout --detach FETCH_HEAD && git rev-parse HEAD) || return 1
  mkdir -p "$OUT/kvxbatch"
  (cd "$K/integrations/candle" && cargo test --locked --release -p kvx-paged-attention --features gpu-tests \
      --test batch_gpu -- --test-threads=1 --nocapture 2>&1 | tee "$OUT/kvxbatch/batch_gpu.log"
   r1=${PIPESTATUS[0]}
   cargo run --locked --release -p kvx-paged-attention --features standalone --bin kvx-batch-bench -- \
      --rounds "${KVXBATCH_ROUNDS:-5}" --json "$OUT/kvxbatch/batch.json" 2>&1 | tee "$OUT/kvxbatch/batch_bench.log"
   r2=${PIPESTATUS[0]}
   [ "$r1" = 0 ] && [ "$r2" = 0 ])
}

s_kvx() {
  local K="$WORK/kvcachex"
  if [ ! -d "$K/.git" ]; then git clone https://github.com/SJ-Hariharan/KVCacheX "$K" || return 1; fi
  (cd "$K" && git fetch origin "$KVX_REF" && git checkout --detach FETCH_HEAD && git rev-parse HEAD) || return 1
  (cd "$K" && ./scripts/fetch_tiny_models.sh && ./scripts/run_gpu_validation.sh "${KVX_VALIDATION:---full}" --out "$OUT/kvx")
}

cuda_env
for s in $STAGES; do
  case "$s" in
    env) stage env s_env ;; setup) stage setup s_setup ;; build) stage build s_build ;;
    test) stage test s_test ;; probe) stage probe s_probe ;; llamacpp) stage llamacpp s_llamacpp ;;
    nsys) stage nsys s_nsys ;; kvx) stage kvx s_kvx ;; prefill) stage prefill s_prefill ;;
    prefillab) stage prefillab s_prefillab ;; flashab) stage flashab s_flashab ;;
    decattnab) stage decattnab s_decattnab ;; memab) stage memab s_memab ;;
    ladder) stage ladder s_ladder ;; passkey) stage passkey s_passkey ;;
    kvxladder) stage kvxladder s_kvxladder ;; kvxquality) stage kvxquality s_kvxquality ;;
    int8ladder) stage int8ladder s_int8ladder ;; flash2ab) stage flash2ab s_flash2ab ;;
    decsplitab) stage decsplitab s_decsplitab ;; p3ab) stage p3ab s_p3ab ;;
    repctx) stage repctx s_repctx ;; sharedpfx) stage sharedpfx s_sharedpfx ;; kvxbatch) stage kvxbatch s_kvxbatch ;; dbg) stage dbg s_dbg ;; lcppl) stage lcppl s_lcppl ;; nsysll) stage nsysll s_nsysll ;; ncu) stage ncu s_ncu ;;
    *) echo "unknown stage $s" ;;
  esac
done

echo "=== SUMMARY $OUT"
python3 scripts/eng/manifest.py "$OUT" >/dev/null 2>&1
for f in "$OUT"/*.status; do printf "%-10s %s\n" "$(basename "$f" .status)" "$(cat "$f")"; done
grep -h -E '^test .*(ok|FAILED)$|test result:' "$OUT/test.log" 2>/dev/null | sort | uniq -c
sed -n '/^label /,$p' "$OUT/probe.log" 2>/dev/null
grep -h -A40 -E 'summary|median' "$OUT/llamacpp.log" 2>/dev/null
sed -n '/^method:/,$p' "$OUT/nsys.log" 2>/dev/null
cat "$OUT/nsysll_table.txt" 2>/dev/null
sed -n '/^== lcppl summary/,$p' "$OUT/lcppl.log" 2>/dev/null
cat "$OUT/ncu_table.txt" 2>/dev/null
grep -h -E '^---|total GPU|%' "$OUT/prefill.log" 2>/dev/null
sed -n '/^label  /,$p' "$OUT/prefillab.log" 2>/dev/null
sed -n '/^label  /,$p' "$OUT/flashab.log" 2>/dev/null
sed -n '/^label  /,$p' "$OUT/decattnab.log" 2>/dev/null
grep -h '^|' "$OUT/memab.log" 2>/dev/null
for d in ladder kvxladder_f16 kvxladder_int8 int8ladder; do
  if [ -d "$OUT/$d" ]; then
    echo "== $d (median over repetitions, min-max; ratio = MiniInfer / llama.cpp)"
    python3 scripts/eng/summarize_ladder.py "$OUT/$d" --json "$OUT/$d/summary.json" 2>&1
  fi
done
grep -h '^{"engine"' "$OUT/ladder.log" "$OUT/kvxladder.log" "$OUT/int8ladder.log" 2>/dev/null
cat "$OUT/repctx_summary.txt" 2>/dev/null
cat "$OUT/sharedpfx_summary.txt" 2>/dev/null
grep -h -E 'PASS|FAIL' "$OUT/passkey.log" 2>/dev/null
grep -h -E '^---|perplexity|ppl|Final estimate|PASS|FAIL' "$OUT/kvxquality.log" 2>/dev/null
grep -h -E 'PASS|FAIL|status' "$OUT/kvx.log" 2>/dev/null
grep -h -m 4 'decode splits auto' "$OUT/decsplitab.log" 2>/dev/null
for f in "$OUT"/decsplit_*.json; do
  [ -f "$f" ] || continue
  python3 - "$f" <<'EOF2'
import json, statistics as st, sys
r = json.load(open(sys.argv[1]))
arms = r["settings"]["arms"]
print(f"== {sys.argv[1].rsplit('/', 1)[-1]} model {r['model']['path']} sha {r['model']['sha256'][:12]} "
      f"arms {arms} rounds {r['settings']['rounds']}")
by = {}
for row in r["rounds"]:
    if not row["measured"]:
        continue
    for a in arms:
        by.setdefault((row["context"], a), []).append((row[a]["decode_tok_s"], row[a]["same_output_as_first_request"]))
print(f"{'ctx':>6} {'arm':>6} {'median t/s':>10} {'min':>8} {'max':>8} {'vs tiles':>8} same")
for ctx in sorted({k[0] for k in by}):
    base = st.median(x for x, _ in by.get((ctx, "tiles"), [(float('nan'), True)]))
    for a in arms:
        v = by.get((ctx, a), [])
        if not v:
            continue
        xs = [x for x, _ in v]
        print(f"{ctx:>6} {a:>6} {st.median(xs):>10.2f} {min(xs):>8.2f} {max(xs):>8.2f} {st.median(xs) / base:>8.3f} {all(s for _, s in v)}")
EOF2
done
python3 scripts/eng/manifest.py "$OUT" || echo "manifest.json: not written"
tar -C "$(dirname "$OUT")" -czf "$OUT.tgz" --exclude='*.sqlite' "$(basename "$OUT")"
echo "EXPORT sha256 $(sha256sum "$OUT.tgz" | cut -d' ' -f1) bytes $(stat -c %s "$OUT.tgz")"
if [ "${EXPORT_PRINT:-0}" = 1 ]; then echo "EXPORT-BEGIN"; base64 -w 0 "$OUT.tgz"; echo; echo "EXPORT-END"; fi
