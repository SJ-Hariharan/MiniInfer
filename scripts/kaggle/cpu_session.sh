#!/usr/bin/env bash
# CPU-only counterpart of gpu_session.sh, for a fresh Linux VM without a GPU (a Kaggle CPU
# session): the formal CPU record of a release commit. Run from a MiniInfer checkout:
#
#   bash scripts/kaggle/cpu_session.sh [--stages LIST] [--kvx-ref REF] [--out DIR]
#
# Stages (default: all, in this order; each runs even if an earlier one failed):
#   env       CPU / memory / OS facts, source revisions
#   setup     rustup + pinned toolchain, both models (sha256-verified)
#   build     MiniInfer --features kvcachex (release)
#   test      all MiniInfer tests on CPU incl. the real-model ones (--include-ignored, Llama-3.2-1B
#             included), CANDLE_DEQUANTIZE_ALL=0 and =1, serial
#   memab     peak RSS (/usr/bin/time -v, else getrusage) and speed per context length (MEMAB_CTX,
#             default 512,2048,4096), one process per length, both models
#   llamacpp  llama.cpp (pinned tag) built for CPU, then scripts/fair_bench.py MiniInfer vs
#             llama.cpp on SmolLM2-360M, same threads, f16 KV
#   kvx       KVCacheX at --kvx-ref: workspace tests, forced-hash-collision tests, the Candle
#             integration tests (CPU), and the simulator report with reduced repetitions
#
# Every stage writes <out>/<stage>.log and <out>/<stage>.status ("exit seconds"). The end packs
# <out>.tgz and prints its sha256; EXPORT_PRINT=1 also prints its base64.
set -uo pipefail

STAGES="env setup build test memab llamacpp kvx"
KVX_REF="kvx/release-v0.2"
LLAMA_TAG="b12918"
OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --stages) STAGES="${2//,/ }"; shift ;;
    --kvx-ref) KVX_REF="$2"; shift ;;
    --llama-tag) LLAMA_TAG="$2"; shift ;;
    --out) OUT="$2"; shift ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
WORK="${WORK:-$(dirname "$ROOT")}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="${OUT:-$WORK/cpu-session-$STAMP}"
mkdir -p "$OUT"
export CARGO_TERM_COLOR=never
export PATH="$HOME/.cargo/bin:$PATH"
TD="$ROOT/target/cpu"
BIN="$TD/release/mininfer"
SMOL="models/smollm2-360m-instruct-q8_0.gguf"
LLAMA1B="models/Llama-3.2-1B-Instruct-Q8_0.gguf"
THREADS="${THREADS:-$(nproc)}"

stage() { # name, function
  local name=$1 fn=$2 t0 rc
  t0=$(date +%s)
  echo "=== stage $name ($(date -u +%H:%M:%S))"
  ( set -o pipefail; "$fn" 2>&1 | tee "$OUT/$name.log" | tail -n 25 )
  rc=$?
  echo "$rc $(( $(date +%s) - t0 ))s" > "$OUT/$name.status"
  echo "=== stage $name exit $rc after $(( $(date +%s) - t0 ))s"
}
tok_for() { case "$1" in *Llama-3.2*|*llama-3.2*) echo models/llama-3.2-tokenizer.json ;; *) echo models/tokenizer.json ;; esac; }

s_env() {
  lscpu; free -m; df -h "$WORK" | tail -1; uname -a
  nvidia-smi -L 2>/dev/null || echo "no NVIDIA GPU (expected for a CPU session)"
  echo "mininfer $(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
  grep -A2 'name = "kvcachex"' Cargo.lock | head -3
  echo "threads used: $THREADS"
}

s_setup() {
  if ! command -v rustup >/dev/null; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o /tmp/rustup-init.sh &&
      sh /tmp/rustup-init.sh -y --profile minimal --default-toolchain none || return 1
  fi
  rustup toolchain install || rustup show || return 1
  rustc --version; cargo --version
  ./scripts/fetch_model.sh || return 1
  ./scripts/fetch_model.sh llama32 || return 1
}

s_build() {
  cargo build --release --locked --features kvcachex --target-dir "$TD" || return 1
  cargo test --release --locked --features kvcachex --target-dir "$TD" --no-run
}

s_test() {
  local rc=0 mode
  for mode in 0 1; do
    echo "--- CANDLE_DEQUANTIZE_ALL=$mode"
    CANDLE_DEQUANTIZE_ALL=$mode cargo test --release --locked --features kvcachex --target-dir "$TD" \
      -- --include-ignored --test-threads=1 || rc=1
  done
  return $rc
}

s_memab() {
  local m n arms=() a rc=0
  # MEMAB_ARMS: label=ENV=VALUE[,ENV=VALUE] arms on this build (default "default="), e.g.
  # MEMAB_ARMS="untiled=MININFER_CPU_PREFILL_TILE_MB=0 default=" for the E37 comparison.
  for a in ${MEMAB_ARMS:-default=}; do
    if [ -n "${a#*=}" ]; then arms+=("${a%%=*}=$BIN:${a#*=}"); else arms+=("${a%%=*}=$BIN"); fi
  done
  for m in "$SMOL" "$LLAMA1B"; do
    [ -f "$m" ] || continue
    n="$(basename "$m" .gguf | cut -c1-12)"
    BACKEND=cpu MODEL="$m" TOKENIZER="$(tok_for "$m")" ROUNDS="${MEMAB_ROUNDS:-2}" \
      CTX="${MEMAB_CTX:-512,2048,4096}" GEN=32 RUNS=2 EXTRA="--threads $THREADS" \
      scripts/eng/bench_mem_ab.sh "$OUT/memab_$n" "${arms[@]}" || rc=1
    python3 scripts/eng/summarize_mem_ab.py "$OUT/memab_$n" "${arms[0]%%=*}"
  done
  return $rc
}

s_llamacpp() {
  local L="$WORK/llama.cpp-cpu"
  if [ ! -x "$L/build/bin/llama-bench" ]; then
    rm -rf "$L"
    git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$L" || return 1
    cmake -S "$L" -B "$L/build" -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release || return 1
    cmake --build "$L/build" --target llama-bench -j "$(nproc)" || return 1
  fi
  (cd "$L" && git rev-parse HEAD)
  python3 scripts/fair_bench.py --env "kaggle_cpu_$STAMP" --engine "mininfer:cpu:$BIN" \
    --engine "llamacpp:cpu:$L/build/bin/llama-bench" --prompts 128,512,1024,2048 --gen 64 \
    --runs 3 --rounds 2 --cooldown 5 --threads "$THREADS" || return 1
  cp -r "results/raw/kaggle_cpu_$STAMP" "$OUT/fair_bench"
}

s_kvx() {
  local K="$WORK/kvcachex"
  if [ ! -d "$K/.git" ]; then git clone https://github.com/SJ-Hariharan/KVCacheX "$K" || return 1; fi
  (cd "$K" && git fetch origin "$KVX_REF" && git checkout --detach FETCH_HEAD && git rev-parse HEAD) || return 1
  (
    cd "$K" || exit 1
    rc=0
    cargo test --workspace --release --locked || rc=1
    cargo test -p kvcachex --release --locked --features degenerate-hash || rc=1
    (cd integrations/candle && cargo test --release --locked) || rc=1
    cargo build --release --locked -p kvx || rc=1
    export KVX_RUSTC="$(rustc --version)" KVX_HW="$(uname -m) $(nproc) cpus"
    ./target/release/kvx report --out "$OUT/kvx_report" --requests "${KVX_REQUESTS:-200}" \
      --seeds "${KVX_SEEDS:-2}" --reps "${KVX_REPS:-5}" || rc=1
    exit $rc
  )
}

for s in $STAGES; do
  case "$s" in
    env) stage env s_env ;; setup) stage setup s_setup ;; build) stage build s_build ;;
    test) stage test s_test ;; memab) stage memab s_memab ;; llamacpp) stage llamacpp s_llamacpp ;;
    kvx) stage kvx s_kvx ;;
    *) echo "unknown stage $s" ;;
  esac
done

echo "=== SUMMARY $OUT"
for f in "$OUT"/*.status; do printf "%-10s %s\n" "$(basename "$f" .status)" "$(cat "$f")"; done
grep -h -E 'test result:' "$OUT/test.log" "$OUT/kvx.log" 2>/dev/null | sort | uniq -c
grep -h '^|' "$OUT/memab.log" 2>/dev/null
grep -h -A40 -E 'summary|median' "$OUT/llamacpp.log" 2>/dev/null | tail -n 40
tar -C "$(dirname "$OUT")" -czf "$OUT.tgz" "$(basename "$OUT")"
echo "EXPORT sha256 $(sha256sum "$OUT.tgz" | cut -d' ' -f1) bytes $(stat -c %s "$OUT.tgz")"
if [ "${EXPORT_PRINT:-0}" = 1 ]; then echo "EXPORT-BEGIN"; base64 -w 0 "$OUT.tgz"; echo; echo "EXPORT-END"; fi
