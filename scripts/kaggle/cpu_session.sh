#!/usr/bin/env bash
# CPU-only counterpart of gpu_session.sh, for a fresh Linux VM without a GPU (a Kaggle CPU
# session): the formal CPU record of a release commit. Run from a MiniInfer checkout:
#
#   bash scripts/kaggle/cpu_session.sh [--stages LIST] [--kvx-ref REF] [--out DIR]
#
# Stages (default: all but isa, in this order; each runs even if an earlier one failed):
#   env       CPU / memory / OS facts, source revisions
#   setup     rustup + pinned toolchain, both models (sha256-verified)
#   build     MiniInfer --features kvcachex (release)
#   test      all MiniInfer tests on CPU incl. the real-model ones (--include-ignored, Llama-3.2-1B
#             included), CANDLE_DEQUANTIZE_ALL=0 and =1, serial
#   memab     peak RSS (/usr/bin/time -v, else getrusage) and speed per context length (MEMAB_CTX,
#             default 512,2048,4096), one process per length, both models
#   llamacpp  llama.cpp (pinned tag) built for CPU, then scripts/fair_bench.py MiniInfer vs
#             llama.cpp on SmolLM2-360M, same threads, f16 KV
#   compare   llama.cpp at $COMPARE_LLAMA against MiniInfer (scripts/eng/cpu_compare.py): first which llama.cpp settings
#             give results that do not depend on chunk size here, then speed at 512 and 2048 tokens (3B: 512)
#   isa       new kernels against old ones ($ISA_STUDY/run.sh, default studies/avx512-kernels-2026-12-26); needs AVX-512 VNNI or i8mm, and the history
#   verify    `mininfer verify-reuse` on SmolLM2-360M, Llama-3.2-1B and Llama-3.2-3B
#   kvx       KVCacheX at --kvx-ref: workspace tests, forced-hash-collision tests, the Candle
#             integration tests (CPU), and the simulator report with reduced repetitions
#
# Every stage writes <out>/<stage>.log and <out>/<stage>.status ("exit seconds"). The end packs
# <out>.tgz and prints its sha256; EXPORT_PRINT=1 also prints its base64.
set -uo pipefail

STAGES="env setup build test memab llamacpp compare verify kvx"
KVX_REF="kvx/release-v0.2"
LLAMA_TAG="b12918"
OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --stages) STAGES="${2//,/ }"; shift ;;
    --kvx-ref) KVX_REF="$2"; shift ;;
    --llama-tag) LLAMA_TAG="$2"; shift ;;
    --out) OUT="$2"; shift ;;
    -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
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
LLAMA3B="models/Llama-3.2-3B-Instruct-Q4_K_M.gguf"
COMPARE_LLAMA="${COMPARE_LLAMA:-06a0bf6714f1b4192af5a0e7e777dbedd699f95b}"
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

s_compare() {
  local L="$WORK/llama.cpp-compare" E="$TD/release/examples/exact_bench" rc=0 row name file rounds lengths exact build=()
  # The native build uses SVE on Arm servers, where it reads prompts less than half as fast (results/raw/llama-cpp-reuse-2026-12-24/hosted/README.md).
  [ "$(uname -m)" = aarch64 ] && build=(-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+i8mm+fp16)
  if [ ! -x "$L/probe" ]; then
    rm -rf "$L"
    git init -q "$L" && git -C "$L" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$COMPARE_LLAMA" &&
      git -C "$L" checkout -q FETCH_HEAD || return 1
    cmake -S "$L" -B "$L/build" -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release "${build[@]}" >"$OUT/llama_cmake.log" || return 1
    cmake --build "$L/build" --target llama-bench -j "$(nproc)" >"$OUT/llama_build.log" 2>&1 || return 1
    g++ -std=c++17 -O2 -I "$L/include" -I "$L/ggml/include" scripts/eng/llama_path_invariance.cpp -o "$L/probe" \
      -L "$L/build/bin" -Wl,-rpath,"$L/build/bin" -lllama -lggml -lggml-base || return 1
  fi
  git -C "$L" rev-parse HEAD
  grep -i "adding CPU backend\|march\|GGML_NATIVE" "$OUT/llama_cmake.log"
  cargo build --release --locked --features kvcachex --target-dir "$TD" --example exact_bench || return 1
  ./scripts/fetch_model.sh llama32-3b || return 1
  for row in "SmolLM2-360M-Q8_0 $SMOL 5 512,2048" "Llama-3.2-1B-Q8_0 $LLAMA1B 3 512,2048" "Llama-3.2-3B-Q4_K_M $LLAMA3B 3 512"; do
    read -r name file rounds lengths <<<"$row"
    # More threads than cores can slow llama.cpp down: show its speed for each count, so that $THREADS is no handicap.
    "$L/build/bin/llama-bench" -m "$file" -fa on,off -t "$(seq -s, 1 "$THREADS")" -p 512 -n 32 -r 3 -o md 2>/dev/null | tee "$OUT/llama_threads_$name.md"
    if [ -n "${COMPARE_EXACT:-}" ]; then # the search below takes over an hour; "none" leaves this arm out
      exact="$COMPARE_EXACT"
    else
      python3 scripts/eng/cpu_compare.py find-exact --probe "$L/probe" --llama-bench "$L/build/bin/llama-bench" \
        --model "$file" --text eval/ppl_corpus_v1.txt --threads "$THREADS" >"$OUT/exact_settings_$name.txt" || { rc=1; continue; }
      grep "^setting" "$OUT/exact_settings_$name.txt"
      exact="$(tail -n 1 "$OUT/exact_settings_$name.txt")"
      [ "$exact" = default ] && exact=""
    fi
    python3 scripts/eng/cpu_compare.py run --llama-bench "$L/build/bin/llama-bench" --exact-bench "$E" --threads "$THREADS" \
      --model "$name=$file" "--exact-args=$exact" --out "$OUT/compare_$name.jsonl" --rounds "$rounds" --lengths "$lengths" || rc=1
  done
  python3 scripts/eng/cpu_compare.py table "$OUT"/compare_*.jsonl
  return $rc
}

s_isa() {
  grep -qE 'avx512_vnni|i8mm' /proc/cpuinfo || { echo "neither AVX-512 VNNI nor i8mm on this CPU"; return 1; }
  "${ISA_STUDY:-studies/avx512-kernels-2026-12-26}/run.sh" "$OUT/isa" "$WORK/isa"
}

s_verify() {
  local rc=0 row file dtype n
  for row in "$SMOL f16 600" "$SMOL int8 300" "$LLAMA1B f16 200" "$LLAMA3B f16 100"; do
    read -r file dtype n <<<"$row"
    [ -f "$file" ] || continue
    echo "--- $file"
    "$BIN" verify-reuse --model "$file" --tokenizer "$(tok_for "$file")" --cache kvcachex --kv-dtype "$dtype" --tokens "$n" || rc=1
  done
  return $rc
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
    compare) stage compare s_compare ;; isa) stage isa s_isa ;; verify) stage verify s_verify ;;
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
