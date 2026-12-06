#!/usr/bin/env bash
# First-hour CUDA sequence. Run from any directory; never overwrites a result directory.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
source ./env.sh
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="$ROOT/results/raw/linux_lab/lab_$stamp"
mkdir -p "$OUT"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target/cuda-check}"
export CUDA_COMPUTE_CAP="${CUDA_COMPUTE_CAP:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')}"

capture() {
  {
    date -u
    git rev-parse HEAD
    git status --short
    printf 'KVCacheX lock source: '
    rg -m1 'source = "git\+https://github.com/SJ-Hariharan/KVCacheX' Cargo.lock || true
    sha256sum models/smollm2-360m-instruct-q8_0.gguf models/tokenizer.json 2>&1 || true
    nvidia-smi -L 2>&1 || true
    nvidia-smi 2>&1 || true
    nvcc --version 2>&1 || true
    rustc -V 2>&1 || true
    cargo -V 2>&1 || true
    printf '\nCARGO_TARGET_DIR=%s\nCUDA_COMPUTE_CAP=%s\n' "$CARGO_TARGET_DIR" "$CUDA_COMPUTE_CAP"
    env | sort | rg '^(CARGO|CUDA|RUST|CANDLE|MININFER)_' || true
    command -v cl && cl 2>&1 | head -5 || true
    command -v vswhere && vswhere -latest -products '*' -property installationVersion || true
  } > "$OUT/environment.txt"
}
capture

run() {
  local label="$1"; shift
  printf '$' > "$OUT/$label.command.txt"
  printf ' %q' "$@" >> "$OUT/$label.command.txt"
  printf '\n' >> "$OUT/$label.command.txt"
  ( "$@" ) > "$OUT/$label.log" 2>&1
  local rc=$?
  printf '%s\n' "$rc" > "$OUT/$label.exit"
  printf '%-42s exit %s\n' "$label" "$rc"
  return 0
}

# Prepare the dedicated binary separately so build failures cannot be mistaken for test failures.
run cuda-native-build cargo test --locked --offline --features cuda --test cuda --no-run
if [[ "$(cat "$OUT/cuda-native-build.exit")" == 0 ]]; then
  run cuda-q8-isolated cargo test --locked --offline --features cuda --test cuda cuda_native_cache_matches_cpu_teacher_forced -- --exact --test-threads=1 --nocapture
  run cuda-f32-isolated env CANDLE_DEQUANTIZE_ALL=1 cargo test --locked --offline --features cuda --test cuda cuda_native_cache_matches_cpu_teacher_forced -- --exact --test-threads=1 --nocapture
else
  printf 'not-started: dedicated CUDA test build failed\n' > "$OUT/cuda-q8-isolated.exit"
  printf 'not-started: dedicated CUDA test build failed\n' > "$OUT/cuda-f32-isolated.exit"
fi

# Full serial CUDA integration suite: each numeric mode has its own compile and test status.
run suite-q8-build cargo test --locked --offline --features kvcachex-cuda --test cuda --no-run
if [[ "$(cat "$OUT/suite-q8-build.exit")" == 0 ]]; then
  run suite-q8 cargo test --locked --offline --features kvcachex-cuda --test cuda -- --test-threads=1 --nocapture
else printf 'not-started: Q8 suite build failed\n' > "$OUT/suite-q8.exit"; fi
run suite-f32-build env CANDLE_DEQUANTIZE_ALL=1 cargo test --locked --offline --features kvcachex-cuda --test cuda --no-run
if [[ "$(cat "$OUT/suite-f32-build.exit")" == 0 ]]; then
  run suite-f32 env CANDLE_DEQUANTIZE_ALL=1 cargo test --locked --offline --features kvcachex-cuda --test cuda -- --test-threads=1 --nocapture
else printf 'not-started: f32 suite build failed\n' > "$OUT/suite-f32.exit"; fi

for status in "$OUT"/*.exit; do printf '%-28s %s\n' "$(basename "$status" .exit)" "$(cat "$status")"; done | sort > "$OUT/status.txt"
printf 'Results: %s\n' "$OUT"
failed=0
for status in "$OUT"/*.exit; do
  value="$(cat "$status")"
  if [[ "$value" =~ ^[0-9]+$ ]] && (( value != 0 )); then failed=1; fi
done
exit "$failed"
