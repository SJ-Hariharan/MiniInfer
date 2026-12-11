#!/usr/bin/env bash
# Cross-hardware MiniInfer benchmark, run by the owner of the machine being measured.
# Writes results ONLY to results/cross-hardware/<id>/ on this machine. Nothing is uploaded.
# No hostname or username is written to any output file. See archive/agent-notes/dev-notes/cross-hardware.md.
#
# Usage: scripts/cross_hardware_bench.sh [--yes]
#   --yes  skip the typed confirmation; the collection summary is still printed
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO_ROOT"

MODEL=models/smollm2-360m-instruct-q8_0.gguf
TOKENIZER=models/tokenizer.json
MODEL_SHA256=48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201
MODEL_URL=https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/main/smollm2-360m-instruct-q8_0.gguf
TOKENIZER_URL=https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/tokenizer.json
PROMPTS=128,512,1024
GEN=64
RUNS=5
WARMUP=1
MAX_CTX=2048
COOLDOWN=20
THREADS=${THREADS:-}   # optional; empty means each tool's own default

ASSUME_YES=0
for arg in "$@"; do
  case "$arg" in
    --yes) ASSUME_YES=1 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

# ---------------------------------------------------------------- helpers
try() { "$@" 2>/dev/null || true; }
esc_sed() { printf '%s' "$1" | sed 's/[][\/.*^$#&]/\\&/g'; }
jstr() {
  local s=$1
  s=${s//\\/\\\\}
  s=${s//\"/\\\"}
  s=${s//$'\t'/ }
  s=${s//$'\n'/; }
  printf '"%s"' "$s"
}
jnum() { if [[ $1 =~ ^[0-9]+$ ]]; then printf '%s' "$1"; else printf 'null'; fi; }
jbool() { if [ "$1" = 1 ]; then printf 'true'; else printf 'false'; fi; }
yn() { if [ "$1" = 1 ]; then printf 'yes'; else printf 'no'; fi; }
sha256_of() {
  if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | awk '{print $1}'
  else sha256sum "$1" | awk '{print $1}'; fi
}
cpu_linux() { lscpu 2>/dev/null | sed -n 's/^Model name: *//p' | head -n 1; }
cores_linux_physical() { lscpu -p=SOCKET,CORE 2>/dev/null | grep -v '^#' | sort -u | wc -l | tr -d ' '; }
mem_linux() { awk '/MemTotal/ {print $2 * 1024}' /proc/meminfo; }
os_linux() { grep '^PRETTY_NAME=' /etc/os-release | cut -d= -f2- | tr -d '"'; }
gpu_mac() {
  system_profiler SPDisplaysDataType 2>/dev/null | grep -E 'Chipset Model|Total Number of Cores|Metal' \
    | sed 's/^ *//' | tr '\n' ';'
}
gpu_nvidia() { nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null | tr '\n' ';'; }
llama_version() { llama-bench --version 2>&1 | head -n 1; }

# ---------------------------------------------------------------- detection (read-only)
OS=$(uname -s | tr '[:upper:]' '[:lower:]')
ARCH=$(uname -m)
TS=$(date -u +%Y%m%dT%H%M%SZ)
ID="$OS-$ARCH-$TS"
HOST_SHORT=$(try hostname -s)   # only used to scrub stray occurrences from logs; never written

if [ "$OS" = darwin ]; then
  CPU_MODEL=$(try sysctl -n machdep.cpu.brand_string)
  MACHINE_MODEL=$(try sysctl -n hw.model)
  CORES_PHYS=$(try sysctl -n hw.physicalcpu)
  CORES_LOG=$(try sysctl -n hw.logicalcpu)
  CORES_PERF=$(try sysctl -n hw.perflevel0.physicalcpu)
  CORES_EFF=$(try sysctl -n hw.perflevel1.physicalcpu)
  MEM_BYTES=$(try sysctl -n hw.memsize)
  OS_VERSION="macOS $(try sw_vers -productVersion)"
  GPU_LIST=$(try gpu_mac)
else
  CPU_MODEL=$(try cpu_linux)
  MACHINE_MODEL=""
  CORES_PHYS=$(try cores_linux_physical)
  CORES_LOG=$(try getconf _NPROCESSORS_ONLN)
  CORES_PERF=""
  CORES_EFF=""
  MEM_BYTES=$(try mem_linux)
  OS_VERSION=$(try os_linux)
  GPU_LIST=""
fi
KERNEL=$(try uname -r)

HAS_NVIDIA=0
if command -v nvidia-smi >/dev/null 2>&1; then HAS_NVIDIA=1; fi
METAL=0
CUDA=0
if [ "$OS" = darwin ] && [ "$ARCH" = arm64 ]; then METAL=1; fi
if [ "$OS" = linux ] && [ "$HAS_NVIDIA" = 1 ]; then CUDA=1; fi
if [ "$HAS_NVIDIA" = 1 ] && [ "$OS" != darwin ]; then GPU_LIST=$(try gpu_nvidia); fi
if [ -z "$GPU_LIST" ]; then GPU_LIST="none detected"; fi

RUSTC_VER=$(try rustc --version)
CARGO_VER=$(try cargo --version)
LLAMA_PRESENT=0
LLAMA_VER=""
if command -v llama-bench >/dev/null 2>&1; then
  LLAMA_PRESENT=1
  LLAMA_VER=$(try llama_version)
fi
MININFER_COMMIT=$(try git -C "$REPO_ROOT" rev-parse --short HEAD)
MODEL_SHA_LOCAL="missing"
if [ -f "$MODEL" ]; then MODEL_SHA_LOCAL=$(sha256_of "$MODEL"); fi

# ---------------------------------------------------------------- consent
cat <<EOF

MiniInfer cross-hardware benchmark
==================================
Result id: $ID

WHAT WILL BE COLLECTED
  - CPU model and core counts (on Apple Silicon also performance and efficiency cores)
  - RAM size, OS name and version, kernel release
  - Machine model identifier on macOS (for example Mac14,2)
  - GPU: name and driver from nvidia-smi on Linux, or chipset and core count from system_profiler on macOS
  - rustc, cargo and llama-bench (if on PATH) versions
  - MiniInfer git commit (short hash) and the sha256 of the model file
  - benchmark settings and the timings printed by mininfer bench and llama-bench

NOT COLLECTED: hostname, username, serial numbers, hardware UUIDs, IP or MAC addresses,
environment variables, shell history, or files outside this repository.

DETECTED NOW
  OS / arch:       $OS / $ARCH
  OS version:      $OS_VERSION (kernel $KERNEL)
  CPU:             ${CPU_MODEL:-unknown}
  Cores:           physical ${CORES_PHYS:-unknown}, logical ${CORES_LOG:-unknown}, performance ${CORES_PERF:-n/a}, efficiency ${CORES_EFF:-n/a}
  RAM (bytes):     ${MEM_BYTES:-unknown}
  GPU:             $GPU_LIST
  rustc:           ${RUSTC_VER:-not found}
  cargo:           ${CARGO_VER:-not found}
  llama-bench:     ${LLAMA_VER:-not on PATH}
  model file:      $MODEL
  model sha256:    $MODEL_SHA_LOCAL

BENCHMARK PLAN
  CPU build:       cargo build --release
  Metal build:     $(yn "$METAL")  (cargo build --release --features metal --target-dir target/metal)
  CUDA build:      $(yn "$CUDA")  EXPERIMENTAL (validated on one T4 and one RTX 4070 Laptop GPU); failures are recorded
  Settings:        prompt tokens $PROMPTS, generate $GEN, runs $RUNS, warmup $WARMUP, max context $MAX_CTX
                   threads ${THREADS:-default per tool}, ${COOLDOWN}s cooldown between engines
  Engines run one at a time, never in parallel.

OUTPUT
  Results are written ONLY to: results/cross-hardware/$ID/  (inside this repository)
  Nothing is uploaded or sent anywhere by this script. The model is never downloaded
  automatically. The builds (cargo) download missing dependencies from crates.io and the
  pinned public KVCacheX git repository on first use; that is cargo, not this script.

EOF

if [ "$ASSUME_YES" -ne 1 ]; then
  printf 'Type yes to collect and benchmark on this machine, anything else to stop: '
  answer=""
  read -r answer || true
  if [ "$answer" != "yes" ]; then
    echo "Not confirmed. Nothing was run and nothing was written."
    exit 1
  fi
fi

# ---------------------------------------------------------------- prerequisites
echo
echo "== checking prerequisites"
if ! command -v cargo >/dev/null 2>&1; then
  echo "cargo not found. Install the Rust toolchain with rustup (https://rustup.rs) and rerun." >&2
  exit 1
fi
MISSING=0
if [ ! -f "$MODEL" ]; then
  echo "missing: $MODEL" >&2
  echo "  download it yourself (this script never downloads):" >&2
  echo "  $MODEL_URL" >&2
  MISSING=1
fi
if [ ! -f "$TOKENIZER" ]; then
  echo "missing: $TOKENIZER" >&2
  echo "  download it yourself (this script never downloads):" >&2
  echo "  $TOKENIZER_URL" >&2
  MISSING=1
fi
if [ "$MISSING" = 1 ]; then exit 1; fi
ACTUAL_SHA=$(sha256_of "$MODEL")
if [ "$ACTUAL_SHA" != "$MODEL_SHA256" ]; then
  echo "sha256 mismatch for $MODEL" >&2
  echo "  expected $MODEL_SHA256" >&2
  echo "  actual   $ACTUAL_SHA" >&2
  echo "Aborting. Use the exact file named above." >&2
  exit 1
fi
echo "   cargo, model and tokenizer present; model sha256 matches"

OUT_REL="results/cross-hardware/$ID"
OUT_DIR="$REPO_ROOT/$OUT_REL"
mkdir -p "$OUT_DIR/logs"

sanitize_outputs() {
  # Remove the repository path, the home directory and the hostname from every text output.
  local f expr
  for f in "$OUT_DIR"/*.json "$OUT_DIR"/*.txt "$OUT_DIR"/logs/*; do
    [ -f "$f" ] || continue
    expr="s#$(esc_sed "$REPO_ROOT")#<repo>#g;s#$(esc_sed "$HOME")#~#g"
    if [ -n "$HOST_SHORT" ]; then expr="$expr;s#$(esc_sed "$HOST_SHORT")#<host>#g"; fi
    sed "$expr" "$f" > "$f.tmp" && mv "$f.tmp" "$f"
  done
}
trap sanitize_outputs EXIT

record_failure() {  # name exit-code
  echo "   FAILED ($1, exit $2), details: $OUT_REL/logs/$1.log"
  printf '%s: exit %s (log: logs/%s.log)\n' "$1" "$2" "$1" >> "$OUT_DIR/failures.txt"
}

# ---------------------------------------------------------------- builds
BUILT_METAL=0
BUILT_CUDA=0
echo "== build: cpu (cargo build --release)"
if ! cargo build --release > "$OUT_DIR/logs/build_cpu.log" 2>&1; then
  echo "CPU build failed, see $OUT_REL/logs/build_cpu.log" >&2
  exit 1
fi

if [ "$METAL" = 1 ]; then
  echo "== build: metal"
  if cargo build --release --features metal --target-dir target/metal > "$OUT_DIR/logs/build_metal.log" 2>&1; then
    BUILT_METAL=1
  else
    rc=$?
    record_failure build_metal "$rc"
  fi
fi

if [ "$CUDA" = 1 ]; then
  echo "== build: cuda (EXPERIMENTAL, untested)"
  if cargo build --release --features cuda --target-dir target/cuda > "$OUT_DIR/logs/build_cuda.log" 2>&1; then
    BUILT_CUDA=1
  else
    rc=$?
    record_failure build_cuda "$rc"
  fi
fi

# ---------------------------------------------------------------- host.json (no hostname, no username)
cat > "$OUT_DIR/host.json" <<EOF
{
  "id": $(jstr "$ID"),
  "collected_utc": $(jstr "$TS"),
  "mininfer_commit": $(jstr "$MININFER_COMMIT"),
  "os": $(jstr "$OS"),
  "os_version": $(jstr "$OS_VERSION"),
  "kernel": $(jstr "$KERNEL"),
  "arch": $(jstr "$ARCH"),
  "machine_model": $(jstr "$MACHINE_MODEL"),
  "cpu_model": $(jstr "$CPU_MODEL"),
  "cores_physical": $(jnum "$CORES_PHYS"),
  "cores_logical": $(jnum "$CORES_LOG"),
  "cores_performance": $(jnum "$CORES_PERF"),
  "cores_efficiency": $(jnum "$CORES_EFF"),
  "memory_bytes": $(jnum "$MEM_BYTES"),
  "gpus": $(jstr "$GPU_LIST"),
  "nvidia_smi_present": $(jbool "$HAS_NVIDIA"),
  "rustc": $(jstr "$RUSTC_VER"),
  "cargo": $(jstr "$CARGO_VER"),
  "llama_bench_present": $(jbool "$LLAMA_PRESENT"),
  "llama_bench_version": $(jstr "$LLAMA_VER"),
  "model": {
    "file": $(jstr "$MODEL"),
    "sha256": $(jstr "$ACTUAL_SHA"),
    "sha256_expected": $(jstr "$MODEL_SHA256")
  },
  "tokenizer_file": $(jstr "$TOKENIZER"),
  "builds": {
    "cpu": true,
    "metal": $(jbool "$BUILT_METAL"),
    "cuda_experimental": $(jbool "$BUILT_CUDA")
  },
  "settings": {
    "prompt_tokens": $(jstr "$PROMPTS"),
    "gen_tokens": $(jnum "$GEN"),
    "runs": $(jnum "$RUNS"),
    "warmup": $(jnum "$WARMUP"),
    "max_ctx": $(jnum "$MAX_CTX"),
    "cooldown_s": $(jnum "$COOLDOWN"),
    "threads": $(jstr "${THREADS:-default}")
  }
}
EOF

# ---------------------------------------------------------------- benchmarks (sequential)
THREAD_ARGS=()
if [ -n "$THREADS" ]; then THREAD_ARGS=(--threads "$THREADS"); fi
LLAMA_THREAD_ARGS=()
if [ -n "$THREADS" ]; then LLAMA_THREAD_ARGS=(-t "$THREADS"); fi

mininfer_bench() {  # binary backend json-out
  "$1" bench --model "$MODEL" --tokenizer "$TOKENIZER" --backend "$2" \
    --prompt-tokens "$PROMPTS" --gen-tokens "$GEN" --runs "$RUNS" --warmup "$WARMUP" \
    --max-ctx "$MAX_CTX" --out "$3" --label "cross-hardware $2" \
    ${THREAD_ARGS[@]+"${THREAD_ARGS[@]}"}
}
llama_cpu() {
  llama-bench -m "$MODEL" ${LLAMA_THREAD_ARGS[@]+"${LLAMA_THREAD_ARGS[@]}"} -ngl 0 -dev none \
    -p "$PROMPTS" -n 0 -r "$RUNS" -o json > "$OUT_DIR/llamacpp_cpu_pp.json" || return $?
  llama-bench -m "$MODEL" ${LLAMA_THREAD_ARGS[@]+"${LLAMA_THREAD_ARGS[@]}"} -ngl 0 -dev none \
    -p 0 -n "$GEN" -d "$PROMPTS" -r "$RUNS" -o json > "$OUT_DIR/llamacpp_cpu_tg.json" || return $?
}
llama_gpu() {  # metal | cuda
  llama-bench -m "$MODEL" ${LLAMA_THREAD_ARGS[@]+"${LLAMA_THREAD_ARGS[@]}"} -ngl 99 \
    -p "$PROMPTS" -n 0 -r "$RUNS" -o json > "$OUT_DIR/llamacpp_$1_pp.json" || return $?
  llama-bench -m "$MODEL" ${LLAMA_THREAD_ARGS[@]+"${LLAMA_THREAD_ARGS[@]}"} -ngl 99 \
    -p 0 -n "$GEN" -d "$PROMPTS" -r "$RUNS" -o json > "$OUT_DIR/llamacpp_$1_tg.json" || return $?
}

RAN=""
STEP_NO=0
run_step() {  # name command...   (stdout and stderr go to logs/<name>.log)
  local name=$1 rc
  shift
  if [ "$STEP_NO" -gt 0 ]; then
    echo "   cooling down ${COOLDOWN}s"
    sleep "$COOLDOWN"
  fi
  STEP_NO=$((STEP_NO + 1))
  echo "== run: $name"
  if "$@" > "$OUT_DIR/logs/$name.log" 2>&1; then
    RAN="$RAN $name"
    echo "   ok"
  else
    rc=$?
    record_failure "$name" "$rc"
  fi
}

run_step mininfer_cpu mininfer_bench ./target/release/mininfer cpu "$OUT_DIR/cpu.json"
if [ "$BUILT_METAL" = 1 ]; then
  run_step mininfer_metal mininfer_bench ./target/metal/release/mininfer metal "$OUT_DIR/metal.json"
fi
if [ "$BUILT_CUDA" = 1 ]; then
  run_step mininfer_cuda mininfer_bench ./target/cuda/release/mininfer cuda "$OUT_DIR/cuda.json"
fi
if [ "$LLAMA_PRESENT" = 1 ]; then
  run_step llamacpp_cpu llama_cpu
  if [ "$METAL" = 1 ]; then run_step llamacpp_metal llama_gpu metal; fi
  if [ "$CUDA" = 1 ]; then run_step llamacpp_cuda llama_gpu cuda; fi
fi

# ---------------------------------------------------------------- README and wrap-up
FAIL_COUNT=0
if [ -f "$OUT_DIR/failures.txt" ]; then FAIL_COUNT=$(wc -l < "$OUT_DIR/failures.txt" | tr -d ' '); fi

cat > "$OUT_DIR/README.txt" <<EOF
MiniInfer cross-hardware benchmark
==================================
Result id:        $ID
Started (UTC):    $TS
MiniInfer commit: ${MININFER_COMMIT:-unknown}
Model:            $MODEL, sha256 $ACTUAL_SHA (expected value verified)
Settings:         prompt tokens $PROMPTS, generate $GEN tokens, runs $RUNS, warmup $WARMUP,
                  max context $MAX_CTX, cooldown ${COOLDOWN}s between engines
Threads:          ${THREADS:-default for each tool}
Steps run:       ${RAN:- none}
Failed steps:     $FAIL_COUNT (see failures.txt and logs/)

Files
  host.json         host and build metadata (no hostname, no username)
  cpu.json          mininfer, CPU backend
  metal.json        mininfer, Metal backend (macOS arm64 only)
  cuda.json         mininfer, CUDA backend (EXPERIMENTAL, untested)
  llamacpp_*.json   llama-bench, CPU (-ngl 0 -dev none) and GPU (-ngl 99), if llama-bench was on PATH
                    llama-bench's own build may be CPU-only; check its backend field before comparing
  logs/             build and run output; failures.txt lists steps that did not finish

Nothing in this directory has been uploaded. Review every file before sharing it.
EOF

echo
echo "Done. Results directory: $OUT_REL"
echo "Steps completed:${RAN:- none}"
echo "Failed steps: $FAIL_COUNT (see $OUT_REL/failures.txt and $OUT_REL/logs/)"
echo "Review every file in $OUT_REL before sharing it with anyone. Nothing was uploaded."
