#!/usr/bin/env bash
# New weight kernels against the old ones on one Linux machine: 512-bit against 256-bit registers on x86 with AVX-512 VNNI (PREDICTIONS.md), smmla against sdot
# on Arm with i8mm (../i8mm-kernels-2026-12-26/PREDICTIONS.md).
#   run.sh OUTDIR WORKDIR
# Called by the stage `isa` of scripts/kaggle/cpu_session.sh, from the repository root, after `setup`. Needs the history (OLD) and about 8 GB of disk.
# FORMATS and ROUNDS are for trying the script out; the defaults are what PREDICTIONS.md fixes.
set -euo pipefail
out=$1; work=$2
OLD=${OLD:-feef5c4}; LLAMA=06a0bf6714f1b4192af5a0e7e777dbedd699f95b
FORMATS=${FORMATS:-"Q8_0 Q4_K Q5_K Q6_K"}
here=$(cd "$(dirname "$0")" && pwd)
T=$(nproc); TOK=models/llama-3.2-tokenizer.json; Q8=models/Llama-3.2-1B-Instruct-Q8_0.gguf
if [ "$(uname -m)" = aarch64 ]; then
  levels="neon neon-i8mm"; arms=("new-dot=$work/bin/new:MININFER_CPU_ISA=neon" "new-i8mm=$work/bin/new:MININFER_CPU_ISA=neon-i8mm"); compared=$levels
else
  levels="avx2 avx512vnni avx512"; arms=("new256=$work/bin/new:MININFER_CPU_ISA=avx512vnni" "new512=$work/bin/new:MININFER_CPU_ISA=avx512"); compared="avx512vnni avx512"
fi
mkdir -p "$out" "$work/bin" "$work/pure"

echo "--- build: old $OLD, new $(git rev-parse HEAD), llama-quantize $LLAMA"
quantizer() {
  local L=$work/llama.cpp-quantize
  git init -q "$L" && git -C "$L" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA" && git -C "$L" checkout -q FETCH_HEAD
  cmake -S "$L" -B "$L/build" -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release && cmake --build "$L/build" --target llama-quantize -j "$T"
}
[ -x "$work/llama.cpp-quantize/build/bin/llama-quantize" ] || quantizer >"$out/quantizer_build.log" 2>&1
[ -d "$work/old" ] || git worktree add -q --detach "$work/old" "$OLD"
export CARGO_TARGET_DIR=$work/target
(cd "$work/old" && cargo build --release --locked --features kvcachex 2>&1 | tail -1)
cp "$CARGO_TARGET_DIR/release/mininfer" "$work/bin/old"
cargo build --release --locked --features kvcachex --example weight_bench --bin mininfer 2>&1 | tail -1
cp "$CARGO_TARGET_DIR/release/mininfer" "$work/bin/new"

echo "--- unit tests of the kernels on this CPU"
cargo test --release --locked --features kvcachex --lib packed -- --nocapture 2>&1 | grep -E '^test |instruction sets|test result|panicked'

echo "--- models"
declare -A model=([Q8_0]=$Q8) type=([Q4_K]=Q4_K_S [Q5_K]=Q5_K_S [Q6_K]=Q6_K)
for f in $FORMATS; do
  [ "$f" = Q8_0 ] && continue
  model[$f]=$work/pure/1b-$f.gguf
  "$work/llama.cpp-quantize/build/bin/llama-quantize" --allow-requantize --pure "$Q8" "$work/pure/4d.gguf" "${type[$f]}" "$T" >"$out/quantize_$f.log" 2>&1
  python3 "$here/trim_dims.py" "$work/pure/4d.gguf" "${model[$f]}"
  rm "$work/pure/4d.gguf"
done
for f in $FORMATS; do sha256sum "${model[$f]}" | sed "s|  .*/|  |"; done | tee "$out/models.sha256"

echo "--- digests: format, arm, tokens, sha256"
for f in $FORMATS; do
  for arm in old $levels; do
    bin=$work/bin/new; [ "$arm" = old ] && bin=$work/bin/old
    level=$arm; [ "$arm" = old ] && level=
    MININFER_CPU_ISA=$level "$bin" verify-reuse --model "${model[$f]}" --tokenizer "$TOK" --file eval/ppl_corpus_v1.txt --cache kvcachex --kv-dtype f16 --tokens 100 \
      --threads "$T" >"$out/verify_${f}_$arm.txt" 2>&1 || { cat "$out/verify_${f}_$arm.txt"; exit 1; }
    echo "$f $arm 100 $(sed -n 's/^sha256 of .*: //p' "$out/verify_${f}_$arm.txt")"
  done
done | tee "$out/digests.txt"

echo "--- speed"
for f in $FORMATS; do
  MODEL=${model[$f]} ROUNDS=${ROUNDS:-5} CTX=512 GEN=64 RUNS=3 KV=f16 EXTRA="--threads $T" scripts/eng/bench_env_ab.sh "$out/speed_$f" \
    "old=$work/bin/old" "${arms[@]}" >"$out/speed_$f.log"
done
python3 "$here/judge.py" "$out" | tee "$out/summary.md"

echo "--- one product: Candle's kernel and ours"
for level in $compared; do echo "$level"; MININFER_CPU_ISA=$level RAYON_NUM_THREADS=$T "$CARGO_TARGET_DIR/release/examples/weight_bench"; done | tee "$out/weight_bench.txt"

echo "--- profile while reading 2048 tokens"
if ! command -v perf >/dev/null || ! perf --version >/dev/null 2>&1; then
  sudo apt-get install -y -q "linux-tools-$(uname -r)" linux-tools-common >"$out/perf_install.log" 2>&1 || echo "perf could not be installed"
fi
sudo sysctl -q kernel.perf_event_paranoid=-1 kernel.kptr_restrict=0
for f in Q8_0 Q4_K; do
  [ -n "${model[$f]:-}" ] || continue
  for level in $compared; do
    MININFER_CPU_ISA=$level perf record -q -e cpu-clock -F 499 -o "$work/perf.data" -- "$work/bin/new" bench --model "${model[$f]}" --backend cpu --scenario single --prompt-tokens 2048 \
      --gen-tokens 1 --runs 4 --warmup 1 --max-ctx 2080 --kv-dtype f16 --threads "$T" --out "$out/profile_${f}_$level.json" >"$out/profile_${f}_$level.log" 2>&1
    perf script -i "$work/perf.data" -F time,ip,sym 2>/dev/null | python3 "$here/profile_share.py" >"$out/profile_${f}_$level.txt"
    perf report -i "$work/perf.data" --stdio --no-children -s symbol 2>/dev/null | head -60 >"$out/profile_${f}_$level.report.txt"
    echo "$f $level: $(head -1 "$out/profile_${f}_$level.txt")"
  done
done
