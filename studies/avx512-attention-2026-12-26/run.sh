#!/usr/bin/env bash
# 512-bit attention kernels against 256-bit ones on one Linux machine with AVX-512 VNNI; see PREDICTIONS.md.   run.sh OUTDIR WORKDIR
# Called by the stage `isa` of scripts/kaggle/cpu_session.sh, from the repository root, after `setup`. Needs the history.
set -euo pipefail
out=$1; work=$2
declare -A commit=([base]=feef5c4 [old]=b67aa7e [new]=7cc9b25)
LLAMA=06a0bf6714f1b4192af5a0e7e777dbedd699f95b
here=$(cd "$(dirname "$0")" && pwd); weights=$here/../avx512-kernels-2026-12-26
T=$(nproc); TOK=models/llama-3.2-tokenizer.json; Q8=models/Llama-3.2-1B-Instruct-Q8_0.gguf
mkdir -p "$out" "$work/bin"
export CARGO_TARGET_DIR=$work/target

for arm in base old new; do
  echo "--- build $arm: ${commit[$arm]}"
  git worktree add -q --detach "$work/$arm" "${commit[$arm]}"
  (cd "$work/$arm" && cargo build --release --locked --features kvcachex --bin mininfer --example weight_bench 2>&1 | tail -1)
  cp "$CARGO_TARGET_DIR/release/mininfer" "$work/bin/$arm"
done
echo "--- unit tests of the kernels on this CPU (new)"
(cd "$work/new" && cargo test --release --locked --features kvcachex --lib -- --nocapture packed exact_attention 2>&1) | grep -E '^test |instruction sets|not tested|test result|panicked'

L=$work/llama.cpp-quantize
{ git init -q "$L" && git -C "$L" fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA" && git -C "$L" checkout -q FETCH_HEAD
  cmake -S "$L" -B "$L/build" -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release && cmake --build "$L/build" --target llama-quantize -j "$T"; } >"$work/quantizer_build.log" 2>&1
"$L/build/bin/llama-quantize" --allow-requantize --pure "$Q8" "$work/4d.gguf" Q4_K_S "$T" >"$out/quantize_Q4_K.log" 2>&1
python3 "$weights/trim_dims.py" "$work/4d.gguf" "$work/1b-Q4_K.gguf"
declare -A model=([Q8_0]=$Q8 [Q4_K]=$work/1b-Q4_K.gguf)
sha256sum "${model[@]}" | sed 's|  .*/|  |' | tee "$out/models.sha256"

echo "--- digests: format, arm, tokens, sha256"
for f in Q8_0 Q4_K; do
  for arm in base: old: new: new:avx2 new:avx512vnni; do
    log=$out/verify_${f}_${arm/:/_}.txt
    MININFER_CPU_ISA=${arm#*:} "$work/bin/${arm%:*}" verify-reuse --model "${model[$f]}" --tokenizer "$TOK" --file eval/ppl_corpus_v1.txt --cache kvcachex --kv-dtype f16 --tokens 200 \
      --threads "$T" >"$log" 2>&1 || { cat "$log"; exit 1; }
    echo "$f $arm 200 $(sed -n 's/^sha256 of .*: //p' "$log")"
  done
done | tee "$out/digests.txt"

echo "--- speed"
for f in Q8_0 Q4_K; do
  MODEL=${model[$f]} ROUNDS=5 CTX=2048 GEN=64 RUNS=3 KV=f16 EXTRA="--threads $T" scripts/eng/bench_env_ab.sh "$out/speed_$f" \
    "base=$work/bin/base" "old=$work/bin/old" "new=$work/bin/new" >"$out/speed_$f.log"
done
python3 "$here/judge.py" "$out" | tee "$out/summary.md"

echo "--- one product, 256-bit and 512-bit registers in turn (new)"
for r in 0 1 2 3 4; do
  for level in $([ $((r % 2)) = 0 ] && echo avx512vnni avx512 || echo avx512 avx512vnni); do
    MININFER_CPU_ISA=$level RAYON_NUM_THREADS=$T "$CARGO_TARGET_DIR/release/examples/weight_bench" | sed "s/^/$r $level /"
  done
done >"$out/weight_bench.txt"
python3 - "$out/weight_bench.txt" <<'PY' | tee "$out/weight_bench.md"
import collections, statistics as st, sys
d = collections.defaultdict(dict)
for x in map(str.split, open(sys.argv[1])):
    d[x[2], x[3]][x[1], x[0]] = float(x[x.index("packed") + 1])
print("| product | 256-bit, GMAC/s | 512-bit, GMAC/s | 512-bit / 256-bit |\n|---|---:|---:|---|")
for k, v in d.items():
    a, b = ([v[level, str(r)] for r in range(5)] for level in ("avx512vnni", "avx512"))
    q = [y / x for x, y in zip(a, b)]
    print(f"| {' '.join(k)} | {st.median(a):.1f} | {st.median(b):.1f} | {st.median(q):.3f} ({min(q):.3f}-{max(q):.3f}) |")
PY

echo "--- profile while reading 2048 tokens (Q8_0)"
if ! perf --version >/dev/null 2>&1; then sudo apt-get install -y -q "linux-tools-$(uname -r)" linux-tools-common >"$work/perf_install.log" 2>&1; fi
sudo sysctl -q kernel.perf_event_paranoid=-1 kernel.kptr_restrict=0
for arm in old new; do
  perf record -q -e cpu-clock -F 499 -o "$work/perf.data" -- "$work/bin/$arm" bench --model "$Q8" --backend cpu --scenario single --prompt-tokens 2048 \
    --gen-tokens 1 --runs 4 --warmup 1 --max-ctx 2080 --kv-dtype f16 --threads "$T" --out "$out/profile_$arm.json" >"$out/profile_$arm.log" 2>&1
  perf script -i "$work/perf.data" -F time,ip,sym 2>/dev/null | python3 "$weights/profile_share.py" >"$out/profile_$arm.txt"
  echo "$arm: $(head -1 "$out/profile_$arm.txt")"
done
