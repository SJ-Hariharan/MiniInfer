#!/usr/bin/env bash
# MiniInfer 0f50e97 + mi3.patch, in the VM of the second run (toolchain, models and llama.cpp are there).
set -uo pipefail
cd /content; mkdir -p out3; O=/content/out3; say(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a $O/summary.txt; }
say "cpu: $(lscpu | sed -n 's/^Model name: *//p') cores $(nproc) gpu: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
cd mi && git reset -q --hard 0f50e97fd7bc3948a36fe0ffc323ce2027de67a2 && git apply --index /content/mi3.patch || { say "patch failed"; exit 1; }
say "source 0f50e97 + patch sha256 $(sha256sum /content/mi3.patch | cut -c1-16)"
export PATH=$HOME/.cargo/bin:$PATH
for d in /usr/local/cuda/compat /usr/local/cuda/lib64/stubs /usr/lib64-nvidia; do [ -e $d/libcuda.so ] && { export LIBRARY_PATH=$d; break; }; done
export PATH=/usr/local/cuda/bin:$PATH LD_LIBRARY_PATH=/usr/lib64-nvidia:/usr/local/cuda/lib64 CUDA_COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d .)
( cd /content/llama && cmake --build build -j 2 --target llama-server ) > $O/llama_build.log 2>&1; say "llama-server exit $?"
./scripts/fetch_model.sh llama32-3b > $O/fetch.log 2>&1; say "3B Q4_K_M exit $?"; export MININFER_KQ_MODEL=$PWD/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf
cargo build --release --locked --features kvcachex-cuda > $O/build.log 2>&1; say "build exit $?"
t(){ n=$1; shift; "$@" > $O/$n.log 2>&1; say "$n exit $?: $(grep -c '^test .* ok$' $O/$n.log) ok, $(grep -c 'FAILED$' $O/$n.log) failed: $(grep 'FAILED$' $O/$n.log | cut -d' ' -f2 | tr '\n' ' ')"; }
t tests_default cargo test --release --locked --features kvcachex-cuda --no-fail-fast -- --test-threads=1
t tests_kquant cargo test --release --locked --features kvcachex-cuda --test cuda kquant -- --test-threads=1 --nocapture
cp models/qwen2.5.gguf models/qwen2.5-0.5b-instruct-q8_0.gguf; cp models/qwen2.5.json models/qwen2.5-tokenizer.json; cp models/qwen3.gguf models/qwen3-0.6b-q8_0.gguf; cp models/qwen3.json models/qwen3-tokenizer.json
t tests_model cargo test --release --locked --features kvcachex-cuda --no-fail-fast --test batch --test kvcachex --test model_correctness -- --ignored --test-threads=1
t tests_tokenizer cargo test --release --locked --features kvcachex-cuda --no-fail-fast --test tokenizer -- --ignored --test-threads=1
cargo build --release --locked --features kvcachex-cuda --example guess_cost >> $O/build.log 2>&1; target/release/examples/guess_cost models/smollm2-360m-instruct-q8_0.gguf $(nproc) 8 > $O/guess_cost.csv 2>$O/guess_cost.log; say "guess_cost exit $?"
bench(){ # name on-command off-command
  n=$1; $2 --port 8091 > $O/s1.log 2>&1 & a=$!; $3 --port 8092 > $O/s2.log 2>&1 & b=$!
  for p in 8091 8092; do for _ in $(seq 120); do curl -sf http://127.0.0.1:$p/health >/dev/null && break; sleep 1; done; done
  python3 scripts/guess_bench.py http://127.0.0.1:8091 http://127.0.0.1:8092 3 128 > $O/guess_$n.jsonl 2> $O/guess_$n.err; say "guess $n exit $?"; grep ratio_median $O/guess_$n.jsonl | tee -a $O/summary.txt; kill $a $b; wait $a $b 2>/dev/null; }
T=$(nproc); L=/content/llama/build/bin/llama-server
for m in "smol smollm2-360m-instruct-q8_0.gguf" "qwen qwen2.5-0.5b-instruct-q8_0.gguf"; do set -- $m
  M="target/release/mininfer serve --model models/$2 --cache kvcachex --kv-dtype f16 --threads $T --max-ctx 1024"; bench mi_$1 "$M" "$M --no-guess"
  C="env CUDA_VISIBLE_DEVICES= $L -m models/$2 --host 127.0.0.1 -t $T -c 1024 -ngl 0 -ctk f16 -ctv f16 -fa on -np 1 -kvu --cache-ram 0"; bench lc_$1 "$C --spec-type ngram-simple" "$C"
done
say DONE
