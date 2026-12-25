#!/usr/bin/env bash
# The pushed branch eng/v0.8-guessing (6abdf71) against main (0f50e97) on one machine: speed in alternating rounds, then every test.
set -uo pipefail
cd /content; mkdir -p out4; O=/content/out4; say(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a $O/summary.txt; }
say "cpu: $(lscpu | sed -n 's/^Model name: *//p') cores $(nproc) gpu: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
NEW=6abdf71aef58a9bdb053f2c6c9192c3ff1b33399; OLD=0f50e97fd7bc3948a36fe0ffc323ce2027de67a2
git clone -q https://github.com/SJ-Hariharan/MiniInfer mi && cd mi && git checkout -q $NEW && git worktree add -q /content/old $OLD || { say "checkout failed"; say DONE; exit 1; }
say "branch $(git rev-parse HEAD) main $(git -C /content/old rev-parse HEAD)"
command -v cargo >/dev/null || curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal --default-toolchain none > $O/rustup.log 2>&1
export PATH=$HOME/.cargo/bin:$PATH; rustup toolchain install >/dev/null 2>&1
for d in /usr/local/cuda/compat /usr/local/cuda/lib64/stubs /usr/lib64-nvidia; do [ -e $d/libcuda.so ] && { export LIBRARY_PATH=$d; break; }; done
export PATH=/usr/local/cuda/bin:$PATH LD_LIBRARY_PATH=/usr/lib64-nvidia:/usr/local/cuda/lib64 CUDA_COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d .)
for m in smollm2 llama32 qwen2.5 qwen3 llama32-3b; do ./scripts/fetch_model.sh $m >> $O/fetch.log 2>&1; say "fetch $m exit $?"; done
export MININFER_KQ_MODEL=$PWD/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf
( cd /content/old && cargo build --release --locked --features kvcachex-cuda ) > $O/build_old.log 2>&1; say "build main exit $?"
cargo build --release --locked --features kvcachex-cuda > $O/build_new.log 2>&1; say "build branch exit $?"
cp /content/old/target/release/mininfer /content/mi_old; cp target/release/mininfer /content/mi_new; sleep 15
sp(){ # tag rounds arguments...
  g=$1; n=$2; shift 2; for b in old new; do /content/mi_$b bench --scenario single "$@" --runs 1 > /dev/null 2>&1; done; for i in $(seq $n); do o="old new"; [ $((i % 2)) = 0 ] && o="new old"; for b in $o; do /content/mi_$b bench --scenario single "$@" --runs 3 --out $O/sp_${g}_${b}_$i.json > $O/sp_last.log 2>&1 || say "speed $g $b $i FAILED: $(tail -1 $O/sp_last.log)"; done; done; say "speed $g done"; }
SM="--model models/smollm2-360m-instruct-q8_0.gguf --tokenizer models/tokenizer.json"; L1="--model models/Llama-3.2-1B-Instruct-Q8_0.gguf --tokenizer models/llama-3.2-tokenizer.json"
sp gpu-smol 6 $SM --backend cuda --max-ctx 4096 --prompt-tokens 512,2048 --gen-tokens 128
sp gpu-smol-kvx 6 $SM --backend cuda --cache kvcachex --max-ctx 4096 --prompt-tokens 512,2048 --gen-tokens 128
sp gpu-llama1b 6 $L1 --backend cuda --max-ctx 4096 --prompt-tokens 512,2048 --gen-tokens 128
sp cpu-smol 6 $SM --kv-dtype f16 --threads $(nproc) --max-ctx 1024 --prompt-tokens 512 --gen-tokens 64
python3 /content/compare.py $O | tee -a $O/summary.txt
t(){ n=$1; shift; "$@" > $O/$n.log 2>&1; say "$n exit $?: $(grep '^test result' $O/$n.log | awk '{p+=$4;f+=$6} END{print p+0" passed, "f+0" failed"}') $(grep 'FAILED$' $O/$n.log | cut -d' ' -f2 | tr '\n' ' ')"; }
C="cargo test --release --locked --features kvcachex-cuda --no-fail-fast"
t tests_default $C -- --test-threads=1
t tests_model $C --test batch --test kvcachex --test model_correctness --test tokenizer --test second_model -- --ignored --test-threads=1
t tests_kquant $C --test cuda kquant -- --test-threads=1 --nocapture
bench(){ n=$1; $2 --port 8091 > $O/s1.log 2>&1 & a=$!; $3 --port 8092 > $O/s2.log 2>&1 & b=$!
  for p in 8091 8092; do for _ in $(seq 120); do curl -sf http://127.0.0.1:$p/health >/dev/null && break; sleep 1; done; done
  python3 scripts/guess_bench.py http://127.0.0.1:8091 http://127.0.0.1:8092 5 128 > $O/guess_$n.jsonl 2> $O/guess_$n.err; say "guess $n exit $?"; grep ratio_median $O/guess_$n.jsonl | tee -a $O/summary.txt; kill $a $b; wait $a $b 2>/dev/null; }
for m in "smol smollm2-360m-instruct-q8_0.gguf" "qwen qwen2.5-0.5b-instruct-q8_0.gguf"; do set -- $m
  M="/content/mi_new serve --model models/$2 --cache kvcachex --kv-dtype f16 --threads $(nproc) --max-ctx 1024"; bench $1 "$M" "$M --no-guess"; done
say DONE
