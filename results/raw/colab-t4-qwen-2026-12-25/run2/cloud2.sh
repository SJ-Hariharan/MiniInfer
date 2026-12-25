#!/usr/bin/env bash
# MiniInfer 0f50e97 + mi2.patch: tests, load, judge, Qwen against llama.cpp 06a0bf6. Self-contained.
set -uo pipefail
cd /content; mkdir -p out2; O=/content/out2; say(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a $O/summary.txt; }
say "cpu: $(lscpu | sed -n 's/^Model name: *//p') cores $(nproc) gpu: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
git clone -q https://github.com/SJ-Hariharan/MiniInfer mi && cd mi && git checkout -q 0f50e97fd7bc3948a36fe0ffc323ce2027de67a2 && git apply --index /content/mi2.patch || { say "patch failed"; exit 1; }
say "source 0f50e97 + patch sha256 $(sha256sum /content/mi2.patch | cut -c1-16)"
command -v cargo >/dev/null || { curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal --default-toolchain none; }
export PATH=$HOME/.cargo/bin:$PATH; rustup toolchain install >/dev/null 2>&1
for d in /usr/local/cuda/compat /usr/local/cuda/lib64/stubs /usr/lib64-nvidia; do [ -e $d/libcuda.so ] && { export LIBRARY_PATH=$d; break; }; done
export PATH=/usr/local/cuda/bin:$PATH LD_LIBRARY_PATH=/usr/lib64-nvidia:/usr/local/cuda/lib64 CUDA_COMPUTE_CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d .)
( git init -q /content/llama && cd /content/llama && git fetch -q --depth 1 https://github.com/ggml-org/llama.cpp 06a0bf6714f1b4192af5a0e7e777dbedd699f95b && git checkout -q FETCH_HEAD &&
  cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_BLAS=OFF -DLLAMA_CURL=OFF && cmake --build build -j 2 --target llama-perplexity ) > $O/llama_build.log 2>&1 & LB=$!
get(){ [ -f models/$2 ] || curl -sSfL -o models/$2 https://huggingface.co/$1; echo "$3  models/$2" | sha256sum -c - ; }
mkdir -p models
get Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf qwen2.5.gguf ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e | tee -a $O/summary.txt
get Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf qwen3.gguf 9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031 | tee -a $O/summary.txt
get Qwen/Qwen2.5-0.5B-Instruct/resolve/main/tokenizer.json qwen2.5.json c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539 | tee -a $O/summary.txt
get Qwen/Qwen3-0.6B/resolve/main/tokenizer.json qwen3.json aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4 | tee -a $O/summary.txt
./scripts/fetch_model.sh > $O/fetch.log 2>&1; say "SmolLM2 exit $?"
cargo build --release --locked --features kvcachex-cuda > $O/build.log 2>&1; say "build exit $?"; wait $LB; say "llama.cpp build exit $?"
t(){ n=$1; shift; "$@" > $O/$n.log 2>&1; say "$n exit $?: $(grep -c '^test .* ok$' $O/$n.log) ok, $(grep -c 'FAILED$' $O/$n.log) failed: $(grep 'FAILED$' $O/$n.log | cut -d' ' -f2 | tr '\n' ' ')"; }
t tests_default cargo test --release --locked --features kvcachex-cuda --no-fail-fast -- --test-threads=1
t tests_model cargo test --release --locked --features kvcachex-cuda --no-fail-fast --test batch --test kvcachex --test model_correctness -- --ignored --test-threads=1
B=target/release/mininfer; SM="--model models/smollm2-360m-instruct-q8_0.gguf --tokenizer models/tokenizer.json"
up(){ $B serve $SM --port 8099 "$@" > $O/server.log 2>&1 & SV=$!; for _ in $(seq 60); do curl -sf http://127.0.0.1:8099/health > /dev/null && return; sleep 1; done; say "server did not start: $(tail -2 $O/server.log)"; }
down(){ kill $SV; wait $SV 2>/dev/null; }
for r in 1 2; do for p in 1 4 8; do up --cache kvcachex --kv-dtype f16 --threads 4 --max-ctx 1024 --parallel $p; python3 scripts/serve_load.py http://127.0.0.1:8099 8 64 > $O/load_cpu_p${p}_r$r.json; say "load cpu parallel $p round $r exit $?: $(tr '\n' ' ' < $O/load_cpu_p${p}_r$r.json)"; down; done; done
for p in 1 8; do up --backend cuda --cache kvcachex --max-ctx 1024 --parallel $p; python3 scripts/serve_load.py http://127.0.0.1:8099 8 64 > $O/load_cuda_p$p.json; say "load cuda parallel $p exit $?: $(tr '\n' ' ' < $O/load_cuda_p$p.json)"; down; done
python3 -m venv /content/v > /dev/null 2>&1 || pip install -q virtualenv && [ -x /content/v/bin/pip ] || virtualenv -q /content/v; /content/v/bin/pip install -q llm-cachecheck==0.12.0
up --cache kvcachex --kv-dtype f16 --threads 4 --max-ctx 2048 --parallel 4
( while [ ! -e /content/stop ]; do python3 scripts/serve_load.py http://127.0.0.1:8099 2 96 >> $O/judge_background.jsonl; done ) & BG=$!
/content/v/bin/llm-cachecheck --base-url http://127.0.0.1:8099 --probes studies/llama-cpp-cpu-reuse/judge/conversations.jsonl --max-tokens 128 --hit-tolerance 32 --out $O/judge_parallel4.json > $O/judge.log 2>&1; J=$?; touch /content/stop; wait $BG; down
say "judge with company exit $J: $(python3 -c "import json;print(json.load(open('$O/judge_parallel4.json'))['summary'])"), background: $(grep -c answers_changed $O/judge_background.jsonl) rounds, $(grep answers_changed $O/judge_background.jsonl | grep -vc '"answers_changed": 0') with changes"
P=/content/llama/build/bin/llama-perplexity; F=eval/ppl_corpus_v1.txt; T=$(nproc)
for m in qwen2.5 qwen3; do
  for c in 512 2048; do
    $B perplexity --threads $T --model models/$m.gguf --tokenizer models/$m.json --file $F --ctx $c --kv-dtype f16 --out $O/${m}_mi_cpu_$c.json > $O/${m}_mi_cpu_$c.log 2>&1; say "$m ctx $c MI cpu exit $?: $(tail -1 $O/${m}_mi_cpu_$c.log)"
    $B perplexity --backend cuda --model models/$m.gguf --tokenizer models/$m.json --file $F --ctx $c --kv-dtype f16 --out $O/${m}_mi_cuda_$c.json > $O/${m}_mi_cuda_$c.log 2>&1; say "$m ctx $c MI cuda exit $?: $(tail -1 $O/${m}_mi_cuda_$c.log)"
    CUDA_VISIBLE_DEVICES= $P -t $T -m models/$m.gguf -f $F -c $c -ctk f16 -ctv f16 > $O/${m}_lc_$c.txt 2>&1; say "$m ctx $c llama.cpp cpu exit $?: $(grep -E 'Final estimate' $O/${m}_lc_$c.txt)"
  done
  for k in contiguous kvcachex; do $B verify-reuse --model models/$m.gguf --tokenizer models/$m.json --cache $k > $O/${m}_verify_$k.txt 2>&1; say "$m verify-reuse $k exit $?: $(grep -c '^exact' $O/${m}_verify_$k.txt) exact, $(grep -ciE '^(differ|FAIL)' $O/${m}_verify_$k.txt) differ"; done
  $B run --backend cuda --model models/$m.gguf --tokenizer models/$m.json --prompt "What is the capital of France?" --max-tokens 200 > $O/${m}_cuda_run.txt 2>&1; say "$m cuda run exit $?: $(tail -2 $O/${m}_cuda_run.txt | head -1)"
done
P=/content/llama/build/bin/llama-perplexity; T=$(nproc)
for m in qwen3 qwen2.5; do
  $B perplexity --threads $T --model models/$m.gguf --tokenizer models/$m.json --file /content/long.txt --ctx 2048 --chunks 24 --kv-dtype f16 --out $O/${m}_long_mi.json > $O/x.log 2>&1; say "$m long MI: $(tail -1 $O/x.log)"
  CUDA_VISIBLE_DEVICES= $P -t $T -m models/$m.gguf -f /content/long.txt -c 2048 --chunks 24 -ctk f16 -ctv f16 > $O/${m}_long_lc.txt 2>&1; say "$m long: $(python3 scripts/ppl_blocks.py $O/${m}_long_mi.json $O/${m}_long_lc.txt)"; say "$m long llama.cpp: $(grep -oE 'PPL = .*' $O/${m}_long_lc.txt)"
done
say DONE
