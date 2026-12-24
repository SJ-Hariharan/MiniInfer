#!/usr/bin/env bash
# A judge we did not write: llm-cachecheck 0.12.0 (https://pypi.org/project/llm-cachecheck/), unmodified, on 100 fixed two-turn conversations.
#   run.sh ARM OUT.json [N]     ARM: llama-default | llama-np1 | llama-ub60 | mininfer;  N: only the first N conversations
# Needs: llm-cachecheck on the PATH (pip install llm-cachecheck==0.12.0), and both engines built (scripts/demo.sh does that).
set -euo pipefail
arm=$1 out=$2 n=${3:-100}
cd "$(dirname "$0")/../../.."
port=${PORT:-18090} model=models/smollm2-360m-instruct-q8_0.gguf
llama=${LLAMA_SERVER:-studies/llama-cpp-cpu-reuse/work/llama.cpp/build/bin/llama-server}
common=(-m "$model" --host 127.0.0.1 --port "$port" -t 4 -c 2048 -ngl 0 -ctk f16 -ctv f16 -fa on -np 1 --cache-ram 0)
case $arm in
  llama-default) cmd=("$llama" "${common[@]}" -kvu) ;; # one slot with the cache layout that llama-server uses without -np
  llama-np1) cmd=("$llama" "${common[@]}") ;;
  llama-ub60) cmd=("$llama" "${common[@]}" -kvu -ub 60) ;;
  mininfer) cmd=("${CARGO_TARGET_DIR:-target}/release/mininfer" serve --model "$model" --tokenizer models/tokenizer.json --kv-dtype f16 --threads 4 --port "$port") ;;
  *) echo "unknown arm $arm" >&2; exit 2 ;;
esac
"${cmd[@]}" > "$out.server.log" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null || true' EXIT
for _ in $(seq 120); do curl -sf "http://127.0.0.1:$port/health" > /dev/null && break; sleep 0.5; done
status=0 # 0 no difference, 1 some answers differ, 2 inconclusive: all three are results here
llm-cachecheck --mode llamacpp --base-url "http://127.0.0.1:$port" --probes studies/llama-cpp-cpu-reuse/judge/conversations.jsonl --n "$n" --max-tokens 128 --out "$out" || status=$?
echo "llm-cachecheck exit status $status ($arm)"
[ "$status" -le 2 ]
