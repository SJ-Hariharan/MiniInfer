#!/bin/bash
# The runs of PREDICTIONS.md, one after the other. Usage: run.sh cache|cache-repeat <512|2048> <runs>|ppl OUT_DIR   (see the variables)
# MININFER, LLAMA (llama-perplexity), MODELS and TEXT name the programs and files.
set -u
O=${!#}; mkdir -p "$O"
others() { # CPU use of all other programs, in cores, every 5 seconds
  while :; do ps -Ao %cpu=,comm= | awk '!/mininfer|llama-perplexity|kernel_task| ps$/ {s+=$1} END {printf "%.2f\n", s/100}'; sleep 5; done
}
cache() { # name tokens runs max_ctx
  sleep "${REST:-120}"
  others > "$O/$1.others" & w=$!
  "$MININFER" bench --scenario cache-ab --model "$MODELS/smollm2-360m-instruct-q8_0.gguf" --tokenizer "$MODELS/tokenizer.json" --prompt-tokens "$2" --gen-tokens 200 --runs "$3" \
    --warmup 1 --kv-dtype f16 --threads 4 --max-ctx "$4" --out "$O/$1.json" > "$O/$1.txt" 2>&1
  c=$?; kill $w; echo "$1 exit $c $(date '+%H:%M:%S') other programs, cores: $(sort -n "$O/$1.others" | awk '{a[NR]=$1} END {printf "median %.2f max %.2f (%d samples)", a[int((NR+1)/2)], a[NR], NR}')" | tee -a "$O/log.txt"
}
ppl() {
  M=$MODELS/Llama-3.2-3B-Instruct-Q4_K_M.gguf
  "$MININFER" perplexity --threads 4 --model "$M" --tokenizer "$MODELS/llama-3.2-tokenizer.json" --file "$TEXT" --ctx 2048 --chunks 24 --kv-dtype f16 --out "$O/llama3b_mininfer.json" > "$O/llama3b_mininfer.txt" 2>&1
  echo "mininfer exit $? $(date '+%H:%M:%S')" | tee -a "$O/log.txt"
  "$LLAMA" -t 4 -m "$M" -f "$TEXT" -c 2048 --chunks 24 -ngl 0 -dev none -ctk f16 -ctv f16 > "$O/llama3b_llamacpp.txt" 2>&1
  echo "llama.cpp exit $? $(date '+%H:%M:%S')" | tee -a "$O/log.txt"
  "$LLAMA" -t 4 -m "$M" -f "$TEXT" -c 2048 --chunks 24 -ngl 0 -dev none -ctk f16 -ctv f16 -fa off > "$O/llama3b_llamacpp_nofa.txt" 2>&1
  echo "llama.cpp -fa off exit $? $(date '+%H:%M:%S')" | tee -a "$O/log.txt"
}
case $1 in
cache) cache 512_a 512 5 800; cache 2048_a 2048 5 2300; cache 512_b 512 7 800; cache 2048_b 2048 5 2300 ;;
cache-repeat) cache "$2_repeat" "$2" "$3" $([ "$2" = 512 ] && echo 800 || echo 2300) ;;
ppl) ppl ;;
esac
