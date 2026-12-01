#!/usr/bin/env bash
# Perplexity agreement: MiniInfer vs llama.cpp (llama-perplexity) on the same GGUF, the same text
# (eval/ppl_corpus_v1.txt, sha256 recorded in the outputs), n_ctx 512, f32 and f16 KV, CPU and
# Metal. Runs sequentially. MiniInfer's `perplexity` command reproduces llama-perplexity's
# chunking and second-half scoring (src/eval.rs). Raw output: results/raw/perplexity/.
# This corpus is a snapshot of the project's own docs: it checks implementation agreement, not
# absolute model quality, and its PPL is not comparable with published wikitext numbers.
# Usage: [THREADS=n] [OUT=dir] [TOK=tokenizer.json] [CTX=512] scripts/eval_perplexity.sh [model.gguf] [label]
# (E17 was run with THREADS=4 and the default OUT.)
set -euo pipefail
cd "$(dirname "$0")/.."
M=${1:-models/smollm2-360m-instruct-q8_0.gguf}
L=${2:-q8_0}
F=eval/ppl_corpus_v1.txt
TOK=${TOK:-models/tokenizer.json}
CTX=${CTX:-512}
OUT=${OUT:-results/raw/perplexity}   # friends: OUT=results/cross-hardware/perplexity (git-ignored)
THREADS=${THREADS:-}                  # empty: each tool's default (the M1 runs used THREADS=4)
MI_T=(); LC_T=()
if [ -n "$THREADS" ]; then MI_T=(--threads "$THREADS"); LC_T=(-t "$THREADS"); fi
mkdir -p "$OUT"
if command -v shasum >/dev/null; then SHA=(shasum -a 256); else SHA=(sha256sum); fi
"${SHA[@]}" "$F" "$M" | sed -E 's#  .*/#  #' > "$OUT/${L}_inputs_sha256.txt"
for kv in f32 f16; do
  echo "== MiniInfer CPU kv=$kv"
  ./target/release/mininfer perplexity --model "$M" --tokenizer "$TOK" ${MI_T[@]+"${MI_T[@]}"} \
    --file "$F" --ctx "$CTX" --kv-dtype "$kv" --out "$OUT/${L}_mininfer_cpu_$kv.json"
  if [ -x ./target/metal/release/mininfer ]; then
    echo "== MiniInfer Metal kv=$kv"
    ./target/metal/release/mininfer perplexity --backend metal --model "$M" --tokenizer "$TOK" \
      --file "$F" --ctx "$CTX" --kv-dtype "$kv" --out "$OUT/${L}_mininfer_metal_$kv.json"
  fi
  if command -v llama-perplexity >/dev/null; then
    echo "== llama.cpp CPU kv=$kv"
    llama-perplexity -m "$M" -f "$F" -c "$CTX" ${LC_T[@]+"${LC_T[@]}"} -ngl 0 -dev none -ctk "$kv" -ctv "$kv" \
      > "$OUT/${L}_llamacpp_cpu_$kv.txt" 2>&1 || echo "llama.cpp CPU kv=$kv failed (see log)"
    grep -E "Final estimate" "$OUT/${L}_llamacpp_cpu_$kv.txt" || true
    echo "== llama.cpp Metal kv=$kv"
    llama-perplexity -m "$M" -f "$F" -c "$CTX" -ngl 99 -ctk "$kv" -ctv "$kv" \
      > "$OUT/${L}_llamacpp_metal_$kv.txt" 2>&1 || echo "llama.cpp Metal kv=$kv failed (see log)"
    grep -E "Final estimate" "$OUT/${L}_llamacpp_metal_$kv.txt" || true
  fi
done
