#!/usr/bin/env bash
# Downloads a validated model and its tokenizer into models/ and verifies their sha256. Skips
# files that are already present and correct.
#   scripts/fetch_model.sh            SmolLM2-360M-Instruct Q8_0 (default; used by CI)
#   scripts/fetch_model.sh llama32    Llama-3.2-1B-Instruct Q8_0 (second validated model, 1.3 GB)
#   scripts/fetch_model.sh llama32-3b Llama-3.2-3B-Instruct Q4_K_M (2.0 GB)
#   scripts/fetch_model.sh llama31-8b Llama-3.1-8B-Instruct Q4_K_M (4.9 GB)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models

fetch() { # url dest sha256
  local url=$1 dest=$2 want=$3 got
  if [ -f "$dest" ]; then
    got=$(sha_of "$dest")
    if [ "$got" = "$want" ]; then echo "ok (cached) $dest"; return; fi
    echo "sha256 mismatch for existing $dest; re-downloading" >&2
  fi
  curl -fL --retry 3 -o "$dest.part" "$url"
  got=$(sha_of "$dest.part")
  if [ "$got" != "$want" ]; then
    rm -f "$dest.part"
    echo "sha256 mismatch for $url: got $got, want $want" >&2
    exit 1
  fi
  mv "$dest.part" "$dest"
  echo "ok $dest"
}

sha_of() {
  if command -v sha256sum >/dev/null; then sha256sum "$1" | awk '{print $1}'
  else shasum -a 256 "$1" | awk '{print $1}'; fi
}

case "${1:-smollm2}" in
  smollm2)
    fetch https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/main/smollm2-360m-instruct-q8_0.gguf \
      models/smollm2-360m-instruct-q8_0.gguf 48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201
    fetch https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/tokenizer.json \
      models/tokenizer.json 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c
    ;;
  llama32)
    # GGUF converted by bartowski with llama.cpp; tokenizer.json from an ungated mirror of Meta's
    # repository (MiniInfer checks that every GGUF vocabulary entry maps to the same id).
    fetch https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q8_0.gguf \
      models/Llama-3.2-1B-Instruct-Q8_0.gguf 432f310a77f4650a88d0fd59ecdd7cebed8d684bafea53cbff0473542964f0c3
    fetch https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/resolve/main/tokenizer.json \
      models/llama-3.2-tokenizer.json 6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b
    ;;
  llama32-3b)
    # Scale-up ladder (E44). Llama-3.2/3.1 share one tokenizer.json (same sha256 as llama32's).
    fetch https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/main/Llama-3.2-3B-Instruct-Q4_K_M.gguf \
      models/Llama-3.2-3B-Instruct-Q4_K_M.gguf 6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff
    fetch https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/resolve/main/tokenizer.json \
      models/llama-3.2-tokenizer.json 6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b
    ;;
  llama31-8b)
    fetch https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
      models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf 7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c
    fetch https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/resolve/main/tokenizer.json \
      models/llama-3.2-tokenizer.json 6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b
    ;;
  *) echo "unknown model '$1' (smollm2 | llama32 | llama32-3b | llama31-8b)" >&2; exit 2 ;;
esac
