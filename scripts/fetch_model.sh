#!/usr/bin/env bash
# Downloads a validated model and its tokenizer into models/ and verifies their sha256. Skips
# files that are already present and correct.
#   scripts/fetch_model.sh            SmolLM2-360M-Instruct Q8_0 (default; used by CI)
#   scripts/fetch_model.sh llama32    Llama-3.2-1B-Instruct Q8_0 (second validated model, 1.3 GB)
#   scripts/fetch_model.sh llama32-3b Llama-3.2-3B-Instruct Q4_K_M (2.0 GB)
#   scripts/fetch_model.sh llama31-8b Llama-3.1-8B-Instruct Q4_K_M (4.9 GB)
#   scripts/fetch_model.sh qwen2.5    Qwen2.5-0.5B-Instruct Q8_0 (676 MB)
#   scripts/fetch_model.sh qwen3      Qwen3-0.6B Q8_0 (639 MB)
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
  qwen2.5)
    fetch https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf \
      models/qwen2.5-0.5b-instruct-q8_0.gguf ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e
    fetch https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/tokenizer.json \
      models/qwen2.5-tokenizer.json c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539
    ;;
  qwen3)
    fetch https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf \
      models/qwen3-0.6b-q8_0.gguf 9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031
    fetch https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/tokenizer.json \
      models/qwen3-tokenizer.json aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4
    ;;
  llama31-8b)
    fetch https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
      models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf 7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c
    fetch https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/resolve/main/tokenizer.json \
      models/llama-3.2-tokenizer.json 6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b
    ;;
  *) echo "unknown model '$1' (smollm2 | llama32 | llama32-3b | llama31-8b | qwen2.5 | qwen3)" >&2; exit 2 ;;
esac
