#!/usr/bin/env bash
# Downloads the one validated model (SmolLM2-360M-Instruct Q8_0 GGUF) and its tokenizer into
# models/ and verifies their sha256. Skips files that are already present and correct.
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

fetch https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/main/smollm2-360m-instruct-q8_0.gguf \
  models/smollm2-360m-instruct-q8_0.gguf 48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201
fetch https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/tokenizer.json \
  models/tokenizer.json 9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c
