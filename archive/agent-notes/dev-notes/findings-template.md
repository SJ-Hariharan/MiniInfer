# MiniInfer benchmark findings

Copy this file, fill it in, and send it with your reviewed results folder. Use only numbers
from your result files. Leave a field blank if you don't know it, and write "n/a" if it does not apply.

## Run
- Date (UTC):
- MiniInfer commit (from `host.json`):
- Result folder id (`results/cross-hardware/<id>`):
- Steps that ran / failed (from `README.txt` and `failures.txt`):
- Did you edit or delete anything in the results before sending? What?

## Machine
- Machine type / CPU / cores (P+E if applicable):
- RAM:
- GPU (if any):
- OS and version:
- Power (battery / AC), cooling (fan / fanless), anything else running:
- Thread setting (`THREADS` or default):

## Model check
- Model SHA-256 matched `48ab3034...0201`? (yes / no)
- llama-bench version (if used):

## Results (medians; tok/s)

Prefill (prompt processing):

| backend | prompt | MiniInfer `prefill_tok_s` | llama.cpp `ppN` |
|---|---:|---:|---:|
| CPU | 128 | | |
| CPU | 512 | | |
| CPU | 1024 | | |
| GPU (Metal/CUDA) | 128 | | |
| GPU | 512 | | |
| GPU | 1024 | | |

Decode (generation after an N-token prompt):

| backend | context N | MiniInfer `decode_tok_s` | llama.cpp `tg64` at depth N |
|---|---:|---:|---:|
| CPU | 128 | | |
| CPU | 512 | | |
| CPU | 1024 | | |
| GPU | 128 | | |
| GPU | 512 | | |
| GPU | 1024 | | |

- MiniInfer peak RSS per backend (`peak_rss_bytes`):
- Optional perplexity (`scripts/eval_perplexity.sh`), MiniInfer vs llama.cpp:

## Observations
- Build problems, errors, warnings:
- Anything surprising (very noisy runs, throttling, a step much slower than others):
- Anything you want kept private, or that may be published (with or without your name):
