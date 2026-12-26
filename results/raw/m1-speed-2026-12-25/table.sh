#!/bin/zsh
# README table: six cells, MiniInfer / llama.cpp with flash attention (default) / without
cd WORK; export PYTHONDONTWRITEBYTECODE=1 RAW=$PWD/table-raw.jsonl
c(){ REPS=$5 python3 ab.py $1 $2 $3 $4 llama llama-fa0 prof-final | sed "s/^/$1 $2: /" }
c s 512 64 5 2; c 1b 512 64 5 2; c s 2048 64 5 1; c 3b 512 48 3 1; c 1b 2048 48 4 1; c 3b 2048 32 3 1; echo TABLE DONE
