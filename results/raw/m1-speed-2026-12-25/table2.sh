#!/bin/zsh
# Repeat of the two disturbed cells of table.sh, decided before looking at any new number: 40 s of rest between runs, every round is kept.
cd WORK; export PYTHONDONTWRITEBYTECODE=1 RAW=$PWD/table2-raw.jsonl PAUSE=40
c(){ REPS=$5 python3 ab.py $1 $2 $3 $4 llama llama-fa0 prof-final | sed "s/^/$1 $2: /" }
c 1b 2048 48 3 1; c 3b 2048 32 3 1; echo TABLE2 DONE
