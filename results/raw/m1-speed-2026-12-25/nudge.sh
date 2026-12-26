#!/bin/zsh
# Rounding noise of the perplexity: silu moved by -1/0/+1 unit in the last digit (NUDGE=1..), or in Candle's form (100). nudge.sh MODEL TOKENIZER NAME NUDGE...
cd WORK; M=MODELS; m=$1; t=$2; n=$3; shift 3
for v in $@; do echo "$n nudge $v: $(NUDGE=$v target-prof/release/mininfer perplexity --threads 4 --model $M/$m --tokenizer $M/$t --file ../mininfer-hyg/eval/ppl_corpus_v1.txt --ctx 512 --kv-dtype f16 | grep '^ppl')" | tee -a nudge.txt; done
