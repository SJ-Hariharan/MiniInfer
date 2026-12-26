#!/bin/zsh
# The checks on real models that follow a change of the CPU code. Results in checks/.
R=REPO; E=$R/../eng-2026-12-25; M=MODELS; B=$R/target/release/mininfer; O=$E/checks; mkdir -p $O; cd $R
shasum -a 256 $B > $O/binary.txt; git rev-parse HEAD >> $O/binary.txt; git diff HEAD -- src | shasum -a 256 >> $O/binary.txt
vr(){ n=$1; m=$2; t=$3; shift 3; $B verify-reuse --model $M/$m --tokenizer $M/$t --file eval/ppl_corpus_v1.txt "$@" > $O/verify_$n.txt 2>&1; echo "verify $n exit $?" | tee -a $O/summary.txt; }
S="smollm2-360m-instruct-q8_0.gguf tokenizer.json"; L1="Llama-3.2-1B-Instruct-Q8_0.gguf llama-3.2-tokenizer.json"; L3="Llama-3.2-3B-Instruct-Q4_K_M.gguf llama-3.2-tokenizer.json"
vr smol_plain ${=S} --kv-dtype f16 --tokens 1100; vr smol_kvx ${=S} --cache kvcachex --kv-dtype f16 --tokens 1100; vr smol_kvx_int8 ${=S} --cache kvcachex --kv-dtype int8 --tokens 600
vr 1b_plain ${=L1} --kv-dtype f16 --tokens 600; vr 1b_kvx ${=L1} --cache kvcachex --kv-dtype f16 --tokens 600; vr 3b_plain ${=L3} --kv-dtype f16 --tokens 200; vr 3b_kvx ${=L3} --cache kvcachex --kv-dtype f16 --tokens 200
pp(){ $B perplexity --threads 4 --model $M/$2 --tokenizer $M/$3 --file eval/ppl_corpus_v1.txt --ctx 512 --kv-dtype f16 > $O/ppl_$1.txt 2>&1; echo "ppl $1 exit $?" | tee -a $O/summary.txt; tail -2 $O/ppl_$1.txt; }
lp(){ $E/llm/build/bin/llama-perplexity -t 4 -m $M/$2 -f eval/ppl_corpus_v1.txt -c 512 -ngl 0 -dev none -ctk f16 -ctv f16 > $O/ppl_$1_llama.txt 2>&1; grep "Final est" $O/ppl_$1_llama.txt; }
pp smol ${=S}; lp smol ${=S}; pp 1b ${=L1}; lp 1b ${=L1}; pp 3b ${=L3}; lp 3b ${=L3}
# the 100 questions of the demo, MiniInfer only
mkdir -p $O/demo/scripts $O/demo/examples; cp scripts/demo.py $O/demo/scripts/; cp -R examples/demo $O/demo/examples/
python3 - $O/demo/scripts/demo.py <<'P'
import sys,re
p=sys.argv[1]; s=open(p).read(); n=s.replace('p = argparse','LLAMA_ARMS = {}\np = argparse',1); assert n!=s; open(p,'w').write(n)
P
python3 $O/demo/scripts/demo.py --model $M/${=S%% *} --tokenizer $M/tokenizer.json --mininfer $B --llama-server none --all --out $O/demo_mininfer.json > $O/demo.txt 2>&1; echo "demo exit $?" | tee -a $O/summary.txt; tail -3 $O/demo.txt
echo CHECKS DONE
