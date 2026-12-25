# run.sh ENGINE MODEL TOK OUT ROUNDS
cd "$(git rev-parse --show-toplevel)"; S=${S:?folder with the built programs and for the logs}
if [ $1 = mininfer ]; then c="$S/mininfer-guess serve --model models/$2 --tokenizer models/$3 --cache kvcachex --kv-dtype f16 --threads 4 --max-ctx 1024"; on=""; off="--no-guess"
else c="$S/llm/build/bin/llama-server -m models/$2 --host 127.0.0.1 -t 4 -c 1024 -ngl 0 -ctk f16 -ctv f16 -fa on -np 1 -kvu --cache-ram 0"; on="$6"; off=""; fi
$c --port 8091 $on 2> $4.s1.log >/dev/null & a=$!; $c --port 8092 $off 2> $4.s2.log >/dev/null & b=$!
for p in 8091 8092; do for _ in $(seq 120); do curl -sf http://127.0.0.1:$p/health >/dev/null && break; sleep 0.5; done; done
uptime >&2; python3 scripts/guess_bench.py http://127.0.0.1:8091 http://127.0.0.1:8092 $5 128 > $4; echo "exit $?"; kill $a $b; wait 2>/dev/null; grep ratio_median $4; uptime
