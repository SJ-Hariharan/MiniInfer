#!/usr/bin/env bash
# W4: shared-prefix vs unique prompts, SmolLM2-360M Q8_0, CPU (M1, 4 P-cores), interleaved arms.
set -uo pipefail
W=<this directory>
OUT=$W/results; mkdir -p $OUT
COMMON="--max-ctx 1280 --max-tokens 32 --max-batch 8"
declare -a ARMS=(
 "contig|--cache contiguous"
 "kvx-default|--cache kvcachex --prefix-caching --admission shared"
 "kvx-pr-240|--cache kvcachex --prefix-caching --kvx-pool-blocks 240 --admission per-request"
 "kvx-sh-240|--cache kvcachex --prefix-caching --kvx-pool-blocks 240 --admission shared"
 "kvx-sh-240-f16|--cache kvcachex --prefix-caching --kvx-pool-blocks 240 --admission shared --kv-dtype f16"
)
for rep in 1 2 3; do
  for a in "${ARMS[@]}"; do
    label=${a%%|*}; args=${a#*|}
    echo "shared16 rep$rep $label $(date +%T)"
    $W/run.sh "shared16-$label-r$rep" $W/shared16.txt $OUT $COMMON $args >> $OUT/summary.jsonl || echo "FAIL $label" >> $OUT/summary.jsonl
  done
done
for rep in 1 2; do
  for a in "${ARMS[0]}" "${ARMS[2]}" "${ARMS[3]}"; do
    label=${a%%|*}; args=${a#*|}
    echo "unique16 rep$rep $label $(date +%T)"
    $W/run.sh "unique16-$label-r$rep" $W/unique16.txt $OUT $COMMON $args >> $OUT/summary.jsonl || echo "FAIL $label" >> $OUT/summary.jsonl
  done
done
echo DONE
