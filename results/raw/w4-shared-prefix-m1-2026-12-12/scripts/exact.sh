#!/usr/bin/env bash
set -u
W=<this directory>
export CANDLE_DEQUANTIZE_ALL=1
C="--max-ctx 1280 --max-tokens 24 --max-batch 8"
$W/run.sh exact-contig $W/unique4.txt $W/exact $C --cache contiguous || echo FAIL contig
$W/run.sh exact-kvx-sh $W/unique4.txt $W/exact $C --cache kvcachex --prefix-caching --kvx-pool-blocks 240 --admission shared || echo FAIL sh
$W/run.sh exact-kvx-pr $W/unique4.txt $W/exact $C --cache kvcachex --prefix-caching --kvx-pool-blocks 240 --admission per-request || echo FAIL pr
