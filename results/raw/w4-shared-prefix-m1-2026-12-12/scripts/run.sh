#!/usr/bin/env bash
# usage: run.sh <label> <prompts> <out_dir> [extra batch args...]
set -euo pipefail
cd <mininfer checkout>
B=${BIN:-<target dir>/release/mininfer}
label=$1; prompts=$2; out=$3; shift 3
mkdir -p "$out"
/usr/bin/time -l "$B" batch --model models/smollm2-360m-instruct-q8_0.gguf --tokenizer models/tokenizer.json \
  --prompts-file "$prompts" --raw "$@" > "$out/$label.jsonl" 2> "$out/$label.err"
python3 - "$out/$label.jsonl" "$out/$label.err" "$label" <<'PY'
import json,sys,statistics as st,re
rs=[json.loads(l)['result'] for l in open(sys.argv[1])]
err=open(sys.argv[2]).read()
rss=int(re.search(r'(\d+)\s+maximum resident set size',err).group(1))/2**20
foot=re.search(r'(\d+)\s+peak memory footprint',err); foot=int(foot.group(1))/2**20 if foot else -1
summ=[l for l in err.splitlines() if 'requests, max batch' in l]
keys=list(rs[0].keys())
def q(v,p): v=sorted(v); return v[min(len(v)-1,int(p*len(v)))]
ttft=[r['first_token_ms'] for r in rs]; e2e=[r['finished_ms'] for r in rs]
reused=sum(r.get('reused_tokens',0) for r in rs)
print(json.dumps({'label':sys.argv[3],'n':len(rs),'ttft_p50':q(ttft,.5) if ttft else None,'ttft_p90':q(ttft,.9) if ttft else None,
 'reused_tokens':reused,'e2e_max_ms':max(e2e),'prompt_tokens':rs[0]['prompt_tokens'],'peak_rss_mib':round(rss),'peak_footprint_mib':round(foot),'summary':summ[-1] if summ else None}))
PY
