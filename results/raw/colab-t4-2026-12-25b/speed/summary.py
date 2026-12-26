import json,glob,re,statistics as st,collections,sys
d=collections.defaultdict(lambda: collections.defaultdict(dict)); toks=collections.defaultdict(set)
for f in glob.glob(sys.argv[1]+'/sp_*_*.json'):
    g,b,i=re.match(r'.*/sp_(.+)_(old|new)_(\d+)\.json',f).groups()
    if len(sys.argv)<3 and i=='0': pass
    for c in json.load(open(f))['cases']:
        d[g,c['prompt_tokens']][b][int(i)]=(c['prefill_tok_s']['median'],c['decode_tok_s']['median'],c['runs'][0]['ttft_ms'])
        toks[g.replace('kvx-','').replace('kvx1b-',''),g,c['prompt_tokens'],b].add(tuple(c['output_tokens_first_run']))
for k in sorted(d):
    o=[]
    for b in ('old','new'):
        v=d[k][b]
        if v: o.append(f"{b} n={len(v)} prompt {st.median(x[0] for x in v.values()):.0f} [{min(x[0] for x in v.values()):.0f}-{max(x[0] for x in v.values()):.0f}] decode {st.median(x[1] for x in v.values()):.1f} [{min(x[1] for x in v.values()):.1f}-{max(x[1] for x in v.values()):.1f}]")
    if d[k]['old']:
        for j,n in ((0,'prompt'),(1,'decode')):
            r=[d[k]['new'][i][j]/d[k]['old'][i][j] for i in d[k]['old'] if i in d[k]['new']]
            o.append(f"{n} new/old {st.median(r):.3f} [{min(r):.3f}-{max(r):.3f}]")
    print(k,' | '.join(o))
print({k:len(v) for k,v in toks.items() if len(v)>1})
for g in {(k[1],k[2]) for k in toks}:
    a=[toks[k] for k in toks if (k[1],k[2])==g]
    if len(a)==2: print(g,'same tokens old/new:',a[0]==a[1])
