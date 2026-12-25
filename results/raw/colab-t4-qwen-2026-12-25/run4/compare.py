import json, glob, statistics as st, sys
O = sys.argv[1]
for tag in sorted({f.split('/')[-1].rsplit('_', 2)[0] for f in glob.glob(O + '/sp_*.json')}):
    rounds = sorted(int(f.rsplit('_', 1)[1][:-5]) for f in glob.glob(f'{O}/{tag}_new_*.json'))
    d = {b: [json.load(open(f'{O}/{tag}_{b}_{i}.json'))['cases'] for i in rounds] for b in ('old', 'new')}
    for k in range(len(d['new'][0])):
        p = d['new'][0][k]['prompt_tokens']
        same = all(d['old'][i][k]['output_tokens_first_run'] == d['new'][i][k]['output_tokens_first_run'] for i in range(len(rounds)))
        for m in ('prefill_tok_s', 'decode_tok_s'):
            o, n = ([c[k][m]['median'] for c in d[b]] for b in ('old', 'new')); r = [b / a for a, b in zip(o, n)]
            print(f"{tag} prompt {p} {m}: main {st.median(o):.1f} branch {st.median(n):.1f} ratio median {st.median(r):.3f} range {min(r):.3f}-{max(r):.3f} n {len(r)} same tokens {same}")
