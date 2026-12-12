import json, re, statistics as st, sys, collections
rows=[json.loads(l) for l in open(sys.argv[1]) if l.startswith('{')]
g=collections.defaultdict(list)
for r in rows:
    wl, arm = r['label'].split('-',1); arm=arm.rsplit('-r',1)[0]
    m=re.search(r'peak (\d+)\), (\d+) decode steps, ([\d.]+) decode tok/s aggregate, ([\d.]+) s wall', r['summary'])
    g[(wl,arm)].append(dict(wall=float(m.group(4)), peak=int(m.group(1)), steps=int(m.group(2)), agg=float(m.group(3)),
        ttft50=r['ttft_p50']/1000, ttft90=r['ttft_p90']/1000, reused=r['reused_tokens'], rss=r['peak_rss_mib'], foot=r['peak_footprint_mib']))
def f(v): return f"{st.median(v):.2f} [{min(v):.2f}-{max(v):.2f}]"
print("| workload | arm | n | wall s | TTFT p50 s | TTFT p90 s | peak active | reused tok | peak footprint MiB | peak RSS MiB |")
print("|---|---|---:|---|---|---|---:|---:|---|---|")
for (wl,arm),v in g.items():
    print(f"| {wl} | {arm} | {len(v)} | {f([x['wall'] for x in v])} | {f([x['ttft50'] for x in v])} | {f([x['ttft90'] for x in v])} | {v[0]['peak']} | {v[0]['reused']} | {st.median([x['foot'] for x in v]):.0f} [{min(x['foot'] for x in v)}-{max(x['foot'] for x in v)}] | {st.median([x['rss'] for x in v]):.0f} |")
