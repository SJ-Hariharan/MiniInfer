#!/usr/bin/env python3
"""Summarise scripts/eng/bench_mem_ab.sh output. Per (config, context): peak RSS and (macOS)
peak memory footprint from /usr/bin/time, and prefill/decode tok/s, as median [min-max] over
rounds. Against a baseline label: per-round ratios (candidate / baseline, same round and
context), median [min-max], and whether every round moved in the same direction. Also checks
that every config produced the same first-run tokens."""
import glob, json, os, re, statistics, sys

d = sys.argv[1]
base = sys.argv[2] if len(sys.argv) > 2 else None
data = {}  # (label, ctx) -> {round: {...}}
for f in sorted(glob.glob(os.path.join(d, "*_c*_r*.txt"))):
    m = re.match(r"(.+)_c(\d+)_r(\d+)\.txt$", os.path.basename(f))
    label, ctx, rnd = m.group(1), int(m.group(2)), int(m.group(3))
    txt = open(f).read()
    e = {}
    mm = re.search(r"(\d+)\s+maximum resident set size", txt)  # macOS, bytes
    if mm:
        e["rss"] = int(mm.group(1)) / 2**20
    mm = re.search(r"Maximum resident set size \(kbytes\): (\d+)", txt)  # Linux
    if mm:
        e["rss"] = int(mm.group(1)) / 1024
    mm = re.search(r"(\d+)\s+peak memory footprint", txt)
    if mm:
        e["foot"] = int(mm.group(1)) / 2**20
    vr = f[:-4] + ".vram"
    if os.path.exists(vr):
        vals = [int(x) for x in open(vr).read().split() if x.strip().isdigit()]
        if vals:
            e["vram"] = max(vals)
    js = f[:-4] + ".json"
    if os.path.exists(js):
        rep = json.load(open(js))
        if "rss" not in e and rep.get("peak_rss_bytes"):
            e["rss"] = rep["peak_rss_bytes"] / 2**20
        c = rep["cases"][0]
        e["dec"] = statistics.median(r["decode_tok_s"] for r in c["runs"])
        e["pre"] = statistics.median(r["prefill_tok_s"] for r in c["runs"])
        e["toks"] = c["output_tokens_first_run"]
    data.setdefault((label, ctx), {})[rnd] = e


def s(x, p=1):
    return f"{statistics.median(x):.{p}f} [{min(x):.{p}f}-{max(x):.{p}f}]" if x else "-"


keys = ["rss", "foot", "vram", "pre", "dec"]
print("| config | ctx | rounds | peak RSS MiB | peak footprint MiB | peak VRAM MiB (nvidia-smi) | prefill tok/s | decode tok/s |")
print("|---|---:|---:|---|---|---|---|---|")
for (label, ctx), rounds in sorted(data.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    v = {k: [r[k] for r in rounds.values() if k in r] for k in keys}
    print(f"| {label} | {ctx} | {len(rounds)} | {s(v['rss'])} | {s(v['foot'])} | {s(v['vram'], 0)} | "
          f"{s(v['pre'], 2)} | {s(v['dec'], 2)} |")

if base:
    print()
    print(f"Ratios candidate / {base}, per round (median [min-max]; 'same dir' = every round on one side of 1):")
    print("| config | ctx | peak RSS | peak footprint | peak VRAM | prefill | decode |")
    print("|---|---:|---|---|---|---|---|")
    for (label, ctx), rounds in sorted(data.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        if label == base or (base, ctx) not in data:
            continue
        b = data[(base, ctx)]
        cells = []
        for k in keys:
            rs = [rounds[r][k] / b[r][k] for r in rounds if r in b and k in rounds[r] and k in b[r]]
            if not rs:
                cells.append("-")
                continue
            same = all(x < 1 for x in rs) or all(x > 1 for x in rs)
            cells.append(f"{s(rs, 3)}{' same dir' if same else ''}")
        print(f"| {label} | {ctx} | " + " | ".join(cells) + " |")

toks = {}
for (label, ctx), rounds in data.items():
    for r in rounds.values():
        if "toks" in r:
            toks.setdefault(ctx, set()).add(tuple(r["toks"]))
print()
for ctx in sorted(toks):
    print(f"ctx {ctx}: {'identical' if len(toks[ctx]) == 1 else 'DIFFERENT'} first-run tokens across configs and rounds")
