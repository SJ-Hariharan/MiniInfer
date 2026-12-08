#!/usr/bin/env python3
"""Summarise scripts/eng/bench_env_ab.sh output: per (config, prompt length) the decode and
prefill tok/s of every measured request (median [min-max]), and, against a baseline label, the
ratio of per-round medians (candidate / baseline, same round), median [min-max] over rounds.
Also checks that every config produced the same first-run tokens."""
import glob, json, os, re, statistics, sys

d = sys.argv[1]
base = sys.argv[2] if len(sys.argv) > 2 else None
data = {}  # (label, n) -> {round: {"dec": [...], "pre": [...], "toks": [...]}}
for f in sorted(glob.glob(os.path.join(d, "*_r*.json"))):
    m = re.match(r"(.+)_r(\d+)\.json$", os.path.basename(f))
    label, rnd = m.group(1), int(m.group(2))
    rep = json.load(open(f))
    for c in rep["cases"]:
        e = data.setdefault((label, c["prompt_tokens"]), {}).setdefault(rnd, {})
        e["dec"] = [r["decode_tok_s"] for r in c["runs"]]
        e["pre"] = [r["prefill_tok_s"] for r in c["runs"]]
        e["toks"] = c["output_tokens_first_run"]

def s(x):
    return f"{statistics.median(x):.2f} [{min(x):.2f}-{max(x):.2f}]"

print("| config | prompt | rounds | decode tok/s | prefill tok/s | decode ratio vs base | prefill ratio vs base |")
print("|---|---:|---:|---|---|---|---|")
for (label, n), rounds in sorted(data.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    dec = [v for r in rounds.values() for v in r["dec"]]
    pre = [v for r in rounds.values() for v in r["pre"]]
    rd = rp = "-"
    if base and label != base and (base, n) in data:
        b = data[(base, n)]
        common = sorted(set(rounds) & set(b))
        xd = [statistics.median(rounds[k]["dec"]) / statistics.median(b[k]["dec"]) for k in common]
        xp = [statistics.median(rounds[k]["pre"]) / statistics.median(b[k]["pre"]) for k in common]
        if common:
            rd, rp = s(xd), s(xp)
    print(f"| {label} | {n} | {len(rounds)} | {s(dec)} | {s(pre)} | {rd} | {rp} |")
toks = {}
for (label, n), rounds in data.items():
    for r in rounds.values():
        toks.setdefault(n, set()).add(tuple(r["toks"]))
print("\nfirst-run tokens identical across configs and rounds:",
      {n: len(v) == 1 for n, v in sorted(toks.items())})
