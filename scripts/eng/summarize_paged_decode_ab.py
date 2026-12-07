#!/usr/bin/env python3
"""Summarise scripts/eng/bench_paged_decode_ab.sh output (cache-decode-ab JSON files).

Per config and context: decode tok/s of every measured request (with --legacy-g1, rescaled by
G/(G+1) for files written before the divisor fix, Codex review finding P2), paged
attention ms per token from the adapter counter deltas (divided by G), and the paired ratio
paged/native for each (process, round) pair. Prints median [min-max] over all pairs.
"""
import glob, json, os, re, statistics, sys

d = sys.argv[1]
# Raw files written before commit aed2b25 divided by G+1 (Codex review P2): pass --legacy-g1.
legacy = "--legacy-g1" in sys.argv[2:]
rows = {}
for f in sorted(glob.glob(os.path.join(d, "*_r*.json"))):
    label = re.sub(r"_r\d+\.json$", "", os.path.basename(f))
    rep = json.load(open(f))
    gen = rep["settings"].get("gen_tokens") or None
    by = {}
    for r in rep["extra"]["raw"]:
        if not r["measured"]:
            continue
        g = len(r["generated_tokens"])
        tok_s = r["decode_tok_s"] * (g / (g + 1) if legacy else 1.0)
        attn = r["adapter_counter_delta_ns"]["paged_attention_ns"] / g / 1e6
        look = r["adapter_counter_delta_ns"]["slot_lookup_ns"] / g / 1e6
        key = (r["prompt_tokens"], r["round"])
        by.setdefault(key, {})[r["arm"]] = (tok_s, attn, look)
    for (n, rnd), arms in by.items():
        if len(arms) != 2:
            continue
        native = [v for k, v in arms.items() if "ontig" in k][0]
        paged = [v for k, v in arms.items() if "kvcachex" in k.lower()][0]
        e = rows.setdefault((label, n), {"native": [], "paged": [], "ratio": [], "attn": [], "look": []})
        e["native"].append(native[0]); e["paged"].append(paged[0])
        e["ratio"].append(paged[0] / native[0]); e["attn"].append(paged[1]); e["look"].append(paged[2])

def s(x, fmt="{:.2f}"):
    return f"{fmt.format(statistics.median(x))} [{fmt.format(min(x))}-{fmt.format(max(x))}]"

print("| config | ctx | pairs | native tok/s | paged tok/s | paged/native | paged attn ms/tok | lookup ms/tok |")
print("|---|---:|---:|---|---|---|---|---|")
for (label, n), e in sorted(rows.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    print(f"| {label} | {n} | {len(e['ratio'])} | {s(e['native'])} | {s(e['paged'])} | {s(e['ratio'])} | {s(e['attn'],'{:.1f}')} | {s(e['look'],'{:.3f}')} |")
