#!/usr/bin/env python3
"""Paired ratios KVCacheX blocks / contiguous cache from `mininfer bench --scenario cache-ab --out X.json`.

    python3 summarize.py X.json [Y.json ...]

One line per file, then all rounds of a prompt length together. A ratio compares the two arms within one round.
"""
import json
import os
import statistics as st
import sys


def show(name, pairs):
    out = f"{name:28} n={len(pairs):2}"
    for i, what in enumerate(("prefill", "decode")):
        r = [b[i] / a[i] for a, b in pairs]
        out += f"  {what} {st.median(r):.3f} ({min(r):.3f}-{max(r):.3f})"
    a, b = zip(*pairs)
    print(out + "  | medians, tokens/s: contiguous %.0f / %.1f, blocks %.0f / %.1f" % tuple(st.median(x[i] for x in v) for v in (a, b) for i in (0, 1)))


pooled = {}
for path in sys.argv[1:]:
    rounds = {}
    for x in json.load(open(path))["extra"]["raw"]:
        s = x["stats"]
        rounds.setdefault((x["prompt_tokens"], x["round"]), {})[x["arm"]] = (s["prefill_tok_s"], s["decode_tok_s"])
    for n in sorted({k[0] for k in rounds}):
        pairs = [(v["Contiguous"], v["Kvcachex"]) for k, v in sorted(rounds.items()) if k[0] == n]
        show(f"{os.path.basename(path)} [{n}]", pairs)
        pooled.setdefault(n, []).extend(pairs)
for n, pairs in sorted(pooled.items()):
    show(f"all [{n}]", pairs)
