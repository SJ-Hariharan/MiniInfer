"""Summarize the Metal SDPA A/B (results/raw/metal_sdpa/round*_<arm>.json).

Per (arm, context): median over rounds of each round's median, and min-max over rounds,
for prefill tok/s, TTFT and decode tok/s separately. Change = candidate median / baseline
median - 1. Every number is read from the raw files.
"""
import glob
import json
import os
import re
import statistics
import sys

d = sys.argv[1] if len(sys.argv) > 1 else "results/raw/metal_sdpa"
acc = {}
fused = {}
for p in sorted(glob.glob(os.path.join(d, "round*_*.json"))):
    m = re.match(r"round(\d+)_(.+)\.json", os.path.basename(p))
    arm = m.group(2)
    r = json.load(open(p))
    fused.setdefault(arm, []).append(r["settings"].get("fused_decode_layer_calls"))
    for c in r["cases"]:
        a = acc.setdefault((arm, c["prompt_tokens"]), {"pp": [], "tg": [], "ttft": []})
        a["pp"].append(c["prefill_tok_s"]["median"])
        a["tg"].append(c["decode_tok_s"]["median"])
        a["ttft"].append(c["ttft_ms"]["median"])


def cell(v, k=1):
    return f"{statistics.median(v):.{k}f} ({min(v):.{k}f}-{max(v):.{k}f})"


ctxs = sorted({k[1] for k in acc})
lines = [f"Rounds per arm: {', '.join(f'{a}={len(v)}' for a, v in fused.items())}. "
         f"Fused layer-calls per process: {fused}.", "",
         "| context | metric | matmul (baseline) | metal-sdpa (candidate) | change of medians |",
         "|---:|---|---:|---:|---:|"]
for n in ctxs:
    b, c = acc.get(("matmul", n)), acc.get(("metal-sdpa", n))
    if not (b and c):
        continue
    for key, name, k in (("pp", "prefill tok/s", 1), ("ttft", "TTFT ms", 1), ("tg", "decode tok/s", 2)):
        ch = statistics.median(c[key]) / statistics.median(b[key]) - 1
        lines.append(f"| {n} | {name} | {cell(b[key], k)} | {cell(c[key], k)} | {ch * 100:+.1f}% |")
out = "\n".join(lines)
open(os.path.join(d, "summary.md"), "w").write(out + "\n")
print(out)
