#!/usr/bin/env python3
"""Applies the rule of PREDICTIONS.md to the files of run.sh: judge.py OUTDIR. Exits with 1 if the files do not show what their labels say."""
import json
import os
import re
import statistics as st
import sys

d, ISA, failed = sys.argv[1], {"base": "Avx512Vnni", "old": "Avx512", "new": "Avx512"}, []
digests = {}
for line in open(os.path.join(d, "digests.txt")):
    fmt, _, _, sha = (line.split() + [""])[:4]
    digests.setdefault(fmt, []).append(sha)
print("| format | arm | prompt tok/s | decode tok/s |\n|---|---|---:|---:|")
ratios = []
for fmt in ("Q8_0", "Q4_K"):
    speed = {}
    for arm in ISA:
        for r in range(5):
            x = json.load(open(os.path.join(d, f"speed_{fmt}", f"{arm}_r{r}.json")))
            isa, dtypes = x["settings"]["cpu_isa"], set(dict(x["model"]["load"]["dtypes"])) - {"F32"}
            if isa != ISA[arm] or dtypes != {fmt.replace("_K", "K")} or x["cases"][0]["prompt_tokens"] != 2048:
                sys.exit(f"{fmt} {arm} round {r}: {isa}, {dtypes}")
            speed.setdefault(arm, []).append([st.median(q[k] for q in x["cases"][0]["runs"]) for k in ("prefill_tok_s", "decode_tok_s")])
        print(f"| {fmt} | {arm} | " + " | ".join(f"{st.median(v):.1f}" for v in zip(*speed[arm])) + " |")
    same = len(digests[fmt]) == 5 and len(set(digests[fmt])) == 1 and re.fullmatch("[0-9a-f]{64}", digests[fmt][0]) is not None
    for a, b in (("new", "old"), ("old", "base"), ("new", "base")):
        pre, dec = ([x[i] / y[i] for x, y in zip(speed[a], speed[b])] for i in (0, 1))
        ratios.append(f"| {fmt} | {a} / {b} | " + " | ".join(f"{st.median(q):.3f} ({min(q):.3f}-{max(q):.3f})" for q in (pre, dec)) + f" | {'same' if same else 'DIFFERENT'} |")
        if (a, b) == ("new", "old"):
            failed += [f"{fmt}: {w}" for ok, w in ((same, "digests differ"), (st.median(pre) >= 1.10, "prompt below 1.10"), (min(pre) >= 1.0, "a round below 1.00"),
                                                  (st.median(dec) >= 0.98, "decoding below 0.98")) if not ok]
print("\n| format | ratio | prompt | decode | digests |\n|---|---|---|---|---|\n" + "\n".join(ratios))
print("\n512-bit attention: " + ("KEEP" if not failed else "DROP: " + "; ".join(failed)))
