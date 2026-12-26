#!/usr/bin/env python3
"""Applies the rule of PREDICTIONS.md to the files of run.sh: judge.py OUTDIR. Exits with 1 if the files do not show what their labels say."""
import glob
import json
import os
import re
import statistics as st
import sys

d = sys.argv[1]
# label -> instruction set; the first is the baseline, the last the kernel that is judged
ISA = {"old": "Avx512Vnni", "new256": "Avx512Vnni", "new512": "Avx512"}
if glob.glob(os.path.join(d, "speed_*", "new-i8mm_r*.json")):
    ISA = {"old": "NeonDot", "new-dot": "NeonDot", "new-i8mm": "NeonI8mm"}
digests = {}
for line in open(os.path.join(d, "digests.txt")):
    fmt, arm, _, sha = (line.split() + [""])[:4]
    digests.setdefault(fmt, {})[arm] = sha

print("| format | arm | prompt tok/s | decode tok/s | prompt / old | decode / old | digest at every level |")
print("|---|---|---:|---:|---|---|---|")
verdicts = []
for path in sorted(glob.glob(os.path.join(d, "speed_*/"))):
    fmt = os.path.basename(path[:-1])[len("speed_"):]
    speed = {}
    for f in glob.glob(os.path.join(path, "*_r*.json")):
        arm, r = re.match(r"(.+)_r(\d+)\.json", os.path.basename(f)).groups()
        x = json.load(open(f))
        isa, dtypes = x["settings"]["cpu_isa"], dict(x["model"]["load"]["dtypes"])
        if isa != ISA[arm] or set(dtypes) - {"F32"} != {fmt.replace("_K", "K")}:
            sys.exit(f"{f}: runs {isa} with {dtypes}")
        runs = x["cases"][0]["runs"]
        speed.setdefault(arm, {})[int(r)] = tuple(st.median(q[k] for q in runs) for k in ("prefill_tok_s", "decode_tok_s"))
    if len({frozenset(v) for v in speed.values()}) != 1 or set(speed) != set(ISA):
        sys.exit(f"{path}: rounds are missing")
    sha = set(digests[fmt].values())
    same = len(sha) == 1 and re.fullmatch("[0-9a-f]{64}", min(sha)) is not None
    ratio = {}
    for arm in ISA:
        ratio[arm] = [[speed[arm][r][i] / speed["old"][r][i] for r in sorted(speed["old"])] for i in (0, 1)]
        cells = [f"{st.median(v[i] for v in speed[arm].values()):.1f}" for i in (0, 1)]
        cells += ["" if arm == "old" else f"{st.median(q):.3f} ({min(q):.3f}-{max(q):.3f})" for q in ratio[arm]]
        print("|", " | ".join([fmt, arm, *cells, "same" if same else "DIFFERENT"]), "|")
    _, (pre256, dec256), (pre, dec) = ratio.values()
    why = [w for ok, w in ((same, "digests differ"), (st.median(pre) >= 1.10, "prompt below 1.10"), (min(pre) >= 1.0, "a round below 1.00"),
                           (st.median(dec) >= 0.98, "decoding below 0.98")) if not ok]
    verdicts.append(f"- {fmt}, {list(ISA)[-1]}: " + ("KEEP" if not why else "DROP: " + ", ".join(why)))
    if fmt == "Q8_0" and "new256" in ISA:
        ok = same and st.median(pre256) >= 1.0 and st.median(dec256) >= 0.98
        verdicts.append("- Q8_0, no sign step in 256-bit: " + ("KEEP" if ok else "DROP"))
print("\n" + "\n".join(verdicts))
