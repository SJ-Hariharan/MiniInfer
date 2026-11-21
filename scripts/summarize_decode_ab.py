"""Summarize the paired in-process decode A/B (results/raw/decode_ab/rep*.json).

For each repetition and context, over measured pairs: arm medians (decode tok/s), the paired
ratio sdpa/matmul per pair (median, min-max, IQR), a seeded bootstrap 95% CI of the median
ratio, how many pairs favour sdpa, and the median ratio split by which arm ran first
(order-effect check). All numbers come from the raw files.
"""
import glob
import json
import os
import random
import statistics as st
import sys

d = sys.argv[1] if len(sys.argv) > 1 else "results/raw/decode_ab"


def q(v, p):
    s = sorted(v)
    k = (len(s) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def boot_ci(v, n=10000, seed=12345):
    rng = random.Random(seed)
    meds = sorted(st.median(rng.choices(v, k=len(v))) for _ in range(n))
    return meds[int(0.025 * n)], meds[int(0.975 * n) - 1]


lines = ["| rep | context | pairs | matmul tok/s median (range) | sdpa tok/s median (range) | paired ratio median | ratio range | ratio IQR | 95% CI (bootstrap) of median ratio | pairs sdpa faster | median ratio, matmul first / sdpa first | outputs identical |",
         "|---|---:|---:|---|---|---:|---|---|---|---:|---|---|"]
pooled = {}
for p in sorted(glob.glob(os.path.join(d, "rep*.json"))):
    rep = os.path.basename(p)[3:-5]
    r = json.load(open(p))
    ctxs = sorted({x["context"] for x in r["pairs"]})
    for n in ctxs:
        rows = [x for x in r["pairs"] if x["context"] == n and x["measured"]]
        mt = [x["matmul"]["decode_tok_s"] for x in rows]
        sd = [x["sdpa"]["decode_tok_s"] for x in rows]
        ratio = [b / a for a, b in zip(mt, sd)]
        pooled.setdefault(n, []).extend(ratio)
        lo, hi = boot_ci(ratio)
        mf = [b / a for x, a, b in zip(rows, mt, sd) if x["first"] == "matmul"]
        sf = [b / a for x, a, b in zip(rows, mt, sd) if x["first"] == "sdpa"]
        same = all(x["matmul"]["same_output_as_first_request"] and x["sdpa"]["same_output_as_first_request"] for x in rows)
        fused_ok = all(x["matmul"]["fused_layer_calls"] == 0 and x["sdpa"]["fused_layer_calls"] > 0 for x in rows)
        lines.append(
            f"| {rep} | {n} | {len(rows)} | {st.median(mt):.2f} ({min(mt):.2f}-{max(mt):.2f}) | "
            f"{st.median(sd):.2f} ({min(sd):.2f}-{max(sd):.2f}) | {st.median(ratio):.3f} | "
            f"{min(ratio):.3f}-{max(ratio):.3f} | {q(ratio, .25):.3f}-{q(ratio, .75):.3f} | {lo:.3f}-{hi:.3f} | "
            f"{sum(x > 1 for x in ratio)}/{len(ratio)} | {st.median(mf):.3f} / {st.median(sf):.3f} | "
            f"{'yes' if same else 'NO'}{'' if fused_ok else ' (fused-call check FAILED)'} |")
lines += ["", "Pooled over repetitions:", "",
          "| context | pairs | median ratio | 95% CI (bootstrap) | change |", "|---:|---:|---:|---|---:|"]
for n in sorted(pooled):
    v = pooled[n]
    lo, hi = boot_ci(v)
    lines.append(f"| {n} | {len(v)} | {st.median(v):.3f} | {lo:.3f}-{hi:.3f} | {(st.median(v) - 1) * 100:+.1f}% |")
out = "\n".join(lines)
open(os.path.join(d, "summary.md"), "w").write(out + "\n")
print(out)
