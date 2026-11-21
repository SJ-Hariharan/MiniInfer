"""Summarize the paired in-process prefill A/B (results/raw/prefill_ab/rep*.json).

For each repetition and context, over measured pairs: arm medians (prefill ms and tok/s), the
paired speedup matmul/sdpa per pair (median, min-max, IQR), a seeded bootstrap 95% CI of the
median speedup, how many pairs favour sdpa, and the median speedup split by which arm ran first
(order-effect check). Output identity and fused-layer call counts are checked per group.
Then a pooled table over reps per context (speedup, CI, change, TTFT per arm), a WIN / NOT A WIN
verdict against the bar, and peak RSS from mem_matmul.json / mem_sdpa.json when present.
All numbers come from the raw files.
"""
import glob
import json
import os
import random
import re
import statistics as st
import sys

d = sys.argv[1] if len(sys.argv) > 1 else "results/raw/prefill_ab"

# (context, minimum pooled median speedup) required for a WIN
REQ = [(64, 0.95), (512, 0.95), (1024, 1.10), (1984, 1.10)]


def q(v, p):
    s = sorted(v)
    k = (len(s) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def boot_ci(v, n=10000, seed=12345):
    rng = random.Random(seed)
    meds = sorted(st.median(rng.choices(v, k=len(v))) for _ in range(n))
    return meds[int(0.025 * n)], meds[int(0.975 * n) - 1]


def rep_key(path):
    name = os.path.basename(path)
    m = re.search(r"\d+", name)
    return (int(m.group()) if m else 0, name)


def med(v, fmt):
    return format(st.median(v), fmt) if v else "n/a"


lines = ["| rep | context | pairs | matmul prefill ms median (range) | sdpa prefill ms median (range) | matmul prefill tok/s median | sdpa prefill tok/s median | paired speedup median | speedup range | speedup IQR | 95% CI (bootstrap) of median speedup | pairs sdpa faster | median speedup, matmul first / sdpa first | outputs |",
         "|---|---:|---:|---|---|---:|---:|---:|---|---|---|---:|---|---|"]
pooled = {}
groups_total = 0
groups_good = 0
for p in sorted(glob.glob(os.path.join(d, "rep*.json")), key=rep_key):
    rep = os.path.basename(p)[3:-5]
    with open(p) as fh:
        r = json.load(fh)
    for n in sorted({x["context"] for x in r["pairs"]}):
        rows = [x for x in r["pairs"] if x["context"] == n and x["measured"]]
        if not rows:
            continue
        mm = [x["matmul"]["prefill_ms"] for x in rows]
        sm = [x["sdpa"]["prefill_ms"] for x in rows]
        mk = [x["matmul"]["prefill_tok_s"] for x in rows]
        sk = [x["sdpa"]["prefill_tok_s"] for x in rows]
        tm = [x["matmul"]["ttft_ms"] for x in rows]
        ts = [x["sdpa"]["ttft_ms"] for x in rows]
        sp = [a / b for a, b in zip(mm, sm)]  # matmul / sdpa: > 1 means sdpa is faster
        sp_mf = [s for x, s in zip(rows, sp) if x["first"] == "matmul"]
        sp_sf = [s for x, s in zip(rows, sp) if x["first"] == "sdpa"]
        same = all(
            x["matmul"]["same_first_token_as_first_request"]
            and x["sdpa"]["same_first_token_as_first_request"]
            and x["matmul"]["first_token"] == x["sdpa"]["first_token"]
            for x in rows)
        fused_ok = all(x["matmul"]["fused_layer_calls"] == 0 and x["sdpa"]["fused_layer_calls"] > 0 for x in rows)
        outputs = ("yes" if same else "NO") + ("" if fused_ok else " (fused-call check FAILED)")
        groups_total += 1
        groups_good += int(same and fused_ok)

        pl = pooled.setdefault(n, {"sp": [], "tm": [], "ts": []})
        pl["sp"].extend(sp)
        pl["tm"].extend(tm)
        pl["ts"].extend(ts)

        lo, hi = boot_ci(sp)
        lines.append(
            f"| {rep} | {n} | {len(rows)} | {st.median(mm):.1f} ({min(mm):.1f}-{max(mm):.1f}) | "
            f"{st.median(sm):.1f} ({min(sm):.1f}-{max(sm):.1f}) | {st.median(mk):.1f} | {st.median(sk):.1f} | "
            f"{st.median(sp):.3f} | {min(sp):.3f}-{max(sp):.3f} | {q(sp, .25):.3f}-{q(sp, .75):.3f} | "
            f"{lo:.3f}-{hi:.3f} | {sum(s > 1 for s in sp)}/{len(sp)} | "
            f"{med(sp_mf, '.3f')} / {med(sp_sf, '.3f')} | {outputs} |")

lines += ["", "Pooled over repetitions:", "",
          "| context | pairs | median speedup | 95% CI (bootstrap) | change | matmul TTFT median ms | sdpa TTFT median ms |",
          "|---:|---:|---:|---|---:|---:|---:|"]
for n in sorted(pooled):
    pl = pooled[n]
    m = st.median(pl["sp"])
    lo, hi = boot_ci(pl["sp"])
    lines.append(
        f"| {n} | {len(pl['sp'])} | {m:.3f} | {lo:.3f}-{hi:.3f} | {(m - 1) * 100:+.1f}% | "
        f"{st.median(pl['tm']):.1f} | {st.median(pl['ts']):.1f} |")

lines += ["", "Verdict (pooled medians):", ""]
ok_all = True
for n, need in REQ:
    if n not in pooled:
        ok_all = False
        lines.append(f"- [FAIL] context {n}: median speedup missing (need >= {need:.2f})")
        continue
    m = st.median(pooled[n]["sp"])
    ok = m >= need
    ok_all = ok_all and ok
    lines.append(f"- [{'PASS' if ok else 'FAIL'}] context {n}: median speedup {m:.3f} (need >= {need:.2f})")
if groups_total == 0:
    ok_all = False
    lines.append("- [FAIL] outputs: missing (no measured rows)")
else:
    ok = groups_good == groups_total
    ok_all = ok_all and ok
    lines.append(f"- [{'PASS' if ok else 'FAIL'}] outputs: {groups_good}/{groups_total} rep-context groups yes "
                 f"(identical first tokens in both arms, fused-call check passed)")
lines += ["", "VERDICT: WIN" if ok_all else "VERDICT: NOT A WIN"]

mem = [(label, os.path.join(d, f"mem_{label}.json")) for label in ("matmul", "sdpa")]
mem = [(label, path) for label, path in mem if os.path.exists(path)]
if mem:
    lines += ["", "Peak RSS:", "", "| arm | peak RSS MiB |", "|---|---:|"]
    for label, path in mem:
        with open(path) as fh:
            mj = json.load(fh)
        lines.append(f"| {label} | {mj['peak_rss_bytes'] / 2**20:.1f} |")

out = "\n".join(lines)
with open(os.path.join(d, "summary.md"), "w") as fh:
    fh.write(out + "\n")
print(out)
