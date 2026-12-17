#!/usr/bin/env python3
"""E56: summarize int8_kv_differential_study (MiniInfer) and kvlogits (llama.cpp) JSONL.

Usage: kv_study_summary.py DIR [REF]   (REF default f16). Prints, per engine/arm, over every
(prompt, n, step): median / p95 / max of max|dlogit|, mean and p99 KL (nats), top-1 agreement
(all steps, and steps whose reference margin > 0.5), split into the chat n=1 case and the rest.
"""
import json, sys, glob, os, statistics as st

def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))]

d = sys.argv[1]
ref = sys.argv[2] if len(sys.argv) > 2 else "f16"
rows = []
for f in glob.glob(os.path.join(d, "*.jsonl")):
    rows += [json.loads(l) for l in open(f)]
rows = [r for r in rows if r["ref"] == ref]
groups = {}
for r in rows:
    key = (r["engine"], r["weights"], r["arm"])
    groups.setdefault(key, []).append(r)
print(f"reference: {ref} K/V; {os.path.basename(os.path.normpath(d))}")
print(f"{'engine':<20}{'weights':<10}{'arm':<17}{'N':>5}{'med max':>9}{'p95 max':>9}{'max':>7}{'meanKL':>10}{'p99KL':>10}{'top1':>8}{'top1 m>.5':>10}  | chat n=1 max")
for key in sorted(groups):
    g = groups[key]
    rest = [r for r in g if not (r["prompt"] == "chat" and r["n"] == 1)]
    chat1 = [r for r in g if r["prompt"] == "chat" and r["n"] == 1]
    mx = [r["max_abs"] for r in rest]
    kl = [r["kl"] for r in rest]
    t1 = sum(r["top1"] for r in rest) / len(rest)
    conf = [r for r in rest if r["ref_margin"] > 0.5]
    t1c = sum(r["top1"] for r in conf) / max(1, len(conf))
    c1 = max((r["max_abs"] for r in chat1), default=float("nan"))
    print(f"{key[0]:<20}{key[1]:<10}{key[2]:<17}{len(rest):>5}{st.median(mx):>9.3f}{q(mx,.95):>9.3f}{max(mx):>7.2f}{st.mean(kl):>10.2e}{q(kl,.99):>10.2e}{t1:>8.3f}{t1c:>10.3f}  | {c1:.2f}")
