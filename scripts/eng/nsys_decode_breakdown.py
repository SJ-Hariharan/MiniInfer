#!/usr/bin/env python3
"""Per-token CUDA decode breakdown from an Nsight Systems capture (step B of the 2026-12-08 plan).

Separates MiniInfer's CUDA decode time into GPU kernel time and everything else (launch overhead,
host work, synchronisation gaps), per generated token, from the GPU's own timestamps. A CPU timer
around an asynchronous launch is NOT kernel time; this reads the CUPTI kernel trace instead.

Capture (Windows PowerShell or Linux; same model/GGUF/KV dtype/context as the llama.cpp run):
  nsys profile --trace=cuda,osrt --sample=none --cuda-memory-usage=false -o mi_decode \\
    target/cuda/release/mininfer bench --backend cuda --model models/smollm2-360m-instruct-q8_0.gguf \\
    --scenario single --prompt-tokens 512 --gen-tokens 64 --runs 3 --warmup 1 --kv-dtype f16
  nsys export --type sqlite -o mi_decode.sqlite mi_decode.nsys-rep
  python3 scripts/eng/nsys_decode_breakdown.py mi_decode.sqlite --gen-tokens 64 --runs 4 > breakdown.txt

Method (default, MiniInfer's device decode step): every decode token ends with one launch of the
marker kernel (--marker, default `mi_pos_inc`, the step's `pos += 1`). A decode step is the kernels
after one marker up to and including the next. Steps whose kernel count exceeds 1.5x the median
are not decode steps (the next request's prefill lies between them) and are left out, as is each
request's first token (its interval holds the prefill). The report gives, over the decode steps
kept: kernels per token, GPU busy time per token (union of kernel intervals), wall time per token
(previous marker end to this marker end), the idle fraction, the spread of step times, and the top
kernels with their launches per token.

Warm-up requests (2026-12-17, audit section 1): `bench --warmup 1` runs a whole extra request before
the measured ones, and its decode steps used to be averaged in. Requests are told apart by the
dropped prefill intervals (request k+1's prefill lies between request k's last marker and its own
first marker); `--warmup N` leaves the first N requests out, and the report lists the decode steps
kept per request. The stage passes the same N as the capture's `--warmup`.

The report ends with the same grouped table as nsys_llamacpp_decode.py (attention / GEMV /
quantize / norm / rope / other, microseconds per token), so the two engines compare directly;
`--json FILE` writes it machine-readably.

Until 2026-12-16 decode was found as the longest runs of kernels separated by idle gaps (--gap-ms).
At long prompts the prefill runs into the decode with no gap, so prefill kernels were counted as
decode (s22, 8B at 32K: mi_flash_prefill_f16_d128 reported at 1.02 s per "decode token"). That
method is kept for captures with no marker kernel (llama.cpp) behind --method gaps, and is only
trustworthy when prefill and decode are separated by idle time.
"""
import argparse
import re
import json
import os
import sqlite3
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_lib as H  # noqa: E402


def union_busy(run):
    """Busy time of kernels (start, end, name) in start order: the union of their intervals."""
    busy, s0, e0 = 0, run[0][0], run[0][1]
    for s, e, _ in run[1:]:
        if s > e0:
            busy += e0 - s0
            s0, e0 = s, e
        else:
            e0 = max(e0, e)
    return busy + (e0 - s0)


def report(steps, names, wall_of, top, method, json_path=None, extra=None):
    per_kernel = defaultdict(lambda: [0, 0])
    tot_k = tot_busy = tot_wall = 0
    walls = []
    for st in steps:
        for s, e, n in st:
            per_kernel[names.get(n, str(n))][0] += 1
            per_kernel[names.get(n, str(n))][1] += e - s
        tot_k += len(st)
        tot_busy += union_busy(st)
        w = wall_of(st)
        walls.append(w)
        tot_wall += w
    toks = len(steps)
    print(f"method: {method}; decode tokens measured: {toks}")
    print(f"kernels per token:        {tot_k / toks:.1f}")
    print(f"GPU busy per token:       {tot_busy / toks / 1e6:.3f} ms")
    print(f"wall per token (GPU span):{tot_wall / toks / 1e6:.3f} ms  -> {1e9 * toks / tot_wall:.1f} tok/s")
    print(f"idle fraction of span:    {1 - tot_busy / tot_wall:.3f}")
    print(f"mean busy per kernel:     {tot_busy / tot_k / 1e3:.2f} us")
    if len(walls) > 1:
        q = sorted(walls)
        print(f"step wall ms: median {statistics.median(q) / 1e6:.3f}, min {q[0] / 1e6:.3f}, "
              f"max {q[-1] / 1e6:.3f}")
    print("\ntop kernels by GPU time (decode steps):")
    print(f"{'launches/token':>15} {'us/token':>10} {'share':>6}  kernel")
    for name, (n, t) in sorted(per_kernel.items(), key=lambda kv: -kv[1][1])[:top]:
        print(f"{n / toks:>15.1f} {t / toks / 1e3:>10.1f} {t / max(tot_busy, 1):>6.1%}  {name[:90]}")
    ns = {k: v[1] for k, v in per_kernel.items()}
    cnt = {k: v[0] for k, v in per_kernel.items()}
    rows, total_us = H.group_rows(ns, cnt, toks)
    H.print_group_table(rows, total_us, "kernel groups (sum of kernel durations per decode token, same grouping as "
                                        "nsys_llamacpp_decode.py)")
    if json_path:
        out = {"method": method, "decode_tokens": toks, "kernels_per_token": tot_k / toks,
               "gpu_busy_ms_per_token": tot_busy / toks / 1e6, "wall_ms_per_token": tot_wall / toks / 1e6,
               "groups": rows, "group_total_us_per_token": total_us,
               "kernels": {k: {"launches_per_token": v[0] / toks, "us_per_token": v[1] / toks / 1e3}
                           for k, v in sorted(per_kernel.items(), key=lambda kv: -kv[1][1])}}
        out.update(extra or {})
        json.dump(out, open(json_path, "w"), indent=1)
        print(f"wrote {json_path}")


def by_marker(rows, names, marker, top, warmup=0, json_path=None):
    pat = re.compile(marker)
    is_marker = [bool(pat.search(names.get(n, str(n)))) for _, _, n in rows]
    idx = [i for i, m in enumerate(is_marker) if m]
    if len(idx) < 2:
        return False
    steps = [rows[a + 1 : b + 1] for a, b in zip(idx, idx[1:])]
    med = statistics.median(len(s) for s in steps)
    # Request k+1 starts at the first interval that holds a prefill (more than 1.5x the median
    # kernel count); the first request's steps come before any such interval.
    req, per_req, kept, kept_req = 0, defaultdict(int), [], []
    dropped = 0
    for st in steps:
        if len(st) > 1.5 * med:
            dropped += 1
            req += 1
            continue
        kept.append(st)
        kept_req.append(req)
        per_req[req] += 1
    print(f"marker /{marker}/: {len(idx)} launches; {len(steps)} intervals, {dropped} left out "
          f"(more than 1.5x the median {med:.0f} kernels: they hold a prefill)")
    print(f"requests found: {req + 1}; decode steps per request: "
          + ", ".join(f"#{k}: {per_req[k]}" for k in sorted(per_req)))
    if warmup:
        left = [st for st, r in zip(kept, kept_req) if r >= warmup]
        print(f"warm-up: the first {warmup} request(s) are left out ({len(kept) - len(left)} decode steps); "
              f"{len(left)} decode steps kept")
        if not left:
            print("no decode steps left after the warm-up exclusion", file=sys.stderr)
            return False
        kept = left
    else:
        print("warm-up: none excluded (--warmup 0); a capture taken with `bench --warmup 1` includes the warm-up "
              "request's steps")
    # Wall of a step: from the end of the previous marker to the end of this step's marker.
    prev_end = {}
    for a, b in zip(idx, idx[1:]):
        prev_end[id(rows[b])] = rows[a][1]
    report(kept, names, lambda st: st[-1][1] - prev_end[id(st[-1])], top, f"marker {marker}",
           json_path, {"warmup_requests_excluded": warmup, "requests_found": req + 1})
    return True


def by_gaps(rows, names, gen_tokens, n_runs, gap_ms, top):
    gap = gap_ms * 1e6
    runs, cur = [], [rows[0]]
    for r in rows[1:]:
        if r[0] - cur[-1][1] > gap:
            runs.append(cur)
            cur = []
        cur.append(r)
    runs.append(cur)
    runs.sort(key=len, reverse=True)
    decode = sorted(runs[:n_runs], key=lambda r: r[0][0])
    print(f"gap runs: {len(decode)} decode runs of {len(runs)}; valid only if prefill and decode are "
          f"separated by more than {gap_ms} ms of idle GPU time")
    # Report per token: split each run evenly into gen_tokens pseudo-steps by kernel count.
    steps = []
    for run in decode:
        k = max(1, len(run) // gen_tokens)
        steps += [run[i : i + k] for i in range(0, k * gen_tokens, k)]
    report(steps, names, lambda st: st[-1][1] - st[0][0], top, f"gaps {gap_ms} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sqlite")
    ap.add_argument("--gen-tokens", type=int, required=True, help="decode tokens per request")
    ap.add_argument("--runs", type=int, required=True, help="requests captured (warm-up included)")
    ap.add_argument("--method", choices=["marker", "gaps"], default="marker")
    ap.add_argument("--marker", default=r"^mi_pos_inc$", help="regex: kernel launched once per decode token")
    ap.add_argument("--gap-ms", type=float, default=5.0, help="(--method gaps) idle gap that ends a run")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=0,
                    help="leave out the first N requests (the capture's `bench --warmup`); (--method marker)")
    ap.add_argument("--json", help="write the grouped breakdown to this file")
    a = ap.parse_args()
    db = sqlite3.connect(a.sqlite)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    rows = db.execute(
        "SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
    ).fetchall()
    if not rows:
        print("no kernels in the capture", file=sys.stderr)
        return 2
    if a.method == "marker":
        if by_marker(rows, names, a.marker, a.top, a.warmup, a.json):
            return 0
        print(f"no marker kernel /{a.marker}/ in the capture: use --method gaps (see the docstring)",
              file=sys.stderr)
        return 3
    by_gaps(rows, names, a.gen_tokens, a.runs, a.gap_ms, a.top)
    return 0


if __name__ == "__main__":
    sys.exit(main())
