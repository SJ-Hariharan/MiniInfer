#!/usr/bin/env python3
"""llama.cpp decode kernel breakdown at depth, by DIFFERENCE of two Nsight Systems captures.

llama-bench has no marker kernel per decode step, and its depth prefill (`-d CTX`) runs inside the
same process as the timed decode, so the decode cannot be cut out of one capture. Instead:

  nsys profile ... llama-bench -m M -p 0 -n 1  -d CTX -r 1 -ngl 99 -fa 1 -ctk K -ctv K -b 512 -ub 512 -t T
  nsys profile ... llama-bench -m M -p 0 -n 33 -d CTX -r 1  (same flags)
  nsys export --type sqlite ...                      (profile --export=sqlite does this)
  nsys_llamacpp_decode.py --short n1.sqlite --long n33.sqlite --steps 32 [--json out.json]

Both captures contain the same warm-up pass and the same depth prefill; the second holds 32 more
decode steps. Summing GPU time per kernel name in each (CUPTI_ACTIVITY_KIND_KERNEL joined with
StringIds) and subtracting gives the kernel time of exactly those 32 steps, per kernel; dividing by
32 gives per token. Launch counts are differenced the same way (a kernel whose count difference is
not a multiple of the steps is shown with its raw per-step value: it runs a different number of
times per layer or token, or is one-time work that differs between the runs).

Kernels are grouped like nsys_decode_breakdown.py (attention / GEMV / quantize / norm / rope /
other) so the two engines' tables line up. The difference is only as exact as the two runs are
alike: the report prints the per-token total next to the wall-clock tok/s llama-bench measured
(`--bench-short`/`--bench-long` JSON, optional) as a cross-check.
"""
import argparse
import json
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_lib as H  # noqa: E402


def kernel_sums(path):
    """{kernel name: (launches, total ns)} from an nsys sqlite export."""
    db = sqlite3.connect(path)
    cols = {r[1] for r in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
    col = "shortName" if "shortName" in cols else "demangledName"
    rows = db.execute(
        f"SELECT s.value, COUNT(*), SUM(k.end - k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k "
        f"JOIN StringIds s ON s.id = k.{col} GROUP BY s.value").fetchall()
    return {n: (c, t) for n, c, t in rows}


def difference(short, long, steps):
    """per-kernel (ms for `steps` steps, launches for `steps` steps), long minus short."""
    out = {}
    for name in set(short) | set(long):
        c0, t0 = short.get(name, (0, 0))
        c1, t1 = long.get(name, (0, 0))
        out[name] = (c1 - c0, t1 - t0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--short", required=True, help="sqlite of the -n 1 capture")
    ap.add_argument("--long", required=True, help="sqlite of the -n 1+STEPS capture")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--json")
    ap.add_argument("--bench-long", help="llama-bench -o json of the long run (cross-check of tok/s)")
    ap.add_argument("--label", default="llama.cpp")
    a = ap.parse_args()
    d = difference(kernel_sums(a.short), kernel_sums(a.long), a.steps)
    neg = {k: v for k, v in d.items() if v[1] < 0}
    pos = {k: v for k, v in d.items() if v[1] > 0}
    ns = {k: v[1] for k, v in pos.items()}
    cnt = {k: v[0] for k, v in pos.items()}
    if not ns:
        print("no kernel got longer between the captures: wrong files or too few steps", file=sys.stderr)
        return 2
    rows, total_us = H.group_rows(ns, cnt, a.steps)
    print(f"{a.label} decode kernel time per token by difference of {a.steps} steps "
          f"({os.path.basename(a.long)} minus {os.path.basename(a.short)})")
    print(f"GPU kernel time per token: {total_us / 1e3:.3f} ms -> {1e6 / total_us:.1f} tok/s if kernels were back to back")
    note = None
    if a.bench_long and os.path.exists(a.bench_long):
        try:
            e = next(x for x in json.load(open(a.bench_long)) if x.get("n_gen", 0) > 0)
            note = {"llama_bench_tok_s_under_nsys": e.get("avg_ts")}
            print(f"llama-bench's own tg rate in the long capture (under nsys): {e.get('avg_ts'):.2f} tok/s "
                  f"({1e3 / e['avg_ts']:.3f} ms/token); kernel sum / that = {total_us / 1e3 * e['avg_ts'] / 1e3:.1%}")
        except Exception as ex:  # noqa: BLE001
            print(f"bench json not usable: {ex!r}")
    print(f"\n{'launches/token':>15} {'us/token':>10} {'share':>6}  kernel")
    tot_ns = sum(ns.values())
    for k, t in sorted(ns.items(), key=lambda kv: -kv[1])[:a.top]:
        print(f"{cnt[k] / a.steps:>15.1f} {t / a.steps / 1e3:>10.1f} {t / tot_ns:>6.1%}  {k[:90]}")
    H.print_group_table(rows, total_us, "kernel groups (us per decode token)")
    if neg:
        print(f"\n{len(neg)} kernel(s) got shorter in the long run (one-time work that differs between runs); "
              f"largest: " + ", ".join(f"{k[:40]} {v[1] / 1e3:.0f} us" for k, v in sorted(neg.items(), key=lambda kv: kv[1][1])[:3]))
    if a.json:
        json.dump({"engine": a.label, "method": "difference of two captures", "steps": a.steps,
                   "gpu_kernel_ms_per_token": total_us / 1e3, "groups": rows,
                   "kernels": {k: {"launches_per_token": cnt[k] / a.steps, "us_per_token": t / a.steps / 1e3}
                               for k, t in sorted(ns.items(), key=lambda kv: -kv[1])},
                   "negative_difference_kernels": {k: v[1] for k, v in neg.items()}, "crosscheck": note},
                  open(a.json, "w"), indent=1)
        print(f"wrote {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
