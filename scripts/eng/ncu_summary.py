#!/usr/bin/env python3
"""Compact table from Nsight Compute CSVs (`ncu --csv --page details`), one row per profiled launch.

    scripts/eng/ncu_summary.py LABEL=FILE.csv [LABEL=FILE.csv ...] [--json OUT.json]

Columns: kernel, grid (a decode attention kernel's grid shows the context it ran at), duration,
DRAM throughput %, achieved occupancy %, registers/thread and the top 3 stall reasons (warps per
issue-active cycle, from the `smsp__average_warps_issue_stalled_*_per_issue_active` metrics the
ncu stage requests next to the SpeedOfLight / Occupancy / LaunchStats / MemoryWorkloadAnalysis /
WarpStateStats sections). A missing value prints `-`: the stage never fills one in.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_lib as H  # noqa: E402


def short(name, n=44):
    return name if len(name) <= n else name[:n - 1] + "~"


def main():
    args = sys.argv[1:]
    jpath = None
    if "--json" in args:
        i = args.index("--json")
        jpath = args[i + 1]
        del args[i:i + 2]
    if not args:
        sys.exit(__doc__)
    result = {}
    print(f"{'set':<10} {'kernel':<44} {'grid':>14} {'dur us':>9} {'DRAM %':>7} {'occ %':>6} {'regs':>5}  top stalls")
    for spec in args:
        label, _, path = spec.partition("=")
        try:
            rows = H.parse_ncu_csv(open(path, errors="replace").read())
        except OSError as e:
            print(f"{label:<10} cannot read {path}: {e}")
            result[label] = {"error": repr(e)}
            continue
        result[label] = rows
        if not rows:
            print(f"{label:<10} no profiled launches in {os.path.basename(path)}")
        for r in rows:
            st = ", ".join(f"{s['reason']} {s['warps_per_issue']:.2f}" for s in r["top_stalls"]) or "-"
            f = lambda k, p: (p % r[k]) if r.get(k) is not None else "-"  # noqa: E731
            print(f"{label:<10} {short(r.get('kernel') or '?'):<44} {r.get('grid') or '-':>14} {f('duration_us', '%.1f'):>9} "
                  f"{f('dram_pct', '%.1f'):>7} {f('occupancy_pct', '%.1f'):>6} {f('regs', '%.0f'):>5}  {st}")
    if jpath:
        json.dump(result, open(jpath, "w"), indent=1)
        print(f"wrote {jpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
