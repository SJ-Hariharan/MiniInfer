#!/usr/bin/env python3
"""Summarize gpu_session.sh's p3ab stage: <dir>/<part>_<model>_<arm>_r<round>.json (bench output).

Per (part, model, prompt length, arm): the per-round medians of prefill and decode tok/s, their
median and range, and the ratio of each arm's median to the part's first arm (the baseline order
below). Also prints the cuda_modes each file recorded, so a switch that did not take is visible.
"""
import collections
import glob
import json
import os
import statistics
import sys

BASE = {"int8pf": ["v1", "v2"], "int8dec": ["off", "on"], "gemvk": ["candle", "nw1", "nw2", "nw4"]}
KEYS = {"int8pf": "flash_kernel", "int8dec": "decode_int8_env", "gemvk": "gemv_k"}


def main(d: str) -> int:
    pts = collections.defaultdict(lambda: {"prefill": [], "decode": []})
    seen = collections.defaultdict(set)
    for f in sorted(glob.glob(os.path.join(d, "*_r*.json"))):
        name = os.path.basename(f)[:-5]
        if name.startswith("prime"):
            continue
        part, model, arm, rnd = name.split("_")
        try:
            b = json.load(open(f))
        except (OSError, ValueError) as e:
            print(f"unreadable {name}: {e}")
            continue
        modes = (b.get("settings") or {}).get("cuda_modes") or {}
        k = KEYS.get(part)
        if k:
            seen[(part, arm)].add(str(modes.get(k)))
        for c in b.get("cases", []):
            key = (part, model, c["prompt_tokens"], arm)
            pts[key]["prefill"].append(c["prefill_tok_s"]["median"])
            pts[key]["decode"].append(c["decode_tok_s"]["median"])
    for (part, arm), v in sorted(seen.items()):
        print(f"{part} arm {arm}: recorded {KEYS[part]} = {sorted(v)}")
    metric = {"int8pf": "prefill", "int8dec": "decode", "gemvk": "decode"}
    for part in BASE:
        rows = sorted({(k[1], k[2]) for k in pts if k[0] == part})
        if not rows:
            continue
        mt = metric[part]
        print(f"\n== {part}: {mt} tok/s, median [min-max] of per-round medians, ratio to {BASE[part][0]}")
        for model, ctx in rows:
            base = pts.get((part, model, ctx, BASE[part][0]), {}).get(mt) or []
            bm = statistics.median(base) if base else None
            cells = []
            for arm in BASE[part]:
                v = pts.get((part, model, ctx, arm), {}).get(mt) or []
                if not v:
                    cells.append(f"{arm} -")
                    continue
                m = statistics.median(v)
                r = f" x{m / bm:.3f}" if bm else ""
                cells.append(f"{arm} {m:.1f} [{min(v):.1f}-{max(v):.1f}] n{len(v)}{r}")
            print(f"{model:4} {ctx:>6}  " + "  ".join(cells))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
