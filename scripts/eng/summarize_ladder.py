#!/usr/bin/env python3
"""Markdown table from longctx_ladder.sh result directories.

    scripts/eng/summarize_ladder.py DIR [DIR ...]

One row per (model, ctx); one column group per (directory label, engine): prefill tok/s, decode
tok/s, peak GPU MiB (nvidia-smi, the engine process) and the exit code. A failed point shows its
exit code and the first recognisable failure line from stderr (OOM, context, kernel), never a
number. Ratios are printed only between MiniInfer and llama.cpp points of the SAME directory (same
KV format, same machine, same session), never across directories.
"""
import json
import os
import re
import sys
from collections import defaultdict

FAIL_PATTERNS = [
    r"out of memory[^\n]*", r"OutOfMemory[^\n]*", r"CUDA_ERROR[^\n]*", r"ContextFull[^\n]*",
    r"exceeds[^\n]*", r"error[^\n]*", r"panicked[^\n]*", r"Killed",
]


def failure(r):
    t = r.get("stderr_tail", "")
    for p in FAIL_PATTERNS:
        m = re.search(p, t, re.I)
        if m:
            return m.group(0)[:90]
    return t.strip().splitlines()[-1][:90] if t.strip() else "no output"


def load(d):
    rows = []
    for f in sorted(os.listdir(d)):
        if f.endswith(".json") and not f.endswith((".bench.json", ".pp.json", ".tg.json")):
            try:
                rows.append(json.load(open(os.path.join(d, f))))
            except Exception as e:  # noqa: BLE001 - report, do not hide
                print(f"<!-- unreadable {f}: {e!r} -->")
    return rows


def main():
    dirs = sys.argv[1:]
    if not dirs:
        sys.exit(__doc__)
    table = defaultdict(dict)  # (model, ctx) -> (label, engine) -> record
    cols = []
    for d in dirs:
        label = os.path.basename(os.path.normpath(d))
        for r in load(d):
            key = (label, r["engine"])
            if key not in cols:
                cols.append(key)
            table[(r["model"], r["ctx"])][key] = r
    head = ["model", "ctx"]
    for label, eng in cols:
        head += [f"{label}/{eng} prefill", "decode", "GPU MiB"]
    print("| " + " | ".join(head) + " | ratio MI/llama.cpp (prefill, decode) |")
    print("|" + "---|" * (len(head) + 1))
    for (model, ctx) in sorted(table, key=lambda k: (k[0], k[1])):
        cells = [model.replace(".gguf", ""), str(ctx)]
        by = table[(model, ctx)]
        ratios = []
        for label, eng in cols:
            r = by.get((label, eng))
            if r is None:
                cells += ["", "", ""]
                continue
            if r.get("exit", 1) != 0 or "parse_error" in r:
                cells += [f"FAIL exit {r.get('exit')}: {failure(r)}", "", str(r.get("gpu_mib_peak") or "")]
                continue
            v = r.get("mininfer") or r.get("llamacpp") or {}
            pf, dc = v.get("prefill_tok_s"), v.get("decode_tok_s")
            if isinstance(pf, dict):
                pf = pf.get("median")
            if isinstance(dc, dict):
                dc = dc.get("median")
            cells += [f"{pf:.1f}" if pf else "?", f"{dc:.2f}" if dc else "?", str(r.get("gpu_mib_peak") or "")]
        for label in dict.fromkeys(l for l, _ in cols):
            mi, lc = by.get((label, "mininfer")), by.get((label, "llamacpp"))
            if mi and lc and mi.get("exit") == 0 and lc.get("exit") == 0 and "mininfer" in mi and "llamacpp" in lc:
                m, l = mi["mininfer"], lc["llamacpp"]
                mp = m["prefill_tok_s"]["median"] if isinstance(m.get("prefill_tok_s"), dict) else m.get("prefill_tok_s")
                md = m["decode_tok_s"]["median"] if isinstance(m.get("decode_tok_s"), dict) else m.get("decode_tok_s")
                if mp and md and l.get("prefill_tok_s") and l.get("decode_tok_s"):
                    ratios.append(f"{label}: {mp / l['prefill_tok_s']:.2f}x, {md / l['decode_tok_s']:.2f}x")
        print("| " + " | ".join(cells) + " | " + "; ".join(ratios) + " |")


if __name__ == "__main__":
    main()
