#!/usr/bin/env python3
"""Markdown + JSON summary of longctx_ladder.sh result directories.

    scripts/eng/summarize_ladder.py DIR [DIR ...] [--json OUT.json]

One row per (directory label, model, ctx): MiniInfer and llama.cpp prefill and decode tok/s as
`median (min-max)` over the repetitions, the ratio of the MEDIANS MiniInfer/llama.cpp, the
conservative ratio range (min of MiniInfer / max of llama.cpp up to max / min), and a
"ranges overlap" flag: yes when the engines' [min, max] intervals intersect, in which case the
difference is not established by these repetitions. Rows are flagged when either engine has fewer
than 5 repetitions (not a primary claim), when the KV formats differ (nearest-format comparison),
when the prompt tokens differ, when the equal-work check recorded a mismatch (threads, ubatch,
prompt, gen), or when a non-idle throttle reason was seen. A failed point shows its exit code and
the first recognisable failure line, never a number. Ratios are formed only between points of the
SAME directory (same session). Files from before schema 2 (single value per point) are read too and
flagged n=1.
"""
import json
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_lib as H  # noqa: E402

FAIL_PATTERNS = [
    r"out of memory[^\n]*", r"OutOfMemory[^\n]*", r"CUDA_ERROR[^\n]*", r"ContextFull[^\n]*",
    r"exceeds[^\n]*", r"error[^\n]*", r"panicked[^\n]*", r"Killed",
]
SKIP_SUFFIXES = (".bench.json", ".pp.json", ".tg.json", ".meas.json")
PRIMARY_MIN_REPS = 5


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
        if f.startswith(".") or not f.endswith(".json") or f.endswith(SKIP_SUFFIXES) or f == "summary.json":
            continue
        try:
            r = json.load(open(os.path.join(d, f)))
        except Exception as e:  # noqa: BLE001 - report, do not hide
            print(f"<!-- unreadable {f}: {e!r} -->")
            continue
        if isinstance(r, dict) and "engine" in r and "ctx" in r:
            rows.append(r)
    return rows


def metric(r, key):
    """stats dict for 'prefill_tok_s' / 'decode_tok_s', from schema 2 or the older layouts."""
    v = r.get(key)
    if isinstance(v, dict) and "median" in v:
        if "min" not in v or v.get("min") is None:
            v = dict(v, min=v["median"], max=v["median"], n=v.get("n", 1))
        return v
    old = r.get("mininfer") or r.get("llamacpp") or {}
    x = old.get(key)
    if isinstance(x, dict) and "median" in x:
        return {"n": x.get("n", 1), "median": x["median"], "min": x.get("min", x["median"]),
                "max": x.get("max", x["median"]), "mad": None}
    if isinstance(x, (int, float)):
        return {"n": 1, "median": float(x), "min": float(x), "max": float(x), "mad": None}
    return None


def fmt(s, d=1):
    if not s or s.get("median") is None:
        return "?"
    f = f"{{:.{d}f}}"
    return f"{f.format(s['median'])} ({f.format(s['min'])}-{f.format(s['max'])})"


def ratio(a, b):
    if not a or not b or not a.get("median") or not b.get("median"):
        return None
    return {"median": a["median"] / b["median"], "lo": a["min"] / b["max"], "hi": a["max"] / b["min"],
            "ranges_overlap": H.ranges_overlap(a, b)}


def ok(r):
    return r is not None and r.get("exit", 1) == 0 and "parse_error" not in r


def notes_for(mi, ll):
    notes = []
    for tag, r in (("MI", mi), ("LL", ll)):
        if not ok(r):
            continue
        n = (metric(r, "decode_tok_s") or {}).get("n", 0)
        if n < PRIMARY_MIN_REPS:
            notes.append(f"{tag} n={n}<{PRIMARY_MIN_REPS}: not primary")
        ec = r.get("equal_work_check") or {}
        bad = [k for k, v in ec.items() if v is False]
        if bad:
            notes.append(f"{tag} mismatch: {','.join(bad)}")
        thr = ((r.get("clocks") or {}).get("throttle_nonidle_reasons_seen")) or []
        if thr:
            notes.append(f"{tag} throttle: {','.join(thr)}")
    if ok(mi) and ok(ll):
        if mi.get("kv") != ll.get("kv"):
            notes.append(f"KV differs ({mi.get('kv')} vs {ll.get('kv')}): nearest-format")
        pa, pb = mi.get("prompt_tokens_actual"), ll.get("prompt_tokens_actual")
        if pa and pb and pa != pb:
            notes.append(f"prompt tokens differ ({pa} vs {pb})")
    return notes


def build(dirs):
    groups = defaultdict(dict)  # (label, model, ctx) -> engine -> record
    for d in dirs:
        label = os.path.basename(os.path.normpath(d))
        for r in load(d):
            groups[(label, r["model"], r["ctx"])][r["engine"]] = r
    rows = []
    for (label, model, ctx) in sorted(groups):
        by = groups[(label, model, ctx)]
        mi, ll = by.get("mininfer"), by.get("llamacpp")
        row = {"label": label, "model": model.replace(".gguf", ""), "ctx": ctx,
               "model_sha256": (mi or ll or {}).get("model_sha256"), "notes": notes_for(mi, ll), "engines": {}}
        for eng, r in (("mininfer", mi), ("llamacpp", ll)):
            if r is None:
                continue
            e = {"exit": r.get("exit"), "kv": r.get("kv"), "prompt_tokens": r.get("prompt_tokens_actual") or r.get("prompt_tokens"),
                 "gpu_mib_peak": r.get("gpu_mib_peak"), "vram_kind": (r.get("vram") or {}).get("peak_kind"),
                 "device_wide_peak_mib": (r.get("vram") or {}).get("device_wide_peak_mib"),
                 "sm_mhz_median": (((r.get("clocks") or {}).get("sm_mhz")) or {}).get("median")}
            if ok(r):
                e["prefill_tok_s"], e["decode_tok_s"] = metric(r, "prefill_tok_s"), metric(r, "decode_tok_s")
            else:
                e["failure"] = failure(r)
            row["engines"][eng] = e
        if ok(mi) and ok(ll):
            row["ratio_prefill"] = ratio(metric(mi, "prefill_tok_s"), metric(ll, "prefill_tok_s"))
            row["ratio_decode"] = ratio(metric(mi, "decode_tok_s"), metric(ll, "decode_tok_s"))
        rows.append(row)
    return rows


def rtxt(r):
    if not r:
        return "", ""
    return f"{r['median']:.2f}x [{r['lo']:.2f}-{r['hi']:.2f}]", "yes" if r["ranges_overlap"] else "no"


def render(rows):
    head = ["set", "model", "ctx", "KV mi/ll", "MI prefill t/s", "LL prefill t/s", "pf ratio [range]", "pf overlap",
            "MI decode t/s", "LL decode t/s", "dec ratio [range]", "dec overlap", "n mi/ll", "VRAM MiB mi/ll", "SM MHz mi/ll", "notes"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        mi, ll = r["engines"].get("mininfer"), r["engines"].get("llamacpp")

        def cell(e, k):
            if e is None:
                return ""
            if "failure" in e:
                return f"FAIL exit {e['exit']}: {e['failure']}" if k == "prefill_tok_s" else ""
            return fmt(e.get(k), 1 if k == "prefill_tok_s" else 2)

        pr, po = rtxt(r.get("ratio_prefill"))
        dr, do = rtxt(r.get("ratio_decode"))
        n = "/".join(str((e.get("decode_tok_s") or {}).get("n", "-")) if e else "-" for e in (mi, ll))
        vr = "/".join(f"{e['gpu_mib_peak']}" if e and e.get("gpu_mib_peak") is not None else "-" for e in (mi, ll))
        sm = "/".join(f"{e['sm_mhz_median']:.0f}" if e and e.get("sm_mhz_median") else "-" for e in (mi, ll))
        kv = "/".join((e or {}).get("kv") or "-" for e in (mi, ll))
        out.append("| " + " | ".join([r["label"], r["model"], str(r["ctx"]), kv, cell(mi, "prefill_tok_s"),
                                       cell(ll, "prefill_tok_s"), pr, po, cell(mi, "decode_tok_s"),
                                       cell(ll, "decode_tok_s"), dr, do, n, vr, sm, "; ".join(r["notes"])]) + " |")
    return "\n".join(out)


def main():
    args = sys.argv[1:]
    jpath = None
    if "--json" in args:
        i = args.index("--json")
        jpath = args[i + 1]
        del args[i:i + 2]
    if not args:
        sys.exit(__doc__)
    rows = build(args)
    print(render(rows))
    print("\nratio = median MiniInfer / median llama.cpp; [range] = min/max to max/min across repetitions; "
          "'overlap' = the engines' min-max intervals intersect (no established difference). "
          f"A row with n < {PRIMARY_MIN_REPS} on either engine is not a primary claim.")
    if jpath:
        json.dump({"schema": 1, "rows": rows}, open(jpath, "w"), indent=1)
        print(f"wrote {jpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
