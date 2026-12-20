#!/usr/bin/env python3
"""Token agreement between two `mininfer perplexity --dump-scored` runs over the same tokens.

Each dump has one line per scored position, `top1<TAB>logprob`: the model's top-1 token and the
log-probability it gave the actual next token. Both runs must use the same text, model, --ctx and
--chunks, so the positions line up (the script checks the line counts).

Reported, reference REF vs test TEST:
  - top-1 agreement: the fraction of positions where both runs predict the same next token
    (teacher-forced: both see the true tokens, so one disagreement does not cascade);
  - mean, p50, p99 and max |delta logprob| of the true token;
  - each run's perplexity, exp(-mean logprob), and their relative difference.

  ppl_agree.py REF.tsv TEST.tsv [--label NAME] [--json OUT]
"""
import argparse
import json
import math
import sys


def load(path):
    top, lp = [], []
    with open(path) as f:
        for line in f:
            a, b = line.split("\t")
            top.append(int(a))
            lp.append(float(b))
    return top, lp


def pct(sorted_vals, q):
    if not sorted_vals:
        return float("nan")
    i = min(len(sorted_vals) - 1, max(0, int(math.ceil(q * len(sorted_vals))) - 1))
    return sorted_vals[i]


def compare(ref, test):
    (rt, rl), (tt, tl) = ref, test
    if len(rt) != len(tt):
        raise SystemExit(f"position counts differ: {len(rt)} vs {len(tt)} (same text, ctx, chunks?)")
    n = len(rt)
    if n == 0:
        raise SystemExit("no scored positions")
    agree = sum(1 for a, b in zip(rt, tt) if a == b)
    d = sorted(abs(a - b) for a, b in zip(rl, tl))
    ppl_r = math.exp(-sum(rl) / n)
    ppl_t = math.exp(-sum(tl) / n)
    return {
        "positions": n,
        "top1_agreement": agree / n,
        "top1_disagreements": n - agree,
        "dlogprob_mean": sum(d) / n,
        "dlogprob_p50": pct(d, 0.50),
        "dlogprob_p99": pct(d, 0.99),
        "dlogprob_max": d[-1],
        "ppl_ref": ppl_r,
        "ppl_test": ppl_t,
        "ppl_rel_diff": ppl_t / ppl_r - 1.0,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("test")
    ap.add_argument("--label", default="")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    r = compare(load(a.ref), load(a.test))
    r["label"] = a.label
    print(
        f"{a.label}: {r['positions']} positions | top-1 agreement {100 * r['top1_agreement']:.3f}% "
        f"({r['top1_disagreements']} differ) | |dlogprob| mean {r['dlogprob_mean']:.4f} p99 "
        f"{r['dlogprob_p99']:.4f} max {r['dlogprob_max']:.4f} | ppl {r['ppl_ref']:.4f} -> "
        f"{r['ppl_test']:.4f} ({100 * r['ppl_rel_diff']:+.3f}%)"
    )
    if a.json:
        with open(a.json, "w") as f:
            json.dump(r, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
