#!/usr/bin/env python3
"""MiniInfer against llama.cpp on the CPU, interleaved: same GGUF, same threads, f16 K/V in both.

  cpu_compare.py run --llama-bench PATH --exact-bench PATH --model NAME=FILE --exact-args "-ub 60" --out FILE.jsonl
  cpu_compare.py table FILE.jsonl...

Arms: `mi` (examples/exact_bench.rs, contiguous cache), `llama` (defaults, flash attention on) and `llama-exact`
(the same plus --exact-args, a setting that llama_path_invariance.cpp found to be independent of chunk size, for texts
of up to 200 tokens). `-ngl 0` keeps llama.cpp off a GPU if its build has one.
Every measurement is its own process. Each round runs every arm once per length and rotates the order.
Prefill: N tokens into an empty cache. Decode: 32 tokens after N. Peak memory: /usr/bin/time -l (macOS).
"""
import argparse, collections, json, os, re, statistics, subprocess, sys, time

DECODE = 32


def timed(cmd, env=None):
    """Runs `cmd`; returns its stdout and its peak memory in MiB: (footprint, resident set) (macOS).
    The footprint leaves out clean pages of a mapped model file, the resident set counts them."""
    p = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True, env=env)
    if p.returncode:
        sys.exit(f"{cmd[0]} failed:\n{p.stderr[-2000:]}")
    find = lambda what: int(re.search(r"(\d+)\s+" + what, p.stderr)[1]) / 2**20
    return p.stdout, (find("peak memory footprint"), find("maximum resident set size"))


def mininfer(a, model, n):
    env = {**os.environ, "RAYON_NUM_THREADS": str(a.threads)}
    out, peak = timed([a.exact_bench, model, "1", str(n), "exact"], env)
    row = out.strip().splitlines()[-1].split(",")
    return {"prefill": float(row[3]), "decode": float(row[4]), "peak_mib": peak[0], "rss_mib": peak[1]}


def llama(a, model, n, extra):
    base = [a.llama_bench, "-m", model, "-t", str(a.threads), "-ngl", "0", "-fa", "on", "-ctk", "f16", "-ctv", "f16", "-r", "1", "-o", "json", *extra]
    pre, peak1 = timed([*base, "-p", str(n), "-n", "0"])
    dec, peak2 = timed([*base, "-p", "0", "-n", str(DECODE), "-d", str(n)])
    pre, dec = json.loads(pre)[0], json.loads(dec)[0]
    return {"prefill": pre["avg_ts"], "decode": dec["avg_ts"], "peak_mib": max(peak1[0], peak2[0]), "rss_mib": max(peak1[1], peak2[1]), "build": pre["build_commit"]}


def run(a):
    name, model = a.model.split("=", 1)
    exact = a.exact_args.split()
    arms = {"mi": lambda n: mininfer(a, model, n), "llama": lambda n: llama(a, model, n, []), "llama-exact": lambda n: llama(a, model, n, exact)}
    names = list(arms)
    with open(a.out, "a") as f:
        for r in range(a.rounds):
            for n in a.lengths:
                for i in range(len(names)):
                    arm = names[(i + r) % len(names)]
                    time.sleep(a.pause)
                    rec = {"model": name, "round": r, "n": n, "arm": arm, "threads": a.threads, "load": os.getloadavg()[0], **arms[arm](n)}
                    if arm == "llama-exact":
                        rec["args"] = a.exact_args
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    print(name, r, n, arm, *(round(rec[k], 1) for k in ("prefill", "decode", "peak_mib", "rss_mib")), flush=True)


def table(a):
    d = collections.defaultdict(dict)
    for path in a.files:
        for line in open(path):
            x = json.loads(line)
            d[x["model"], x["n"], x["arm"]][x["round"]] = x
    print("| model | tokens | arm | prefill tok/s | decode tok/s | peak footprint / resident MiB | MiniInfer / arm, prefill | decode |")
    print("|---|---|---|---|---|---|---|---|")
    for (model, n, arm), runs in d.items():
        med = lambda k: statistics.median(x[k] for x in runs.values())
        cells = [f"{med('prefill'):.1f}", f"{med('decode'):.1f}", f"{med('peak_mib'):.0f} / {med('rss_mib'):.0f}"]
        for k in ("prefill", "decode"):
            mi = d[model, n, "mi"]
            q = [mi[r][k] / x[k] for r, x in runs.items() if r in mi]
            cells.append("" if arm == "mi" else f"{statistics.median(q):.2f} ({min(q):.2f}-{max(q):.2f})")
        print("|", " | ".join([model, str(n), arm, *cells]), "|")


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = p.add_subparsers(required=True)
q = sub.add_parser("run")
q.add_argument("--llama-bench", required=True)
q.add_argument("--exact-bench", required=True)
q.add_argument("--model", required=True)
q.add_argument("--exact-args", default="-ub 60")
q.add_argument("--out", required=True)
q.add_argument("--rounds", type=int, default=5)
q.add_argument("--lengths", type=lambda s: [int(x) for x in s.split(",")], default=[512, 2048])
q.add_argument("--threads", type=int, default=4)
q.add_argument("--pause", type=float, default=3, help="seconds between runs")
q.set_defaults(go=run)
q = sub.add_parser("table")
q.add_argument("files", nargs="+")
q.set_defaults(go=table)
a = p.parse_args()
a.go(a)
