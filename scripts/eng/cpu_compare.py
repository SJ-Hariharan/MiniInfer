#!/usr/bin/env python3
"""MiniInfer against llama.cpp on the CPU, interleaved: same GGUF, same threads, f16 K/V in both.

  cpu_compare.py find-exact --probe PATH --llama-bench PATH --model FILE --text FILE
  cpu_compare.py run --llama-bench PATH --exact-bench PATH --model NAME=FILE --exact-args "-ub 60" --out FILE.jsonl
  cpu_compare.py table FILE...   (.jsonl files of `run`, or logs of what it printed; rounds of all files count together)

Arms: `mi` (examples/exact_bench.rs, contiguous cache), `llama` (defaults, flash attention on), `llama-fa-off` and `llama-exact`
(`llama` plus --exact-args; none with --exact-args none). **`llama-exact` is exact for prefill only:** llama-bench cannot switch the unified cache on, and
without it one-token steps over f16 K/V are not exact after 256 tokens, whatever `-ub` is (studies/llama-cpp-cpu-reuse). `find-exact` tries 8 settings with llama_path_invariance.cpp (unified cache, up to 512 tokens), times the exact ones in
turn (3 rounds, 512 tokens) and prints the one with the best median as its last line, or "none" if none of the 8 is exact. `-ngl 0` keeps llama.cpp off a GPU if its build has one.
Every measurement is its own process. Each round runs every arm once per length and rotates the order.
Prefill: N tokens into an empty cache. Decode: 32 tokens after N. Peak memory: /usr/bin/time -l on macOS, elsewhere the
resident set from wait4.
"""
import argparse, collections, json, os, re, statistics, subprocess, sys, tempfile, time

DECODE = 32


def timed(cmd, env=None):
    """Runs `cmd`; returns its stdout and its peak memory in MiB: (footprint, resident set).
    The footprint (macOS only) leaves out clean pages of a mapped model file, the resident set counts them."""
    if sys.platform != "darwin":
        with tempfile.TemporaryFile("w+") as out:
            p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.DEVNULL, text=True, env=env)
            _, status, used = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(status)
            if p.returncode:
                sys.exit(f"{cmd[0]} failed with {p.returncode}")
            out.seek(0)
            return out.read(), (used.ru_maxrss / 1024,) * 2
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


def llama(a, model, n, extra, fa="on"):
    base = [a.llama_bench, "-m", model, "-t", str(a.threads), "-ngl", "0", "-fa", fa, "-ctk", "f16", "-ctv", "f16", "-r", "1", "-o", "json", *extra]
    pre, peak1 = timed([*base, "-p", str(n), "-n", "0"])
    dec, peak2 = timed([*base, "-p", "0", "-n", str(DECODE), "-d", str(n)])
    pre, dec = json.loads(pre)[0], json.loads(dec)[0]
    return {"prefill": pre["avg_ts"], "decode": dec["avg_ts"], "peak_mib": max(peak1[0], peak2[0]), "rss_mib": max(peak1[1], peak2[1]), "build": pre["build_commit"]}


# (micro-batch, repacked weights); 0 and True are llama.cpp's defaults.
SETTINGS = [(ub, repack) for repack in (True, False) for ub in (0, 63, 60, 32)]


def find_exact(a):
    speeds = {}
    for ub, repack in SETTINGS:
        args = ((f"-ub {ub} " if ub else "") + ("" if repack else "--repack 0")).strip()
        env = {**os.environ, "PROBE_UB": str(ub), "PROBE_REPACK": str(int(repack)), "PROBE_THREADS": str(a.threads)}
        out = subprocess.run([a.probe, a.model, a.text, "0", str(a.tokens)], capture_output=True, text=True, env=env, check=True).stdout
        rows = [x for x in out.split("kv=q8_0")[0].splitlines() if "state bytes" in x]
        # The saved state of a shared prefix also holds the cells' other owner, so its bytes always differ there.
        same = [" hidden 0/" in x and " logits 0/" in x and ("EXACT" in x or "shared prefix" in x) for x in rows]
        exact, differ = sum(same), len(same) - sum(same)
        if exact and not differ:
            speeds[args] = []
        print(out, end="")
        print(f"setting '{args or 'default'}': f16 K/V, {exact} paths exact, {differ} differ", flush=True)
    for _ in range(3):
        for args, runs in speeds.items():
            runs.append(llama(a, a.model, 512, args.split())["prefill"])
    for args, runs in speeds.items():
        print(f"setting '{args or 'default'}': prefill at 512 tokens", *(f"{x:.1f}" for x in runs), "tok/s")
    print(max(speeds, key=lambda x: statistics.median(speeds[x])) or "default" if speeds else "none")


def run(a):
    name, model = a.model.split("=", 1)
    exact = a.exact_args.split()
    arms = {"mi": lambda n: mininfer(a, model, n), "llama": lambda n: llama(a, model, n, []), "llama-fa-off": lambda n: llama(a, model, n, [], "off"),
            "llama-exact": lambda n: llama(a, model, n, exact)}
    if a.exact_args == "none":
        del arms["llama-exact"]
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
            if line.startswith("{"):
                x = json.loads(line)
            else:  # a line that `run` printed; a saved log holds other lines too
                w = line.split()
                if len(w) != 8 or w[3] not in ("mi", "llama", "llama-fa-off", "llama-exact"):
                    continue
                x = {"model": w[0], "round": int(w[1]), "n": int(w[2]), "arm": w[3], **dict(zip(("prefill", "decode", "peak_mib", "rss_mib"), map(float, w[4:])))}
            d[x["model"], x["n"], x["arm"]][path, x["round"]] = x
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
q.add_argument("--exact-args", default="none")
q.add_argument("--out", required=True)
q.add_argument("--rounds", type=int, default=5)
q.add_argument("--lengths", type=lambda s: [int(x) for x in s.split(",")], default=[512, 2048])
q.add_argument("--threads", type=int, default=4)
q.add_argument("--pause", type=float, default=3, help="seconds between runs")
q.set_defaults(go=run)
q = sub.add_parser("find-exact")
q.add_argument("--probe", required=True, help="scripts/eng/llama_path_invariance.cpp, built")
q.add_argument("--llama-bench", required=True)
q.add_argument("--model", required=True)
q.add_argument("--text", required=True)
q.add_argument("--tokens", type=int, default=200, help="120 to 512")
q.add_argument("--threads", type=int, default=4)
q.set_defaults(go=find_exact)
q = sub.add_parser("table")
q.add_argument("files", nargs="+")
q.set_defaults(go=table)
a = p.parse_args()
a.go(a)
