#!/usr/bin/env python3
"""Repeated-context workloads: one token-level workload file, replayed by MiniInfer and llama-server.

  repeated_context.py make    --vocab N --out DIR [--scale 8192]      write the workload files
  repeated_context.py llama   --server BIN --model GGUF --workload F --out F.json [--ctx N] [-- ARGS]
  repeated_context.py summary DIR                                      table over *.json in DIR

MiniInfer replays a file with `mininfer bench --scenario replay --workload F --arms no-reuse,lcp,kvcachex`.

Workloads (token ids drawn from a seeded RNG, so both engines see identical prompts; content does
not change attention or GEMM cost). `S` is --scale tokens:
  shared-system  one S-token system prompt, 8 requests each adding a distinct 64-token question.
  doc-rotation   3 documents of S tokens; 9 requests cycle A, B, C, A, ... each with a question.
                 Longest-common-prefix reuse of the previous request cannot help here; a prefix
                 cache holding all three documents can.
  branching      an S-token conversation forks into 3 branches (256 tokens each); each branch then
                 grows by two turns (128 tokens each), visited branch by branch, then round robin.
  agent          coding-agent loop: S/2-token system + tools, 10 turns each appending a 64-token
                 assistant message and a 1024-token tool result; at turn 6 the history after the
                 system prompt is compacted into a 512-token summary (the prefix breaks there).
Every request generates `gen` tokens (default 16). The generated tokens are not fed back: the next
prompt carries a synthetic assistant message instead, so every engine recomputes those positions
(the same work for all engines; a real chat would find the generated tokens cached).

llama.cpp: `llama` starts llama-server with the given arguments (prompt caching is on by default:
`cache_prompt`, the host-RAM prompt cache `--cache-ram`, slot reuse), sends the requests in order
to /completion as token arrays (greedy, EOS ignored), and records the server's own timings:
`cache_n` (prompt tokens reused), `prompt_n` (recomputed) and `prompt_ms` (prompt processing, the
TTFT analogue; MiniInfer's TTFT also includes sampling the first token). Peak GPU memory of the
server process is sampled with nvidia-smi every 100 ms.
"""
import argparse
import glob
import json
import os
import random
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request


def toks(rng, n, lo=1000, hi=120000):
    return [rng.randrange(lo, hi) for _ in range(n)]


def make(a):
    hi = min(a.vocab - 1, 120000)
    rng = random.Random(a.seed)
    S, G = a.scale, a.gen
    out = {}

    sysp = toks(rng, S, hi=hi)
    out["shared-system"] = [
        {"id": f"q{i}", "tokens": sysp + toks(rng, 64, hi=hi), "gen": G} for i in range(8)
    ]

    docs = [toks(rng, S, hi=hi) for _ in range(3)]
    out["doc-rotation"] = [
        {"id": f"d{i % 3}q{i}", "tokens": docs[i % 3] + toks(rng, 64, hi=hi), "gen": G} for i in range(9)
    ]

    base = toks(rng, S, hi=hi)
    branches = [base + toks(rng, 256, hi=hi) for _ in range(3)]
    reqs = [{"id": f"b{b}t0", "tokens": list(branches[b]), "gen": G} for b in range(3)]
    for t in (1, 2):
        for b in range(3):
            branches[b] = branches[b] + toks(rng, 128, hi=hi)
            reqs.append({"id": f"b{b}t{t}", "tokens": list(branches[b]), "gen": G})
    out["branching"] = reqs

    sysa = toks(rng, S // 2, hi=hi)
    hist, reqs = [], []
    for t in range(10):
        if t == 6:
            hist = toks(rng, 512, hi=hi)  # compaction: the history is replaced by a summary
        hist = hist + toks(rng, 64, hi=hi) + toks(rng, 1024, hi=hi)
        reqs.append({"id": f"turn{t}", "tokens": sysa + hist, "gen": G})
    out["agent"] = reqs

    os.makedirs(a.out, exist_ok=True)
    for name, r in out.items():
        path = os.path.join(a.out, f"{name}.json")
        with open(path, "w") as f:
            json.dump({"name": name, "scale": S, "seed": a.seed, "requests": r}, f)
        longest = max(len(x["tokens"]) for x in r)
        print(f"{path}: {len(r)} requests, longest prompt {longest} tokens (+{G} generated)")
    return 0


class VramSampler(threading.Thread):
    """Peak used GPU memory of one process (nvidia-smi --query-compute-apps), every 100 ms."""

    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid, self.peak, self.stop = pid, 0, threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                r = subprocess.run(
                    ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=5)
                for line in r.stdout.splitlines():
                    p, m = [x.strip() for x in line.split(",")[:2]]
                    if p == str(self.pid):
                        self.peak = max(self.peak, int(m))
            except Exception:
                pass
            time.sleep(0.1)


def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def llama(a):
    w = json.load(open(a.workload))
    port = a.port
    cmd = [a.server, "-m", a.model, "--port", str(port), "--host", "127.0.0.1", "-c", str(a.ctx)] + a.extra
    log = open(a.out + ".server.log", "w")
    srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    vs = VramSampler(srv.pid)
    vs.start()
    base = f"http://127.0.0.1:{port}"
    try:
        t0 = time.time()
        while True:
            if srv.poll() is not None:
                raise SystemExit(f"llama-server exited with {srv.returncode}; see {a.out}.server.log")
            try:
                with urllib.request.urlopen(base + "/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            if time.time() - t0 > 600:
                raise SystemExit("llama-server did not become healthy in 600 s")
            time.sleep(1)
        greedy = {"temperature": 0.0, "top_k": 1, "ignore_eos": True, "cache_prompt": True, "seed": 1}
        post(base + "/completion", dict(greedy, prompt=list(range(100, 108)), n_predict=2), 600)  # prime
        recs = []
        for i, r in enumerate(w["requests"]):
            c0 = time.time()
            resp = post(base + "/completion", dict(greedy, prompt=r["tokens"], n_predict=r["gen"]), 3600)
            wall = (time.time() - c0) * 1000
            t = resp.get("timings", {})
            rec = {"id": r["id"], "prompt_tokens": len(r["tokens"]), "reused_tokens": t.get("cache_n"),
                   "prefilled_tokens": t.get("prompt_n"), "ttft_ms": t.get("prompt_ms"),
                   "decode_tok_s": t.get("predicted_per_second"), "wall_ms": wall,
                   "tokens": resp.get("tokens")}
            if i >= a.warmup:
                recs.append(rec)
            print(f"{r['id']:>8} prompt {rec['prompt_tokens']:>6} reused {rec['reused_tokens']!s:>6} "
                  f"recomputed {rec['prefilled_tokens']!s:>6} prompt_ms {rec['ttft_ms'] or 0:9.1f}", flush=True)
        props = {}
        try:
            with urllib.request.urlopen(base + "/props", timeout=10) as r:
                props = json.loads(r.read())
        except Exception:
            pass
    finally:
        try:
            os.killpg(srv.pid, signal.SIGTERM)
            srv.wait(timeout=30)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            os.killpg(srv.pid, signal.SIGKILL)
        vs.stop.set()
    tt = [r["ttft_ms"] for r in recs if r["ttft_ms"] is not None]
    res = {
        "engine": "llama.cpp", "arm": a.label, "command": cmd[1:], "workload": w["name"],
        "workload_file": os.path.basename(a.workload), "measured": len(recs),
        "recomputed_tokens": sum(r["prefilled_tokens"] or 0 for r in recs),
        "reused_tokens": sum(r["reused_tokens"] or 0 for r in recs),
        "ttft_ms_sum": sum(tt), "ttft_ms_median": statistics.median(tt) if tt else None,
        "peak_vram_mib": vs.peak, "server_props": {k: props.get(k) for k in ("total_slots", "build_info")},
        "requests": recs,
    }
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"llama.cpp {a.label} {w['name']}: recomputed {res['recomputed_tokens']}, reused {res['reused_tokens']}, "
          f"prompt_ms sum {res['ttft_ms_sum']:.1f}, peak VRAM {vs.peak} MiB")
    return 0


def measure(a):
    """Run a command, sample its peak GPU memory, and add `peak_vram_mib` to its JSON output."""
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    p = subprocess.Popen(cmd, start_new_session=True)
    vs = VramSampler(p.pid)
    vs.start()
    rc = p.wait()
    vs.stop.set()
    vs.join(timeout=2)
    if rc == 0 and os.path.exists(a.json):
        d = json.load(open(a.json))
        d["peak_vram_mib"] = vs.peak
        json.dump(d, open(a.json, "w"), indent=1)
    print(f"exit {rc}; peak VRAM {vs.peak} MiB")
    return rc


def summary(a):
    rows = []
    for f in sorted(glob.glob(os.path.join(a.dir, "*.json"))):
        d = json.load(open(f))
        if d.get("engine") == "llama.cpp":
            rows.append((d["workload"], f"llama.cpp {d['arm']}", d["recomputed_tokens"], d["reused_tokens"],
                         d["ttft_ms_sum"], d["ttft_ms_median"], d.get("peak_vram_mib")))
        elif "extra" in d and "arms" in d.get("extra", {}):
            ex = d["extra"]
            vram = d.get("peak_vram_mib")
            for arm in ex["arms"]:
                rows.append((ex["workload"]["name"], f"MiniInfer {arm['arm']}", arm["recomputed_tokens"],
                             arm["reused_tokens"], arm["ttft_ms_sum"], arm["ttft_ms"]["median"], vram))
    print(f"{'workload':14} {'engine / arm':22} {'recomputed':>10} {'reused':>9} {'TTFT sum ms':>12} "
          f"{'TTFT p50':>9} {'VRAM MiB':>9}")
    for r in rows:
        print(f"{r[0]:14} {r[1]:22} {r[2]:>10} {r[3]:>9} {r[4]:>12.1f} {r[5] or 0:>9.1f} {r[6] or '-':>9}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--vocab", type=int, required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--scale", type=int, default=8192)
    m.add_argument("--gen", type=int, default=16)
    m.add_argument("--seed", type=int, default=20261216)
    ll = sub.add_parser("llama")
    ll.add_argument("--server", required=True)
    ll.add_argument("--model", required=True)
    ll.add_argument("--workload", required=True)
    ll.add_argument("--out", required=True)
    ll.add_argument("--ctx", type=int, required=True)
    ll.add_argument("--label", default="default")
    ll.add_argument("--warmup", type=int, default=1)
    ll.add_argument("--port", type=int, default=8913)
    ll.add_argument("extra", nargs=argparse.REMAINDER, help="after --: extra llama-server arguments")
    me = sub.add_parser("measure")
    me.add_argument("--json", required=True, help="the command's JSON output, to receive peak_vram_mib")
    me.add_argument("command", nargs=argparse.REMAINDER, help="after --: the command to run")
    s = sub.add_parser("summary")
    s.add_argument("dir")
    a = ap.parse_args()
    if a.cmd == "llama" and a.extra[:1] == ["--"]:
        a.extra = a.extra[1:]
    return {"make": make, "llama": llama, "measure": measure, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
