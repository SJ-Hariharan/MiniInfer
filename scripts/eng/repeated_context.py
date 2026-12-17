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
to /completion as token arrays (greedy, EOS ignored, streamed) and records, per request, the server's
own timings (`cache_n` reused, `prompt_n` recomputed, `prompt_ms` prompt processing) AND the client-
side time to the first streamed token (`ttft_client_ms`) and the request wall time (`wall_ms`).
`prompt_ms` excludes a host-RAM prompt-cache restore (by code order, research section 7.2) and the
HTTP round trip; the client-side figure includes both, so it is the fair counterpart of MiniInfer's
TTFT (which includes prefix lookup and the first token's sampling). `--pin session` sends
`id_slot` = the request's session (branching: the branch; doc-rotation: the document; agent: one
session; shared-system: each request is a session, round-robin) modulo the slot count.
Every request is kept (nothing is dropped at measurement time): the result carries aggregates for
warmup=0 (the cold first request included) and warmup=1 (it excluded), and `summary` prints both.
MiniInfer arms must be run with `--warmup 0` for the same reason. Peak GPU memory of the server
process (and the device-wide figure, clocks and throttle reasons) come from harness_lib.GpuSampler.
"""
import argparse
import glob
from collections import defaultdict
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_lib as H  # noqa: E402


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


def sampler_for(pid, prefix):
    """GpuSampler for the process `pid`, writing raw nvidia-smi lines to <prefix>.vram/.gpumem/.clocks."""
    smp = H.GpuSampler(prefix, H.visible_gpu_id())
    smp.start()
    return smp


def vram_fields(smp, pid):
    vram, clocks = smp.stop(pid)
    return {"peak_vram_mib": vram.get("peak_mib"), "vram": vram, "clocks": clocks}


def post(url, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def post_stream(url, body, timeout):
    """POST with stream=true; returns the final timings, the tokens, the client-side time to the first
    streamed token and the total wall time (milliseconds)."""
    body = dict(body, stream=True, return_tokens=True)
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    first, toks, timings = None, [], {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            ch = json.loads(payload)
            if first is None and (ch.get("tokens") or ch.get("content")):
                first = time.time()
            toks.extend(ch.get("tokens") or [])
            if ch.get("timings"):
                timings = ch["timings"]
    end = time.time()
    return {"timings": timings, "tokens": toks, "ttft_client_ms": (first - t0) * 1000 if first else None,
            "wall_ms": (end - t0) * 1000}


def session_of(workload, rid, i):
    """Session index of request `rid` (position i) for id_slot pinning."""
    try:
        if workload == "branching":      # b<branch>t<turn>
            return int(rid[1])
        if workload == "doc-rotation":   # d<doc>q<i>
            return int(rid[1])
    except (ValueError, IndexError):
        pass
    if workload == "agent":              # one session
        return 0
    return i                             # shared-system: every request is its own session


def aggregate(rows):
    """Totals over request rows: recomputed/reused tokens, server TTFT (prompt_ms) and client TTFT."""
    def col(k):
        return [r[k] for r in rows if r.get(k) is not None]
    tt, tc, wl = col("ttft_ms"), col("ttft_client_ms"), col("wall_ms")
    return {"requests": len(rows),
            "recomputed_tokens": sum(r.get("prefilled_tokens") or 0 for r in rows),
            "reused_tokens": sum(r.get("reused_tokens") or 0 for r in rows),
            "ttft_ms_sum": sum(tt), "ttft_ms_median": statistics.median(tt) if tt else None,
            "ttft_client_ms_sum": sum(tc) if tc else None,
            "ttft_client_ms_median": statistics.median(tc) if tc else None,
            "wall_ms_sum": sum(wl) if wl else None}


def llama(a):
    w = json.load(open(a.workload))
    port = a.port
    cmd = [a.server, "-m", a.model, "--port", str(port), "--host", "127.0.0.1", "-c", str(a.ctx)] + a.extra
    log = open(a.out + ".server.log", "w")
    srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    smp = sampler_for(srv.pid, a.out[:-5] if a.out.endswith(".json") else a.out)
    n_slots = None
    for i_, tok_ in enumerate(a.extra):
        if tok_ in ("-np", "--parallel") and i_ + 1 < len(a.extra):
            n_slots = int(a.extra[i_ + 1])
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
            body = dict(greedy, prompt=r["tokens"], n_predict=r["gen"])
            slot = None
            if a.pin == "session":
                slot = session_of(w["name"], r["id"], i) % (n_slots or 1)
                body["id_slot"] = slot
            resp = post_stream(base + "/completion", body, 3600)
            t = resp["timings"]
            rec = {"index": i, "id": r["id"], "prompt_tokens": len(r["tokens"]), "id_slot": slot,
                   "reused_tokens": t.get("cache_n"), "prefilled_tokens": t.get("prompt_n"),
                   "ttft_ms": t.get("prompt_ms"), "ttft_client_ms": resp["ttft_client_ms"],
                   "decode_tok_s": t.get("predicted_per_second"), "wall_ms": resp["wall_ms"],
                   "tokens": resp["tokens"]}
            recs.append(rec)  # every request, the cold first one included
            print(f"{r['id']:>8} prompt {rec['prompt_tokens']:>6} reused {rec['reused_tokens']!s:>6} "
                  f"recomputed {rec['prefilled_tokens']!s:>6} prompt_ms {rec['ttft_ms'] or 0:9.1f} "
                  f"client_ttft_ms {rec['ttft_client_ms'] or 0:9.1f}", flush=True)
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
        vf = vram_fields(smp, srv.pid)
    w0, w1 = aggregate(recs), aggregate(recs[1:])
    res = {
        "engine": "llama.cpp", "arm": a.label, "round": a.round, "command": cmd[1:], "server_flags": a.extra,
        "pin": a.pin, "n_slots": n_slots, "workload": w["name"],
        "workload_file": os.path.basename(a.workload), "measured": len(recs),
        "warmup0": w0, "warmup1": w1,
        # legacy keys = the old warm-up-1 numbers
        "recomputed_tokens": w1["recomputed_tokens"], "reused_tokens": w1["reused_tokens"],
        "ttft_ms_sum": w1["ttft_ms_sum"], "ttft_ms_median": w1["ttft_ms_median"],
        "peak_vram_mib": vf["peak_vram_mib"], "vram": vf["vram"], "clocks": vf["clocks"],
        "server_props": {k: props.get(k) for k in ("total_slots", "build_info")},
        "requests": recs,
    }
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"llama.cpp {a.label} {w['name']}: warmup0 recomputed {w0['recomputed_tokens']} reused {w0['reused_tokens']} "
          f"prompt_ms sum {w0['ttft_ms_sum']:.1f} client ttft sum {w0['ttft_client_ms_sum'] or 0:.1f}; "
          f"warmup1 prompt_ms sum {w1['ttft_ms_sum']:.1f}; peak VRAM {vf['peak_vram_mib']} MiB ({vf['vram'].get('method')})")
    return 0


def measure(a):
    """Run a command, sample its GPU memory/clocks, and add `peak_vram_mib` (+ `vram`, `clocks`) to its JSON."""
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    p = subprocess.Popen(cmd, start_new_session=True)
    smp = sampler_for(p.pid, a.json[:-5] if a.json.endswith(".json") else a.json)
    rc = p.wait()
    vf = vram_fields(smp, p.pid)
    if rc == 0 and os.path.exists(a.json):
        d = json.load(open(a.json))
        d.update(vf)
        d["round"] = a.round
        json.dump(d, open(a.json, "w"), indent=1)
    print(f"exit {rc}; peak VRAM {vf['peak_vram_mib']} MiB ({vf['vram'].get('method')})")
    return rc


def _variants(rows, first_index):
    """{'warmup0': rows or None, 'warmup1': rows or None} from request rows that start at request
    `first_index` (a MiniInfer file run with --warmup N holds requests N.. only)."""
    return {"warmup0": rows if first_index == 0 else None,
            "warmup1": rows[max(0, 1 - first_index):] if first_index <= 1 else rows}


def collect(d):
    """(workload, arm label, {variant: aggregate}, vram MiB) per result file in DIR."""
    out = []
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        if r.get("engine") == "llama.cpp":
            if r.get("skipped"):
                out.append((r.get("workload", "?"), "llama.cpp " + r["arm"], None, None, f))
                continue
            rows = r["requests"]
            v = {k: aggregate(x) if x else None for k, x in _variants(rows, 0).items()}
            out.append((r["workload"], f"llama.cpp {r['arm']}", v, r.get("peak_vram_mib"), f))
        elif "extra" in r and "arms" in r.get("extra", {}):
            ex, first = r["extra"], int(r.get("settings", {}).get("warmup", 0))
            for arm in ex["arms"]:
                v = {k: aggregate(x) if x else None for k, x in _variants(arm["requests"], first).items()}
                out.append((ex["workload"]["name"], f"MiniInfer {arm['arm']}", v, r.get("peak_vram_mib"), f))
    return out


def summary(a):
    cells = defaultdict(list)  # (variant, workload, arm) -> [(aggregate, vram)]
    skipped = []
    for wl, arm, v, vram, f in collect(a.dir):
        if v is None:
            skipped.append((wl, arm))
            continue
        for var, agg in v.items():
            if agg:
                cells[(var, wl, arm)].append((agg, vram))

    def med_rng(xs):
        xs = [x for x in xs if x is not None]
        if not xs:
            return "-"
        return f"{statistics.median(xs):.0f}" + (f" ({min(xs):.0f}-{max(xs):.0f})" if len(xs) > 1 else "")

    js = {"schema": 1, "variants": {}}
    for var, title in (("warmup0", "warmup=0: every request counted, the cold first request included"),
                       ("warmup1", "warmup=1: the first request left out")):
        print(f"\n== {title}; median over rounds (min-max)")
        print(f"{'workload':14} {'engine / arm':26} {'rounds':>6} {'recomputed':>10} {'reused':>9} "
              f"{'TTFT sum ms':>20} {'client TTFT sum ms':>22} {'VRAM MiB':>9}")
        for (v_, wl, arm) in sorted(k for k in cells if k[0] == var):
            xs = cells[(v_, wl, arm)]
            ag = [x for x, _ in xs]
            vr = [y for _, y in xs if y is not None]
            print(f"{wl:14} {arm:26} {len(xs):>6} {med_rng([x['recomputed_tokens'] for x in ag]):>10} "
                  f"{med_rng([x['reused_tokens'] for x in ag]):>9} {med_rng([x['ttft_ms_sum'] for x in ag]):>20} "
                  f"{med_rng([x['ttft_client_ms_sum'] for x in ag]):>22} {med_rng(vr):>9}")
            js["variants"].setdefault(var, []).append({
                "workload": wl, "arm": arm, "rounds": len(xs), "per_round": ag, "vram_mib": vr})
    for wl, arm in skipped:
        print(f"SKIPPED {wl} {arm} (see its json)")
    print("\nTTFT sum ms: MiniInfer = its own TTFT (prefix lookup + prefill + first token); llama.cpp = the "
          "server's prompt_ms (excludes a host-RAM cache restore and HTTP). client TTFT = request sent to "
          "first streamed token (llama.cpp only), the like-for-like figure.")
    if a.json:
        json.dump(js, open(a.json, "w"), indent=1)
        print(f"wrote {a.json}")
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
    ll.add_argument("--warmup", type=int, default=0, help="ignored: every request is kept; see warmup0 / warmup1")
    ll.add_argument("--pin", choices=["none", "session"], default="none", help="send id_slot = session %% slots")
    ll.add_argument("--round", type=int, default=0)
    ll.add_argument("--port", type=int, default=8913)
    ll.add_argument("extra", nargs=argparse.REMAINDER, help="after --: extra llama-server arguments")
    me = sub.add_parser("measure")
    me.add_argument("--json", required=True, help="the command's JSON output, to receive peak_vram_mib")
    me.add_argument("--round", type=int, default=0)
    me.add_argument("command", nargs=argparse.REMAINDER, help="after --: the command to run")
    s = sub.add_parser("summary")
    s.add_argument("dir")
    s.add_argument("--json", help="also write the summary machine-readably")
    a = ap.parse_args()
    if a.cmd == "llama" and a.extra[:1] == ["--"]:
        a.extra = a.extra[1:]
    return {"make": make, "llama": llama, "measure": measure, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
