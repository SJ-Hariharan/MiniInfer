#!/usr/bin/env python3
"""Self-test of scripts/eng/shared_prefix.py (E61 harness); no GPU, no network beyond 127.0.0.1.

    python3 scripts/eng/selftest_sharedpfx.py

Runs `make`, the arm planner, the concurrent client end to end against a fake llama-server (an
executable script this test writes: it answers --help, /health, /props, /slots and streams canned
SSE from /completion with a bounded number of slots), and `summary` on synthetic MiniInfer and
llama result files with values checked by hand.
"""
import json
import os
import stat
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import shared_prefix as S  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else f"  {detail}"))
    if not cond:
        FAILS.append(name)


def close(a, b, tol=1e-9):
    return a is not None and abs(a - b) <= tol * max(1.0, abs(b))


def py(*args):
    return subprocess.run([sys.executable, os.path.join(HERE, "shared_prefix.py"), *args],
                          capture_output=True, text=True)


FAKE = r'''#!{py}
import json, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
argv = sys.argv[1:]
HELP = """
-c,    --ctx-size N       size of the prompt context
-fa,   --flash-attn [on|off|auto]   flash attention
-kvu,  --kv-unified, -no-kvu, --no-kv-unified   unified KV
-cram, --cache-ram N      host cache MiB
--warmup, --no-warmup     warmup
-np,   --parallel N       slots
--threads-http N          http threads
--slots, --no-slots       slots endpoint
"""
if "--help" in argv:
    print(HELP); sys.exit(0)
def arg(name, d=None):
    return argv[argv.index(name) + 1] if name in argv else d
open(arg("--port") + ".args", "w").write(json.dumps(argv))
NP, CTX = int(arg("-np", 1)), int(arg("-c", 4096))
UNI = "--kv-unified" in argv
PER_SLOT = CTX if UNI else CTX // NP
DELAY = float(__import__("os").environ.get("FAKE_DELAY", "0.04"))
sem, busy, lock = threading.Semaphore(NP), [0], threading.Lock()
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/health": return self._json(200, {"status": "ok"})
        if self.path == "/props": return self._json(200, {"total_slots": NP, "build_info": "fake-1"})
        if self.path == "/slots":
            with lock: n = busy[0]
            return self._json(200, [{"id": i, "n_ctx": PER_SLOT, "is_processing": i < n} for i in range(NP)])
        self._json(404, {})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt, gen = body["prompt"], body["n_predict"]
        if len(prompt) + gen > PER_SLOT:
            return self._json(400, {"error": {"message": "the request exceeds the available context size"}})
        with sem:
            with lock: busy[0] += 1
            try:
                self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
                t0 = time.time()
                time.sleep(DELAY)  # "prefill"
                pm = (time.time() - t0) * 1000
                for i in range(gen):
                    tok = (sum(prompt[:4]) + i) % 1000
                    ch = {"index": 0, "content": "t%d " % tok, "tokens": [tok], "stop": False}
                    self.wfile.write(("data: " + json.dumps(ch) + "\n\n").encode()); self.wfile.flush()
                    time.sleep(DELAY)
                fin = {"index": 0, "content": "", "tokens": [], "stop": True, "stop_type": "limit",
                       "tokens_evaluated": len(prompt), "tokens_cached": len(prompt) + gen,
                       "timings": {"prompt_n": len(prompt), "cache_n": 0, "prompt_ms": pm,
                                   "predicted_n": gen, "predicted_ms": gen * DELAY * 1000}}
                self.wfile.write(("data: " + json.dumps(fin) + "\n\n").encode()); self.wfile.flush()
            finally:
                with lock: busy[0] -= 1
ThreadingHTTPServer(("127.0.0.1", int(arg("--port"))), H).serve_forever()
'''


def write_fake(tmp):
    p = os.path.join(tmp, "fake-llama-server")
    open(p, "w").write(FAKE.replace("{py}", sys.executable))
    os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR)
    return p


def test_make(tmp):
    d = os.path.join(tmp, "wl")
    r = py("make", "--vocab", "128256", "--out", d, "--prefix", "64", "--suffix", "8", "--gen", "4", "--sessions", "3,5")
    check("make: exits 0, writes shared-N and distinct-N", r.returncode == 0 and sorted(os.listdir(d)) ==
          ["distinct-3.json", "distinct-5.json", "shared-3.json", "shared-5.json"], r.stderr + r.stdout)
    sh = json.load(open(os.path.join(d, "shared-5.json")))
    ds = json.load(open(os.path.join(d, "distinct-5.json")))
    reqs = sh["requests"]
    check("make: 5 requests, each 64+8 tokens, gen 4", len(reqs) == 5 and all(len(x["tokens"]) == 72 and x["gen"] == 4 for x in reqs))
    check("make: shared prefix identical across requests", all(x["tokens"][:64] == reqs[0]["tokens"][:64] for x in reqs))
    check("make: suffixes distinct", len({tuple(x["tokens"][64:]) for x in reqs}) == 5)
    check("make: distinct control has same lengths, no common prefix",
          all(len(x["tokens"]) == 72 for x in ds["requests"]) and len({tuple(x["tokens"][:64]) for x in ds["requests"]}) == 5)
    check("make: replay format keys + names", sh["name"] == "shared-5" and all(set(x) == {"id", "tokens", "gen"} for x in reqs))
    check("make: token ids inside the vocabulary", max(max(x["tokens"]) for x in reqs) < 128256)
    d2 = os.path.join(tmp, "wl2")
    py("make", "--vocab", "128256", "--out", d2, "--prefix", "64", "--suffix", "8", "--gen", "4", "--sessions", "3,5")
    check("make: deterministic for a seed", open(os.path.join(d, "shared-5.json")).read() == open(os.path.join(d2, "shared-5.json")).read())
    d3 = os.path.join(tmp, "wl3")
    py("make", "--vocab", "128256", "--out", d3, "--prefix", "64", "--suffix", "8", "--gen", "4", "--sessions", "5", "--seed", "7")
    check("make: another seed differs", open(os.path.join(d, "shared-5.json")).read() != open(os.path.join(d3, "shared-5.json")).read())
    return d


def test_plan():
    det = S.detect_flags(S.FAKE_HELP if hasattr(S, "FAKE_HELP") else "")
    check("detect: empty help finds nothing", not any(det.values()))
    full = ("-fa, --flash-attn [on|off|auto] x\n-kvu, --kv-unified, -no-kvu, --no-kv-unified\n"
            "-cram, --cache-ram N\n--warmup, --no-warmup\n--threads-http N\n--slots, --no-slots\n")
    det = S.detect_flags(full)
    check("detect: all flags recognised", all(det.values()), det)
    n, ctx, fl, notes, err = S.plan_arm("np-fit", 16, 8576, 49152, det)
    check("np-fit: K = floor(49152/8576) = 5, ctx 42880, non-unified", (n, ctx, err) == (5, 42880, None)
          and fl[:4] == ["-np", "5", "-c", "42880"] and "--no-kv-unified" in fl and "--kv-unified" not in fl, (n, ctx, fl))
    check("np-fit: --cache-ram 0, -fa on, f16 KV, -b/-ub 512, --no-warmup",
          "--cache-ram" in fl and fl[fl.index("--cache-ram") + 1] == "0" and "-fa" in fl and fl[fl.index("-fa") + 1] == "on"
          and fl[fl.index("-ctk") + 1] == "f16" and fl[fl.index("-ctv") + 1] == "f16" and fl[fl.index("-b") + 1] == "512"
          and fl[fl.index("-ub") + 1] == "512" and "--no-warmup" in fl and "--threads-http" in fl, fl)
    n, ctx, fl, notes, err = S.plan_arm("kvu", 16, 8576, 49152, det)
    check("kvu: -np 16 --kv-unified -c 49152", (n, ctx, err) == (16, 49152, None) and fl[:4] == ["-np", "16", "-c", "49152"]
          and "--kv-unified" in fl and fl[fl.index("--cache-ram") + 1] == "0", fl)
    n, ctx, fl, notes, err = S.plan_arm("kvu-ram", 16, 8576, 49152, det)
    check("kvu-ram: kvu plus --cache-ram 16384", err is None and fl[fl.index("--cache-ram") + 1] == "16384" and "--kv-unified" in fl, fl)
    n, ctx, fl, notes, err = S.plan_arm("np-fit", 4, 60000, 49152, det)
    check("np-fit: budget below one sequence is an error", err is not None and "holds no" in err, err)
    bare = S.detect_flags("--flash-attn\n")
    n, ctx, fl, notes, err = S.plan_arm("kvu", 4, 100, 1000, bare)
    check("kvu on a build without --kv-unified: error, not silent", err and "kv-unified" in err, err)
    n, ctx, fl, notes, err = S.plan_arm("kvu-ram", 4, 100, 1000, S.detect_flags("--kv-unified\n"))
    check("kvu-ram without --cache-ram: error", err and "cache-ram" in err, err)
    n, ctx, fl, notes, err = S.plan_arm("np-fit", 4, 100, 1000, bare)
    check("missing optional flags are noted, not passed", err is None and "--no-warmup" not in fl and "--cache-ram" not in fl
          and "-fa" in fl and "on" not in fl[fl.index("-fa"):fl.index("-fa") + 2] and len(notes) >= 3, (fl, notes))


def run_arm(tmp, fake, wl, arm, budget, port, delay="0.04", tag=""):
    out = os.path.join(tmp, f"llama_{os.path.basename(wl)[:-5]}_{arm}{tag}_r1.json")
    env = dict(os.environ, FAKE_DELAY=delay)
    r = subprocess.run([sys.executable, os.path.join(HERE, "shared_prefix.py"), "llama", "--server", fake, "--model", "m.gguf",
                        "--workload", wl, "--out", out, "--budget-tokens", str(budget), "--arm", arm, "--port", str(port),
                        "--round", "1"], capture_output=True, text=True, env=env, cwd=tmp)
    if r.returncode != 0 or not os.path.exists(out):
        print(r.stdout, r.stderr)
        return None, r
    return json.load(open(out)), r


def test_llama(tmp, wldir):
    fake = write_fake(tmp)
    # tiny workload: 4 requests of 24+2 prompt tokens, gen 10; S = 36
    wl = os.path.join(tmp, "tiny.json")
    base = list(range(1000, 1024))
    reqs = [{"id": f"s{i}", "tokens": base + [2000 + i, 3000 + i], "gen": 10} for i in range(4)]
    json.dump({"name": "shared-4", "requests": reqs}, open(wl, "w"))
    wsha = S.sha256_path(wl)
    # np-fit: budget 72 -> K = 2 slots of 36 cells
    res, r = run_arm(tmp, fake, wl, "np-fit", 72, 18951)
    check("llama np-fit: ran", res is not None and res["aggregate"] is not None, r.stderr)
    if res is None:
        return
    g = res["aggregate"]
    args = json.load(open(os.path.join(tmp, "18951.args")))
    check("np-fit: server got -np 2 -c 72 and no --kv-unified",
          args[args.index("-np") + 1] == "2" and args[args.index("-c") + 1] == "72" and "--kv-unified" not in args
          and "--no-kv-unified" in args, args)
    check("np-fit: all 4 requests completed with 10 generated tokens each",
          g["completed"] == 4 and g["failed"] == 0 and all(x["generated"] == 10 and len(x["tokens"]) == 10 for x in res["requests"]), g)
    check("np-fit: tokens are the fake server's deterministic ids",
          res["requests"][1]["tokens"] == [(sum(reqs[1]["tokens"][:4]) + i) % 1000 for i in range(10)])
    check("np-fit: workload sha256, budget, slots recorded", res["workload_sha256"] == wsha and res["budget_tokens"] == 72
          and res["n_slots"] == 2 and res["ctx"] == 72 and res["workload"] == "shared-4")
    check("np-fit: concurrency capped at 2 (inferred and /slots)", g["max_inflight_inferred"] == 2
          and (g["max_concurrent_slots_observed"] or 0) <= 2 and g["peak_concurrency"] <= 2, g)
    t = sorted(res["requests"], key=lambda x: x["ttft_ms"])
    check("np-fit: queued requests' TTFT includes the wait from the common t=0", t[2]["ttft_ms"] > t[0]["finish_ms"] - 1
          and all(x["submit_ms"] < 200 for x in res["requests"]), [(x["ttft_ms"], x["finish_ms"], x["submit_ms"]) for x in t])
    check("np-fit: server timings recorded", all(x["prompt_n"] == 26 and x["cache_n"] == 0 and x["predicted_n"] == 10
                                                and x["prompt_ms"] is not None for x in res["requests"]))
    check("np-fit: makespan, tok/s, p50/p95 consistent", close(g["generated_tok_s"], 40 / (g["makespan_ms"] / 1000))
          and g["ttft_p95_ms"] >= g["ttft_p50_ms"] and g["makespan_ms"] == max(x["finish_ms"] for x in res["requests"]))
    check("np-fit: VRAM fields present (None without nvidia-smi)", "peak_vram_mib" in res and "vram" in res)
    mk_fit = g["makespan_ms"]
    # kvu: all 4 slots on one buffer of 140 cells
    res, r = run_arm(tmp, fake, wl, "kvu", 140, 18952)
    g = res["aggregate"]
    args = json.load(open(os.path.join(tmp, "18952.args")))
    check("kvu: server got -np 4 --kv-unified -c 140", args[args.index("-np") + 1] == "4" and args[args.index("-c") + 1] == "140"
          and "--kv-unified" in args, args)
    check("kvu: 4 concurrent, faster than np-fit", g["max_inflight_inferred"] == 4 and g["completed"] == 4 and g["makespan_ms"] < mk_fit,
          (g["max_inflight_inferred"], g["makespan_ms"], mk_fit))
    check("kvu: /slots saw concurrent processing", (g["max_concurrent_slots_observed"] or 0) >= 2 and res["slots"]["available"], res["slots"])
    res, r = run_arm(tmp, fake, wl, "kvu-ram", 140, 18953)
    args = json.load(open(os.path.join(tmp, "18953.args")))
    check("kvu-ram: --cache-ram 16384", args[args.index("--cache-ram") + 1] == "16384", args)
    # error path: the unified buffer cannot hold a request -> per-request errors recorded
    res, r = run_arm(tmp, fake, wl, "kvu", 20, 18954, delay="0.01", tag="small")
    g = res["aggregate"]
    check("kvu with too few cells: errors recorded per request, no completions",
          g["failed"] == 4 and g["completed"] == 0 and len(g["errors"]) == 4 and "HTTP 400" in g["errors"][0]["error"]
          and g["makespan_ms"] is None, g)
    res, r = run_arm(tmp, fake, wl, "np-fit", 10, 18955, tag="none")
    check("np-fit with budget below one sequence: skipped with a reason", res is not None and "holds no" in (res.get("skipped") or ""), res)
    return fake


def synth(tmp):
    d = os.path.join(tmp, "sumdir")
    os.makedirs(d)

    def llama(arm, rnd, mk, tps, p50, p95, reused, conc, vram, done=4):
        json.dump({"schema": 1, "harness": "shared_prefix", "engine": "llama.cpp", "arm": arm, "round": rnd,
                   "workload": "shared-4", "requests": [], "peak_vram_mib": vram,
                   "aggregate": {"requests": 4, "completed": done, "makespan_ms": mk, "generated_tok_s": tps,
                                 "ttft_p50_ms": p50, "ttft_p95_ms": p95, "reused_tokens": reused, "peak_concurrency": conc}},
                  open(os.path.join(d, f"llama_shared-4_{arm}_r{rnd}.json"), "w"))

    for k, (mk, tps) in enumerate([(1000, 40), (1200, 33.3), (1100, 36.4)], 1):
        llama("np-fit", k, mk, tps, 500 + k, 900 + k, 0, 2, 9000)
    for k, (mk, tps) in enumerate([(600, 66.7), (700, 57.1), (650, 61.5)], 1):
        llama("kvu", k, mk, tps, 300 + k, 600 + k, 0, 4, 9500)
    for k in (1, 2):  # a faster but INCOMPLETE arm must not become the reference
        llama("kvu-ram", k, 300, 100, 100, 200, 0, 4, 9600, done=3)

    def mini(arm, rows, vram):
        raw = [{"round": i, "arm": arm, "makespan_ms": mk, "generated_tok_s": tps, "ttft_ms": {"median": p50},
                "ttft_p95_ms": p95, "reused_tokens": reused, "stats": {"max_active": act}}
               for i, (mk, tps, p50, p95, reused, act) in enumerate(rows)]
        json.dump({"extra": {"workload": {"name": "shared-4", "requests": 4}, "arms": [{"arm": arm}], "raw": raw},
                   "peak_vram_mib": vram}, open(os.path.join(d, f"mi_shared-4_{arm}_r1.json"), "w"))

    mini("kvcachex", [(130, 300.0, 40, 90, 72, 4), (140, 290.0, 44, 92, 72, 4)], 8000)
    mini("contiguous", [(2000, 20.0, 800, 1500, 0, 2)], 9100)
    open(os.path.join(d, "notes.json"), "w").write("{not json")
    return d


def test_summary(tmp):
    d = synth(tmp)
    cells, skipped = S.build_cells(d)
    t = S.summarize_cells(cells)["shared-4"]
    by = {(r["engine"], r["arm"]): r for r in t}
    check("summary: 5 engine/arm rows, MiniInfer rows first", len(t) == 5 and t[0]["engine"] == "MiniInfer", [(r["engine"], r["arm"]) for r in t])
    kv = by[("llama.cpp", "kvu")]
    check("summary: kvu median makespan 650 over 3 rounds", S.med(kv["makespan_ms"]) == 650 and kv["rounds"] == 3 and kv["peak_concurrency"] == 4)
    mi = by[("MiniInfer", "kvcachex")]
    check("summary: MiniInfer rounds read from extra.raw (2), vram once", mi["rounds"] == 2 and S.med(mi["makespan_ms"]) == 135
          and mi["vram_mib"] == [8000, None] and mi["peak_concurrency"] == 4)
    check("summary: incomplete llama arm is not the reference", not by[("llama.cpp", "kvu-ram")]["complete"]
          and mi["ratio_to"] == "llama.cpp kvu", mi["ratio_to"])
    check("summary: makespan ratio = 135 / 650", close(mi["ratios"]["makespan"], 135 / 650), mi["ratios"])
    check("summary: tok/s ratio = 295 / median(66.7, 57.1, 61.5)", close(mi["ratios"]["tok_s"], 295 / 61.5), mi["ratios"])
    check("summary: TTFT p50 ratio = 42 / 302", close(mi["ratios"]["ttft_p50"], 42 / 302), mi["ratios"])
    check("summary: reference arm's own ratios are 1", close(kv["ratios"]["makespan"], 1.0) and close(kv["ratios"]["tok_s"], 1.0))
    check("summary: np-fit makespan ratio 1100/650", close(by[("llama.cpp", "np-fit")]["ratios"]["makespan"], 1100 / 650))
    out = os.path.join(tmp, "summary.out.json")
    r = py("summary", d, "--json", out)
    o = r.stdout
    check("summary CLI: exits 0, prints table and ratio block", r.returncode == 0 and "== shared-4" in o and "ratio to best llama-server arm = llama.cpp kvu" in o
          and "MiniInfer kvcachex" in o and "135 [130-140]" in o and "650 [600-700]" in o and "0.21x" in o, r.stderr + o)
    js = json.load(open(out))
    check("summary CLI: --json written", js["workloads"]["shared-4"][0]["engine"] == "MiniInfer")


def test_end_to_end_summary(tmp, fake):
    d = os.path.join(tmp, "e2e")
    os.makedirs(d)
    wl = os.path.join(tmp, "tiny.json")
    for k, (arm, b) in enumerate([("np-fit", 72), ("kvu", 140)]):
        out = os.path.join(d, f"llama_shared-4_{arm}_r1.json")
        subprocess.run([sys.executable, os.path.join(HERE, "shared_prefix.py"), "llama", "--server", fake, "--model", "m", "--workload", wl,
                        "--out", out, "--budget-tokens", str(b), "--arm", arm, "--port", str(18960 + k)],
                       capture_output=True, text=True, cwd=tmp)
    r = py("summary", d)
    check("summary on real client output: both llama arms, kvu is the reference with ratio 1.00x",
          r.returncode == 0 and "llama.cpp np-fit" in r.stdout and "llama.cpp kvu" in r.stdout
          and "ratio to best llama-server arm = llama.cpp kvu" in r.stdout and "1.00x" in r.stdout, r.stdout + r.stderr)


def main():
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        wldir = test_make(tmp)
        test_plan()
        fake = test_llama(tmp, wldir)
        test_summary(tmp)
        if fake:
            test_end_to_end_summary(tmp, fake)
    print(f"\n{'ALL PASSED' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
