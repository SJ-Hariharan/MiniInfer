#!/usr/bin/env python3
"""Concurrent shared-prefix workload (E61): N sessions share one long prefix, all active at once,
under one KV memory budget. Standard library only.

  shared_prefix.py make    --vocab N --out DIR [--prefix 8192] [--suffix 256] [--gen 128]
                           [--sessions 4,8,16,32] [--seed S]
  shared_prefix.py llama   --server BIN --model GGUF --workload F --out F.json
                           --budget-tokens T --arm np-fit|kvu|kvu-ram [--port P] [--round R]
  shared_prefix.py summary DIR [--json OUT]

Workload files use the replay format, `{"name", "requests": [{"id", "tokens", "gen"}]}`:
  shared-N.json    N requests = one shared random-token prefix (seeded) + a distinct suffix each.
  distinct-N.json  control: the same lengths, but every request has its own random prefix.
MiniInfer replays one with `mininfer bench --scenario concurrent --workload F --arms
kvcachex,kvcachex-noshare,contiguous --kv-budget-mib M --batch-sizes N ...` (all requests submitted
at t = 0; TTFT and completion measured from submission, queueing included).

`llama` starts llama-server and submits ALL requests at t = 0, one thread each, to /completion as
token arrays (greedy: temperature 0, top_k 1; n_predict = gen; ignore_eos; cache_prompt; streamed).
Per request it records the client-side time to the first streamed token and the completion time, both
from the common t = 0 (queueing in the server included, like MiniInfer), the server's timings
(prompt_n recomputed, cache_n reused, prompt_ms, predicted_n, predicted_ms), and the generated token
ids (the server's `return_tokens`; the text if the build returns no ids). The KV budget T is the same
total number of KV cells for every arm:
  np-fit   `-np K -c K*S`, S = longest prompt + gen, K = floor(T / S), per-slot (non-unified) KV: what
           fits; the other requests wait in the server's queue.
  kvu      `-np N --kv-unified -c T`: all N slots share one KV buffer of T cells. This is the
           strongest llama-server configuration for this workload: no cells are reserved per slot, so
           concurrency is bounded only by the cells the requests actually use. It still cannot share
           the prefix's cells between slots (only n_cmpl parent/child requests copy a sequence).
  kvu-ram  kvu plus the host-RAM prompt cache (`--cache-ram 16384`): evicted/idle prompts can be
           restored from host memory. The device KV budget T is unchanged; host RAM is extra.
The other arms run with `--cache-ram 0` (when the build has the flag) so the RAM cache is an explicit
ablation, not a default that differs between builds.
Max concurrency is observed by polling /slots (slots with is_processing) every 100 ms and, as a
cross-check, inferred from the overlap of the requests' [first token, finish] intervals. Peak VRAM of
the server process (exact PID) and the device-wide figure come from harness_lib.GpuSampler.

`summary` prints, per workload, one row per engine/arm over the rounds found in DIR (files named
`<engine>_<workload>_<arm>_r<k>.json`; engine, workload and arm are read from inside the files), then
each arm's ratio to the best llama-server arm (lowest median makespan among arms that completed every
request).
"""
import argparse
import glob
import hashlib
import json
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import repeated_context as R  # noqa: E402  (toks, sampler_for, vram_fields, post)

ARMS = ("np-fit", "kvu", "kvu-ram")
HARNESS = "shared_prefix"


# ---------------------------------------------------------------------------------- make

def make(a):
    hi = min(a.vocab - 1, 120000)
    sessions = [int(x) for x in a.sessions.split(",") if x.strip()]
    os.makedirs(a.out, exist_ok=True)
    for n in sessions:
        rng = random.Random(f"{a.seed}:{n}")
        prefix = R.toks(rng, a.prefix, hi=hi)
        shared = [{"id": f"s{i}", "tokens": prefix + R.toks(rng, a.suffix, hi=hi), "gen": a.gen}
                  for i in range(n)]
        distinct = [{"id": f"s{i}", "tokens": R.toks(rng, a.prefix + a.suffix, hi=hi), "gen": a.gen}
                    for i in range(n)]
        for kind, reqs in (("shared", shared), ("distinct", distinct)):
            name = f"{kind}-{n}"
            path = os.path.join(a.out, name + ".json")
            with open(path, "w") as f:
                json.dump({"name": name, "kind": kind, "sessions": n, "prefix": a.prefix,
                           "suffix": a.suffix, "gen": a.gen, "seed": a.seed, "requests": reqs}, f)
            print(f"{path}: {n} requests x ({a.prefix} {'shared' if kind == 'shared' else 'own'} prefix + "
                  f"{a.suffix} suffix + {a.gen} generated)")
    return 0


# ------------------------------------------------------------------------ flag detection

def _has(text, flag):
    return re.search(r"(?<![\w-])" + re.escape(flag) + r"(?![\w-])", text) is not None


def detect_flags(help_text):
    """Which of the optional llama-server flags this build's --help lists."""
    fa = re.search(r"--flash-attn[^\n]*\n?[^\n]*", help_text)
    return {
        "kv_unified": _has(help_text, "--kv-unified") or _has(help_text, "-kvu"),
        "no_kv_unified": _has(help_text, "--no-kv-unified") or _has(help_text, "-no-kvu"),
        "cache_ram": _has(help_text, "--cache-ram"),
        "no_warmup": _has(help_text, "--no-warmup"),
        "flash_attn": _has(help_text, "--flash-attn") or _has(help_text, "-fa"),
        "flash_attn_value": bool(fa and re.search(r"on\|off", fa.group(0))),
        "threads_http": _has(help_text, "--threads-http"),
        "slots_endpoint": _has(help_text, "--slots"),
        "no_context_shift": _has(help_text, "--no-context-shift"),
    }


def cross_slot_share(log_path):
    """Evidence of llama.cpp #32358 cross-slot prompt sharing in a server log: the number of
    'copying the first N tokens of the prompt from slot' lines, the tokens they copied, and any
    startup line saying why sharing is disabled. Absent lines mean no sharing happened (or a build
    from before #32358), which the result must say rather than assume."""
    copies, tokens, disabled = 0, 0, []
    try:
        text = open(log_path, errors="replace").read()
    except OSError:
        return {"log": None}
    for line in text.splitlines():
        m = re.search(r"copying the first (\d+) tokens of the prompt from slot", line)
        if m:
            copies += 1
            tokens += int(m.group(1))
        elif re.search(r"shar\w* (is )?disabled|disabl\w* .*shar", line, re.I):
            disabled.append(line.strip()[:200])
    return {"copies": copies, "copied_tokens": tokens, "disabled": disabled[:5]}


def server_help(server):
    try:
        r = subprocess.run([server, "--help"], capture_output=True, text=True, timeout=60)
        return (r.stdout or "") + (r.stderr or "")
    except (OSError, subprocess.TimeoutExpired) as e:
        return "help unavailable: " + repr(e)


def plan_arm(arm, n_req, longest, budget, det, kv_type="f16", cache_ram_mib=16384, threads=None):
    """Server geometry and flags of one arm: (n_slots, ctx, flags, notes, error). `longest` is S,
    the longest prompt + gen; `budget` is T cells."""
    notes, err = [], None
    if arm not in ARMS:
        return 0, 0, [], notes, f"unknown arm {arm}"
    if arm == "np-fit":
        k = budget // longest
        if k < 1:
            err = f"budget {budget} cells holds no {longest}-cell sequence"
        k_eff = max(k, 1)
        n_slots, ctx = k_eff, k_eff * longest
        flags = ["-np", str(n_slots), "-c", str(ctx)]
        if det["no_kv_unified"]:
            flags.append("--no-kv-unified")
        else:
            notes.append("build has no --no-kv-unified: per-slot KV relies on the default")
        notes.append(f"np-fit: K = floor({budget} / {longest}) = {k} slots of {longest} cells")
    else:
        n_slots, ctx = n_req, budget
        flags = ["-np", str(n_slots), "-c", str(ctx)]
        if det["kv_unified"]:
            flags.append("--kv-unified")
        else:
            err = "llama-server lacks --kv-unified / -kvu"
        # llama.cpp #32358 (2026-12-17): slots share prompt-prefix cells when the KV is unified,
        # flash attention is on and context shift is off. Our requests always fit, so turning
        # context shift off changes nothing else; older builds without the flag are unaffected.
        if det.get("no_context_shift"):
            flags.append("--no-context-shift")
    if det["cache_ram"]:
        flags += ["--cache-ram", str(cache_ram_mib if arm == "kvu-ram" else 0)]
    elif arm == "kvu-ram":
        err = err or "llama-server lacks --cache-ram"
    else:
        notes.append("build has no --cache-ram: host-RAM prompt cache state is the build's default")
    flags += ["-ngl", "99"]
    if det["flash_attn"]:
        flags += ["-fa", "on"] if det["flash_attn_value"] else ["-fa"]
    else:
        notes.append("build lists no flash-attn flag: not passed")
    flags += ["-ctk", kv_type, "-ctv", kv_type, "-b", "512", "-ub", "512"]
    if det["no_warmup"]:
        flags.append("--no-warmup")
    else:
        notes.append("build has no --no-warmup: the server's own warmup run is left on")
    if det["threads_http"]:
        flags += ["--threads-http", str(max(n_req + 4, 8))]
    else:
        notes.append("build has no --threads-http: HTTP thread count is the build's default")
    if threads:
        flags += ["-t", str(threads)]
    return n_slots, ctx, flags, notes, err


# ----------------------------------------------------------------------- concurrent client

def parse_stream_line(line):
    """One SSE line -> dict chunk, or None (not data / [DONE])."""
    line = line.strip()
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        return json.loads(payload)
    except ValueError:
        return {"error": "unparsed stream line: " + payload[:200]}


def one_request(base, req, greedy, t0, start_evt, row, timeout):
    """Thread body: wait for the common start, POST a streamed completion, fill `row` (times in ms from t0)."""
    body = dict(greedy, prompt=req["tokens"], n_predict=req["gen"], stream=True, return_tokens=True)
    data = json.dumps(body).encode()
    start_evt.wait()
    toks, text, timings, final = [], [], {}, {}
    first = None
    row["submit_ms"] = (time.perf_counter() - t0[0]) * 1000
    try:
        http = urllib.request.Request(base + "/completion", data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(http, timeout=timeout) as r:
            row["http_status"] = r.status
            for raw in r:
                ch = parse_stream_line(raw.decode("utf-8", "replace"))
                if ch is None:
                    continue
                if ch.get("error"):
                    row["error"] = str(ch["error"])[:500]
                    continue
                got = bool(ch.get("tokens") or ch.get("content"))
                if first is None and (got or (not ch.get("stop") and "timings" not in ch)):
                    first = time.perf_counter()
                toks.extend(ch.get("tokens") or [])
                if ch.get("content"):
                    text.append(ch["content"])
                if ch.get("timings"):
                    timings = ch["timings"]
                if ch.get("stop"):
                    final = {k: ch.get(k) for k in ("stop_type", "stopped_eos", "stopped_limit", "stopped_word",
                                                    "truncated", "tokens_evaluated", "tokens_cached") if k in ch}
    except urllib.error.HTTPError as e:
        row["http_status"] = e.code
        try:
            row["error"] = f"HTTP {e.code}: " + e.read().decode("utf-8", "replace")[:500]
        except Exception:
            row["error"] = f"HTTP {e.code}"
    except Exception as e:  # connection reset, timeout, ...
        row["error"] = repr(e)[:500]
    end = time.perf_counter()
    if first is None and not row.get("error") and (toks or text or timings.get("predicted_n")):
        first = end
    row["ttft_ms"] = (first - t0[0]) * 1000 if first else None
    row["finish_ms"] = (end - t0[0]) * 1000
    row["prompt_n"] = timings.get("prompt_n")
    row["cache_n"] = timings.get("cache_n")
    row["prompt_ms"] = timings.get("prompt_ms")
    row["predicted_n"] = timings.get("predicted_n")
    row["predicted_ms"] = timings.get("predicted_ms")
    row["generated"] = len(toks) if toks else timings.get("predicted_n")
    row["tokens"] = toks
    if not toks:
        row["text"] = "".join(text)
    row["final"] = final
    if not row.get("error") and row["generated"] != req["gen"]:
        row["warning"] = f"generated {row['generated']} tokens, expected {req['gen']}"


class SlotPoller(threading.Thread):
    """Polls /slots and keeps the largest number of slots with is_processing set."""

    def __init__(self, base, interval=0.1):
        super().__init__(daemon=True)
        self.base, self.interval = base, interval
        self.stop_evt = threading.Event()
        self.max_processing, self.samples, self.failures = 0, 0, 0
        self.n_ctx_per_slot = None

    def run(self):
        while not self.stop_evt.is_set():
            try:
                with urllib.request.urlopen(self.base + "/slots", timeout=2) as r:
                    slots = json.loads(r.read())
                busy = sum(1 for s in slots if s.get("is_processing"))
                self.max_processing = max(self.max_processing, busy)
                self.samples += 1
                if self.n_ctx_per_slot is None and slots:
                    self.n_ctx_per_slot = slots[0].get("n_ctx")
            except Exception:
                self.failures += 1
            self.stop_evt.wait(self.interval)

    def finish(self):
        self.stop_evt.set()
        self.join(timeout=5)
        return {"available": self.samples > 0, "samples": self.samples, "failures": self.failures,
                "max_processing": self.max_processing if self.samples else None,
                "n_ctx_per_slot": self.n_ctx_per_slot}


def run_concurrent(base, reqs, greedy, timeout=7200, poll=True):
    """Submit every request at once from one thread each. Returns (rows, slots_info, t0 wall time)."""
    rows = [{"index": i, "id": r["id"], "prompt_tokens": len(r["tokens"]), "gen": r["gen"]}
            for i, r in enumerate(reqs)]
    start_evt, t0 = threading.Event(), [0.0]
    ths = [threading.Thread(target=one_request, args=(base, r, greedy, t0, start_evt, row, timeout), daemon=True)
           for r, row in zip(reqs, rows)]
    for t in ths:
        t.start()
    poller = SlotPoller(base) if poll else None
    if poller:
        poller.start()
    time.sleep(0.05)  # let every thread reach the barrier
    t0[0] = time.perf_counter()
    start_evt.set()
    for t in ths:
        t.join()
    slots = poller.finish() if poller else {"available": False}
    return rows, slots


def quantile(v, p):
    v = sorted(v)
    return v[int((len(v) - 1) * p + 0.5)] if v else None


def inferred_concurrency(rows):
    """Largest number of requests whose [first token, finish] intervals overlap."""
    ev = []
    for r in rows:
        if r.get("ttft_ms") is not None and not r.get("error"):
            ev += [(r["ttft_ms"], 1), (r["finish_ms"], -1)]
    cur = best = 0
    for _, d in sorted(ev, key=lambda e: (e[0], e[1])):  # finishes before starts at a tie
        cur += d
        best = max(best, cur)
    return best


def aggregate(rows, slots):
    ok = [r for r in rows if not r.get("error")]
    mk = max((r["finish_ms"] for r in ok), default=None)
    gen = sum(r["generated"] or 0 for r in ok)
    tt = [r["ttft_ms"] for r in ok if r.get("ttft_ms") is not None]
    obs = slots.get("max_processing") if slots.get("available") else None
    inf = inferred_concurrency(rows)
    return {
        "requests": len(rows), "completed": len(ok), "failed": len(rows) - len(ok),
        "makespan_ms": mk, "generated_tokens": gen,
        "generated_tok_s": gen / (mk / 1000) if mk else None,
        "ttft_p50_ms": statistics.median(tt) if tt else None, "ttft_p95_ms": quantile(tt, 0.95),
        "max_concurrent_slots_observed": obs, "max_inflight_inferred": inf,
        "peak_concurrency": obs if obs is not None else inf,
        "reused_tokens": sum(r.get("cache_n") or 0 for r in ok),
        "recomputed_tokens": sum(r.get("prompt_n") or 0 for r in ok),
        "errors": [{"id": r["id"], "error": r["error"]} for r in rows if r.get("error")],
    }


# ------------------------------------------------------------------------------- llama

def wait_healthy(srv, base, limit=900):
    t0 = time.time()
    while True:
        if srv.poll() is not None:
            return f"llama-server exited with {srv.returncode}"
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as r:
                if r.status == 200:
                    return None
        except Exception:
            pass
        if time.time() - t0 > limit:
            return f"llama-server not healthy within {limit} s"
        time.sleep(1)


def sha256_path(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def llama(a):
    w = json.load(open(a.workload))
    reqs = w["requests"]
    longest = max(len(r["tokens"]) + r["gen"] for r in reqs)
    help_text = server_help(a.server)
    det = detect_flags(help_text)
    n_slots, ctx, flags, notes, err = plan_arm(a.arm, len(reqs), longest, a.budget_tokens, det,
                                              a.kv_type, a.cache_ram_mib, a.threads)
    res = {"schema": 1, "harness": HARNESS, "engine": "llama.cpp", "arm": a.arm, "round": a.round,
           "workload": w["name"], "workload_file": os.path.basename(a.workload),
           "workload_sha256": sha256_path(a.workload), "n_requests": len(reqs),
           "longest_sequence_tokens": longest, "budget_tokens": a.budget_tokens,
           "n_slots": n_slots, "ctx": ctx, "flags_detected": det, "notes": notes,
           "greedy": {"temperature": 0.0, "top_k": 1, "ignore_eos": True, "cache_prompt": True, "seed": 1}}
    cmd = [a.server, "-m", a.model, "--host", "127.0.0.1", "--port", str(a.port)] + flags
    res["command"], res["flags"] = cmd[1:], flags
    print(f"arm {a.arm}: {n_slots} slots, ctx {ctx}, budget {a.budget_tokens} cells; notes: {notes}", flush=True)
    if err:
        res.update(skipped=err, aggregate=None, requests=[])
        json.dump(res, open(a.out, "w"), indent=1)
        print(f"SKIPPED {a.arm}: {err}")
        return 0
    prefix = a.out[:-5] if a.out.endswith(".json") else a.out
    log = open(prefix + ".server.log", "w")
    srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    smp = R.sampler_for(srv.pid, prefix)
    base = f"http://127.0.0.1:{a.port}"
    rows, slots, props, vf, rc = [], {"available": False}, {}, None, 0
    try:
        bad = wait_healthy(srv, base)
        if bad:
            res["error"] = bad + f"; see {prefix}.server.log"
            rc = 1
        else:
            greedy = res["greedy"]
            try:  # prime: kernel/graph setup outside the measured window (8 distinct tokens)
                R.post(base + "/completion", dict(greedy, prompt=list(range(100, 108)), n_predict=2), 600)
            except Exception as e:
                res["prime_error"] = repr(e)[:300]
            rows, slots = run_concurrent(base, reqs, greedy, a.timeout)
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
        vf = R.vram_fields(smp, srv.pid)
    agg = aggregate(rows, slots) if rows else None
    res["cross_slot_share"] = cross_slot_share(prefix + ".server.log")
    res.update(requests=rows, aggregate=agg, slots=slots, peak_vram_mib=vf["peak_vram_mib"],
               vram=vf["vram"], clocks=vf["clocks"],
               server_props={k: props.get(k) for k in ("total_slots", "build_info")})
    json.dump(res, open(a.out, "w"), indent=1)
    if agg:
        print(f"llama.cpp {a.arm} {w['name']}: {agg['completed']}/{agg['requests']} completed, makespan "
              f"{agg['makespan_ms'] or 0:.0f} ms, {agg['generated_tok_s'] or 0:.1f} tok/s, TTFT p50 "
              f"{agg['ttft_p50_ms'] or 0:.0f} p95 {agg['ttft_p95_ms'] or 0:.0f} ms, peak concurrency "
              f"{agg['peak_concurrency']} (slots {agg['max_concurrent_slots_observed']}, inferred "
              f"{agg['max_inflight_inferred']}), reused {agg['reused_tokens']}, peak VRAM {vf['peak_vram_mib']} MiB, "
              f"cross-slot copies {res['cross_slot_share'].get('copies')} ({res['cross_slot_share'].get('copied_tokens')} tok)")
        for e in agg["errors"][:5]:
            print("  error", e)
    else:
        print("no results:", res.get("error"))
    return rc


# ----------------------------------------------------------------------------- native (arm J)

def lcp_len(reqs):
    first = reqs[0]["tokens"]
    n = min(len(r["tokens"]) for r in reqs) - 1  # every request keeps >= 1 own token
    for r in reqs[1:]:
        t = r["tokens"]
        k = 0
        while k < n and t[k] == first[k]:
            k += 1
        n = k
    return max(n, 0)


def native(a):
    """Engine-level llama.cpp with EXPLICIT prefix sharing (scripts/eng/llama_shared.cpp): one prefix
    prefill, llama_memory_seq_cp into every request's sequence on a unified KV of --budget-tokens
    cells, concurrent greedy decoding. arm native-share (share 1) or native-noshare (share 0)."""
    w = json.load(open(a.workload))
    reqs = w["requests"]
    share = 1 if a.arm == "native-share" else 0
    p = lcp_len(reqs) if share else 0
    prefix = a.out[:-5] if a.out.endswith(".json") else a.out
    txt = prefix + ".workload.txt"
    with open(txt, "w") as f:
        f.write(f"{len(reqs)} {lcp_len(reqs)}\n")
        for i, r in enumerate(reqs):
            f.write(f"{i} {r['gen']} {len(r['tokens'])} " + " ".join(map(str, r["tokens"])) + "\n")
    cmd = [a.binary, "--model", a.model, "--workload", txt, "--kv-type", a.kv_type, "--cells", str(a.budget_tokens),
           "--np", str(a.np or len(reqs)), "--share", str(share), "--rounds", "1", "--warmup", str(a.warmup)]
    res = {"schema": 1, "harness": HARNESS, "engine": "llama.cpp", "arm": a.arm, "round": a.round,
           "workload": w["name"], "workload_file": os.path.basename(a.workload),
           "workload_sha256": sha256_path(a.workload), "n_requests": len(reqs), "budget_tokens": a.budget_tokens,
           "prefix_len": p, "command": cmd[1:], "level": "engine (C API, no HTTP)",
           "greedy": {"argmax": True, "ignore_eos": True}}
    print(f"arm {a.arm}: prefix {p} shared={share}, {a.budget_tokens} cells, np {a.np or len(reqs)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=open(prefix + ".stderr.log", "w"),
                            start_new_session=True, text=True)
    smp = R.sampler_for(proc.pid, prefix)
    try:
        out, _ = proc.communicate(timeout=a.timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, _ = proc.communicate()
        res["error"] = f"timeout after {a.timeout} s"
    vf = R.vram_fields(smp, proc.pid)
    rows = [json.loads(l) for l in out.splitlines() if l.startswith("{")]
    res.update(returncode=proc.returncode, peak_vram_mib=vf["peak_vram_mib"], vram=vf["vram"], clocks=vf["clocks"])
    if proc.returncode != 0 or not rows:
        res.setdefault("error", f"exit {proc.returncode}; see {prefix}.stderr.log")
        res.update(aggregate=None, requests=[])
        json.dump(res, open(a.out, "w"), indent=1)
        print("FAILED:", res["error"])
        return 1
    r = rows[-1]
    ttft = [q["first_token_ms"] for q in r["requests"]]
    fin = [q["finished_ms"] for q in r["requests"]]
    gen = r["generated_tokens"]
    agg = {"requests": len(reqs), "completed": sum(1 for q in r["requests"] if q["generated"] == reqs[q["id"]]["gen"]),
           "makespan_ms": r["makespan_ms"], "generated_tok_s": gen / (r["wall_ms"] / 1e3),
           "ttft_p50_ms": quantile(ttft, 0.5), "ttft_p95_ms": quantile(ttft, 0.95),
           "completion_p50_ms": quantile(fin, 0.5), "reused_tokens": p * (len(reqs) - 1) if share else 0,
           "peak_concurrency": r["max_active"], "prompt_tokens_computed": r["prompt_tokens_computed"],
           "peak_cells": r["peak_cells"], "errors": []}
    res.update(aggregate=agg, requests=r["requests"], native=r)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"llama.cpp {a.arm} {w['name']}: {agg['completed']}/{agg['requests']} completed, makespan "
          f"{agg['makespan_ms']:.0f} ms, {agg['generated_tok_s']:.1f} tok/s, TTFT p50 {agg['ttft_p50_ms']:.0f} "
          f"p95 {agg['ttft_p95_ms']:.0f} ms, peak concurrency {agg['peak_concurrency']}, prompt tokens computed "
          f"{agg['prompt_tokens_computed']}, peak VRAM {vf['peak_vram_mib']} MiB")
    return 0 if agg["completed"] == agg["requests"] else 1


# ------------------------------------------------------------------------------ xinfer

def xinfer_request(base, req, text, t0, start_evt, row, timeout, gen):
    """Thread body for xInfer's OpenAI-compatible chat API (text in, streamed text out)."""
    body = {"messages": [{"role": "user", "content": text}], "temperature": 0.0, "top_k": 1,
            "max_tokens": gen, "stream": True, "stream_options": {"include_usage": True}}
    data = json.dumps(body).encode()
    start_evt.wait()
    first, usage, pieces = None, {}, 0
    row["submit_ms"] = (time.perf_counter() - t0[0]) * 1000
    try:
        http = urllib.request.Request(base + "/v1/chat/completions", data=data,
                                      headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(http, timeout=timeout) as r:
            row["http_status"] = r.status
            for raw in r:
                ch = parse_stream_line(raw.decode("utf-8", "replace"))
                if ch is None:
                    continue
                if ch.get("error"):
                    row["error"] = str(ch["error"])[:500]
                    continue
                for c in ch.get("choices") or []:
                    if (c.get("delta") or {}).get("content"):
                        pieces += 1
                        if first is None:
                            first = time.perf_counter()
                if ch.get("usage"):
                    usage = ch["usage"]
    except urllib.error.HTTPError as e:
        row["http_status"] = e.code
        try:
            row["error"] = f"HTTP {e.code}: " + e.read().decode("utf-8", "replace")[:500]
        except Exception:
            row["error"] = f"HTTP {e.code}"
    except Exception as e:
        row["error"] = repr(e)[:500]
    end = time.perf_counter()
    row["ttft_ms"] = (first - t0[0]) * 1000 if first else None
    row["finish_ms"] = (end - t0[0]) * 1000
    row["server_prompt_tokens"] = usage.get("prompt_tokens")
    row["cache_n"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    row["generated"] = usage.get("completion_tokens")
    row["stream_pieces"] = pieces
    if not row.get("error") and row["generated"] != gen:
        row["warning"] = f"generated {row['generated']} tokens, expected {gen}"


def xinfer(a):
    """xInfer (Rust, MIT; github.com/guoqingbao/xinfer) serving the same workload over its
    OpenAI-compatible chat API. Its API takes text, so each request's token ids are decoded with the
    model's tokenizer and re-encoded by the server (chat template included): prompt lengths are
    the server's (usage.prompt_tokens, recorded per request), not the workload's exactly. Its prefix
    cache reuses blocks of FINISHED sequences only (docs/prefix-cache.md), so requests that arrive
    together do not share the prefix. KV memory is set by --kv-fraction, not a token budget: the
    budget is NOT matched to the other arms (the server log's KV capacity is recorded)."""
    from tokenizers import Tokenizer  # Kaggle images ship it; this arm only
    w = json.load(open(a.workload))
    reqs = w["requests"]
    gen = max(r["gen"] for r in reqs)
    if any(r["gen"] != gen for r in reqs):
        print("xinfer arm needs one gen length (server-wide --max-tokens/--ignore-eos)")
        return 1
    tok = Tokenizer.from_file(a.tokenizer)
    texts = [tok.decode(r["tokens"], skip_special_tokens=True) for r in reqs]
    cmd = [a.binary, "--m", a.model, "--port", str(a.port), "--max-num-seqs", str(len(reqs)),
           "--ignore-eos", "--max-tokens", str(gen)] + (a.server_args.split() if a.server_args else [])
    res = {"schema": 1, "harness": HARNESS, "engine": "xinfer", "arm": a.arm, "round": a.round,
           "workload": w["name"], "workload_file": os.path.basename(a.workload),
           "workload_sha256": sha256_path(a.workload), "n_requests": len(reqs),
           "budget_tokens": None, "budget_note": "KV sized by --kv-fraction, not matched",
           "command": cmd[1:], "greedy": {"temperature": 0.0, "top_k": 1, "ignore_eos": "server flag"},
           "prompt_note": "token ids decoded to text, re-tokenized by the server with its chat template"}
    prefix = a.out[:-5] if a.out.endswith(".json") else a.out
    log = open(prefix + ".server.log", "w")
    srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    smp = R.sampler_for(srv.pid, prefix)
    base = f"http://127.0.0.1:{a.port}"
    rows, rc = [], 0
    try:
        t_end, ready = time.time() + a.load_timeout, False
        while time.time() < t_end and srv.poll() is None:
            try:
                with urllib.request.urlopen(base + "/v1/models", timeout=5) as r:
                    ready = r.status == 200
            except Exception:
                pass
            if ready:
                break
            time.sleep(2)
        if not ready:
            res["error"] = f"server not ready (exit {srv.poll()}); see {prefix}.server.log"
            rc = 1
        else:
            try:  # prime outside the measured window
                R.post(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                                                       "max_tokens": 2, "temperature": 0.0}, 900)
            except Exception as e:
                res["prime_error"] = repr(e)[:300]
            rows = [{"index": i, "id": r["id"], "prompt_tokens": len(r["tokens"]), "gen": r["gen"]}
                    for i, r in enumerate(reqs)]
            start_evt, t0 = threading.Event(), [0.0]
            ths = [threading.Thread(target=xinfer_request, daemon=True,
                                    args=(base, r, t, t0, start_evt, row, a.timeout, gen))
                   for r, t, row in zip(reqs, texts, rows)]
            for t in ths:
                t.start()
            time.sleep(0.05)
            t0[0] = time.perf_counter()
            start_evt.set()
            for t in ths:
                t.join()
    finally:
        try:
            os.killpg(srv.pid, signal.SIGTERM)
            srv.wait(timeout=30)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            os.killpg(srv.pid, signal.SIGKILL)
        vf = R.vram_fields(smp, srv.pid)
    agg = aggregate(rows, {"available": False}) if rows else None
    kv_lines = []
    try:
        kv_lines = [l.strip()[:200] for l in open(prefix + ".server.log", errors="replace")
                    if re.search(r"kv ?cache|blocks|prefix", l, re.I)][:20]
    except OSError:
        pass
    res.update(requests=rows, aggregate=agg, peak_vram_mib=vf["peak_vram_mib"], vram=vf["vram"],
               clocks=vf["clocks"], server_kv_log=kv_lines)
    json.dump(res, open(a.out, "w"), indent=1)
    if agg:
        print(f"xinfer {a.arm} {w['name']}: {agg['completed']}/{agg['requests']} completed, makespan "
              f"{agg['makespan_ms'] or 0:.0f} ms, {agg['generated_tok_s'] or 0:.1f} tok/s, TTFT p50 "
              f"{agg['ttft_p50_ms'] or 0:.0f} p95 {agg['ttft_p95_ms'] or 0:.0f} ms, cached "
              f"{agg['reused_tokens']}, peak VRAM {vf['peak_vram_mib']} MiB")
    else:
        print("no results:", res.get("error"))
    return rc if agg and agg["completed"] == agg["requests"] else 1


# ----------------------------------------------------------------------------- summary

def samples_of(d):
    """[(workload, engine, arm, sample dict, file)] from one result file; sample keys: makespan, tok_s,
    p50, p95, reused, conc, vram, completed, requests."""
    try:
        r = json.load(open(d))
    except Exception:
        return [], None
    if r.get("harness") == HARNESS and r.get("engine") in ("llama.cpp", "xinfer"):
        eng = r["engine"]
        if r.get("skipped") or not r.get("aggregate"):
            return [], (r.get("workload", "?"), eng + " " + str(r.get("arm")), r.get("skipped") or r.get("error") or "no result")
        g = r["aggregate"]
        return [(r["workload"], eng, r["arm"], {
            "makespan": g["makespan_ms"], "tok_s": g["generated_tok_s"], "p50": g["ttft_p50_ms"],
            "p95": g["ttft_p95_ms"], "reused": g["reused_tokens"], "conc": g["peak_concurrency"],
            "vram": r.get("peak_vram_mib"), "completed": g["completed"], "requests": g["requests"]})], None
    ex = r.get("extra") or {}
    if "arms" in ex and "raw" in ex and "workload" in ex:
        out = []
        n = ex["workload"].get("requests")
        for i, row in enumerate(ex["raw"]):
            out.append((ex["workload"]["name"], "MiniInfer", row["arm"], {
                "makespan": row.get("makespan_ms"), "tok_s": row.get("generated_tok_s"),
                "p50": (row.get("ttft_ms") or {}).get("median"), "p95": row.get("ttft_p95_ms"),
                "reused": row.get("reused_tokens"), "conc": (row.get("stats") or {}).get("max_active"),
                "vram": r.get("peak_vram_mib") if i == 0 else None,
                "completed": n, "requests": n}))
        return out, None
    return [], None


def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def fmt_mr(xs, nd=0):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "-"
    m = f"{statistics.median(xs):.{nd}f}"
    return m + (f" [{min(xs):.{nd}f}-{max(xs):.{nd}f}]" if len(xs) > 1 else "")


def build_cells(d):
    cells, skipped = {}, []
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        if os.path.basename(f) == "summary.json":
            continue
        ss, sk = samples_of(f)
        if sk:
            skipped.append(sk)
        for wl, eng, arm, s in ss:
            cells.setdefault((wl, eng, arm), []).append(s)
    return cells, skipped


def summarize_cells(cells):
    """{workload: [row dict]} with medians over rounds and ratios to the best llama-server arm."""
    out = {}
    for (wl, eng, arm), xs in cells.items():
        col = lambda k: [x[k] for x in xs]  # noqa: E731
        full = all(x["completed"] == x["requests"] for x in xs)
        out.setdefault(wl, []).append({
            "engine": eng, "arm": arm, "rounds": len(xs), "complete": full,
            "completed": min(x["completed"] or 0 for x in xs), "requests": xs[0]["requests"],
            "peak_concurrency": max((c for c in col("conc") if c is not None), default=None),
            "makespan_ms": col("makespan"), "tok_s": col("tok_s"), "ttft_p50_ms": col("p50"),
            "ttft_p95_ms": col("p95"), "reused_tokens": col("reused"), "vram_mib": col("vram")})
    for wl, rows in out.items():
        rows.sort(key=lambda r: (r["engine"] != "MiniInfer", r["arm"]))
        ll = [r for r in rows if r["engine"] == "llama.cpp" and med(r["makespan_ms"]) is not None]
        pool = [r for r in ll if r["complete"]] or ll
        best = min(pool, key=lambda r: med(r["makespan_ms"])) if pool else None
        for r in rows:
            r["ratio_to"] = None
            if best:
                def q(k):
                    a, b = med(r[k]), med(best[k])
                    return a / b if a is not None and b else None
                r["ratio_to"] = f"llama.cpp {best['arm']}"
                r["ratios"] = {"makespan": q("makespan_ms"), "tok_s": q("tok_s"),
                               "ttft_p50": q("ttft_p50_ms"), "ttft_p95": q("ttft_p95_ms")}
            r["best_complete"] = bool(best and best["complete"])
    return out


def summary(a):
    cells, skipped = build_cells(a.dir)
    table = summarize_cells(cells)
    js = {"schema": 1, "harness": HARNESS, "workloads": table, "skipped": skipped}
    for wl in sorted(table, key=natural_key):
        rows = table[wl]
        print(f"\n== {wl}: median [min-max] over rounds")
        print(f"{'engine / arm':26} {'rnds':>4} {'done':>7} {'peak conc':>9} {'makespan ms':>22} {'gen tok/s':>16} "
              f"{'TTFT p50 ms':>20} {'TTFT p95 ms':>20} {'reused tok':>10} {'VRAM MiB':>9}")
        for r in rows:
            print(f"{r['engine'] + ' ' + r['arm']:26} {r['rounds']:>4} {str(r['completed']) + '/' + str(r['requests']):>7} "
                  f"{r['peak_concurrency'] if r['peak_concurrency'] is not None else '-':>9} "
                  f"{fmt_mr(r['makespan_ms']):>22} {fmt_mr(r['tok_s'], 1):>16} {fmt_mr(r['ttft_p50_ms']):>20} "
                  f"{fmt_mr(r['ttft_p95_ms']):>20} {fmt_mr(r['reused_tokens']):>10} {fmt_mr(r['vram_mib']):>9}")
        ref = next((r["ratio_to"] for r in rows if r.get("ratio_to")), None)
        if ref:
            note = "" if rows[0].get("best_complete") else " (no llama arm completed every request: reference is partial)"
            print(f"  ratio to best llama-server arm = {ref}{note}: makespan (lower better), tok/s (higher better), TTFT")
            print(f"  {'engine / arm':26} {'makespan':>9} {'tok/s':>8} {'TTFT p50':>9} {'TTFT p95':>9}")
            for r in rows:
                q = r.get("ratios") or {}
                f = lambda v: "-" if v is None else f"{v:.2f}x"  # noqa: E731
                print(f"  {r['engine'] + ' ' + r['arm']:26} {f(q.get('makespan')):>9} {f(q.get('tok_s')):>8} "
                      f"{f(q.get('ttft_p50')):>9} {f(q.get('ttft_p95')):>9}")
    for wl, arm, why in skipped:
        print(f"SKIPPED {wl} {arm}: {why}")
    print("\npeak conc: MiniInfer = most sequences active in the batch engine; llama.cpp = most slots with "
          "is_processing seen by /slots polling (else inferred from overlapping first-token..finish intervals). "
          "All TTFT and completion times are client-side from the common t = 0 (queueing included). "
          "done = requests completed (llama-server failures are excluded from makespan and tok/s). "
          "VRAM = exact-PID peak of the engine process.")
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
    m.add_argument("--prefix", type=int, default=8192)
    m.add_argument("--suffix", type=int, default=256)
    m.add_argument("--gen", type=int, default=128)
    m.add_argument("--sessions", default="4,8,16,32")
    m.add_argument("--seed", type=int, default=20261217)
    ll = sub.add_parser("llama")
    ll.add_argument("--server", required=True)
    ll.add_argument("--model", required=True)
    ll.add_argument("--workload", required=True)
    ll.add_argument("--out", required=True)
    ll.add_argument("--budget-tokens", type=int, required=True)
    ll.add_argument("--arm", choices=ARMS, required=True)
    ll.add_argument("--port", type=int, default=8914)
    ll.add_argument("--round", type=int, default=0)
    ll.add_argument("--kv-type", default="f16", help="-ctk/-ctv type (f16, or q8_0 as the nearest int8)")
    ll.add_argument("--cache-ram-mib", type=int, default=16384, help="host-RAM prompt cache of kvu-ram")
    ll.add_argument("--threads", type=int, default=None, help="llama-server -t (default: not passed, as repctx)")
    ll.add_argument("--timeout", type=int, default=7200, help="per-request client timeout, seconds")
    nv = sub.add_parser("native")
    nv.add_argument("--binary", required=True, help="llama-shared (scripts/eng/llama_shared.cpp)")
    nv.add_argument("--model", required=True)
    nv.add_argument("--workload", required=True)
    nv.add_argument("--out", required=True)
    nv.add_argument("--budget-tokens", type=int, required=True)
    nv.add_argument("--arm", choices=["native-share", "native-noshare"], required=True)
    nv.add_argument("--round", type=int, default=0)
    nv.add_argument("--kv-type", default="f16", help="f16, or q8_0 as the nearest int8")
    nv.add_argument("--np", type=int, default=0, help="max concurrent requests (default: all)")
    nv.add_argument("--warmup", type=int, default=1, help="uncounted rounds in the same process")
    nv.add_argument("--timeout", type=int, default=7200)
    xi = sub.add_parser("xinfer")
    xi.add_argument("--binary", required=True)
    xi.add_argument("--model", required=True)
    xi.add_argument("--tokenizer", required=True, help="tokenizer.json used to decode workload ids to text")
    xi.add_argument("--workload", required=True)
    xi.add_argument("--out", required=True)
    xi.add_argument("--arm", default="xinfer", help="label, e.g. xinfer or xinfer-noprefix")
    xi.add_argument("--server-args", default="", help="extra server flags, e.g. '--kv-fraction 0.5'")
    xi.add_argument("--port", type=int, default=8000)
    xi.add_argument("--round", type=int, default=0)
    xi.add_argument("--load-timeout", type=int, default=1800)
    xi.add_argument("--timeout", type=int, default=7200)
    s = sub.add_parser("summary")
    s.add_argument("dir")
    s.add_argument("--json")
    a = ap.parse_args()
    return {"make": make, "llama": llama, "native": native, "xinfer": xinfer, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
