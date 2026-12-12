#!/usr/bin/env python3
"""Like-for-like MiniInfer vs llama.cpp benchmark, on macOS, Windows or Linux (stdlib only).

Both engines get the SAME GGUF file, the same prompt lengths, the same number of generated
tokens, the same KV dtype (f16 by default), the same physical batch (512), greedy decoding, and
on CPU the same thread count. Engines never run concurrently; the engine order is rotated every
round. Each engine call measures `--runs` repetitions after `--warmup`; the summary reports the
median over all measured repetitions and the min-max range, plus every individual value.

Decode is compared the way llama-bench measures it: MiniInfer decodes `--gen` tokens after an
N-token prompt; llama-bench runs `tg<gen>` at depth N (`-d N`). Prompt token ids differ
(MiniInfer: fixed synthetic text; llama-bench: random ids); for a dense model the work per
token does not depend on the ids.

Measured per engine call: prefill tok/s, decode tok/s, TTFT (MiniInfer: measured, request start
to first token; llama.cpp: DERIVED as prompt length / llama-bench prefill rate, reported as
`ttft_kind: "derived"` and not a measured first-token latency), peak host RSS of the process
(wait4 / GetProcessMemoryInfo), and for "cuda" engines on NVIDIA machines: VRAM sampled with
nvidia-smi every 200 ms, per device and summed over devices, plus the engine process's own
`used_memory` from `--query-compute-apps`, and GPU utilisation (near-zero utilisation during a
"cuda" run reveals a CPU fallback).

GPU pinning (2026-12-12): every engine process runs with CUDA_VISIBLE_DEVICES set to
`--cuda-device` (default 0), so both engines see exactly one GPU. Before this, on a two-GPU host
(Kaggle "T4 x2") llama-bench split the model over both GPUs (`split_mode: layer`, pipeline
parallel for prompts longer than one micro-batch) while MiniInfer used one, and the sampler read
only GPU 0. Results taken without pinning (s13-s18) are not single-GPU comparisons.

No hostname, user name or path outside the repository is written to the output.

Example (M1):
  python3 scripts/fair_bench.py --env macos_m1 \\
      --engine mininfer:cpu:target/release/mininfer \\
      --engine mininfer:metal:target/metal/release/mininfer \\
      --engine llamacpp:cpu:llama-bench --engine llamacpp:metal:llama-bench --threads 4
Example (Windows, NVIDIA):
  py scripts\\fair_bench.py --env windows_cuda --engine mininfer:cuda:target\\cuda\\release\\mininfer.exe
      --engine llamacpp:cuda:C:\\llama\\llama-bench.exe
"""
import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE_ENV = None  # environment for engine processes (set in main: CUDA_VISIBLE_DEVICES pin)


# ------------------------------------------------------------------ process measurement
def run_measured(cmd, log_path, sampler=None):
    """Run cmd, return (returncode, stdout, peak_rss_bytes or None)."""
    with open(log_path, "w", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, cwd=ROOT,
                             env=ENGINE_ENV or None)
        if sampler is not None:
            sampler.pids.add(p.pid)
        out = p.stdout.read()
        p.stdout.close()
        peak = None
        if hasattr(os, "wait4"):
            _, status, ru = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(status)
            # macOS reports bytes, Linux kilobytes
            peak = ru.ru_maxrss if sys.platform == "darwin" else ru.ru_maxrss * 1024
        else:
            p.wait()
            peak = _windows_peak_working_set(p)
    return p.returncode, out.decode("utf-8", "replace"), peak


def _windows_peak_working_set(p):
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t)
                for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                          "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                          "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")
            ]

        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        if k32.K32GetProcessMemoryInfo(int(p._handle), ctypes.byref(c), c.cb):
            return c.PeakWorkingSetSize
    except Exception:
        pass
    return None


class GpuSampler:
    """Samples nvidia-smi (if present) in the background: VRAM used per device (and summed over
    devices), the engine process's own GPU memory, and utilisation. `enabled=False` (CPU and
    Metal engines) records nothing, so host-wide GPU telemetry is not attributed to them."""

    def __init__(self, enabled=True):
        self.exe = shutil.which("nvidia-smi") if enabled else None
        self.samples = []  # (per-device used MiB list, per-device util list)
        self.proc_samples = []  # MiB used by the watched process tree's compute contexts
        self.pids = set()
        self._stop = threading.Event()

    def __enter__(self):
        if self.exe:
            self._t = threading.Thread(target=self._loop, daemon=True)
            self._t.start()
        return self

    def _loop(self):
        while not self._stop.is_set():
            try:
                r = subprocess.run([self.exe, "--query-gpu=memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits"], capture_output=True,
                                   text=True, timeout=5)
                rows = [l.split(",") for l in r.stdout.strip().splitlines() if l.strip()]
                self.samples.append(([float(u) for u, _ in rows], [float(t) for _, t in rows]))
                if self.pids:
                    q = subprocess.run([self.exe, "--query-compute-apps=pid,used_memory",
                                        "--format=csv,noheader,nounits"], capture_output=True,
                                       text=True, timeout=5)
                    mine = 0.0
                    for l in q.stdout.strip().splitlines():
                        parts = [x.strip() for x in l.split(",")]
                        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in self.pids:
                            try:
                                mine += float(parts[1])
                            except ValueError:
                                pass  # "[N/A]" on some drivers / containers
                    self.proc_samples.append(mine)
            except Exception:
                pass
            self._stop.wait(0.2)

    def __exit__(self, *a):
        self._stop.set()

    def summary(self):
        if not self.samples:
            return None
        n_dev = max(len(m) for m, _ in self.samples)
        per_dev = [max((m[i] for m, _ in self.samples if i < len(m)), default=0.0)
                   for i in range(n_dev)]
        utils = [max(u) if u else 0.0 for _, u in self.samples]
        out = {"peak_vram_mib": max(sum(m) for m, _ in self.samples),  # summed over devices
               "peak_vram_mib_per_device": per_dev, "n_devices_sampled": n_dev,
               "gpu_util_max_pct": max(utils), "gpu_util_median_pct": statistics.median(utils),
               "samples": len(utils)}
        if self.proc_samples and max(self.proc_samples) > 0:
            out["peak_process_vram_mib"] = max(self.proc_samples)
        return out


# ------------------------------------------------------------------ environment snapshot
def _cmd(args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return None


def environment():
    env = {"os": platform.platform(), "machine": platform.machine(),
           "python": platform.python_version(), "logical_cpus": os.cpu_count()}
    if sys.platform == "darwin":
        env["cpu"] = _cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        env["mem_bytes"] = _cmd(["sysctl", "-n", "hw.memsize"])
        env["swap"] = _cmd(["sysctl", "-n", "vm.swapusage"])
        mp = _cmd(["memory_pressure", "-Q"])
        env["memory_free_pct"] = mp.splitlines()[-1] if mp else None
        env["thermal"] = _cmd(["pmset", "-g", "therm"])
    elif sys.platform == "win32":
        env["cpu"] = os.environ.get("PROCESSOR_IDENTIFIER")
    else:
        try:
            env["cpu"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo")
                              if l.startswith("model name"))
        except Exception:
            pass
    if shutil.which("nvidia-smi"):
        env["nvidia_smi"] = _cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,"
                                  "compute_cap,pstate,temperature.gpu", "--format=csv,noheader"])
    return env


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ engines
def mininfer_cmd(a, exe, backend, out_json):
    cmd = [exe, "bench", "--backend", backend, "--model", a.model, "--tokenizer", a.tokenizer,
           "--prompt-tokens", a.prompts, "--gen-tokens", str(a.gen), "--runs", str(a.runs),
           "--warmup", str(a.warmup), "--max-ctx", str(a.max_ctx), "--kv-dtype", a.kv,
           "--prefill-chunk", "512", "--out", out_json, "--label", f"fair_bench {backend}"]
    if backend == "cpu" and a.threads:
        cmd += ["--threads", str(a.threads)]
    return cmd


def llamacpp_cmds(a, exe, backend):
    common = [exe, "-m", a.model, "-r", str(a.runs), "-ctk", a.kv, "-ctv", a.kv, "-ub", "512",
              "-b", "2048", "-o", "json"]
    if backend == "cpu":
        common += ["-ngl", "0"] + (["-t", str(a.threads)] if a.threads else [])
        if a.llama_cpu_dev_none:
            common += ["-dev", "none"]
    else:
        common += ["-ngl", "99"]
    return (common + ["-p", a.prompts, "-n", "0"],
            common + ["-p", "0", "-n", str(a.gen), "-d", a.prompts])


def run_engine(a, kind, backend, exe, out_dir, rnd):
    tag = f"{kind}_{backend}"
    rec = {"engine": kind, "backend": backend, "round": rnd, "cases": []}
    with GpuSampler(enabled=backend == "cuda") as gpu:
        t0 = time.time()
        if kind == "mininfer":
            out_json = os.path.join(out_dir, f"{tag}.json")
            rc, _, peak = run_measured(mininfer_cmd(a, exe, backend, out_json),
                                       os.path.join(out_dir, f"{tag}.log"), gpu)
            if rc != 0:
                raise SystemExit(f"{tag} failed (exit {rc}); see {out_dir}/{tag}.log")
            r = json.load(open(out_json))
            rec["settings"] = r.get("settings")
            for c in r["cases"]:
                runs = c["runs"]
                rec["cases"].append({
                    "prompt_tokens": c["prompt_tokens"],
                    "prefill_tok_s": [x["prefill_tok_s"] for x in runs],
                    "decode_tok_s": [x["decode_tok_s"] for x in runs],
                    "ttft_ms": [x["ttft_ms"] for x in runs],
                    "kv_allocated_bytes": runs[0]["kv_allocated_bytes"],
                })
        else:
            pp_cmd, tg_cmd = llamacpp_cmds(a, exe, backend)
            rc1, pp_out, peak1 = run_measured(pp_cmd, os.path.join(out_dir, f"{tag}_pp.log"), gpu)
            rc2, tg_out, peak2 = run_measured(tg_cmd, os.path.join(out_dir, f"{tag}_tg.log"), gpu)
            if rc1 != 0 or rc2 != 0:
                raise SystemExit(f"{tag} failed; see {out_dir}/{tag}_*.log")
            open(os.path.join(out_dir, f"{tag}_pp.json"), "w").write(pp_out)
            open(os.path.join(out_dir, f"{tag}_tg.json"), "w").write(tg_out)
            pp, tg = json.loads(pp_out), json.loads(tg_out)
            peak = max(x for x in (peak1, peak2) if x is not None) if (peak1 or peak2) else None
            dec = {t["n_depth"]: t["samples_ts"] for t in tg}
            first = pp[0]
            rec["settings"] = {k: first.get(k) for k in ("build_commit", "build_number", "backends",
                                                         "n_gpu_layers", "n_threads", "type_k",
                                                         "type_v", "flash_attn", "n_batch",
                                                         "n_ubatch", "devices", "gpu_info",
                                                         "split_mode", "main_gpu")}
            for t in pp:
                n = t["n_prompt"]
                rec["cases"].append({
                    "prompt_tokens": n,
                    "prefill_tok_s": t["samples_ts"],
                    "decode_tok_s": dec.get(n, []),
                    "ttft_ms": [n / s * 1e3 for s in t["samples_ts"]],
                    "ttft_kind": "derived",  # n / prefill rate, not a measured first token
                })
        rec["wall_s"] = time.time() - t0
    rec["peak_rss_bytes"] = peak
    rec["gpu"] = gpu.summary()
    return rec


def summarize(records):
    acc = {}
    for r in records:
        for c in r["cases"]:
            k = (r["backend"], c["prompt_tokens"], r["engine"])
            a = acc.setdefault(k, {"pp": [], "tg": [], "ttft": [], "rss": [], "vram": [], "util": []})
            a["pp"] += c["prefill_tok_s"]
            a["tg"] += c["decode_tok_s"]
            a["ttft"] += c["ttft_ms"]
            if r["peak_rss_bytes"]:
                a["rss"].append(r["peak_rss_bytes"] / 2**20)
            if r["gpu"]:
                a["vram"].append(r["gpu"].get("peak_process_vram_mib", r["gpu"]["peak_vram_mib"]))
                a["util"].append(r["gpu"]["gpu_util_median_pct"])

    def f(v, d=1):
        return "n/a" if not v else f"{statistics.median(v):.{d}f} ({min(v):.{d}f}-{max(v):.{d}f})"

    lines = ["| backend | prompt | engine | n | prefill tok/s | decode tok/s | TTFT ms | peak RSS MiB | peak VRAM MiB | GPU util % (median) |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k in sorted(acc):
        a = acc[k]
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {len(a['pp'])} | {f(a['pp'])} | {f(a['tg'], 2)} | "
                     f"{f(a['ttft'])} | {max(a['rss']):.0f} | " if a["rss"] else
                     f"| {k[0]} | {k[1]} | {k[2]} | {len(a['pp'])} | {f(a['pp'])} | {f(a['tg'], 2)} | {f(a['ttft'])} | n/a | ")
        lines[-1] += (f"{max(a['vram']):.0f} | {statistics.median(a['util']):.0f} |" if a["vram"] else "n/a | n/a |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", required=True, help="result directory name, e.g. macos_m1, windows_cpu, windows_cuda")
    ap.add_argument("--engine", action="append", required=True,
                    help="kind:backend:path, kind in {mininfer, llamacpp}, backend in {cpu, metal, cuda}")
    ap.add_argument("--model", default=os.path.join("models", "smollm2-360m-instruct-q8_0.gguf"))
    ap.add_argument("--tokenizer", default=os.path.join("models", "tokenizer.json"))
    ap.add_argument("--prompts", default="128,512,1024,2048")
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--kv", default="f16", choices=["f16", "f32"])
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for both engines")
    ap.add_argument("--cooldown", type=float, default=15.0, help="seconds between engine calls")
    ap.add_argument("--llama-cpu-dev-none", action="store_true",
                    help="pass -dev none to llama-bench CPU runs (GPU builds would otherwise still "
                         "use the GPU for some ops)")
    ap.add_argument("--cuda-device", default=os.environ.get("CUDA_VISIBLE_DEVICES") or "0",
                    help="CUDA_VISIBLE_DEVICES for every engine process (one GPU each; 'all' leaves "
                         "the variable unset, which lets llama.cpp split over every visible GPU)")
    a = ap.parse_args()
    global ENGINE_ENV
    ENGINE_ENV = dict(os.environ)
    if a.cuda_device == "all":
        ENGINE_ENV.pop("CUDA_VISIBLE_DEVICES", None)  # every GPU, even if the caller pinned one
    else:
        ENGINE_ENV["CUDA_VISIBLE_DEVICES"] = a.cuda_device
    a.max_ctx = max(int(p) for p in a.prompts.split(",")) + a.gen
    engines = []
    for e in a.engine:
        kind, backend, exe = e.split(":", 2)
        assert kind in ("mininfer", "llamacpp") and backend in ("cpu", "metal", "cuda"), e
        engines.append((kind, backend, exe))

    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    base = os.path.join(ROOT, "results", "raw", a.env, f"fair_{stamp}")
    os.makedirs(base)
    meta = {"started_utc": stamp, "args": {k: v for k, v in vars(a).items() if k != "engine"},
            "engines": [{"kind": k, "backend": b, "exe": os.path.basename(x)} for k, b, x in engines],
            "model_sha256": sha256(os.path.join(ROOT, a.model)),
            "environment_before": environment()}
    records = []
    for rnd in range(1, a.rounds + 1):
        out = os.path.join(base, f"round{rnd}")
        os.makedirs(out)
        order = engines[(rnd - 1) % len(engines):] + engines[:(rnd - 1) % len(engines)]
        for kind, backend, exe in order:
            print(f"== round {rnd}: {kind} {backend}", flush=True)
            records.append(run_engine(a, kind, backend, exe, out, rnd))
            time.sleep(a.cooldown)
    meta["environment_after"] = environment()
    json.dump({"meta": meta, "records": records}, open(os.path.join(base, "fair_bench.json"), "w"), indent=1)
    table = summarize(records)
    open(os.path.join(base, "summary.md"), "w").write(
        f"KV {a.kv}, gen {a.gen}, {a.runs} runs x {a.rounds} rounds per engine (median, min-max over all "
        f"measured runs). Peak RSS is per engine process. CUDA_VISIBLE_DEVICES for every engine: "
        f"{ENGINE_ENV.get('CUDA_VISIBLE_DEVICES', 'unset (all GPUs visible)')}. Peak VRAM is the engine "
        f"process's own GPU memory when nvidia-smi reports it, else memory used summed over all GPUs. "
        f"llama.cpp TTFT is derived (prompt length / prefill rate), not measured.\n\n" + table)
    print(table)
    print(f"raw results: {os.path.relpath(base, ROOT)}")


if __name__ == "__main__":
    main()
