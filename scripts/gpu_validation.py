#!/usr/bin/env python3
"""MiniInfer NVIDIA CUDA validation: environment capture, CUDA build, CUDA correctness tests,
end-to-end inference, MiniInfer/KVCacheX integration and benchmarks, with one final status line.

Designed for a Kaggle notebook (GPU accelerator, Internet on) but runs on any Linux machine with
an NVIDIA driver, the CUDA toolkit (nvcc, NVRTC) and Internet access. Standard library only.

    python3 scripts/gpu_validation.py                 # from the MiniInfer repository root
    python3 scripts/gpu_validation.py --quick         # fewer benchmark rounds

Writes results/gpu-validation/<gpu>-<date>-<time>-<commit>/ (never overwrites an earlier run):
environment.txt, benchmark-summary.md, benchmark-results.json, logs/, correctness/, performance/.
The last line printed is exactly one of: STATUS: PASS | STATUS: FAIL | STATUS: PARTIAL | STATUS: BLOCKED

Status rules:
  BLOCKED  no NVIDIA GPU / driver, no CUDA toolkit, no Internet, or the model download failed
           (nothing about MiniInfer was tested on CUDA).
  FAIL     the CUDA build failed, or a CUDA correctness test failed.
  PARTIAL  the build and every correctness test passed, but a benchmark failed.
  PASS     build, all correctness tests (both numeric modes) and all benchmarks succeeded.
No credentials are read or written. Model weights are downloaded to models/ (git-ignored).
"""
import argparse
import datetime
import hashlib
import json
import os
import pathlib
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL_URL = "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/main/smollm2-360m-instruct-q8_0.gguf"
MODEL_SHA = "48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201"
TOKENIZER_URL = "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/tokenizer.json"
TOKENIZER_SHA = "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
FEATURES = "kvcachex-cuda"
TEST_RE = re.compile(r"test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored")

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="fewer benchmark rounds")
ap.add_argument("--out-root", default=str(ROOT / "results" / "gpu-validation"))
ap.add_argument("--skip-bench", action="store_true")
args = ap.parse_args()

RUN = {"started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
       "steps": [], "environment": {}, "correctness": {}, "performance": {}, "limitations": []}
OUT = None  # set once the GPU name and commit are known
LOG_BUF = []  # logs produced before OUT exists


def sh(cmd, name, check=False, env=None, tail=25, timeout=None):
    """Run a shell command, log its full output, record the step. Output is streamed to a file
    while the command runs, so a command killed by `timeout` still leaves everything it printed
    (exit code 124)."""
    t0 = time.time()
    spool = pathlib.Path(os.environ.get("TMPDIR", "/tmp")) / f"mininfer-step-{os.getpid()}.out"
    with open(spool, "w") as f:
        p = subprocess.Popen(cmd, shell=True, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, text=True,
                             env={**os.environ, **(env or {})}, start_new_session=True)
        try:
            rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, 9)  # the whole process group: cargo and the test binary
            p.wait()
            rc = 124
    outp = spool.read_text(errors="replace")
    if rc == 124:
        outp += f"\n[timeout after {timeout}s: killed]"
    secs = round(time.time() - t0, 1)
    rows = TEST_RE.findall(outp)
    tests = {"suites": len(rows), "passed": sum(int(r[1]) for r in rows),
             "failed": sum(int(r[2]) for r in rows), "ignored": sum(int(r[3]) for r in rows)}
    text = f"$ {cmd}\n{outp}\n[exit {rc} after {secs}s]\n"
    fname = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:70] + ".log"
    if OUT is None:
        LOG_BUF.append((fname, text))
    else:
        (OUT / "logs" / fname).write_text(text)
    lines = outp.rstrip().splitlines()
    print(f"$ {cmd}\n" + "\n".join(lines[-tail:]) + f"\n[{name}] exit {rc} in {secs}s\n", flush=True)
    RUN["steps"].append({"name": name, "cmd": cmd, "rc": rc, "seconds": secs, "tests": tests, "log": fname})
    if check and rc != 0:
        raise RuntimeError(f"{name} failed (exit {rc})")
    return rc, outp, tests


def finish(status, reason):
    RUN["status"] = status
    RUN["status_reason"] = reason
    RUN["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    out = OUT
    if out is None:  # blocked before the run directory could be named
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        out = make_out(f"unknown-gpu-{stamp}-{git_commit()[:12]}")
    (out / "benchmark-results.json").write_text(json.dumps(RUN, indent=2))
    (out / "benchmark-summary.md").write_text(summary_md(status, reason))
    print(f"\nresults: {out}")
    print(f"reason: {reason}")
    print(f"STATUS: {status}", flush=True)
    sys.exit(0)


def make_out(name):
    global OUT
    base = pathlib.Path(args.out_root) / name
    d, i = base, 1
    while d.exists():  # never overwrite an earlier run
        d = base.with_name(f"{base.name}-{i}")
        i += 1
    for sub in ("logs", "correctness", "performance"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    for fname, text in LOG_BUF:
        (d / "logs" / fname).write_text(text)
    LOG_BUF.clear()
    OUT = d
    return d


def git_commit():
    try:
        return subprocess.run("git rev-parse HEAD", shell=True, cwd=ROOT, capture_output=True,
                              text=True).stdout.strip() or "nogit"
    except OSError:
        return "nogit"


def lock_versions():
    """Versions and sources from Cargo.lock (what the build actually uses)."""
    lock = (ROOT / "Cargo.lock").read_text()
    out = {}
    for name in ("candle-core", "candle-nn", "cudarc", "kvcachex", "kvx-paged-attention", "tokenizers"):
        m = re.search(r'\[\[package\]\]\nname = "%s"\nversion = "([^"]+)"\n(source = "([^"]+)")?' % re.escape(name), lock)
        if m:
            out[name] = {"version": m.group(1), "source": m.group(3)}
    return out


def online(host, port=443):
    try:
        socket.create_connection((host, port), timeout=8).close()
        return True
    except OSError:
        return False


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest, want_sha):
    dest = pathlib.Path(dest)
    if dest.exists() and sha256(dest) == want_sha:
        return "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "mininfer-gpu-validation"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    got = sha256(tmp)
    if got != want_sha:
        tmp.unlink()
        raise RuntimeError(f"sha256 mismatch for {url}: {got}")
    tmp.rename(dest)
    return "downloaded"


class GpuMemSampler:
    """Samples whole-device used memory with nvidia-smi at ~10 Hz (includes other processes)."""

    def __init__(self):
        self.peak, self.samples, self._stop = 0, 0, threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                v = subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0",
                                   shell=True, capture_output=True, text=True, timeout=5).stdout.strip()
                self.peak = max(self.peak, int(v.splitlines()[0]))
                self.samples += 1
            except (ValueError, IndexError, subprocess.TimeoutExpired):
                pass
            self._stop.wait(0.1)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()


def summary_md(status, reason):
    e = RUN["environment"]
    lines = [f"# MiniInfer CUDA validation: {status}", "", f"Reason: {reason}", "",
             "## Environment", ""]
    for k in ("gpu_name", "gpu_memory_total_mib", "driver_version", "cuda_driver_api_version", "nvcc_version",
              "compute_capability", "os", "python", "rustc", "cargo", "miniinfer_commit", "kvcachex_rev",
              "model", "model_sha256", "precision"):
        if k in e:
            lines.append(f"- {k}: `{e[k]}`")
    if "dependency_versions" in e:
        lines.append(f"- dependencies: `{json.dumps(e['dependency_versions'])}`")
    lines += ["", "## Steps", "", "| step | exit | seconds | tests passed/failed |", "|---|---:|---:|---|"]
    for s in RUN["steps"]:
        t = s["tests"]
        tt = f"{t['passed']}/{t['failed']}" if t["suites"] else ""
        lines.append(f"| {s['name']} | {s['rc']} | {s['seconds']} | {tt} |")
    perf = RUN.get("performance", {})
    if perf.get("cache_ab"):
        lines += ["", "## Single-sequence decode (cache-ab, median of rounds)", "",
                  "| prompt | cache | TTFT ms | prefill tok/s | decode tok/s (min-max) |", "|---:|---|---:|---:|---|"]
        for c in perf["cache_ab"]:
            lines.append(f"| {c['prompt_tokens']} | {c['arm']} | {c['ttft_ms']:.1f} | {c['prefill_tok_s']:.1f} | "
                         f"{c['decode_tok_s']:.1f} ({c['decode_min']:.1f}-{c['decode_max']:.1f}) |")
    for key, title in (("batch_contiguous", "native contiguous cache"), ("batch_kvcachex", "KVCacheX paged cache")):
        if perf.get(key):
            lines += ["", f"## Multi-sequence decode, {title} (median of rounds)", "",
                      "| max batch | aggregate decode tok/s | generated tok/s (wall) |", "|---:|---:|---:|"]
            for r in perf[key]:
                lines.append(f"| {r['max_batch']} | {r['decode_tok_s']['median']:.1f} | "
                             f"{r['generated_tok_s']['median']:.1f} |")
    if perf.get("peak_gpu_mem_mib"):
        lines += ["", "Peak whole-device GPU memory during benchmarks (nvidia-smi, 10 Hz sampling): "
                  + ", ".join(f"{k} {v} MiB" for k, v in perf["peak_gpu_mem_mib"].items())]
    if RUN["limitations"]:
        lines += ["", "## Limitations and notes", ""] + [f"- {x}" for x in RUN["limitations"]]
    lines += ["", f"STATUS: {status}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- 1-5: environment
env = RUN["environment"]
env["os"] = platform.platform()
env["python"] = platform.python_version()
env["miniinfer_commit"] = git_commit()
rc, smi, _ = sh("nvidia-smi", "nvidia-smi", tail=40)
if rc != 0 or not shutil.which("nvidia-smi"):
    finish("BLOCKED", "no NVIDIA GPU or driver visible (nvidia-smi failed); in Kaggle set Accelerator: GPU")
rc, q, _ = sh("nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,driver_version,compute_cap "
              "--format=csv,noheader,nounits -i 0", "nvidia-smi-query")
try:
    name, mtot, mused, mfree, drv, cc = [x.strip() for x in q.strip().splitlines()[0].split(",")]
except ValueError:
    finish("BLOCKED", f"could not parse nvidia-smi output: {q!r}")
env.update({"gpu_name": name, "gpu_memory_total_mib": int(mtot), "gpu_memory_used_mib_at_start": int(mused),
            "gpu_memory_free_mib_at_start": int(mfree), "driver_version": drv, "compute_capability": cc})
m = re.search(r"CUDA Version:\s*([\d.]+)", smi)
env["cuda_driver_api_version"] = m.group(1) if m else None
gpu_slug = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()
stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
make_out(f"{gpu_slug}-{stamp}-{env['miniinfer_commit'][:12]}")
if not os.environ.get("CUDA_HOME") and pathlib.Path("/usr/local/cuda").exists():
    os.environ["CUDA_HOME"] = "/usr/local/cuda"
cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
os.environ["PATH"] = f"{pathlib.Path.home() / '.cargo' / 'bin'}:{cuda_home}/bin:{os.environ['PATH']}"
os.environ["LD_LIBRARY_PATH"] = f"{cuda_home}/lib64:" + os.environ.get("LD_LIBRARY_PATH", "")


def libcuda_dir():
    """Directory with an unversioned libcuda.so for the linker (the driver library, or the
    toolkit's stub). Kaggle mounts the driver in /usr/local/nvidia/lib64, which is not on the
    default linker path, and its CUDA image ships no stub: linking then fails with
    `unable to find library -lcuda` (first Kaggle run, 2026-11-29)."""
    candidates = ["/usr/local/nvidia/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/usr/lib64-nvidia",
                  f"{cuda_home}/lib64/stubs", f"{cuda_home}/targets/x86_64-linux/lib/stubs"]
    for d in candidates:
        if (pathlib.Path(d) / "libcuda.so").exists():
            return d
    return None


env["libcuda_dir"] = libcuda_dir()
if env["libcuda_dir"]:
    for var in ("LIBRARY_PATH", "LD_LIBRARY_PATH"):
        os.environ[var] = env["libcuda_dir"] + ":" + os.environ.get(var, "")
else:
    RUN["limitations"].append("no unversioned libcuda.so found in the usual directories; linking may fail")
os.environ["CUDA_COMPUTE_CAP"] = cc.replace(".", "")
os.environ["CARGO_TERM_COLOR"] = "never"
rc, nv, _ = sh("nvcc --version", "nvcc-version")
if rc != 0:
    finish("BLOCKED", "CUDA toolkit (nvcc) not found; Candle's CUDA kernels cannot be compiled")
m = re.search(r"release ([\d.]+)", nv)
env["nvcc_version"] = m.group(1) if m else nv.strip().splitlines()[-1]
sh(f"ls {cuda_home}/lib64 | grep -E 'libnvrtc|libcublas' | head -20", "cuda-libraries")
net = {h: online(h) for h in ("github.com", "static.crates.io", "huggingface.co", "static.rust-lang.org")}
env["internet"] = net
if not all(net.values()):
    finish("BLOCKED", f"Internet access missing ({net}); in Kaggle enable Settings > Internet")

# ---------------------------------------------------------------- 6-9: toolchain, sources
if not shutil.which("cargo"):
    sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none",
       "install-rustup", check=False)
rc, _, _ = sh("rustup show active-toolchain || rustup toolchain install", "rust-toolchain", timeout=1800)
_, rv, _ = sh("rustc --version && cargo --version", "rust-versions")
lines = rv.strip().splitlines()
env["rustc"] = next((x for x in lines if x.startswith("rustc")), None)
env["cargo"] = next((x for x in lines if x.startswith("cargo")), None)
env["dependency_versions"] = lock_versions()
env["kvcachex_rev"] = (env["dependency_versions"].get("kvcachex", {}).get("source") or "").split("#")[-1]
env["precision"] = "Q8_0 weights (int8 activation quantization in matmuls), f32 activations, f16 KV cache (the default of every cache on CUDA)"
sh("git log -1 --format='%H %s' && git status --short | head -20", "git-state")

# ---------------------------------------------------------------- 12: model
try:
    sh("true", "model-download-start")
    s1 = fetch(MODEL_URL, ROOT / "models" / "smollm2-360m-instruct-q8_0.gguf", MODEL_SHA)
    s2 = fetch(TOKENIZER_URL, ROOT / "models" / "tokenizer.json", TOKENIZER_SHA)
    env["model"] = "HuggingFaceTB/SmolLM2-360M-Instruct-GGUF smollm2-360m-instruct-q8_0.gguf (revision: main)"
    env["model_sha256"] = MODEL_SHA
    env["tokenizer_sha256"] = TOKENIZER_SHA
    print(f"model {s1}, tokenizer {s2}; sha256 verified")
except Exception as e:  # noqa: BLE001 - any download failure blocks the run
    finish("BLOCKED", f"model download failed: {e}")

# The k-quant GEMV tests need a Q4_K_M file; without one they fail before they compare anything.
if not os.environ.get("MININFER_KQ_MODEL"):
    rc, _, _ = sh("scripts/fetch_model.sh llama32-3b", "fetch-kquant-model", timeout=3600)
    if rc == 0:
        os.environ["MININFER_KQ_MODEL"] = str(ROOT / "models" / "Llama-3.2-3B-Instruct-Q4_K_M.gguf")
    else:
        RUN["limitations"].append("the Q4_K_M model could not be fetched: failures of cuda_kquant_gemv_* say nothing about the kernels")
env["kquant_model"] = os.environ.get("MININFER_KQ_MODEL")

env_txt = "\n".join(f"{k}: {v}" for k, v in env.items())
(OUT / "environment.txt").write_text(env_txt + "\n\n" + smi + "\n" + nv)
print(env_txt)

# ---------------------------------------------------------------- 10: CUDA build (timed separately)
rc, _, _ = sh(f"cargo build --release --locked --features {FEATURES}", "build-cuda", timeout=3600, tail=40)
if rc != 0:
    finish("FAIL", "CUDA build failed (see logs/build-cuda.log)")
rc, _, _ = sh(f"cargo test --release --locked --features {FEATURES} --no-run", "build-tests-cuda", timeout=3600)
if rc != 0:
    finish("FAIL", "building the CUDA test binaries failed")

# ---------------------------------------------------------------- 11, 13-17: correctness
failures = []
# Each CUDA test runs on its own with its own timeout, so a hang is attributed to one test and
# the others still report (the first Kaggle runs hit the 3600 s limit with no per-test result).
rc, listing, _ = sh(f"cargo test --release --locked --features {FEATURES} --test cuda -- --list", "list-cuda-tests")
names = [l.split(": test")[0] for l in listing.splitlines() if l.endswith(": test")]
if rc != 0 or not names:
    finish("FAIL", "could not list the CUDA tests")
for mode, extra in (("q8", {}), ("f32", {"CANDLE_DEQUANTIZE_ALL": "1"})):
    per_test, collected = {}, []
    for n in names:
        rc, outp, t = sh(f"cargo test --release --locked --features {FEATURES} --test cuda -- {n} --exact "
                         f"--test-threads=1 --nocapture", f"test-cuda-{mode}-{n}", env=extra, timeout=900, tail=15)
        result = "timeout" if rc == 124 else ("pass" if rc == 0 and t["passed"] == 1 else "fail")
        per_test[n] = {"result": result, "seconds": RUN["steps"][-1]["seconds"]}
        collected.append(f"##### {n}: {result}\n{outp}")
        if result != "pass":
            failures.append(f"{n} ({mode}): {result}")
    (OUT / "correctness" / f"cuda-tests-{mode}.txt").write_text("\n".join(collected))
    allout = "\n".join(collected)
    RUN["correctness"][f"cuda_{mode}"] = {"tests": per_test,
                                          "measurements": [x for x in allout.splitlines() if "|dlogit|" in x
                                                           or "tokens equal" in x or "answer" in x]}
# CPU-side unit tests of the same build (adapter tests on host storage, paged attention kernel)
rc, outp, t = sh(f"cargo test --release --locked --features {FEATURES} --lib", "test-lib-cpu", timeout=1800)
RUN["correctness"]["lib_cpu"] = {"rc": rc, **t}
if rc != 0 or t["failed"]:
    failures.append("library unit tests")
if failures:
    finish("FAIL", "correctness failures: " + ", ".join(failures))

# ---------------------------------------------------------------- 18: benchmarks
bench_fail = []
if not args.skip_bench:
    bin_ = ROOT / "target" / "release" / "mininfer"
    runs, warm = ("2", "1") if args.quick else ("5", "1")
    model = ROOT / "models" / "smollm2-360m-instruct-q8_0.gguf"
    common = f"{bin_} bench --backend cuda --model {model} --tokenizer {ROOT / 'models' / 'tokenizer.json'}"
    peaks = {}
    jobs = [
        ("cache_ab", f"{common} --scenario cache-ab --prompt-tokens 128,512,1024 --gen-tokens 64 --runs {runs} "
                     f"--warmup {warm} --max-ctx 1280 --out {OUT / 'performance' / 'cache_ab.json'}"),
        ("batch_contiguous", f"{common} --scenario batch --cache contiguous --batch-sizes 1,2,4,8 --batch-requests 8 "
                             f"--prompt-tokens 128 --gen-tokens 64 --runs {runs} --warmup {warm} --max-ctx 256 "
                             f"--out {OUT / 'performance' / 'batch_contiguous.json'}"),
        ("batch_kvcachex", f"{common} --scenario batch --cache kvcachex --batch-sizes 1,2,4,8 --batch-requests 8 "
                           f"--prompt-tokens 128 --gen-tokens 64 --runs {runs} --warmup {warm} --max-ctx 256 "
                           f"--out {OUT / 'performance' / 'batch_kvcachex.json'}"),
    ]
    for key, cmd in jobs:
        with GpuMemSampler() as smp:
            rc, outp, _ = sh(cmd, f"bench-{key}", timeout=3600, tail=30)
        peaks[key] = smp.peak
        if rc != 0:
            bench_fail.append(key)
            continue
        rep = json.loads((OUT / "performance" / f"{key}.json").read_text())
        if key == "cache_ab":
            RUN["performance"]["cache_ab"] = [
                {"prompt_tokens": c["prompt_tokens"], "arm": c["arm"], "ttft_ms": c["ttft_ms"]["median"],
                 "prefill_tok_s": c["prefill_tok_s"]["median"], "decode_tok_s": c["decode_tok_s"]["median"],
                 "decode_min": c["decode_tok_s"]["min"], "decode_max": c["decode_tok_s"]["max"],
                 "runs": c["ttft_ms"]["n"]} for c in rep["cases"]]
        else:
            RUN["performance"][key] = rep["extra"]["batch_summary"]
    RUN["performance"]["peak_gpu_mem_mib"] = peaks
    RUN["limitations"].append("Peak GPU memory is whole-device usage sampled by nvidia-smi at about 10 Hz "
                              "(includes the CUDA context and any other process); short peaks can be missed.")
    RUN["limitations"].append("Timings include host-side sampling (one device-to-host logits copy per token, "
                              "which also synchronizes the stream). Compilation time is excluded "
                              "(build-cuda step), NVRTC compilation of the paged-attention kernel happens at "
                              "pool creation and is included in the first request of each arm only during warm-up.")
else:
    RUN["limitations"].append("benchmarks skipped (--skip-bench)")

if bench_fail:
    finish("PARTIAL", "build and correctness passed; benchmarks failed: " + ", ".join(bench_fail))
if args.skip_bench:
    finish("PARTIAL", "build and correctness passed; benchmarks were skipped")
finish("PASS", "CUDA build, CUDA correctness tests (Q8 and f32 modes), end-to-end inference, "
               "KVCacheX integration and benchmarks all succeeded")
