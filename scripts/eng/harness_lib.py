#!/usr/bin/env python3
"""Shared helpers for the Phase III benchmark harness (standard library only).

Imported by measured_run.py, ladder_point.py, summarize_ladder.py, repeated_context.py,
nsys_decode_breakdown.py, nsys_llamacpp_decode.py and ncu_summary.py. Nothing here runs a
benchmark; the pieces that touch nvidia-smi are isolated in GpuSampler and gpu_info().
"""
import hashlib
import json
import os
import re
import statistics
import subprocess
import time
from collections import defaultdict


# ------------------------------------------------------------------------------- statistics

def stats(values):
    """Median, min, max, MAD (median absolute deviation) and the values themselves."""
    v = [float(x) for x in values if x is not None]
    if not v:
        return {"n": 0, "values": [], "median": None, "min": None, "max": None, "mad": None}
    med = statistics.median(v)
    return {"n": len(v), "values": v, "median": med, "min": min(v), "max": max(v),
            "mad": statistics.median([abs(x - med) for x in v])}


def ranges_overlap(a, b):
    """True if the [min, max] intervals of two stats dicts intersect."""
    if a.get("min") is None or b.get("min") is None:
        return None
    return a["min"] <= b["max"] and b["min"] <= a["max"]


def sha256_file(path, cache_dir=None):
    """sha256 of a (possibly multi-GB) file; cached next to the results, keyed by name+size+mtime."""
    st = os.stat(path)
    key = f"{os.path.basename(path)}.{st.st_size}.{int(st.st_mtime)}"
    cf = os.path.join(cache_dir, ".sha256_" + key) if cache_dir else None
    if cf and os.path.exists(cf):
        txt = open(cf).read().strip()
        if re.fullmatch(r"[0-9a-f]{64}", txt):
            return txt
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    d = h.hexdigest()
    if cf:
        with open(cf, "w") as f:
            f.write(d + "\n")
    return d


# --------------------------------------------------------------------------- GPU sampling

THROTTLE_BITS = [
    (0x1, "gpu_idle"), (0x2, "applications_clocks_setting"), (0x4, "sw_power_cap"),
    (0x8, "hw_slowdown"), (0x10, "sync_boost"), (0x20, "sw_thermal_slowdown"),
    (0x40, "hw_thermal_slowdown"), (0x80, "hw_power_brake_slowdown"), (0x100, "display_clock_setting"),
]


def decode_throttle(mask):
    """Names of the bits set in an nvidia-smi throttle-reason mask (int or '0x...' string)."""
    try:
        m = int(mask, 16) if isinstance(mask, str) else int(mask)
    except (TypeError, ValueError):
        return ["unparsed:" + str(mask)]
    return [n for bit, n in THROTTLE_BITS if m & bit]


def _num(s):
    try:
        return float(s.strip().replace("[N/A]", "nan").replace("[Not Supported]", "nan"))
    except ValueError:
        return float("nan")


def _stat3(xs):
    xs = [x for x in xs if x == x]
    if not xs:
        return None
    return {"min": min(xs), "median": statistics.median(xs), "max": max(xs)}


def parse_clock_lines(lines, field="clocks_throttle_reasons.active"):
    """Summarise `--query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,<throttle>`
    csv lines (noheader, nounits). Statistics are over ACTIVE samples (the 'gpu_idle' throttle bit
    clear), because samples taken before the engine starts or after it exits would drag the minimum
    down; all-sample counts are kept."""
    rows = []
    for line in lines:
        p = [x.strip() for x in line.strip().split(",")]
        if len(p) < 6:
            continue
        rows.append({"sm": _num(p[1]), "mem": _num(p[2]), "power": _num(p[3]), "temp": _num(p[4]),
                     "thr": p[5]})
    if not rows:
        return {"n_samples": 0, "note": "no clock samples"}

    def is_active(r):
        try:
            return not (int(r["thr"], 16) & 0x1)
        except ValueError:
            return True

    act = [r for r in rows if is_active(r)] or rows
    thr = defaultdict(int)
    for r in act:
        thr[r["thr"]] += 1
    nonidle = sorted({n for k in thr for n in decode_throttle(k) if n != "gpu_idle"})
    return {
        "n_samples": len(rows), "n_active_samples": len(act), "interval_ms": 500, "field": field,
        "sm_mhz": _stat3([r["sm"] for r in act]), "mem_mhz": _stat3([r["mem"] for r in act]),
        "power_w": _stat3([r["power"] for r in act]), "temp_c": _stat3([r["temp"] for r in act]),
        "throttle_masks": {k: {"count": c, "reasons": decode_throttle(k)} for k, c in sorted(thr.items())},
        "throttle_nonidle_reasons_seen": nonidle,
    }


def parse_apps_lines(lines, pid):
    """`--query-compute-apps=pid,used_memory` lines -> (peak MiB of `pid` or None, set of pids seen)."""
    mine, seen = None, set()
    for line in lines:
        p = [x.strip() for x in line.split(",")]
        if len(p) != 2 or not p[0].isdigit() or not p[1].isdigit():
            continue
        seen.add(int(p[0]))
        if int(p[0]) == pid:
            mine = max(mine or 0, int(p[1]))
    return mine, seen


def _read_lines(path):
    try:
        return open(path, errors="replace").read().splitlines()
    except OSError:
        return []


def _smi(args, timeout=10):
    try:
        r = subprocess.run(["nvidia-smi"] + args, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout.strip(), r.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return 127, "", repr(e)


def visible_gpu_id(default="0"):
    """The nvidia-smi `-i` value for the one GPU the engine sees: first entry of CUDA_VISIBLE_DEVICES
    (with CUDA_DEVICE_ORDER=PCI_BUS_ID the CUDA index equals nvidia-smi's), else `default`."""
    v = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if v and v != "all":
        return v.split(",")[0].strip()
    return default


def throttle_field():
    for f in ("clocks_throttle_reasons.active", "clocks_event_reasons.active"):
        rc, out, _ = _smi(["--query-gpu=" + f, "--format=csv,noheader"])
        if rc == 0 and out and "not a valid" not in out.lower():
            return f
    return None


def gpu_info(gpu_id=None):
    """name, driver, CUDA version (from the nvidia-smi banner), memory.total; None fields if absent."""
    info = {"name": None, "driver": None, "cuda_version": None, "memory_total_mib": None, "index": gpu_id}
    args = ["--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"]
    if gpu_id is not None:
        args.insert(0, f"--id={gpu_id}")
    rc, out, err = _smi(args)
    if rc == 0 and out:
        p = [x.strip() for x in out.splitlines()[0].split(",")]
        info.update(name=p[0], driver=p[1], memory_total_mib=int(p[2]) if p[2].isdigit() else None)
    else:
        info["error"] = err or "nvidia-smi unavailable"
    rc, out, _ = _smi([])
    m = re.search(r"CUDA Version:\s*([0-9.]+)", out) if rc == 0 else None
    info["cuda_version"] = m.group(1) if m else None
    return info


class GpuSampler:
    """nvidia-smi streamers for one GPU while one process runs: per-process memory (compute-apps),
    device-wide memory.used and clocks/power/temperature/throttle reasons. Raw lines are kept in
    <prefix>.vram / .gpumem / .clocks. Nothing falls back silently: `vram.method` says which number
    is the headline and why."""

    def __init__(self, prefix, gpu_id, vram_ms=100, clock_ms=500, enabled=True):
        self.prefix, self.gpu_id, self.vram_ms, self.clock_ms = prefix, gpu_id, vram_ms, clock_ms
        self.enabled, self.procs, self.baseline = enabled, [], None
        self.field = None
        self.err = None

    def start(self):
        if not self.enabled:
            return
        if _smi(["-L"])[0] != 0:
            self.enabled, self.err = False, "nvidia-smi unavailable"
            return
        idarg = ["-i", str(self.gpu_id)] if self.gpu_id is not None else []
        rc, out, _ = _smi(idarg + ["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        self.baseline = int(out.splitlines()[0]) if rc == 0 and out.splitlines() and out.splitlines()[0].strip().isdigit() else None
        self.field = throttle_field()
        clk = "timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu," + (self.field or "pstate")
        specs = [
            (".vram", ["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits", "-lms", str(self.vram_ms)]),
            (".gpumem", ["--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", str(self.vram_ms)]),
            (".clocks", ["--query-gpu=" + clk, "--format=csv,noheader,nounits", "-lms", str(self.clock_ms)]),
        ]
        for suffix, a in specs:
            out_f = open(self.prefix + suffix, "w")
            err_f = open(self.prefix + suffix + ".err", "w")
            self.procs.append(subprocess.Popen(["nvidia-smi"] + idarg + a, stdout=out_f, stderr=err_f))

    def stop(self, pid):
        for p in self.procs:
            p.terminate()
        for p in self.procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        v = {"gpu_query_id": self.gpu_id, "interval_ms": self.vram_ms,
             "device_baseline_mib": self.baseline, "engine_pid": pid}
        if not self.enabled:
            v.update(method="unavailable: " + (self.err or "sampling disabled"), peak_mib=None, peak_kind=None)
            return v, {"n_samples": 0, "note": v["method"]}
        proc_peak, pids_seen = parse_apps_lines(_read_lines(self.prefix + ".vram"), pid)
        dev = [int(x) for x in (l.strip() for l in _read_lines(self.prefix + ".gpumem")) if x.isdigit()]
        v["samples_compute_apps_pids_seen"] = sorted(pids_seen)
        v["samples_device"] = len(dev)
        v["process_peak_mib"] = proc_peak
        v["device_peak_mib"] = max(dev) if dev else None
        v["device_delta_mib"] = (max(dev) - self.baseline) if dev and self.baseline is not None else None
        if proc_peak is not None:
            v.update(method="compute-apps pid match", peak_mib=proc_peak, peak_kind="process")
        elif dev:
            v.update(method="device memory.used minus idle baseline (engine pid not listed by "
                            "compute-apps, e.g. container PID namespace)",
                     peak_mib=v["device_delta_mib"], peak_kind="device_delta")
        else:
            v.update(method="no samples", peak_mib=None, peak_kind=None)
        c = parse_clock_lines(_read_lines(self.prefix + ".clocks"), self.field or "pstate")
        return v, c


# ----------------------------------------------------------------------- kernel grouping

GROUPS = ["attention", "GEMV", "quantize", "norm", "rope", "other"]
_GROUP_RES = [
    ("attention", re.compile(r"flash_attn|fattn|mi_attn|mi_flash|mi_causal_softmax|attn_", re.I)),
    ("GEMV", re.compile(r"mul_mat_vec|mmvq|mmv_|gemv|mul_mat_q|dequantize_mul_mat_vec", re.I)),
    ("quantize", re.compile(r"quantize_", re.I)),
    ("rope", re.compile(r"rope", re.I)),
    ("norm", re.compile(r"norm", re.I)),
]


def kernel_group(name):
    """attention / GEMV / quantize / rope / norm / other. Order matters: `rope_norm_f32` is rope,
    `mi_add_rmsnorm_f32` is norm, `quantize_q8_1` is not GEMV."""
    for g, rx in _GROUP_RES:
        if rx.search(name):
            return g
    return "other"


def group_rows(per_kernel_ns, per_kernel_count, tokens):
    """{kernel: ns}, {kernel: launches}, tokens -> rows of (group, us/token, launches/token, share)."""
    tot = sum(per_kernel_ns.values()) or 1
    g_ns, g_n = defaultdict(float), defaultdict(float)
    for k, t in per_kernel_ns.items():
        g_ns[kernel_group(k)] += t
        g_n[kernel_group(k)] += per_kernel_count.get(k, 0)
    return [{"group": g, "us_per_token": g_ns[g] / tokens / 1e3, "launches_per_token": g_n[g] / tokens,
             "share": g_ns[g] / tot} for g in GROUPS if g in g_ns], tot / tokens / 1e3


def print_group_table(rows, total_us, title):
    print(f"\n{title}")
    print(f"{'group':<10} {'us/token':>10} {'launches/token':>15} {'share':>7}")
    for r in rows:
        print(f"{r['group']:<10} {r['us_per_token']:>10.1f} {r['launches_per_token']:>15.1f} {r['share']:>7.1%}")
    print(f"{'total':<10} {total_us:>10.1f}")


# ------------------------------------------------------------------------ ncu CSV parsing

_UNIT_TO_US = {"nsecond": 1e-3, "usecond": 1.0, "msecond": 1e3, "second": 1e6}


def _csv_rows(text):
    import csv
    import io
    lines = [l for l in text.splitlines() if l.startswith('"') or l.startswith("ID")]
    if not lines:
        return []
    return list(csv.DictReader(io.StringIO("\n".join(lines))))


def _val(s):
    try:
        return float(str(s).replace(",", "").strip())
    except ValueError:
        return None


def parse_ncu_csv(text):
    """ncu `--csv --page details` output -> one dict per profiled kernel launch:
    kernel, grid, block, duration_us, dram_pct, occupancy_pct, regs, stalls (top 3 by value).

    Metric names are matched by their ncu display names (`Duration`, `DRAM Throughput`, `Achieved
    Occupancy`, `Registers Per Thread`) and the per-reason stall metrics by the raw name pattern
    `smsp__average_warps_issue_stalled_<reason>_per_issue_active` (requested explicitly by the ncu
    stage with --metrics, because the details page prints only the aggregate warp-state rows)."""
    by_id = {}
    for r in _csv_rows(text):
        i = r.get("ID")
        if i is None:
            continue
        k = by_id.setdefault(i, {"kernel": r.get("Kernel Name"), "grid": r.get("Grid Size"),
                                 "block": r.get("Block Size"), "stalls": {}})
        name, unit, val = r.get("Metric Name") or "", r.get("Metric Unit") or "", _val(r.get("Metric Value"))
        if val is None:
            continue
        if name == "Duration":
            k["duration_us"] = val * _UNIT_TO_US.get(unit.strip(), 1.0)
        elif name == "DRAM Throughput":
            k["dram_pct"] = val
        elif name == "Achieved Occupancy":
            k["occupancy_pct"] = val
        elif name == "Registers Per Thread":
            k["regs"] = val
        else:
            m = re.search(r"issue_stalled_(\w+?)_per_issue_active", name)
            if m:
                k["stalls"][m.group(1)] = val
    out = []
    for i, k in by_id.items():
        top = sorted(k.pop("stalls").items(), key=lambda kv: -kv[1])[:3]
        k["top_stalls"] = [{"reason": n, "warps_per_issue": v} for n, v in top]
        k["id"] = i
        out.append(k)
    return out
