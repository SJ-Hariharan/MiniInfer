#!/usr/bin/env python3
"""Run ONE engine process with GPU sampling and write a measurement JSON next to its output.

  measured_run.py --out X.meas.json [--log X.log] [--stdout X.json] [--gpu-index N] [--no-gpu]
                  [--env K=V ...] -- command ...

The command is started directly (no shell, no wrapper), so `proc.pid` IS the engine process and
nvidia-smi's per-process memory can be matched against it. While it runs, nvidia-smi streams
(see harness_lib.GpuSampler) record: the engine's own GPU memory (compute-apps), the device-wide
memory.used (second number; includes other processes and driver overhead), and clocks.sm,
clocks.mem, power.draw, temperature.gpu and the throttle-reason mask every 500 ms. The result JSON
records which method produced each VRAM number; when the engine's pid is not listed (container
PID namespaces) the headline is the device-wide delta over the idle baseline and says so.
Peak RSS is the child's ru_maxrss (kibibytes on Linux, bytes on macOS).
"""
import argparse
import json
import os
import resource
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_lib as H  # noqa: E402


def run(cmd, out, log=None, stdout=None, gpu_id=None, gpu=True, env_extra=()):
    env = dict(os.environ)
    for kv in env_extra:
        k, _, v = kv.partition("=")
        env[k] = v
    prefix = out[:-len(".meas.json")] if out.endswith(".meas.json") else out
    samp = H.GpuSampler(prefix, gpu_id if gpu_id is not None else H.visible_gpu_id(), enabled=gpu)
    samp.start()
    lf = open(log, "wb") if log else subprocess.DEVNULL
    of = open(stdout, "wb") if stdout else lf
    t0 = time.time()
    try:
        p = subprocess.Popen(cmd, stdout=of, stderr=lf, env=env, start_new_session=True)
    except OSError as e:
        samp.stop(-1)
        rec = {"command": cmd, "exit": 127, "error": repr(e)}
        json.dump(rec, open(out, "w"), indent=1)
        return 127
    rc = p.wait()
    wall = time.time() - t0
    ru = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    vram, clocks = samp.stop(p.pid)
    rec = {"command": cmd, "env_extra": list(env_extra), "exit": rc, "wall_s": round(wall, 3),
           "engine_pid": p.pid, "peak_rss_kib": ru // 1024 if sys.platform == "darwin" else ru,
           "vram": vram, "clocks": clocks,
           "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES")}
    json.dump(rec, open(out, "w"), indent=1)
    return rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log")
    ap.add_argument("--stdout")
    ap.add_argument("--gpu-index")
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        ap.error("no command")
    return run(cmd, a.out, a.log, a.stdout, a.gpu_index, not a.no_gpu, a.env)


if __name__ == "__main__":
    sys.exit(main())
