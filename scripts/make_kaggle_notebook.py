#!/usr/bin/env python3
"""Generate notebooks/kaggle_miniinfer_cuda_validation.ipynb (standard library only).

    python3 scripts/make_kaggle_notebook.py [--ref miniinfer/integrate-kvcachex] [--commit <sha>]

The notebook clones MiniInfer at --ref (optionally checking that HEAD equals --commit) and runs
scripts/gpu_validation.py, which does all the work and prints the run's single STATUS line.
Edit this generator, not the .ipynb.
"""
import argparse
import json
import pathlib

ap = argparse.ArgumentParser()
ap.add_argument("--ref", default="miniinfer/integrate-kvcachex")
ap.add_argument("--commit", default="", help="expected commit SHA (empty: accept the ref's tip)")
ap.add_argument("--repo", default="https://github.com/SJ-Hariharan/MiniInfer")
ap.add_argument("--out", default="notebooks/kaggle_miniinfer_cuda_validation.ipynb")
a = ap.parse_args()

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


md(f"""
# MiniInfer CUDA validation (Kaggle)

Builds MiniInfer with `--features kvcachex-cuda` (Candle CUDA backend + KVCacheX device storage and
paged-attention kernel), runs the CUDA correctness tests in both numeric modes, runs end-to-end
inference of SmolLM2-360M-Instruct (Q8_0 GGUF, ~390 MB, sha256-verified), and benchmarks the native
and KVCacheX caches, single- and multi-sequence.

**Settings before running:** *Accelerator*: any GPU (the notebook detects which one it got);
*Internet*: on (needs github.com, crates.io, static.rust-lang.org, huggingface.co).
No secrets, tokens, datasets or Drive are used. Run all cells top to bottom. A full run takes roughly
30-60 minutes, most of it compiling Candle's CUDA kernels.

Output: `results/gpu-validation/<gpu>-<date>-<time>-<commit>/` inside the clone and a tarball
`/kaggle/working/miniinfer-gpu-validation.tar.gz` to download (Output panel). The run ends with
exactly one line `STATUS: PASS | FAIL | PARTIAL | BLOCKED`. A successful build alone is not a pass.

Source ref: `{a.ref}`{f", expected commit `{a.commit}`" if a.commit else ""}. Regenerate with
`python3 scripts/make_kaggle_notebook.py`.
""")

code(f'''
import os, pathlib, socket, subprocess, sys

REPO = "{a.repo}"
REF = "{a.ref}"
EXPECTED_COMMIT = "{a.commit}"  # empty: accept the tip of REF
WORK = pathlib.Path("/kaggle/working") if pathlib.Path("/kaggle/working").exists() else pathlib.Path.cwd()
SRC = WORK / "MiniInfer"
READY = False

def online(host):
    try:
        socket.create_connection((host, 443), timeout=8).close()
        return True
    except OSError:
        return False

subprocess.run("nvidia-smi || true", shell=True)
net = {{h: online(h) for h in ("github.com", "huggingface.co", "static.crates.io", "static.rust-lang.org")}}
print("internet:", net)
if not net["github.com"]:
    print("Internet is off or GitHub is unreachable: enable Settings > Internet and restart.")
    print("STATUS: BLOCKED")
else:
    if not SRC.exists():
        subprocess.run(["git", "clone", "--branch", REF, REPO, str(SRC)], check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=SRC, capture_output=True, text=True).stdout.strip()
    print("MiniInfer commit:", head)
    if EXPECTED_COMMIT and not head.startswith(EXPECTED_COMMIT):
        print(f"HEAD {{head}} is not the expected commit {{EXPECTED_COMMIT}}")
        print("STATUS: BLOCKED")
    else:
        READY = True
''')

code('''
# Runs everything; streams output. The script prints the run's single STATUS line.
if READY:
    p = subprocess.Popen([sys.executable, "-u", "scripts/gpu_validation.py"], cwd=SRC,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="")
    p.wait()
''')

code('''
# Package the results for download (no STATUS line here: it was printed above).
if READY:
    out = WORK / "miniinfer-gpu-validation.tar.gz"
    subprocess.run(["tar", "czf", str(out), "-C", str(SRC), "results/gpu-validation"], check=True)
    print("download:", out)
    for d in sorted((SRC / "results" / "gpu-validation").iterdir()):
        print(" run directory:", d.name)
''')

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"},
                                   "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}},
      "nbformat": 4, "nbformat_minor": 5}
out = pathlib.Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(nb, indent=1) + "\n")
print(f"wrote {out}")
