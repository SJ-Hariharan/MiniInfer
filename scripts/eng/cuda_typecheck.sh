#!/usr/bin/env bash
# Type-checks and lints the CUDA features on a machine without the CUDA toolkit (e.g. the M1):
# a stand-in `nvcc` prints a real-format `--version` (cudarc parses line 4) and writes EMPTY
# output files, so Candle's kernel build scripts succeed without compiling anything. This is
# compile/lint evidence only: nothing is linked against CUDA or run, and the .ptx are empty.
#   scripts/eng/cuda_typecheck.sh [extra cargo clippy args]
set -euo pipefail
fake=${TMPDIR:-/tmp}/mininfer-fake-cuda
mkdir -p "$fake/bin" "$fake/root/include" "$fake/root/lib64"
cat > "$fake/bin/nvcc" <<'PY'
#!/usr/bin/env python3
import os, sys
a = sys.argv[1:]
if "--version" in a or "-V" in a:
    print("nvcc: NVIDIA (R) Cuda compiler driver\nCopyright (c) 2005-2024 NVIDIA Corporation\n"
          "Built on Thu_Mar_28_02:18:24_PDT_2024\nCuda compilation tools, release 12.4, V12.4.131\n"
          "Build cuda_12.4.r12.4/compiler.34097967_0")
    sys.exit(0)
outs = [a[i + 1] for i, x in enumerate(a[:-1]) if x in ("-o", "--output-file")]
odir = [a[i + 1] for i, x in enumerate(a[:-1]) if x in ("--output-directory", "-odir")]
for o in outs:
    os.makedirs(os.path.dirname(o) or ".", exist_ok=True); open(o, "w").close()
for d in odir:
    os.makedirs(d, exist_ok=True)
    for x in a:
        if x.endswith(".cu"):
            open(os.path.join(d, os.path.splitext(os.path.basename(x))[0] + ".ptx"), "w").close()
PY
chmod +x "$fake/bin/nvcc"
# Previously cached kernel build outputs can be stale: touch the empty .ptx files.
find "${CUDA_CHECK_TARGET:-target/cuda-check}" -path "*candle-kernels-*/out/*.ptx" -exec touch {} + 2>/dev/null || true
PATH="$fake/bin:$PATH" CUDA_COMPUTE_CAP=75 CUDA_ROOT="$fake/root" CUDA_PATH="$fake/root" \
  CARGO_TARGET_DIR="${CUDA_CHECK_TARGET:-target/cuda-check}" cargo clippy --offline --locked --features kvcachex-cuda --all-targets "$@" -- -D warnings
