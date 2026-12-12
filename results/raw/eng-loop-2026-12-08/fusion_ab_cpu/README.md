# CPU A/B: fused QKV and gate/up projections (E28), 2026-12-08 11:08-11:14

M1 (4P+4E), macOS 15.5, no other heavy work (the 1-minute load was 8.4 at the start, decaying
from a build that had just finished; see `machine_before.txt`, `machine_after.txt`). One binary
(`mininfer-3250f69`, sha256 in `binary.sha256`, MiniInfer `eng/perf-2026-12-08` @ 3250f69,
`--features kvcachex`), two configurations that differ only in the environment, rotated per round:

    ROUNDS=4 CTX=128,512,1024 GEN=64 RUNS=4 BACKEND=cpu scripts/eng/bench_env_ab.sh <dir> \
      "fused=target/eng-bins/mininfer-3250f69:MININFER_FUSED_PROJ=1" \
      "split=target/eng-bins/mininfer-3250f69:MININFER_FUSED_PROJ=0"
    python3 scripts/eng/summarize_env_ab.py <dir> split

Each process: `bench --scenario single`, SmolLM2-360M Q8_0, f16 KV, contiguous cache, 4 measured
runs + 1 warm-up per context. Ratios are per-round fused/split of the round medians.

| config | prompt | rounds | decode tok/s | prefill tok/s | decode ratio vs split | prefill ratio vs split |
|---|---:|---:|---|---|---|---|
| fused | 128 | 4 | 85.68 [61.85-91.60] | 369.85 [304.38-453.24] | 0.95 [0.90-1.05] | 0.95 [0.90-1.08] |
| split | 128 | 4 | 87.13 [73.48-89.28] | 386.68 [364.27-408.43] | - | - |
| fused | 512 | 4 | 76.30 [59.04-78.60] | 301.83 [267.80-336.90] | 0.99 [0.89-1.02] | 0.99 [0.94-1.04] |
| split | 512 | 4 | 76.08 [65.14-77.11] | 308.71 [284.55-320.33] | - | - |
| fused | 1024 | 4 | 64.55 [58.09-66.12] | 265.59 [254.25-278.86] | 1.02 [0.99-1.03] | 1.00 [0.98-1.02] |
| split | 1024 | 4 | 63.37 [54.41-64.64] | 268.04 [256.15-274.29] | - | - |

Tokens: identical across configurations and rounds at every context.
Reading: no CPU effect beyond noise in either direction (every ratio range contains 1.0).
