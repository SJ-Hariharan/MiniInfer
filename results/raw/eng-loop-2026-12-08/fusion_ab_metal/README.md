# Metal A/B: fused QKV and gate/up projections (E28), 2026-12-08

M1 GPU (MacBook Air), macOS 15.5, idle apart from the Claude desktop app (`machine_before.txt`,
`machine_after.txt`). Run outside the command sandbox (the sandbox hides Metal devices). One
binary (`mininfer-metal-724271e`, `--features metal,kvcachex`, sha256 in `binary.sha256`, commit
in `commit.txt`), two configurations rotated per round:

    ROUNDS=4 CTX=128,512,1024,2048 GEN=64 RUNS=4 BACKEND=metal KV=f16 scripts/eng/bench_env_ab.sh <dir> \
      "fused=target/eng-bins/mininfer-metal-724271e:MININFER_FUSED_PROJ=1" \
      "split=target/eng-bins/mininfer-metal-724271e:MININFER_FUSED_PROJ=0"
    python3 scripts/eng/summarize_env_ab.py <dir> split

| config | prompt | rounds | decode tok/s | prefill tok/s | decode ratio vs split | prefill ratio vs split |
|---|---:|---:|---|---|---|---|
| fused | 128 | 4 | 94.56 [93.50-95.60] | 1225.49 [1175.99-1239.88] | 1.00 [1.00-1.01] | 0.80 [0.80-0.80] |
| split | 128 | 4 | 94.21 [87.68-95.57] | 1534.49 [1520.25-1563.72] | - | - |
| fused | 512 | 4 | 90.24 [89.77-92.82] | 1204.23 [885.68-1209.39] | 1.00 [0.98-1.01] | 0.77 [0.76-0.77] |
| split | 512 | 4 | 89.82 [89.35-94.57] | 1574.21 [1569.25-1581.60] | - | - |
| fused | 1024 | 4 | 81.40 [80.82-85.57] | 1186.64 [1161.66-1188.10] | 1.01 [1.00-1.01] | 0.77 [0.76-0.77] |
| split | 1024 | 4 | 80.84 [75.82-83.46] | 1539.54 [1537.78-1548.63] | - | - |
| fused | 2048 | 4 | 76.01 [75.59-80.26] | 1135.40 [1124.86-1137.20] | 1.01 [1.00-1.01] | 0.78 [0.78-0.78] |
| split | 2048 | 4 | 75.36 [74.86-75.79] | 1454.69 [1453.07-1457.17] | - | - |

Tokens identical across configurations and rounds. Reading: fusion makes Metal prefill 20-23%
slower at every length (tight, disjoint ranges) and does not change decode. Decision: fusion
off by default (opt-in `MININFER_FUSED_PROJ=1`). Cause not investigated (candidates: the
narrowed, non-contiguous Q/K/V and gate/up views forcing copies before RoPE and the SwiGLU
multiply, or Candle choosing a slower quantized matmul kernel for the wider fused output).
