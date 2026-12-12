# CPU A/B: native decode through the in-place split-K kernel (E27), 2026-12-08 11:17-11:30

M1 (4P+4E), macOS 15.5, idle apart from the Claude desktop app (`machine_before.txt`,
`machine_after.txt`). One binary (`mininfer-e27`, sha256 in `binary.sha256`; `commit.txt`:
`eng/perf-2026-12-08` @ 3250f69 plus the uncommitted E27 change, which then still had a
temporary `MININFER_NATIVE_ATTN` switch), two configurations rotated per round:

    ROUNDS=4 CTX=128,512,1024,1984 GEN=64 RUNS=4 BACKEND=cpu KV=f16 scripts/eng/bench_env_ab.sh <dir> \
      "matmul=target/eng-bins/mininfer-e27:MININFER_NATIVE_ATTN=matmul" \
      "span=target/eng-bins/mininfer-e27:MININFER_NATIVE_ATTN=span"
    python3 scripts/eng/summarize_env_ab.py <dir> matmul

`bench --scenario single`, SmolLM2-360M Q8_0, f16 KV, contiguous cache (K pre-transposed), 4
measured runs + 1 warm-up per context and process. `matmul`: Candle matmul + softmax + matmul
attention for decode (before E27). `span`: `head_major_attention_cpu` reads the cache buffers in
place on Candle's BarrierPool. Prefill (multi-token steps) uses matmul in both.

| config | prompt | rounds | decode tok/s | prefill tok/s | decode ratio vs matmul | prefill ratio vs matmul |
|---|---:|---:|---|---|---|---|
| matmul | 128 | 4 | 89.00 [73.78-91.39] | 385.86 [371.37-455.86] | - | - |
| span | 128 | 4 | 105.62 [100.34-107.21] | 381.70 [362.33-389.30] | 1.19 [1.16-1.20] | 0.99 [0.85-1.00] |
| matmul | 512 | 4 | 77.84 [77.00-79.24] | 309.52 [306.41-340.66] | - | - |
| span | 512 | 4 | 86.60 [76.42-87.82] | 307.35 [292.82-310.81] | 1.12 [1.07-1.12] | 1.00 [0.90-1.00] |
| matmul | 1024 | 4 | 64.61 [56.66-65.55] | 267.34 [261.34-278.25] | - | - |
| span | 1024 | 4 | 70.85 [65.63-72.39] | 268.76 [252.28-273.04] | 1.09 [1.03-1.24] | 1.00 [0.96-1.01] |
| matmul | 1984 | 4 | 49.92 [45.38-50.70] | 217.65 [214.04-220.97] | - | - |
| span | 1984 | 4 | 53.27 [46.24-54.01] | 218.78 [213.56-220.23] | 1.06 [1.04-1.15] | 1.00 [0.99-1.01] |

Tokens (greedy, first run of every process): identical across configurations and rounds at
every context. Every per-round decode ratio is above 1.0. Decision: keep; made the default for
the CPU contiguous cache and the switch removed (`CacheKind::ContiguousMatmul` keeps the old
path as an ablation).
