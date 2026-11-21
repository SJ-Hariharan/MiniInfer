Rounds: 6. Cells: median over rounds (min-max over rounds) of each round's median.

| backend | prompt | engine | prefill tok/s | decode tok/s | TTFT ms | peak mem MiB | weights |
|---|---:|---|---:|---:|---:|---:|---|
| metal | 128 | MiniInfer (baseline: prefill matmul, decode matmul) | 784.1 (756.5-1259.5) | 79.35 (78.57-92.58) | 163.3 (101.6-169.2) | 548 | same GGUF |
| metal | 128 | MiniInfer (default: prefill metal-sdpa, decode metal-sdpa) | 947.0 (704.0-1565.6) | 81.88 (74.53-97.59) | 135.2 (81.8-181.8) | 525 | same GGUF |
| metal | 128 | llama.cpp | 1230.3 (1193.8-2155.6) | 63.85 (63.66-83.14) | 104.0 (59.4-107.2) | n/a | same GGUF (llama-bench, build 11669, flash_attn=-1) |
| metal | 512 | MiniInfer (baseline: prefill matmul, decode matmul) | 550.6 (548.7-819.8) | 72.17 (71.78-84.12) | 929.9 (624.5-933.1) | 548 | same GGUF |
| metal | 512 | MiniInfer (default: prefill metal-sdpa, decode metal-sdpa) | 938.9 (865.8-1600.0) | 78.30 (72.24-90.91) | 545.3 (320.0-591.3) | 525 | same GGUF |
| metal | 512 | llama.cpp | 1339.6 (1302.1-2236.1) | 61.37 (60.61-82.80) | 382.2 (229.0-393.2) | n/a | same GGUF (llama-bench, build 11669, flash_attn=-1) |
| metal | 1024 | MiniInfer (baseline: prefill matmul, decode matmul) | 455.4 (452.4-661.6) | 63.84 (63.38-74.34) | 2248.4 (1547.7-2263.4) | 548 | same GGUF |
| metal | 1024 | MiniInfer (default: prefill metal-sdpa, decode metal-sdpa) | 950.1 (948.2-1556.6) | 64.74 (63.67-83.05) | 1077.7 (657.8-1080.0) | 525 | same GGUF |
| metal | 1024 | llama.cpp | 1282.1 (1237.7-2112.9) | 59.35 (58.97-80.48) | 798.7 (484.6-827.3) | n/a | same GGUF (llama-bench, build 11669, flash_attn=-1) |
| metal | 1984 | MiniInfer (baseline: prefill matmul, decode matmul) | 333.0 (331.4-475.7) | 53.16 (53.06-62.66) | 5957.7 (4170.9-5986.8) | 548 | same GGUF |
| metal | 1984 | MiniInfer (default: prefill metal-sdpa, decode metal-sdpa) | 905.9 (892.4-1456.5) | 57.80 (57.14-74.87) | 2190.1 (1362.2-2223.1) | 525 | same GGUF |
| metal | 1984 | llama.cpp | 1159.5 (1149.6-1911.7) | 56.62 (55.93-76.19) | 1711.1 (1037.8-1725.8) | n/a | same GGUF (llama-bench, build 11669, flash_attn=-1) |
