Rounds: 3. Cells: median over rounds (min-max over rounds) of each round's median.

| backend | prompt | engine | prefill tok/s | decode tok/s | TTFT ms | peak mem MiB | weights |
|---|---:|---|---:|---:|---:|---:|---|
| cpu | 128 | MiniInfer | 236.0 (224.2-244.8) | 69.93 (63.86-73.52) | 542.3 (522.9-570.8) | 1201 | same GGUF |
| cpu | 128 | llama.cpp | 211.2 (201.8-211.9) | 72.51 (52.66-73.21) | 606.1 (604.2-634.2) | n/a | same GGUF (llama-bench, build 11669, flash_attn=-1) |
| cpu | 512 | MiniInfer | 197.5 (196.9-210.6) | 55.49 (54.04-59.30) | 2592.6 (2431.4-2600.6) | 1201 | same GGUF |
| cpu | 512 | llama.cpp | 165.6 (161.4-180.8) | 42.16 (38.93-44.94) | 3092.5 (2832.1-3172.6) | n/a | same GGUF (llama-bench, build 11669, flash_attn=-1) |
| cpu | 1024 | MiniInfer | 171.6 (166.1-183.4) | 43.01 (42.38-45.72) | 5968.3 (5583.9-6165.6) | 1201 | same GGUF |
| cpu | 1024 | llama.cpp | 126.0 (116.1-130.5) | 31.62 (26.25-33.41) | 8126.5 (7847.2-8823.1) | n/a | same GGUF (llama-bench, build 11669, flash_attn=-1) |
| metal | 128 | MLX-LM | 624.1 (545.2-626.7) | 99.63 (85.59-99.67) | 205.7 (204.9-235.9) | 598 | MLX 8-bit g64, converted from HF bf16 (different file; mlx-lm 0.32.2) |
| metal | 128 | MiniInfer | 748.1 (496.4-776.5) | 78.36 (55.68-80.37) | 171.1 (164.8-257.8) | 514 | same GGUF |
| metal | 128 | llama.cpp | 1171.6 (1158.3-1876.8) | 63.34 (57.43-63.50) | 109.3 (68.2-110.5) | n/a | same GGUF (llama-bench, build 11669, flash_attn=-1) |
| metal | 512 | MLX-LM | 910.7 (812.9-915.5) | 75.50 (70.94-75.63) | 563.0 (560.0-630.8) | 800 | MLX 8-bit g64, converted from HF bf16 (different file; mlx-lm 0.32.2) |
| metal | 512 | MiniInfer | 539.8 (456.3-544.5) | 70.46 (62.92-71.64) | 948.4 (940.3-1122.0) | 514 | same GGUF |
| metal | 512 | llama.cpp | 1286.6 (1161.3-1335.4) | 61.00 (58.08-61.31) | 397.9 (383.4-440.9) | n/a | same GGUF (llama-bench, build 11669, flash_attn=-1) |
| metal | 1024 | MLX-LM | 980.0 (889.0-983.7) | 63.85 (62.79-70.02) | 1045.8 (1041.8-1152.9) | 1081 | MLX 8-bit g64, converted from HF bf16 (different file; mlx-lm 0.32.2) |
| metal | 1024 | MiniInfer | 440.5 (411.0-450.3) | 62.26 (55.97-63.54) | 2324.7 (2274.1-2491.4) | 514 | same GGUF |
| metal | 1024 | llama.cpp | 1254.4 (1117.1-1258.3) | 59.21 (51.84-59.37) | 816.3 (813.8-916.6) | n/a | same GGUF (llama-bench, build 11669, flash_attn=-1) |
