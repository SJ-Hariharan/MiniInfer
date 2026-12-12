KV f16, gen 64, 3 runs x 2 rounds per engine (median, min-max over all measured runs). Peak RSS is per engine process. CUDA_VISIBLE_DEVICES for every engine: 0. Peak VRAM is the engine process's own GPU memory when nvidia-smi reports it, else memory used summed over all GPUs. llama.cpp TTFT is derived (prompt length / prefill rate), not measured.

| backend | prompt | engine | n | prefill tok/s | decode tok/s | TTFT ms | peak RSS MiB | peak VRAM MiB | GPU util % (median) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | 128 | llamacpp | 6 | 137.8 (126.9-139.8) | 40.91 (38.27-41.28) | 929.1 (915.7-1009.0) | 639 | n/a | n/a |
| cpu | 128 | mininfer | 6 | 52.9 (52.6-53.3) | 22.84 (22.04-23.59) | 2421.4 (2402.2-2432.2) | 560 | n/a | n/a |
| cpu | 512 | llamacpp | 6 | 130.6 (126.9-131.9) | 32.92 (31.65-33.95) | 3921.6 (3881.6-4034.3) | 639 | n/a | n/a |
| cpu | 512 | mininfer | 6 | 46.1 (45.7-46.4) | 19.48 (18.72-20.10) | 11111.4 (11033.6-11192.7) | 560 | n/a | n/a |
| cpu | 1024 | llamacpp | 6 | 120.8 (120.2-122.2) | 28.39 (26.50-28.85) | 8476.6 (8382.5-8518.5) | 639 | n/a | n/a |
| cpu | 1024 | mininfer | 6 | 40.6 (39.9-40.8) | 16.50 (15.68-16.66) | 25202.4 (25110.4-25639.9) | 560 | n/a | n/a |
| cpu | 2048 | llamacpp | 6 | 106.2 (105.7-107.3) | 20.35 (19.48-20.76) | 19293.4 (19086.9-19376.7) | 639 | n/a | n/a |
| cpu | 2048 | mininfer | 6 | 33.2 (32.6-33.5) | 12.76 (12.41-13.19) | 61636.3 (61104.7-62857.3) | 560 | n/a | n/a |
