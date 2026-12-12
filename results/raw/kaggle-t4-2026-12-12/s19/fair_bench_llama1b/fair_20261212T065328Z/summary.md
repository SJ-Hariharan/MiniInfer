KV f16, gen 64, 3 runs x 1 rounds per engine (median, min-max over all measured runs). Peak RSS is per engine process. CUDA_VISIBLE_DEVICES for every engine: 0. Peak VRAM is the engine process's own GPU memory when nvidia-smi reports it, else memory used summed over all GPUs. llama.cpp TTFT is derived (prompt length / prefill rate), not measured.

| backend | prompt | engine | n | prefill tok/s | decode tok/s | TTFT ms | peak RSS MiB | peak VRAM MiB | GPU util % (median) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cuda | 128 | llamacpp | 3 | 3721.5 (3233.1-3724.2) | 154.12 (154.06-154.18) | 34.4 (34.4-39.6) | 1602 | 1686 | 83 |
| cuda | 128 | mininfer | 3 | 5745.2 (5728.2-5793.1) | 157.23 (157.21-157.30) | 22.3 (22.1-22.3) | 662 | 2884 | 0 |
| cuda | 1024 | llamacpp | 3 | 7767.9 (7468.0-7773.6) | 150.60 (150.49-151.06) | 131.8 (131.7-137.1) | 1602 | 1686 | 83 |
| cuda | 1024 | mininfer | 3 | 6070.0 (6026.6-6073.7) | 153.68 (153.58-153.74) | 168.7 (168.6-169.9) | 662 | 2884 | 0 |
