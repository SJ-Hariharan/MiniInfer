KV f16, gen 64, 3 runs x 2 rounds per engine (median, min-max over all measured runs). Peak RSS is per engine process. CUDA_VISIBLE_DEVICES for every engine: 0. Peak VRAM is the engine process's own GPU memory when nvidia-smi reports it, else memory used summed over all GPUs. llama.cpp TTFT is derived (prompt length / prefill rate), not measured.

| backend | prompt | engine | n | prefill tok/s | decode tok/s | TTFT ms | peak RSS MiB | peak VRAM MiB | GPU util % (median) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cuda | 128 | llamacpp | 6 | 5460.0 (4544.8-5534.5) | 282.75 (276.79-283.32) | 23.4 (23.1-28.2) | 657 | 688 | 89 |
| cuda | 128 | mininfer | 6 | 8286.0 (8232.0-8326.5) | 283.39 (283.11-283.70) | 15.4 (15.4-15.5) | 455 | 1060 | 96 |
| cuda | 512 | llamacpp | 6 | 12315.5 (9708.5-14534.3) | 276.50 (270.92-276.78) | 42.0 (35.2-52.7) | 657 | 688 | 89 |
| cuda | 512 | mininfer | 6 | 12268.0 (12179.9-12361.8) | 276.87 (276.56-277.25) | 41.7 (41.4-42.0) | 455 | 1060 | 96 |
| cuda | 1024 | llamacpp | 6 | 14384.5 (13583.4-14667.7) | 267.92 (263.19-268.99) | 71.2 (69.8-75.4) | 657 | 688 | 89 |
| cuda | 1024 | mininfer | 6 | 11302.5 (11192.7-11411.4) | 268.73 (267.29-269.65) | 90.6 (89.7-91.5) | 455 | 1060 | 96 |
| cuda | 2048 | llamacpp | 6 | 13418.0 (13119.3-13530.6) | 251.26 (248.50-252.04) | 152.6 (151.4-156.1) | 657 | 688 | 89 |
| cuda | 2048 | mininfer | 6 | 10383.6 (10256.7-10490.9) | 254.68 (254.13-255.86) | 197.3 (195.2-199.7) | 455 | 1060 | 96 |
