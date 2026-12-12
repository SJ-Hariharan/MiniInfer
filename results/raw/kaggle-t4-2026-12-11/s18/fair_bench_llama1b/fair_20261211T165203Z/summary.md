KV f16, gen 64, 3 runs x 1 rounds per engine (median, min-max over all measured runs). Peak RSS is per engine process.

| backend | prompt | engine | n | prefill tok/s | decode tok/s | TTFT ms | peak RSS MiB | peak VRAM MiB | GPU util % (median) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cuda | 128 | llamacpp | 3 | 3987.4 (3661.5-3991.6) | 165.79 (162.28-166.14) | 32.1 (32.1-35.0) | 1691 | 821 | 32 |
| cuda | 128 | mininfer | 3 | 5884.8 (5808.7-5886.1) | 157.78 (157.46-157.78) | 21.8 (21.7-22.0) | 663 | 2887 | 0 |
| cuda | 1024 | llamacpp | 3 | 9237.3 (8230.7-10306.2) | 161.62 (160.77-161.76) | 110.9 (99.4-124.4) | 1691 | 821 | 32 |
| cuda | 1024 | mininfer | 3 | 6086.4 (6032.5-6135.0) | 154.10 (154.03-154.17) | 168.2 (166.9-169.7) | 663 | 2887 | 0 |
