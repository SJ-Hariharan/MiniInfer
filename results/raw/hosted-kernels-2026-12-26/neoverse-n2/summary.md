| format | arm | prompt tok/s | decode tok/s | prompt / old | decode / old | digest at every level |
|---|---|---:|---:|---|---|---|
| Q4_K | old | 165.1 | 53.6 |  |  | same |
| Q4_K | new-dot | 165.2 | 54.4 | 1.000 (0.998-1.004) | 1.018 (1.003-1.021) | same |
| Q4_K | new-i8mm | 198.5 | 53.6 | 1.203 (1.199-1.207) | 1.001 (0.992-1.005) | same |
| Q5_K | old | 188.9 | 42.5 |  |  | same |
| Q5_K | new-dot | 189.5 | 42.5 | 1.000 (0.999-1.006) | 0.986 (0.973-1.010) | same |
| Q5_K | new-i8mm | 204.0 | 42.6 | 1.074 (1.072-1.084) | 0.993 (0.972-1.014) | same |
| Q6_K | old | 173.2 | 44.0 |  |  | same |
| Q6_K | new-dot | 173.0 | 44.2 | 0.999 (0.998-1.001) | 1.010 (0.988-1.023) | same |
| Q6_K | new-i8mm | 172.8 | 43.6 | 0.999 (0.997-1.003) | 0.994 (0.962-1.013) | same |
| Q8_0 | old | 208.5 | 43.7 |  |  | same |
| Q8_0 | new-dot | 208.6 | 43.4 | 1.000 (0.997-1.005) | 0.997 (0.966-1.005) | same |
| Q8_0 | new-i8mm | 217.0 | 43.3 | 1.038 (1.036-1.052) | 0.982 (0.939-0.997) | same |

- Q4_K, new-i8mm: KEEP
- Q5_K, new-i8mm: DROP: prompt below 1.10
- Q6_K, new-i8mm: DROP: prompt below 1.10, a round below 1.00
- Q8_0, new-i8mm: DROP: prompt below 1.10
