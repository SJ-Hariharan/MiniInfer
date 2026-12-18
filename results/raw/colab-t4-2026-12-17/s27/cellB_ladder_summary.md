s27 cell B (Colab T4, b5d01e0): stage ladder exit 0 after 7336 s; nsysll exit 0 after 140 s.
Command: WORK=/content/w SESSION_BUDGET=36000 LADDER_MODELS="8b 3b" LADDER_CTX="4096 16384 32768 65536" REPS=5
NSYSLL_MODEL=8b NSYSLL_CTX=32768 NSYSLL_KV=f16 bash scripts/kaggle/gpu_session.sh --stages ladder,nsysll --out /content/s27b
EXPORT sha256 d5fdbebc9bce4346770740091ab306effe338de7f85e271f48cbd08fdfe55a16 bytes 193279; manifest 255 files.
Summary table, verbatim from scripts/eng/summarize_ladder.py (printed by the stage):

| set | model | ctx | KV mi/ll | MI prefill t/s | LL prefill t/s | pf ratio [range] | pf overlap | MI decode t/s | LL decode t/s | dec ratio [range] | dec overlap | n mi/ll | VRAM MiB mi/ll | SM MHz mi/ll | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ladder | Llama-3.2-3B-Instruct-Q4_K_M | 4096 | f16/f16 | 1850.9 (1825.0-1875.0) | 2161.3 (2131.3-2187.1) | 0.86x [0.83-0.88] | no | 57.14 (56.69-59.31) | 63.71 (63.37-64.41) | 0.90x [0.88-0.94] | no | 5/5 | 2790/2800 | 1005/1065 | MI throttle: sw_power_cap; LL throttle: sw_power_cap |
| ladder | Llama-3.2-3B-Instruct-Q4_K_M | 16384 | f16/f16 | 1254.1 (1227.5-1265.9) | 1423.7 (1407.2-1440.9) | 0.88x [0.85-0.90] | no | 37.60 (35.70-39.70) | 46.38 (46.21-46.67) | 0.81x [0.76-0.86] | no | 5/5 | 4134/4156 | 1080/1005 | MI throttle: sw_power_cap; LL throttle: sw_power_cap |
| ladder | Llama-3.2-3B-Instruct-Q4_K_M | 32768 | f16/f16 | 899.7 (888.8-907.2) | 1012.2 (994.4-1021.7) | 0.89x [0.87-0.91] | no | 28.37 (28.11-28.74) | 30.19 (30.07-30.30) | 0.94x [0.93-0.96] | no | 5/5 | 5926/5964 | 1140/1005 | MI throttle: sw_power_cap; LL throttle: sw_power_cap |
| ladder | Llama-3.2-3B-Instruct-Q4_K_M | 65536 | f16/f16 | 570.1 (569.6-571.2) | 620.0 (619.3-623.3) | 0.92x [0.91-0.92] | no | 18.60 (18.46-18.70) | 22.20 (22.04-22.39) | 0.84x [0.82-0.85] | no | 5/5 | 9510/9580 | 1170/975 | MI throttle: sw_power_cap; LL throttle: sw_power_cap |
| ladder | Meta-Llama-3.1-8B-Instruct-Q4_K_M | 4096 | f16/f16 | 953.5 (934.4-968.6) | 1071.1 (1056.3-1086.8) | 0.89x [0.86-0.92] | no | 30.57 (29.87-31.97) | 30.19 (29.84-30.85) | 1.01x [0.97-1.07] | yes | 5/5 | 5704/5368 | 795/1110 | MI throttle: sw_power_cap; LL throttle: sw_power_cap |
| ladder | Meta-Llama-3.1-8B-Instruct-Q4_K_M | 16384 | f16/f16 | 700.7 (682.3-704.7) | 801.7 (776.2-803.0) | 0.87x [0.85-0.91] | no | 19.37 (19.34-20.24) | 21.43 (21.13-21.75) | 0.90x [0.89-0.96] | no | 5/5 | 7240/6916 | 990/1005 | MI throttle: sw_power_cap; LL throttle: sw_power_cap |
| ladder | Meta-Llama-3.1-8B-Instruct-Q4_K_M | 32768 | f16/f16 | 561.3 (560.5-564.0) | 627.4 (624.9-629.2) | 0.89x [0.89-0.90] | no | 16.00 (15.84-16.18) | 18.46 (18.05-18.74) | 0.87x [0.85-0.90] | no | 5/5 | 9288/8980 | 1005/1005 | MI throttle: sw_power_cap; LL throttle: sw_power_cap |
| ladder | Meta-Llama-3.1-8B-Instruct-Q4_K_M | 65536 | f16/f16 | 402.4 (402.2-402.6) | 430.2 (430.0-430.6) | 0.94x [0.93-0.94] | no | 11.85 (11.82-11.89) | 14.18 (13.96-14.30) | 0.84x [0.83-0.85] | no | 5/5 | 13384/13108 | 1020/975 | MI throttle: sw_power_cap; LL throttle: sw_power_cap |

nsysll: llama.cpp 8B Q4_K_M ctx 32768 KV f16, decode kernel time per token by difference of 32 steps (n33 minus n1)
GPU kernel time per token: 43.913 ms -> 22.8 tok/s if back to back
groups: attention 10413.9 us (64 launches, 23.7%); GEMV 31588.6 us (193, 71.9%); total 43912.8
(MiniInfer, cell A nsys, same model/ctx/KV: attention 19294.3 us, GEMV 38592.2 us, total 59596.9 us)
