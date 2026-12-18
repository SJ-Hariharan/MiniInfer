s27 cell C, first pass (Colab T4, b5d01e0): stage int8ladder exit 0 after 6008 s.
Command: WORK=/content/w SESSION_BUDGET=36000 LADDER_MODELS=8b LADDER_CTX="32768 65536 131072" REPS=5 REPS_OVERRIDE="131072:3"
bash scripts/kaggle/gpu_session.sh --stages int8ladder --out /content/s27c
EXPORT sha256 8571def23cddc428f293f75f93cdba8ba5c0fddde59cbb98470fdae8b10c733c bytes 140576
Summary, verbatim (MiniInfer KV int8-absmax-token-head; llama.cpp KV q8_0, -fa 1: nearest format, not identical):

| set | model | ctx | KV mi/ll | MI prefill t/s | LL prefill t/s | pf ratio [range] | pf overlap | MI decode t/s | LL decode t/s | dec ratio [range] | dec overlap | n mi/ll | VRAM MiB mi/ll | SM MHz mi/ll | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| int8ladder | Meta-Llama-3.1-8B-Instruct-Q4_K_M | 32768 | int8/q8_0 | 544.9 (541.9-565.7) | 607.1 (604.5-609.9) | 0.90x [0.89-0.94] | no | 17.68 (17.52-17.80) | 10.91 (10.76-11.10) | 1.62x [1.58-1.65] | no | 5/5 | 7304/7046 | 1035/1005 | MI throttle: sw_power_cap; LL throttle: sw_power_cap; KV differs (int8 vs q8_0): nearest-format |
| int8ladder | Meta-Llama-3.1-8B-Instruct-Q4_K_M | 65536 | int8/q8_0 | 384.9 (384.5-385.2) | 416.7 (416.2-417.4) | 0.92x [0.92-0.93] | no | 13.39 (13.36-13.46) | 6.26 (6.04-6.33) | 2.14x [2.11-2.23] | no | 5/5 | 9416/9268 | 1035/975 | MI throttle: sw_power_cap; LL throttle: sw_power_cap; KV differs (int8 vs q8_0): nearest-format |
| int8ladder | Meta-Llama-3.1-8B-Instruct-Q4_K_M | 131072 | int8/q8_0 | FAIL exit 1: exceeds --max-ctx 131072 | 245.8 (245.8-246.4) |  |  |  | 3.10 (2.99-3.23) |  |  | -/3 | 4882/13922 | 585/930 | LL n=3<5: not primary; LL throttle: sw_power_cap |

128K MiniInfer failure: harness bug, not an engine failure. The harness gave prompt 131040 (ctx - GEN) and
MiniInfer --gen-tokens 33 (GEN + 1), and 131040 + 33 > --max-ctx 131072, so the bench refused before running.
Fixed in 1c74950 (both engines get ctx - GEN - 1 = 131039). The first-pass 128K files (both engines) were moved
to /content/s27c/aside_128k_offbyone and the 128K point rerun for both engines at 131039 (second pass, same cell).

Second pass (1c74950): stage int8ladder exit 0 after 5038 s (32K/64K skipped as done; 128K rerun for both engines, prompt 131039).
EXPORT sha256 f516afbd7073295de4cf8aa9f14fc0393bb617746335757d3a2d601f0f159f33 bytes 243735
| int8ladder | Meta-Llama-3.1-8B-Instruct-Q4_K_M | 131072 | int8/q8_0 | 241.7 (241.6-241.7) | 245.9 (245.1-246.5) | 0.98x [0.98-0.99] | no | 8.99 (8.98-9.03) | 3.10 (2.99-3.21) | 2.90x [2.80-3.02] | no | 3/3 | 13608/13922 | 1050/930 | MI n=3<5: not primary; MI throttle: sw_power_cap; LL n=3<5: not primary; LL throttle: sw_power_cap; KV differs (int8 vs q8_0): nearest-format |
Note: SM clock medians differ at 128K (MiniInfer 1050 MHz, llama.cpp 930 MHz); decode at this depth is KV-read bound,
so the clock gap cannot explain a 2.9x difference, but it is recorded. n=3 per engine: supporting, not primary.
