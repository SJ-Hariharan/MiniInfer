# Cache reuse in llama.cpp on CPUs, and the same checks on MiniInfer (24 December 2026)

llama.cpp 06a0bf6 everywhere, CPU backend. The study that explains these files: [`studies/llama-cpp-cpu-reuse/`](../../../studies/llama-cpp-cpu-reuse/README.md).
Machine for `m1_*`: Apple M1, 8 GB, macOS 15.5, Release build without Metal, BLAS and Accelerate, 4 threads. Models: SmolLM2-360M Q8_0, Llama-3.2-1B Q8_0, Llama-3.2-3B Q4_K_M.

| file | what | command |
|---|---|---|
| `m1_smollm2_q8.jsonl` | main table | `run.py main` |
| `m1_smollm2_q8_more.jsonl` | 256 against 257 tokens, threads, every path, other settings, one path off at a time | `run.py sets edge "every path" weights switches` |
| `m1_smollm2_q8_switches.jsonl` | the switches again, with `llamafile_sgemm` and the two-row product | `run.py sets switches` |
| `m1_smollm2_q8_noflash.jsonl` | `-fa off` on every path | `run.py sets "no flash"` |
| `m1_smollm2_q8_2100.jsonl` | `-ub 60 -kvu` with 2100 tokens | `run.py sets "every path" --tokens 2100` |
| `m1_llama1b_q8.jsonl` | main table and every path, Llama-3.2-1B | |
| `m1_llama3b_q4km.jsonl` | main table (300 tokens) and other settings, Llama-3.2-3B Q4_K_M | |
| `m1_smollm2_q8_speed.jsonl` | what the main settings cost, and MiniInfer in the same rotation. **Noisy:** the laptop slowed down in rounds 3 to 5, so read the ranges, not only the medians | `run.py speed 'default server' ... --tokens 1024 --rounds 5 --pause 20 --exact-bench ...` |
| `m1_smollm2_q8_speed_512.jsonl` | the front page's speeds: the demo's settings, and MiniInfer with its plain cache. 6 rounds, one run at a time, 30 seconds apart. The very first measurement (default server, 653 tokens/s) is an outlier; the other five are 1005 to 1018 | `run.py speed 'default server' ... --tokens 512 --rounds 6 --pause 30 --exact-bench ...` |
| `m1_smollm2_q8_speed_warm.jsonl` | **not usable:** a first speed run on a laptop still warm from hours of tests; the speed nearly doubled within the run | the same with every setting and `--pause 3` |
| `m1_smollm2_q8_gaps.jsonl`, `m1_llama3b_q4km_gaps.jsonl` | the clean setting of each model on every path, with uneven splits (added after a review) | `run.py sets gaps --label ...` |
| `m1_demo_3.txt` | the output of `./scripts/demo.sh`, 3 questions | `scripts/demo.sh` |
| `m1_demo_all.json` | 100 questions cold and after a cache hit: all answers | `scripts/demo.sh --all` (through `demo.py`) |
| `verify_reuse_m1/` | `mininfer verify-reuse` at 200, 600, 1100 and 2100 tokens | in `command.txt` |
| `judge/` | an external checker on llama-server and `mininfer serve`, x86 and Arm | [README](judge/README.md) |
| `hosted/`, `hosted-parts/` | the study on GitHub's x86 and Arm machines | [README](hosted/README.md), [README](hosted-parts/README.md) |

The correctness runs shared the machine with other programs; that changes their duration, not their results. MiniInfer's code (`src/`) was the same in all of them, commit 3e190c8.
