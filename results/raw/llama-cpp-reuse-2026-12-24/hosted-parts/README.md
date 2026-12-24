# The llama.cpp study as parallel jobs on GitHub's hosted CPUs (24 December 2026)

Same workflow, code and llama.cpp commit (06a0bf6) as in [`../hosted/`](../hosted/README.md), split into jobs, each on its own machine. The first line of every `.jsonl` file names the CPU.

- `ubuntu-*`: [run 51630510677](https://github.com/SJ-Hariharan/MiniInfer/actions/runs/51630510677), MiniInfer 4817a22.
- `two-rows-*`: [run 51633723063](https://github.com/SJ-Hariharan/MiniInfer/actions/runs/51633723063), which adds the switch for Arm's two-row product (P32, P33 in `PREDICTIONS.md`). MiniInfer 5fae4d2.
- `gaps-*`: [run 51647427402](https://github.com/SJ-Hariharan/MiniInfer/actions/runs/51647427402), MiniInfer 37649ea: every path for the settings that were clean, with uneven splits (P34 to P36).

Print a table with `python3 studies/llama-cpp-cpu-reuse/run.py table FILE`. In rows of the patched build, the last column cannot show what is switched off; read the label.
Compare speed only within one file. On the Neoverse machines the native build of llama.cpp is slow (see `../hosted/README.md`), so its speed ratios may not hold for other builds.
