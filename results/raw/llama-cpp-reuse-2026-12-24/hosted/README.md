# The llama.cpp study on GitHub's hosted CPUs (24 December 2026)

Workflow `study.yml` at eddc1a6, [run 51621558509](https://github.com/SJ-Hariharan/MiniInfer/actions/runs/51621558509), llama.cpp 06a0bf6 built on each machine (native, CPU only; the flags are in the
first line of each file). 4 hardware threads. Print the tables with `python3 studies/llama-cpp-cpu-reuse/run.py table FILE`.

| folder | CPU |
|---|---|
| `study-ubuntu-24.04-arm` | Arm Neoverse V3 (i8mm, SVE2) |
| `study-ubuntu-latest` | Intel Xeon 6975P-C (AVX-512, VNNI, AMX) |

- `smollm2_q8.jsonl`: the main table. `smollm2_q8_more.jsonl`: other settings, and one path switched off at a time. `llama3b_q4km.jsonl`: Llama-3.2-3B Q4_K_M, 300 tokens. `*_speed.jsonl`: what each setting costs.
- `arm_sve.jsonl`: `llama-bench`, SmolLM2, flash attention, 4 threads, 3 alternating rounds of a fresh native build (`build`) and one without SVE (`build-neon`,
  `-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+i8mm+fp16`).

## Reading prompts on the Neoverse V3, tokens per second (median of 3)

| build | 512 tokens | 2048 tokens |
|---|---|---|
| native | 287 | 112 |
| without SVE | 600 | 398 |

With `f32` K/V the numbers are the same within 1%. The two builds differ in more than SVE (the native one also has SVE2, bf16 and others), so this shows that the native build is slow here, not
which kernel is. MiniInfer was not timed in this run.
