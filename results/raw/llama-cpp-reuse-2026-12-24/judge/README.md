# llm-cachecheck on llama-server and MiniInfer (24 December 2026)

[llm-cachecheck](https://pypi.org/project/llm-cachecheck/) 0.12.0, unmodified, on 100 fixed two-turn conversations
([conversations.jsonl](../../../../studies/llama-cpp-cpu-reuse/judge/conversations.jsonl), committed in 3e190c8 before the first run). It asks the second question once with the first turn in the
cache and once from scratch, and compares the answers. SmolLM2-360M Q8_0, greedy, up to 128 tokens, 4 threads, `f16` K/V, one request at a time.

Command: `studies/llama-cpp-cpu-reuse/judge/run.sh ARM OUT.json`. Workflow `judge.yml`,
[run 51623723154](https://github.com/SJ-Hariharan/MiniInfer/actions/runs/51623723154), MiniInfer c16b011, llama.cpp 06a0bf6 built on each machine.

| arm | flags | x86: changed | Arm: changed |
|---|---|---|---|
| `llama-default` | `-np 1 -kvu`: one slot with the cache layout that llama-server uses without `-np` | **89 of 100** | **85 of 99** |
| `llama-np1` | `-np 1` | **88 of 100** | **85 of 99** |
| `llama-ub60` | `-np 1 -kvu -ub 60` | 0 of 100 | 0 of 99 |
| `mininfer` | `mininfer serve` | 0 of 100 | 0 of 100 |

- "Changed" means that the text of an answer differs. It does not mean that it got worse.
- On Arm, conversation 1 is inconclusive in the three llama.cpp arms: the cache covered 139 tokens, and the checker wanted about 166.
- Every hit covered at least 44 tokens (median 168), and no recomputation used the cache.
- Each arm ran on its own hosted machine, and GitHub gave the x86 arms different AMD CPUs (`lscpu.txt`): EPYC 7763 for `llama-default`, 9V74 for `llama-np1`, 9V45 for the other two. So nothing here compares speed, and on x86 the CPU changed together with the flags. All
  Arm arms ran on a Neoverse N2, which makes that the cleaner comparison.
- The rate depends on the model and the text. 360M is a small model, whose most likely tokens are often close to each other.
