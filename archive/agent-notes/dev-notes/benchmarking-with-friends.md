# Benchmarking MiniInfer on your machine

Thank you for helping. MiniInfer is a small Rust/Candle inference runtime for one small model
on consumer hardware. So far it has been measured on **one Apple M1 (8 GB)** only. Results from
other machines are the one roadmap item that cannot be done without help
([implementation plan](implementation-plan.md), item 5).

You run one script on your own machine. It writes result files into a local folder. You review
them, and then you decide whether to send them. Nothing is published, and no one sees your
results unless you send them.

## What is supported

| platform | MiniInfer backend | status |
|---|---|---|
| macOS, Apple Silicon | CPU | **verified** (M1, tests and benchmarks) |
| macOS, Apple Silicon | Metal (GPU) | **verified** (M1, tests and benchmarks) |
| Linux x86_64 / aarch64 | CPU | **expected to work, unvalidated**: Linux code paths exist, but MiniInfer has never been built or run on Linux. Your run would be the first check. |
| Linux + NVIDIA GPU | CUDA | **experimental, never built or run**. The script tries it only if `nvidia-smi` exists. Candle's CUDA build needs a working CUDA toolkit (`nvcc`), see [Candle's installation guide](https://github.com/huggingface/candle/blob/main/candle-book/src/guide/installation.md). Failures are recorded, not hidden. |
| macOS, Intel | CPU | untested. Candle's Metal backend is for macOS, but MiniInfer's Metal path has only been run on Apple Silicon. |
| Windows (native) | - | **not supported**: the scripts are Bash. |
| Windows + WSL2 | CPU | exploratory only: it would be the Linux CPU path, and it has not been tried. |

You do **not** need Ollama, LM Studio, vLLM or MLX. The optional comparison engine is
[llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-bench`, which reads the same model
file.

## What the script does

`scripts/cross_hardware_bench.sh`:

1. Prints what it will collect and the plan, then asks you to type `yes`. Anything else stops it,
   and nothing is written.
2. Checks for `cargo`, the model and the tokenizer, and verifies the model's SHA-256. It stops if
   any is missing or the hash differs. **It never downloads anything itself.**
3. Builds MiniInfer: CPU always; Metal on Apple Silicon; CUDA on Linux if `nvidia-smi` exists.
   `cargo` downloads missing dependencies from crates.io, and the pinned public
   [KVCacheX](https://github.com/SJ-Hariharan/KVCacheX) repository (about 0.4 MB), on first use.
   That download is cargo's, not the script's.
4. Runs, one at a time with a 20 s pause between them:
   - `mininfer bench` on each built backend;
   - `llama-bench` CPU (`-ngl 0 -dev none`) and GPU (`-ngl 99`), only if `llama-bench` is already
     on your `PATH`.

   Settings: prompts of 128, 512 and 1024 tokens; 64 generated tokens; 1 warm-up and 5 measured
   runs; greedy decoding.
5. Writes everything to `results/cross-hardware/<os>-<arch>-<UTC time>/` inside your clone. The
   repository's paths, your home directory and your short hostname are replaced by `<repo>`, `~`
   and `<host>` in every text file it wrote.

It does **not** install software, upload results, open network connections of its own, or send
anything.

**Resource use** (from the M1 runs; the whole script has not been timed end to end):
- disk: about 0.4 GB for the model, about 2 GB per build directory (CPU, and Metal on a Mac);
- RAM: up to about 1.2 GB for the CPU run, about 0.5 GB on Metal;
- time: the benchmark steps took 259 s on the M1 with builds already done (experiment log E18).
  The first build adds compile time on top (not timed on a fresh machine; typically several minutes).

Close heavy applications first, keep the laptop on power, and wait for any indexing or updates
to finish. Other load makes the numbers noisy.

## Setup (macOS or Linux)

Prerequisites: `git`, `curl`, and a Rust toolchain from [rustup](https://rustup.rs). The repository
pins Rust 1.99.1 in `rust-toolchain.toml`; rustup fetches it on the first `cargo` command.
Optional: `llama-bench` from llama.cpp on your `PATH` (for example Homebrew's `llama.cpp` on
macOS). Install these yourself; the script will not.

```bash
git clone https://github.com/SJ-Hariharan/MiniInfer.git
```

```bash
cd MiniInfer && mkdir -p models
```

Download the model and its tokenizer from the official SmolLM2 repositories on Hugging Face:

```bash
curl -L -o models/smollm2-360m-instruct-q8_0.gguf https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/main/smollm2-360m-instruct-q8_0.gguf
```

```bash
curl -L -o models/tokenizer.json https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/tokenizer.json
```

Check the model's hash (use `sha256sum` on Linux). It must print
`48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201`:

```bash
shasum -a 256 models/smollm2-360m-instruct-q8_0.gguf
```

Run the benchmark. It shows what it will collect and waits for you to type `yes`:

```bash
scripts/cross_hardware_bench.sh
```

`--yes` skips only that typed confirmation (the summary is still printed). Use it only if you have
already read the summary and agree.

## What is collected

Read the summary the script prints on your machine; it is the authoritative list. The script
was audited for this guide:

- `host.json`:
  - CPU model and core counts (performance/efficiency cores on Apple Silicon), RAM size, OS name
    and version, kernel release;
  - on macOS, the machine model identifier (for example `Mac14,2`) and GPU chipset/core count;
    on Linux, the GPU name, driver and memory from `nvidia-smi`;
  - `rustc`, `cargo` and `llama-bench` versions, the MiniInfer commit, the model SHA-256, and the
    settings.
- `cpu.json` / `metal.json` / `cuda.json` (from `mininfer bench`):
  - the same kind of host fields: OS, CPU name, core counts, memory, thread count, build features;
  - the model file name and hash, timings for every run, peak memory, and a Unix timestamp.
- `llamacpp_*.json` (from `llama-bench`): llama.cpp's own fields, including `cpu_info`,
  `gpu_info`, `backends`, `model_filename` (as given: `models/...`), `test_time`, KV type
  (`type_k`/`type_v`), `flash_attn` and per-run timings.
- `logs/`: build and run output, which contains file paths (scrubbed as described above).

Not collected: hostname, username, serial numbers, hardware UUIDs, IP or MAC addresses,
environment variables, or files outside the repository.

The scrubbing is a simple text replacement. It does not catch a different spelling of your
hostname, a username that appears in a path outside your home directory, or anything a tool
prints that the audit did not foresee. **Review the files before sending them.**

## Review, then send

Your results folder is `results/cross-hardware/<id>/`; the script prints its name at the end.

1. Open `README.txt`. It lists which steps ran and which failed.
2. Skim `host.json`, the `*.json` result files and `logs/` for anything you consider identifying.
   Searching helps: `grep -ri "yourname\|yourhostname" results/cross-hardware/`. You may delete
   or edit anything; if you do, say so in your findings.
3. Write a short findings document from [findings-template.md](findings-template.md).
4. Zip the folder together with the findings document, and send both to the project owner through
   a channel you already use with them (for example email or a direct message).

You do not need a GitHub account, and you don't need to open a pull request or commit
anything. The folder is git-ignored, so it won't be committed by accident. Nothing you send is
published without your explicit approval. If you prefer to share publicly, you can attach the
reviewed files to a GitHub issue yourself.

## Comparing MiniInfer and llama.cpp fairly

- **Same file:** both runtimes must read the same GGUF (check the SHA-256 above). `llama-bench`
  records `model_filename`. MiniInfer records the hash.
- **Same settings:** prompt lengths 128 / 512 / 1024, 64 generated tokens, same thread count. Set
  `THREADS=<n>` before the script to pin it for both. By default each tool chooses its own:
  MiniInfer uses the performance cores on Apple Silicon.
- **Prefill and decode separately:**
  - prefill = MiniInfer `prefill_tok_s` vs llama-bench `ppN` (depth 0);
  - decode = MiniInfer `decode_tok_s` after an N-token prompt vs llama-bench `tgG` at depth N
    (`-d N`; llama-bench describes `-d` as prefilling the KV cache with N tokens before the test).
- **Known differences** to mention, not to correct for:
  - llama.cpp defaults to an f16 KV cache and auto flash attention;
  - MiniInfer uses an f32 KV cache, Candle's fused SDPA kernels on Metal, and matmul attention on
    CPU;
  - llama-bench excludes tokenization and sampling. MiniInfer's decode rate includes sampling one
    token per step.
- **Noise:** run on an otherwise idle machine. If numbers look odd, a second run is more useful
  than a single surprising value.
- **Other machines:** compare MiniInfer with llama.cpp **on the same machine**. Results from
  different machines are separate hardware observations, not a ranking of machines or of the
  runtimes.

Optional quality check, about 1-5 minutes. This compares perplexity on a fixed text with
llama.cpp, using the method in [experiment log E17](../../../docs/experiment-log.md):

```bash
OUT=results/cross-hardware/perplexity scripts/eval_perplexity.sh
```

It runs after the benchmark has built MiniInfer, and uses `llama-perplexity` if it is on your
`PATH`. With `OUT` set as above, the output goes to a git-ignored folder; send it along with your
results if you like.

## Optional: a prompt for your coding agent

If you use a coding agent, you can paste this prompt. It keeps you in control:

```text
You are helping me (the owner of this computer) run the MiniInfer benchmark in this repository
and prepare a findings report for a friend. Rules:
- Do not push, publish, upload, email or otherwise transmit any file or result.
- Do not modify MiniInfer's source, scripts or configuration.
- Do not install software or download files unless I explicitly say yes to that specific item.
  You may tell me exactly what is missing and the command I would run.
- Do not run the benchmark until I explicitly ask you to run it. Then run
  scripts/cross_hardware_bench.sh in the foreground, and let me answer its consent prompt myself
  (do not pass --yes unless I tell you to).
Steps:
1. Read docs/benchmarking-with-friends.md. Check which prerequisites are present (git, cargo,
   rustup, curl, optional llama-bench) and tell me which platform row of the support table
   applies to my machine.
2. Check that models/smollm2-360m-instruct-q8_0.gguf and models/tokenizer.json exist and that the
   model's SHA-256 is 48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201. Report the
   result; if anything is missing, show me the download commands from the guide and wait.
3. When I ask, run the benchmark as described above.
4. Afterwards, inspect results/cross-hardware/<id>/ for my username, hostname, serial numbers,
   IP/MAC addresses or other personal data. Show me what you found and propose edits; change files
   only after I approve.
5. Fill in docs/findings-template.md as a new file outside the repository (or in the results
   folder), using only numbers that appear in the result files, with prefill and decode reported
   separately and failures listed. Then stop; I will send it myself.
```

## Questions or problems

If a build or step fails, the script keeps going where it can and records the failure in
`failures.txt` and `logs/`. Failures are useful findings too. Please send them, especially for
Linux and CUDA, which have never been tried.
