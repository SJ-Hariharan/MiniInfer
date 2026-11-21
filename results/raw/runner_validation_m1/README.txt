MiniInfer cross-hardware benchmark
==================================
Result id:        darwin-arm64-20261121T153915Z
Started (UTC):    20261121T153915Z
MiniInfer commit: 820663c
Model:            models/smollm2-360m-instruct-q8_0.gguf, sha256 48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201 (expected value verified)
Settings:         prompt tokens 128,512,1024, generate 64 tokens, runs 5, warmup 1,
                  max context 2048, cooldown 20s between engines
Threads:          default for each tool
Steps run:        mininfer_cpu mininfer_metal llamacpp_cpu llamacpp_metal
Failed steps:     0 (see failures.txt and logs/)

Files
  host.json         host and build metadata (no hostname, no username)
  cpu.json          mininfer, CPU backend
  metal.json        mininfer, Metal backend (macOS arm64 only)
  cuda.json         mininfer, CUDA backend (EXPERIMENTAL, untested)
  llamacpp_*.json   llama-bench, CPU (-ngl 0 -dev none) and GPU (-ngl 99), if llama-bench was on PATH
                    llama-bench's own build may be CPU-only; check its backend field before comparing
  logs/             build and run output; failures.txt lists steps that did not finish

Nothing in this directory has been uploaded. Review every file before sharing it.
