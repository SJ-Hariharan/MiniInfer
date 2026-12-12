# Kaggle CPU session c2b (2026-12-12): the x86 AVX2 kernel on real hardware (E41)

- Notebook: Kaggle, CPU (no accelerator): 4 vCPUs, Intel Xeon @ 2.20 GHz, family 6 model 79 (Broadwell),
  AVX2 + FMA, no AVX-VNNI / AVX-512 (`c2b/env.log`), 31 GB RAM, so `MININFER_CPU_Q8_GEMM=prefill` (the
  default) engages the E41 kernel. Started from the notebook console as a detached background process:
  `git checkout 41df2485da47866426d3be34c24c57e772cce0f9 && MEMAB_ROUNDS=2 MEMAB_CTX=128,512,2048 MEMAB_ARMS='candle=MININFER_CPU_Q8_GEMM=off default= all=MININFER_CPU_Q8_GEMM=all' bash scripts/kaggle/cpu_session.sh --stages env,setup,build,test,memab,llamacpp,kvx --kvx-ref main --out /kaggle/working/c2b`
- Commits under test: MiniInfer `41df248` (`dirty=0`, `c2b/env.log`; source identical to `6945525` +
  test fix `f602cdc`), KVCacheX `main` = `f5d4523` (`c2b/kvx.log`), llama.cpp `509468d` (b12918,
  `c2b/llamacpp.log`), the same llama.cpp build as c1, s18 and s19.
- **A first attempt (c2) was lost.** It ran at `6945525` in an earlier session of the same notebook; its
  test stage failed one kernel test under `CANDLE_DEQUANTIZE_ALL=1` (the test built its Candle reference
  with `QMatMul::from_qtensor`, which dequantizes in that mode, so the kernel never ran; fixed in
  `f602cdc`), and the session was then stopped by Kaggle's idle timeout before its files were copied.
  Nothing from c2 is used in any document; c2b is a full re-run from scratch.
- Every stage exited 0 (`c2b/*.status`): build 761 s, setup 34 s, test 990 s, memab 4908 s,
  llamacpp 1687 s, kvx 373 s. Tests: 200 passed, 0 failed over both numeric modes
  (`CANDLE_DEQUANTIZE_ALL=0` and `=1`), 0 ignored, including `tests/cpu_q8.rs` 4/4 with the AVX2 kernel
  engaged and `matches_candle_quantized_llama_reference` (unchanged 1e-4 bound; it measured 0.88 under
  Rosetta, see E41) with real models.
  The kvx stage is KVCacheX's CPU test suite (204 passed, 0 failed) plus a reduced
  `kvx report` (synthetic scheduler simulation, labelled REDUCED in `c2b/kvx_report/REPORT.md`).
- Arms in `memab` (2 interleaved rounds per context, one process per run): `candle` = kernel off
  (Candle 0.11.1's `k_quants::matmul` fallback), `default` = kernel for prefill only, `all` = kernel
  for prefill and decode. fair_bench ran with the default (environment unset); these records predate the
  `cpu_q8_gemm` field in bench `settings`, so the mode is recorded only in the launch command above.
- Transfer: on Kaggle, `sha256sum` of every file in `c2b/` was written to `c2b/ALLFILES.SHA256SUMS`
  (117 files), then `tar cJf c2b.tar.xz c2b` (nothing excluded), sha256 printed there
  (`072315ae8e344e8f323e9640ad2ca08493be7b0d7ba888dcc38796a60e8e9ec0`, 46,116 bytes), printed as base64
  in the notebook console, read back as page text and decoded here. `shasum -a 256 c2b.tar.xz` here gives
  the same digest, and all 117 files match `c2b/ALLFILES.SHA256SUMS`. Nothing was transcribed by hand.
  `c2b.SHA256SUMS` lists every file as unpacked here.
- Summaries: `c2b/memab.log` (kernel A/B, both models; ratio tables against `candle`) and
  `c2b/fair_bench/fair_20261212T093303Z/summary.md` (MiniInfer vs llama.cpp, SmolLM2-360M Q8_0).
- Cross-session caveat: with the kernel off, MiniInfer ran 1.2–1.4× faster here than in c1 on the same
  instance type (SmolLM2 512 tokens: 33.0 / 20.4 vs 24.4 / 17.2 tok/s prefill / decode), although that
  path is Candle's and unchanged since c1; llama.cpp's prefill was 1.17× faster here as well. Only the
  paired in-session A/B isolates the kernel.
