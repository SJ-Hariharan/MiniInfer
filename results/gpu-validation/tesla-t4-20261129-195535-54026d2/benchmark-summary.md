# MiniInfer CUDA validation: FAIL (Kaggle committed run, Tesla T4, 2026-11-29 19:55 UTC, commit 54026d2)

Transcribed from the saved notebook output (Kaggle version log, "ran in 4585.2 s"). Same GPU,
driver 580.178.04, CUDA 13.0 as the first run.

- `cargo build --release --locked --features kvcachex-cuda`: exit 0 in 526.2 s (link fix works).
- `cargo test ... --no-run`: exit 0 in 419.2 s (all test binaries, including tests/cuda.rs).
- `cargo test ... --test cuda -- --test-threads=1 --nocapture` (Q8 mode) did not finish within its
  3600 s timeout. No test result was printed before the timeout.
- The script's timeout handler then crashed (`TypeError: can't concat str to bytes`), so the
  captured output was lost and no STATUS line was printed. Fixed afterwards: output is streamed
  to the log while a step runs, each CUDA test runs alone with a 900 s timeout, and a timeout is
  reported as FAIL with the test's name.

Interpretation: at least one CUDA test hangs or runs far slower than expected on the T4. Which
one is not known from this run. No CUDA correctness or inference result exists yet.

STATUS: FAIL
