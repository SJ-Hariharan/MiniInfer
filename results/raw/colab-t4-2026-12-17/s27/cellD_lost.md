s27 cell D (Colab T4, 1c74950): sharedpfx (SHAREDPFX_MODEL=8b, ROUNDS=5) then repctx (8b, ROUNDS=5), --out /content/s27d.
Started 00:16:38 VM time. The cell log, last read about 3h50m in, showed shared-4 and shared-8 complete
(5 rounds x 6 arms each) and shared-16 at round 4. Some time after that the Colab runtime was reclaimed
(found 2026-12-18 17:42 IST: "Runtime disconnected", Manage sessions "No active sessions").
No sharedpfx values were extracted before the VM was lost; repctx never started. Nothing from cell D is
reported anywhere: the stage has to be rerun, writing each workload's results to durable storage as it finishes.
Lesson: a multi-hour stage on Colab must copy results off the VM per workload (or run as a Kaggle commit run,
whose outputs survive), not only at the end of the cell.
