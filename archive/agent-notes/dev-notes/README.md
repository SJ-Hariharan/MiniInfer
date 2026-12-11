# Development notes (historical)

Process documents kept for the record. They are not needed to use, build or evaluate MiniInfer,
and some statements in them are out of date (for example, they predate Windows support, the
second validated model and the `#[ignore]`d model tests). The maintained documents are in
[`docs/`](../../../docs/): architecture, platform support, model support, benchmark methodology, the
experiment log and known limitations.

| file | what it was |
|---|---|
| MINIINFER_INITIAL_AUDIT.md | audit of the repository before the KVCacheX integration |
| MINIINFER_IMPLEMENTATION_REPORT.md | report of the KVCacheX integration and batched decode work |
| implementation-plan.md | original plan and roadmap |
| research-audit.md, research-papers.md, competitor-analysis.md, research-notes-discussions.md | background reading and design research |
| benchmarking-with-friends.md, findings-template.md, cross-hardware.md | the earlier consent-based cross-machine benchmark (`scripts/cross_hardware_bench.sh`, Bash only); for new runs use `scripts/fair_bench.py` |
