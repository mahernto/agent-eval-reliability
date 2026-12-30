# Agent Eval Reliability

Code and analysis scripts for my MSc thesis at Universidad Carlos III de Madrid (UC3M), supervised by Prof. Boni García: measuring run-to-run variability, test-oracle validity, and evaluation cost in coding-agent benchmarks.

**Version:** `0.1.0` (work in progress). `protocol/protocol-v0.md` and `rubric/judge-rubric-v0.md` are drafts that will be frozen and tagged before the main experiments. `scripts/run_judge.py` is currently unit-tested and dry-run verified only, pending human-labeled calibration data.

## Research Questions

- **RQ1 (Variability):** How much do resolve rates fluctuate across repeated runs of the same agent on the same tasks, and what `(n, K)` allocation provides useful statistical power?
- **RQ2 (Validity):** How often do weak tests accept faulty or partial patches, or over-specified tests reject valid ones, and how well do test-blind LLM judges agree with human audit?
- **RQ3 (Cost):** What are the real token, API, compute, and human-annotation costs of reliable evaluation, and which cheaper protocols preserve most of that signal?

## What This Repo Includes

A Docker + `OpenCode` evaluation harness built for `SWE-bench-Live` (with `nebius/SWE-rebench-leaderboard` also under consideration for 2026 post-cutoff Python tasks), plus a differential full-repo test runner, a test-blind LLM-as-a-judge prototype, and a pure-stdlib statistical analysis script.

## Preliminary Smoke Study

To validate the harness before running a pilot, I ran a `4 tasks x 3 repeats` (`12` rollouts) smoke test with `opencode/nemotron-3.5-lightning-free` (`OpenCode v2.6.7`). It is strictly a pipeline check, not a benchmark result. It surfaced four practical issues now handled in code:

- Future commits left inside `.git` history of container images (requiring packfile scrubbing before each rollout).
- Both weak and over-specified test cases affecting official pass/fail verdicts.
- Full-repo grading pitfalls (pre-existing container failures, agent edits to test files, and truncated upstream `PASS_TO_PASS` metadata).
- Spurious `finish` tool calls reduced by prompt instructions, plus patch-hash deduplication to avoid re-judging identical diffs.

Full write-up, tables, and limitations are in [`docs/smoke-study-2026-12.md`](docs/smoke-study-2026-12.md); compact artifacts live under [`data/smoke-2026-12/`](data/smoke-2026-12/README.md).

## Layout

```text
agent-eval-reliability/
├── protocol/protocol-v0.md     # Draft experimental protocol
├── rubric/judge-rubric-v0.md   # Draft three-axis rubric for human and LLM grading
├── prompts/                    # Operational LLM judge prompt (kept separate from rubric notes)
├── scripts/                    # Task screening, Docker runner, tests, cost/compliance, judge, stats
├── configs/                    # Example config and 2025 candidate task screening manifest
├── docs/                       # Smoke-study report and related work notes
├── data/smoke-2026-12/         # Compact artifacts from the 4x3 smoke study
├── tests/                      # Stdlib unit tests (run in GitHub Actions)
└── results/                    # Empty until pre-registered experiments run
```

## Quickstart

No Docker or API keys are needed to run the checks and reproduce the smoke-study summary:

```bash
pip install -e .
make test           # Unit tests
make dry-run        # Docker-free single-task dry run
make analyze-smoke  # Reproduce stats from data/smoke-2026-12/sanitized_4x3
make ppi-demo       # Synthetic stdout-only PPI++ self-test
```

For real containerized runs on Linux/WSL2 with Docker and `OpenCode`, use `scripts/run_batch.py` with [`configs/example_config.yaml`](configs/example_config.yaml). Output schema details are documented in [`results/SCHEMA.md`](results/SCHEMA.md).

## Component Status

- **Verified (Docker + unit tests):** task screening, single/batch execution with `.git` scrubbing, patch deduplication, differential full-repo test grading, cost/compliance logging, and statistical analysis.
- **Prototype (unit tests + dry-run only):** `scripts/run_judge.py` (test-blind, cross-family LLM judge; live calibration awaits human-labeled pilot patches).
