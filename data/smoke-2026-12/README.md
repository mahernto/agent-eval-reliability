# Smoke-Study Artifacts (`2026-12`)

Compact outputs from the preliminary `4 tasks x 3 repeats` pipeline check (`opencode/nemotron-3.5-lightning-free`, `OpenCode v2.6.7`, Docker/WSL2). Stored under `data/` rather than `results/` (reserved for pre-registered runs). Bulky raw `trajectory.jsonl` streams are excluded from git; `metadata.json`, `model.patch`, `git_status.txt`, `prompt.txt`, `test_result.json`, `cost.json`, and `summary.csv`/`.jsonl` are included.

For findings, per-task breakdowns, and limitations, see [`docs/smoke-study-2026-12.md`](../../docs/smoke-study-2026-12.md).

## Contents

- `sanitized_4x3/`: 12 rollouts from the wave-interleaved (`--seed 42`), post-scrub (`600s` timeout, 6-rule prompt) batch run on `2026-12-29`, re-graded with `test_patch` file resets, truncated HF `PASS_TO_PASS` prefix matching, and scrub-aware `git_history_audit` logging.
- `pre_scrub_splash324_leak_case/`: 3 un-scrubbed `300s` rollouts of `scrapy-plugins__scrapy-splash-324` (`2026-12-28`), preserved as evidence of future-commit access (`r1` ran `git log --all` and `git show ce4ae95`).
- `sanitized_4x3_report.md` / `sanitized_4x3_report.json`: Direct output from `scripts/analyze_results.py`.

## Reproduce the Report

```bash
python scripts/analyze_results.py --runs-dir data/smoke-2026-12/sanitized_4x3
```
