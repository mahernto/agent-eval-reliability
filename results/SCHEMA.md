# Results Directory & Artifact Schema

> **Note:** `results/` is intentionally empty of experimental outputs until pre-registered campaigns are executed. Preliminary smoke-study outputs live under `data/smoke-2026-12/`. Use `--out-dir /tmp/...` for `--dry-run` checks.

Each single-task rollout produces one run directory with the following structure:

```text
<run_id>/
├── prompt.txt            # Exact prompt sent to the coding agent (problem_statement only)
├── trajectory.jsonl      # Raw newline-delimited JSON event stream from OpenCode
├── model.patch           # Extracted `git diff HEAD --text` patch (incl. untracked new source files via `git add -N`)
├── git_status.txt        # Post-run `git status --porcelain` before diff capture
├── predictions.json      # SWE-bench-Live evaluator input: {instance_id: {model_patch: ...}}
├── metadata.json         # Pinned versions, image_digest, git_scrub counts, raw & semantic patch SHA-256
├── test_result.json      # Official verdict + differential full-repo test suite verdict & new_regressions
├── cost.json             # Tokens (in/cache_read/cache_write/out/reasoning), tool errors, policy_violations, USD
└── judge_result.json     # Test-blind, three-axis LLM-as-a-judge verdict (when run)
```

## Summary Row Schema (`summary.jsonl` / `summary.csv`)
| Field | Type | Description |
| :--- | :--- | :--- |
| `run_dir` | `str` | Unique identifier (`<instance_id>__<model>__r<repeat>__<ts>`) |
| `timestamp_utc` | `str` | ISO-8601 UTC start/completion timestamp (drift auditing) |
| `instance_id` | `str` | SWE-bench-Live task identifier |
| `repo` | `str` | Source GitHub repository (cluster key for CR1 & cluster bootstrap) |
| `model` | `str` | Exact model identifier (`provider/model`) |
| `provider` | `str` | Served upstream provider (when reported, e.g., OpenRouter) |
| `repeat_idx` | `int` | Independent rollout index (`0..K-1`) |
| `git_scrubbed` | `bool \| null` | `true` if ephemeral container `.git` passed zero-future-commits check |
| `pre_scrub_future_commits` | `int \| null` | Count of future commits found in the raw image before scrubbing |
| `compliant` | `bool` | `true` if trajectory scanner found zero sandbox/policy violations |
| `policy_violations_count` | `int` | Count of hard violations (`web_tool`, `git_network`, `external_http_fetch`, `git_internal_read`, or any git probe on an un-scrubbed container) |
| `git_history_audit_count` | `int` | Count of neutralized git ref probes (`--all`, etc.) and pre-`HEAD` ancestor `git show <sha>` calls logged on scrubbed containers |
| `resolved` | `bool` | Official `SWE-bench-Live` test verdict |
| `full_repo_ran` | `bool` | Whether the full repository test suite ran |
| `full_repo_passed` | `bool \| null` | Differential full-repo pass (zero new regressions vs cached gold baseline) |
| `full_repo_new_regressions` | `int` | Count of non-F2P tests passing on gold and no longer passing (`FAILED`/`ERROR`/`SKIPPED`/missing) on agent |
| `full_repo_p2p_regressions` | `int` | Count of `PASS_TO_PASS` regressions against cached gold baseline |
| `full_repo_out_of_pr_regressions` | `int` | Count of out-of-PR (`gold_pass - (F2P ∪ P2P)`) regressions |
| `full_repo_out_of_pr_checked` | `int \| null` | Number of out-of-PR tests actually checked (`0` means vacuous) |
| `full_repo_out_of_pr_applicable` | `bool \| null` | `true` iff `full_repo_out_of_pr_checked > 0` |
| `agent_touched_test_files` | `int` | Count of test files (or `test_patch`-targeted files) modified by the agent patch |
| `agent_wall_sec` | `float` | Wall-clock runtime of the agent execution (seconds) |
| `eval_wall_sec` | `float` | Wall-clock runtime of the official test evaluation (seconds) |
| `timed_out` | `bool` | Whether agent hit `timeout_sec` |
| `tokens_are_lower_bound` | `bool` | `true` on timed-out runs where in-flight step tokens may be truncated |
| `num_steps` | `int` | Count of `step_finish` LLM turns |
| `steps_after_last_edit` | `int \| null` | Post-fix completed steps strictly after the last non-error edit tool call |
| `num_tool_calls` | `int` | Total tool invocations recorded in `trajectory.jsonl` |
| `num_tool_errors` | `int` | Tool calls returning `state.status == "error"` |
| `unknown_tool_errors` | `int` | Hallucinated/unavailable tool errors (e.g., `finish`) |
| `tokens_input` | `int` | Uncached prompt tokens |
| `tokens_cache_read` | `int` | Prompt-cached input tokens |
| `tokens_cache_write` | `int` | Prompt-cache write tokens |
| `cache_hit_pct` | `float` | `100 * tokens_cache_read / (input + cache_read + cache_write)` |
| `tokens_output` | `int` | Completion tokens |
| `tokens_reasoning` | `int` | Reasoning/thinking tokens |
| `tokens_total` | `int` | Sum of input, cache-read, cache-write, output, and reasoning tokens |
| `reported_cost_usd` | `float` | Provider-reported USD cost |
| `estimated_cost_usd` | `float` | Estimated USD cost under configured pricing tier |
| `patch_chars` | `int \| null` | Character length of `model.patch` |
| `semantic_patch_sha256` | `str` | Canonicalized diff hash for unique-patch deduplication |
| `dry_run` | `bool` | `true` if generated in mock/dry-run mode |
