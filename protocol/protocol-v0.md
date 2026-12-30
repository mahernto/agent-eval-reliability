# Experimental Protocol (Draft)

> Working draft updated after the December 2026 smoke test. The final version will be tagged and frozen in Git during the pre-registration step, before running the main experiment.

---

## 1. Task Selection, Contamination Control, and Sandbox Integrity
- **Source benchmark:** `SWE-bench-Live/SWE-bench-Live` (**`full` split** for the main experiment, with the exact Hugging Face `revision` commit SHA pinned in `tasks_manifest.jsonl`). Note that the cached `lite` split ends `2025-03`, which is not post-cutoff for 2026 models.
- **Post-cutoff filter:** Choose the two evaluated models first, record their documented training cutoffs, and restrict to `created_at >= max(cutoff_A, cutoff_B) + 30 days`. Where the pool is small, add a zero-execution memorization probe (issue text to predicted edited file/function) as a covariate.
- **Screening (`scripts/screen_tasks.py`):**
  1. **Compressed image size cap (`--max-image-gb 6.0`):** Reproducible Docker Hub v2 manifest check instead of bandwidth-dependent pull timeouts.
  2. **Future `.git` history scrubbing:** All 13 tested `SWE-bench-Live` candidate images contained `2` to `106` future commits reachable via `origin/*` refs/tags (exploited in `scrapy-splash-324 r1`). Every agent container runs `SCRUB_GIT_BASH` (`git remote remove`, delete non-HEAD refs and post-HEAD tags, `git repack -a -d`, `git prune --expire=now`) and asserts `git rev-list --all --not HEAD --count == 0`, while keeping ancestor tags for `setuptools-scm`.
  3. **Solution-leakage heuristic (`SWE-Bench+`):** Flag diff blocks, unified hunks, PR/commit URLs, and verbatim overlap with gold `+` lines.
  4. **Gold baseline & planned sanity checks:** `screen_tasks.py` currently runs the gold patch against the full test suite and logs full pytest counts and failing node IDs. Planned additions for the main-experiment screening pass: verify `empty_patch` fails `FAIL_TO_PASS`, run `gold x 3` to catch flaky tests, and cache the gold full-repo status map $S_{\text{gold}}$ for differential regression grading (already supported inside `run_tests.py`).
- **Stratified, cluster-capped sampling:** Seeded draw across difficulty tiers (`1f`, `2f`, `3+f`), capped at `<= 3` tasks per repository (target $G \ge 35\text{–}40$ repo clusters), reporting a CONSORT attrition table.

## 2. Agent Configurations, Isolation, and Scheduling
- **Fixed scaffold:** `OpenCode` (exact version pinned inside container; `webfetch`, `websearch`, and `question` denied via `OPENCODE_CONFIG_CONTENT`; `--cpus 2 --memory 6g`; UUID container names).
- **Model pair:** Two models representing a realistic upgrade or tier trade-off (e.g., `vX` vs. `vX.1` or `standard` vs. `mini`), with pinned upstream provider (`allow_fallbacks: false` on OpenRouter) and realistic decoding defaults (do not lower `temperature=0` purely to suppress variance; Miller 2024 Sec. 3.3).
- **Wave-interleaved randomization (`scripts/run_batch.py`):** Shuffle all `(instance_id, model)` pairs within each repeat wave `r=0..K-1` to decouple temporal drift and avoid back-to-back cross-run KV-cache inflation.
- **Timeout and diff capture:** Default `timeout_sec = 600`; stop lingering in-container `opencode` processes before running `git add -N . && git diff HEAD --text` (captures untracked new source files; sets `tokens_are_lower_bound = true` on truncated runs).
- **Infra failure policy:** HTTP 429/502, Docker pull errors, or missing `results.json` are retried and logged as infra failures, never scored as `0`.

## 3. Target Nested Design (Subject to Pilot Estimates)
At `n=50`, `MDE ≈ ±13–20 pp` (coarse for 2–5 pp leaderboard gaps). For a similar rollout budget (`576` vs. `500`), the plan targets a nested design (finalized after the pilot):
- **Breadth tier:** `n = 80` tasks ($\ge 40$ repos) $\times 2$ models $\times K = 3$ (`480` rollouts) to reduce $\omega^2/n$ and stabilize CR1/cluster-bootstrap inference.
- **Depth tier:** `12` stratified tasks $\times 2$ models $\times +4$ extra runs (`K = 7` total, `+96` rollouts) for `pass@k` / `pass^k` curves and $\hat{\sigma}_i^2$ estimates.

## 4. Multi-Grader Validity Pipeline
Rollouts are grouped by `(instance_id, semantic_patch_sha256)` (`save_trajectory.py`) so downstream graders run once per unique semantic patch class:
1. **Official + differential full-repo tests (`run_tests.py`):** Strips `--maxfail=1`/`-x`, sets `LC_ALL=C.UTF-8`, runs on both passing and failing patches, and flags out-of-PR regressions differentially against cached $S_{\text{gold}}$.
2. **Differential executable tests (`PatchDiff`-lite):** On divergent official-passing classes, write and run targeted pytest checks separating agent and gold behavior.
3. **Test-blind, cross-family reference-guided LLM judge (`run_judge.py`):** Uses `prompts/judge_prompt_v1.md` (blind to automated test verdicts by default to avoid anchoring; `--include-test-outcomes` is reserved for anchoring ablations). Enforces cross-family checks against all evaluated models. Two judge tiers (frontier vs. budget) test cheaper-judge trade-offs.
4. **Blinded dual-annotated human audit:** Stratified sample with known inclusion probabilities $\pi_h$ across pass, fail, and unstable tasks; target `60–80` unique patch classes independently double-annotated (with advisor adjudication), blinded to model, test verdicts, and judge verdicts. Calibrate `rubric-v1` on a pilot dev split; report final Cohen's $\kappa$ and Gwet's AC1 on the held-out split.

## 5. Planned Estimands and Statistical Methods (`scripts/analyze_results.py`)
- **E1 (Variance and power):** Hierarchical GLMM / Bayesian model (`resolved ~ model + (1|repo/task)`), CR1 cluster-robust SE (`G/(G-1)` + $t_{G-1}$), cluster bootstrap (guarded at $G \ge 10$), exact UMVUE `pass^k = C(c,k)/C(n,k)`, and DEFF-adjusted MDE grid across $\rho \in \{0.50, 0.70, 0.85\}$.
- **E2 (Two-sided oracle validity):** Design-weighted `P(human-correct | test-pass)` and `P(human-correct | test-fail)`.
- **E3 (Oracle-confounded instability):** Share of test-unstable tasks driven by `WEAK_TEST_FP`, `OVERSPECIFIED_TEST_FN`, `ENV_OR_FLAKY_TEST`, or `SANDBOX_LEAK`, plus semantic patch diversity $U_i$ on test-stable tasks.
- **E4 (Cost-effective protocols):** Provider-reported USD, raw tokens (`input`, `cache_read`, `cache_write`, `output`, `reasoning`), Docker compute, human minutes per label, effectiveness-aware cost ($\$$/true fix), and offline $(n', K', \text{judge})$ Pareto frontiers. Optional extension: stratified power-tuned PPI++.
