#!/usr/bin/env python3
"""
Crash-resilient, wave-interleaved batch runner for N tasks x M models x K repeats.

Features:
- Accepts --instance-ids or --tasks-file (one instance_id per line; # comments ignored).
- Supports multiple models via --models m1 m2 (with --model backwards-compatible alias).
- Wave-interleaved randomized scheduling (seeded) avoids back-to-back cross-run KV-cache
  inflation and decouples task/model comparisons from temporal API drift.
- --resume skips already-completed (instance_id, model, repeat_idx) tuples.
- Retries transient infrastructure failures (--max-retries) when test_result.json was not written.
- Persists summary.jsonl and summary.csv after every completed run.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml


def load_task_ids(instance_ids: list[str] | None, tasks_file: Path | None) -> list[str]:
    tasks: list[str] = []
    if tasks_file is not None:
        for line in tasks_file.read_text(encoding="utf-8").splitlines():
            clean = line.strip()
            if clean and not clean.startswith("#"):
                tasks.append(clean)
    if instance_ids:
        tasks.extend(instance_ids)
    seen: set[str] = set()
    unique: list[str] = []
    for t in tasks:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    return unique


def resolve_models(cli_models: list[str] | None, cli_model: str | None, config_path: Path) -> list[str]:
    if cli_models:
        return cli_models
    if cli_model:
        return [cli_model]
    if os.environ.get("AGENT_MODEL"):
        return [os.environ["AGENT_MODEL"]]
    if config_path.exists():
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        raw = (cfg.get("agent") or {}).get("model", "")
        if raw and "${" not in raw:
            return [raw]
    return ["opencode/nemotron-3.5-lightning-free"]


def build_schedule(
    tasks: list[str],
    models: list[str],
    repeats: int,
    interleave: bool = True,
    seed: int = 42,
) -> list[tuple[str, str, int]]:
    """Build (instance_id, model, repeat_idx) execution schedule."""
    if not interleave:
        return [(iid, m, r) for iid in tasks for m in models for r in range(repeats)]
    rng = random.Random(seed)
    schedule: list[tuple[str, str, int]] = []
    for r in range(repeats):
        wave = [(iid, m, r) for iid in tasks for m in models]
        rng.shuffle(wave)
        schedule.extend(wave)
    return schedule


def find_completed_runs(out_dir: Path) -> dict[tuple[str, str, int], Path]:
    """Scan out_dir for completed runs (skipping dirs with infra_error.json or unresolved eval_error)."""
    completed: dict[tuple[str, str, int], Path] = {}
    if not out_dir.exists():
        return completed
    for d in sorted(out_dir.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        if (d / "infra_error.json").exists():
            continue
        meta_p = d / "metadata.json"
        test_p = d / "test_result.json"
        cost_p = d / "cost.json"
        if meta_p.exists() and test_p.exists() and cost_p.exists():
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                test = json.loads(test_p.read_text(encoding="utf-8"))
                if (not meta.get("dry_run")) and (test.get("resolved") is None or test.get("eval_error")):
                    continue
                key = (meta["instance_id"], meta["model"], int(meta["repeat_idx"]))
                if key in completed:
                    print(
                        f"[WARN] Duplicate completed run for {key}: replacing {completed[key].name} with {d.name}",
                        file=sys.stderr,
                    )
                completed[key] = d
            except Exception:
                continue
    return completed


def extract_row(run_dir: Path) -> dict[str, Any]:
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    test = json.loads((run_dir / "test_result.json").read_text(encoding="utf-8"))
    cost = json.loads((run_dir / "cost.json").read_text(encoding="utf-8"))
    tok = cost.get("tokens", {})
    fr = test.get("full_repo_tests") or {}
    ps = meta.get("patch_summary") or {}
    gs = meta.get("git_scrub") or {}
    in_tok = int(tok.get("input", 0))
    cache_tok = int(tok.get("cache_read", 0))
    cache_write_tok = int(tok.get("cache_write", 0))
    cache_hit_pct = round(100.0 * cache_tok / max(1, in_tok + cache_tok + cache_write_tok), 2)
    return {
        "run_dir": run_dir.name,
        "timestamp_utc": meta.get("timestamp_utc", ""),
        "instance_id": meta["instance_id"],
        "repo": meta.get("repo", ""),
        "model": meta["model"],
        "provider": meta.get("provider") or "",
        "repeat_idx": int(meta["repeat_idx"]),
        "dry_run": bool(meta.get("dry_run", False)),
        "git_scrubbed": gs.get("scrubbed"),
        "pre_scrub_future_commits": gs.get("pre_scrub_future_commits"),
        "compliant": cost.get("compliant", True),
        "policy_violations_count": len(cost.get("policy_violations") or []),
        "git_history_audit_count": len(cost.get("git_history_audit") or []),
        "resolved": test.get("resolved"),
        "full_repo_ran": fr.get("ran", False),
        "full_repo_passed": fr.get("passed"),
        "full_repo_new_regressions": len(fr.get("new_regressions") or []),
        "full_repo_p2p_regressions": len(fr.get("p2p_regressions") or []),
        "full_repo_out_of_pr_regressions": len(fr.get("out_of_pr_regressions") or []),
        "full_repo_out_of_pr_checked": fr.get("n_out_of_pr_checked"),
        "full_repo_out_of_pr_applicable": fr.get("out_of_pr_applicable"),
        "agent_touched_test_files": len(fr.get("agent_touched_test_files") or []),
        "agent_wall_sec": meta.get("wall_time_sec"),
        "eval_wall_sec": test.get("eval_wall_time_sec"),
        "timed_out": meta.get("timed_out"),
        "tokens_are_lower_bound": cost.get("tokens_are_lower_bound", False),
        "num_steps": cost.get("num_steps"),
        "steps_after_last_edit": cost.get("steps_after_last_edit"),
        "num_tool_calls": cost.get("num_tool_calls"),
        "num_tool_errors": cost.get("num_tool_errors", 0),
        "unknown_tool_errors": cost.get("unknown_tool_errors", 0),
        "tokens_input": in_tok,
        "tokens_cache_read": cache_tok,
        "tokens_cache_write": cache_write_tok,
        "cache_hit_pct": cache_hit_pct,
        "tokens_output": int(tok.get("output", 0)),
        "tokens_reasoning": int(tok.get("reasoning", 0)),
        "tokens_total": int(tok.get("total", 0)),
        "reported_cost_usd": cost.get("reported_cost_usd", 0.0),
        "estimated_cost_usd": cost.get("estimated_cost_usd"),
        "patch_chars": ps.get("chars", meta.get("patch_chars")),
        "semantic_patch_sha256": meta.get("semantic_patch_sha256", ""),
    }


def write_summaries(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    jsonl_path = out_dir / "summary.jsonl"
    csv_path = out_dir / "summary.csv"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    if rows:
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    single_script = repo_root / "scripts/run_single_task.py"

    parser = argparse.ArgumentParser(description="Wave-interleaved, crash-resilient batch runner.")
    parser.add_argument("--instance-ids", nargs="+", default=None, help="One or more SWE-bench-Live instance IDs.")
    parser.add_argument("--tasks-file", type=Path, default=None, help="File with one instance_id per line.")
    parser.add_argument("--tasks-manifest", type=Path, default=None, help="Optional frozen JSONL task manifest.")
    parser.add_argument("--dataset-revision", default=None, help="Optional pinned HF dataset commit SHA.")
    parser.add_argument("--repeats", type=int, default=3, help="Number of independent repeats K per task.")
    parser.add_argument("--config", type=Path, default=repo_root / "configs/example_config.yaml")
    parser.add_argument("--model", default=None, help="Single agent model override.")
    parser.add_argument("--models", nargs="+", default=None, help="Multiple models for interleaved paired runs.")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/agent-eval-batch"))
    parser.add_argument("--timeout-sec", type=int, default=None, help="Per-rollout agent timeout (seconds).")
    parser.add_argument("--cpus", default=None, help="Docker CPU limit per container.")
    parser.add_argument("--memory", default=None, help="Docker memory limit per container.")
    parser.add_argument("--no-git-scrub", action="store_true", help="Disable git history scrubbing (NOT recommended).")
    parser.add_argument("--no-interleave", action="store_true", help="Run task-major instead of randomized wave-interleaved.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for randomized wave schedule.")
    parser.add_argument("--max-retries", type=int, default=1, help="Retries for transient infra failures.")
    parser.add_argument("--full-repo-tests", action="store_true", help="Run differential full repo test suite.")
    parser.add_argument("--full-repo-all", action="store_true", help="Run full repo tests even on failing patches.")
    parser.add_argument("--full-repo-timeout", type=int, default=300, help="Full-repo test suite timeout (seconds).")
    parser.add_argument("--resume", action="store_true", help="Skip already-completed (task, model, repeat) runs.")
    parser.add_argument("--dry-run", action="store_true", help="Run entire batch in mock mode (no Docker/API).")
    args = parser.parse_args()

    tasks = load_task_ids(args.instance_ids, args.tasks_file)
    if not tasks:
        raise SystemExit("Provide at least one task via --instance-ids or --tasks-file.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    models = resolve_models(args.models, args.model, args.config)
    schedule = build_schedule(tasks, models, args.repeats, interleave=not args.no_interleave, seed=args.seed)
    completed = find_completed_runs(args.out_dir) if args.resume else {}

    total_jobs = len(schedule)
    failures = 0

    for job_idx, (iid, model, r) in enumerate(schedule, 1):
        key = (iid, model, r)
        if args.resume and key in completed:
            print(f"[{job_idx}/{total_jobs}] SKIP (completed): {iid} | {model} | r={r} -> {completed[key].name}")
            continue

        cmd = [
            sys.executable, str(single_script),
            "--instance-id", iid,
            "--config", str(args.config),
            "--model", model,
            "--repeat-idx", str(r),
            "--out-dir", str(args.out_dir),
            "--full-repo-timeout", str(args.full_repo_timeout),
        ]
        if args.tasks_manifest is not None:
            cmd.extend(["--tasks-manifest", str(args.tasks_manifest)])
        if args.dataset_revision:
            cmd.extend(["--dataset-revision", args.dataset_revision])
        if args.timeout_sec is not None:
            cmd.extend(["--timeout-sec", str(args.timeout_sec)])
        if args.cpus is not None:
            cmd.extend(["--cpus", str(args.cpus)])
        if args.memory is not None:
            cmd.extend(["--memory", str(args.memory)])
        if args.no_git_scrub:
            cmd.append("--no-git-scrub")
        if args.full_repo_tests:
            cmd.append("--full-repo-tests")
        if args.full_repo_all:
            cmd.append("--full-repo-all")
        if args.dry_run:
            cmd.append("--dry-run")

        succeeded = False
        for attempt in range(args.max_retries + 1):
            tag = f" (retry {attempt}/{args.max_retries})" if attempt > 0 else ""
            print(f"\n[{job_idx}/{total_jobs}] LAUNCH{tag}: {iid} | model={model} | repeat={r}", flush=True)
            proc = subprocess.run(cmd)
            if proc.returncode == 0:
                succeeded = True
                break
            if attempt < args.max_retries:
                backoff = 5 * (attempt + 1)
                print(f"[WARN] Subprocess failed (exit={proc.returncode}); retrying in {backoff}s...", flush=True)
                time.sleep(backoff)

        if not succeeded:
            failures += 1
            print(f"[WARN] Job failed after retries: {iid} | {model} | r={r}; continuing batch...", flush=True)

        all_done = find_completed_runs(args.out_dir)
        rows = [extract_row(p) for p in all_done.values()]
        write_summaries(args.out_dir, rows)

    all_done = find_completed_runs(args.out_dir)
    rows = [extract_row(p) for p in all_done.values()]
    write_summaries(args.out_dir, rows)

    by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_key[(row["model"], row["instance_id"])].append(row)

    print("\n==================== BATCH SUMMARY ====================")
    print(f"Output dir: {args.out_dir}")
    print(f"Completed:  {len(rows)}/{total_jobs} | Failures: {failures}")
    for (m, iid), trows in sorted(by_key.items()):
        res_ok = sum(1 for x in trows if x["resolved"] is True)
        fr_ok = sum(1 for x in trows if x["full_repo_passed"] is True)
        viol = sum(1 for x in trows if not x.get("compliant", True))
        toks = [x["tokens_total"] for x in trows]
        mean_tok = int(sum(toks) / max(1, len(toks)))
        print(
            f"  - [{m}] {iid}: runs={len(trows)} | resolved={res_ok}/{len(trows)} "
            f"| full_repo_ok={fr_ok} | non_compliant={viol} | mean_tokens={mean_tok:,}"
        )
    print(f"Saved:      {args.out_dir / 'summary.csv'} & {args.out_dir / 'summary.jsonl'}")
    print("=======================================================")


if __name__ == "__main__":
    main()
