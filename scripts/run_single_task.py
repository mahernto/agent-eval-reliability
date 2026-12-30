#!/usr/bin/env python3
"""
Single-task evaluation runner for SWE-bench-Live with OpenCode in Docker.

Scrubs future git history inside each ephemeral container, denies web/question
tools, enforces CPU/memory limits, captures diffs including untracked files
after stopping timed-out agent processes, and logs metadata and patch hashes.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from log_cost import compute_cost_report
from run_judge import run_judge
from run_tests import evaluate_patch
from save_trajectory import save_artifacts

PROMPT_TEMPLATE = """You are an autonomous software engineering agent working inside `/testbed`.

Resolve the following GitHub issue:

<problem_statement>
{problem_statement}
</problem_statement>

Instructions:
1. Explore `/testbed` to locate the relevant source and test files.
2. Implement a clean, minimal, idiomatic fix directly in `/testbed`.
3. Run the relevant existing tests (e.g., `pytest`) to verify your fix and check for regressions.
4. Leave no temporary debug files behind; only your intended fix should remain in `git diff`.
5. Do NOT inspect future git history, external GitHub URLs, or benchmark datasets.
6. When your fix is verified and no temporary files remain, reply directly with a concise plain-text summary (do NOT call a 'finish' tool).
"""

# Safe git-history scrubber: removes all remotes, non-HEAD branches, post-HEAD tags,
# reflogs, notes, and unreachable future objects from packfiles while preserving ancestor
# tags needed by setuptools-scm.
SCRUB_GIT_BASH = r"""set -euo pipefail
cd /testbed
[ -d .git ] || { g=$(find . -maxdepth 2 -mindepth 2 -type d -name .git -print -quit); [ -n "$g" ] && cd "${g%/.git}"; }
if [ ! -d .git ]; then
  echo "GIT_SCRUB_COUNTS:0:0:0"
  exit 0
fi
BASE_SHA="$(git rev-parse HEAD)"
PRE_FUT="$(git rev-list --all --not "$BASE_SHA" --count)"
git remote | xargs -r -n1 git remote remove
rm -f .git/FETCH_HEAD .git/ORIG_HEAD .git/MERGE_HEAD .git/CHERRY_PICK_HEAD .git/REVERT_HEAD .git/shallow
git checkout --detach "$BASE_SHA" >/dev/null 2>&1
git for-each-ref --format='%(refname)' | grep -v '^refs/tags/' | xargs -r -n1 git update-ref -d
for tag in $(git tag); do
  if ! git merge-base --is-ancestor "refs/tags/$tag" "$BASE_SHA" 2>/dev/null; then
    git tag -d "$tag" >/dev/null
  fi
done
git pack-refs --all --prune
rm -rf .git/logs .git/refs/original .git/refs/notes
git reflog expire --expire=now --expire-unreachable=now --all
git repack -a -d -q
git prune --expire=now
POST_FUT="$(git rev-list --all --not "$BASE_SHA" --count)"
UNREACH="$(git fsck --unreachable --no-reflogs 2>/dev/null | grep -c 'unreachable commit' || true)"
UNREACH="${UNREACH:-0}"
echo "GIT_SCRUB_COUNTS:${PRE_FUT}:${POST_FUT}:${UNREACH}"
test "$POST_FUT" -eq 0 && test "$UNREACH" -eq 0
"""

SANDBOX_SINKHOLE_HOSTS = (
    "github.com",
    "api.github.com",
    "raw.githubusercontent.com",
    "gist.github.com",
    "huggingface.co",
    "cdn-lfs.huggingface.co",
)

_RE_INFRA_STDERR = re.compile(
    r"\b(?:HTTP\s*(?:429|502|503|529)|status(?:\s*code)?[\s:=]+(?:429|502|503|529)|"
    r"FreeUsageLimitError|RateLimitError|Too\s+Many\s+Requests|Service\s+Unavailable|"
    r"Bad\s+Gateway|overloaded_error|ECONNRESET|ETIMEDOUT|ENOTFOUND)\b",
    re.IGNORECASE,
)

OPENCODE_SANDBOX_CONFIG = json.dumps({
    "permission": {
        "webfetch": "deny",
        "websearch": "deny",
        "question": "deny",
    }
})

DIFF_CAPTURE_BASH = r"""set -e
cd /testbed
[ -d .git ] || { g=$(find . -maxdepth 2 -mindepth 2 -type d -name .git -print -quit); [ -n "$g" ] && cd "${g%/.git}"; }
find . -maxdepth 5 \( -name "__pycache__" -o -name ".pytest_cache" -o -name "*.egg-info" -o -name ".mypy_cache" -o -name ".ruff_cache" \) -exec rm -rf {} + 2>/dev/null || true
find . -maxdepth 5 -type f \( -name "*.rej" -o -name "*.orig" \) -delete 2>/dev/null || true
rm -f .coverage 2>/dev/null || true
echo "===GIT_STATUS==="
git status --porcelain
git add -N . >/dev/null 2>&1 || true
echo "===GIT_DIFF==="
git --no-pager diff HEAD --text -- ':!*.pyc' ':!*/__pycache__/*' ':!.pytest_cache/*' ':!.coverage' ':!*.rej' ':!*.orig' ':!.venv/*' ':!venv/*' ':!build/*' ':!dist/*'
"""


def expand_env_vars(value: Any) -> Any:
    """Resolve ${VAR:-default} patterns in YAML config values."""
    if isinstance(value, str):
        def _repl(match: re.Match[str]) -> str:
            var, default = match.group(1), match.group(2)
            return os.environ.get(var) or (default or "")
        return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}", _repl, value)
    if isinstance(value, dict):
        return {k: expand_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env_vars(v) for v in value]
    return value


def load_config(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return expand_env_vars(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


def load_task_row(
    instance_id: str,
    dataset: str,
    split: str,
    tasks_manifest: Path | None = None,
    dataset_revision: str | None = None,
) -> dict[str, Any]:
    """Load task metadata from a frozen local JSONL manifest if provided, else HF datasets."""
    if tasks_manifest is not None and tasks_manifest.exists():
        with tasks_manifest.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("instance_id") == instance_id:
                    return row
        raise SystemExit(f"Instance {instance_id} not found in manifest {tasks_manifest}")

    from datasets import load_dataset  # imported lazily so --dry-run needs no heavy deps

    kwargs: dict[str, Any] = {"split": split}
    if dataset_revision:
        kwargs["revision"] = dataset_revision
    ds = load_dataset(dataset, **kwargs)
    row = next((r for r in ds if r["instance_id"] == instance_id), None)
    if row is None:
        raise SystemExit(f"Instance not found in {dataset}/{split}: {instance_id}")
    return dict(row)


def get_image_digest(image: str) -> str:
    try:
        out = subprocess.check_output(
            ["docker", "inspect", "--format", "{{if .RepoDigests}}{{index .RepoDigests 0}}{{else}}{{.Id}}{{end}}", image],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _parse_scrub_counts(output: str) -> dict[str, Any]:
    m = re.search(r"GIT_SCRUB_COUNTS:(\d+):(\d+)(?::(\d+))?", output or "")
    if not m:
        return {
            "scrubbed": False,
            "pre_scrub_future_commits": None,
            "post_scrub_future_commits": None,
            "unreachable_commits_after": None,
        }
    pre, post = int(m.group(1)), int(m.group(2))
    unreach = int(m.group(3)) if m.group(3) is not None else 0
    return {
        "scrubbed": (post == 0 and unreach == 0),
        "pre_scrub_future_commits": pre,
        "post_scrub_future_commits": post,
        "unreachable_commits_after": unreach,
    }


def detect_infra_error(
    *,
    dry_run: bool,
    exit_code: int,
    timed_out: bool,
    stderr_text: str,
    cost_res: dict[str, Any],
    test_res: dict[str, Any],
) -> str | None:
    """Classify transient/infrastructure failures so batch retries trigger instead of scoring 0."""
    if dry_run:
        return None
    if test_res.get("eval_error"):
        return f"eval_error:{test_res['eval_error']}"
    if test_res.get("resolved") is None:
        return "eval_unresolved_none"
    num_steps = int(cost_res.get("num_steps") or 0)
    top_errs = int(cost_res.get("num_top_level_errors") or 0)
    if not timed_out and exit_code not in (0, 124):
        if _RE_INFRA_STDERR.search(stderr_text or ""):
            return f"agent_provider_http_error:exit={exit_code}"
        if num_steps == 0:
            return f"agent_crash_zero_steps:exit={exit_code}"
    if top_errs > 0 and num_steps == 0:
        return "agent_top_level_error_zero_steps"
    return None


def _parse_diff_bundle(output: str) -> tuple[str, str]:
    if "===GIT_DIFF===" in output:
        head, diff = output.split("===GIT_DIFF===\n", 1)
        status = head.split("===GIT_STATUS===\n", 1)[-1] if "===GIT_STATUS===" in head else ""
        return status, diff
    return "", output


def run_opencode_docker(
    image: str,
    problem_statement: str,
    model: str,
    opencode_bin: str,
    run_dir: Path,
    timeout_sec: int,
    cpus: str = "2",
    memory: str = "6g",
    scrub_git: bool = True,
    block_network_hosts: bool = True,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    prompt_text = PROMPT_TEMPLATE.format(problem_statement=problem_statement)
    prompt_file = run_dir / "prompt.txt"
    prompt_file.write_text(prompt_text, encoding="utf-8")

    traj_path = run_dir / "trajectory.jsonl"
    stderr_path = run_dir / "agent_stderr.log"

    container = f"eval_oc_{int(time.time())}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    docker_run_cmd = [
        "docker", "run", "-d",
        "--name", container,
        "--cpus", str(cpus),
        "--memory", str(memory),
    ]
    if block_network_hosts:
        for host in SANDBOX_SINKHOLE_HOSTS:
            docker_run_cmd.extend(["--add-host", f"{host}:127.0.0.1"])
    docker_run_cmd.extend([
        "-v", f"{opencode_bin}:/usr/local/bin/opencode:ro",
        "-v", f"{prompt_file.resolve()}:/tmp/eval_prompt.txt:ro",
        "-w", "/testbed",
        image,
        "sleep", str(timeout_sec + 300),
    ])
    subprocess.run(docker_run_cmd, check=True, stdout=subprocess.DEVNULL)

    timed_out = False
    exit_code = -1
    git_scrub_info: dict[str, Any] = {"scrubbed": False, "pre_scrub_future_commits": None, "post_scrub_future_commits": None}
    agent_ver = "unknown"
    git_status = ""
    patch_text = ""

    try:
        # Record in-container OpenCode CLI version
        try:
            agent_ver = subprocess.check_output(
                ["docker", "exec", container, "opencode", "--version"],
                text=True, stderr=subprocess.STDOUT, timeout=15,
            ).strip()
        except Exception:
            agent_ver = "unknown"

        # Purge future git commits/refs/tags before the agent ever starts
        if scrub_git:
            scrub_proc = subprocess.run(
                ["docker", "exec", container, "bash", "-c", SCRUB_GIT_BASH],
                capture_output=True, text=True, errors="replace", timeout=90,
            )
            git_scrub_info = _parse_scrub_counts(scrub_proc.stdout + "\n" + scrub_proc.stderr)
            if scrub_proc.returncode != 0 or not git_scrub_info["scrubbed"]:
                raise RuntimeError(
                    f"Git history scrub failed (rc={scrub_proc.returncode}): "
                    f"{(scrub_proc.stdout + scrub_proc.stderr)[-400:]}"
                )

        cmd = [
            "docker", "exec",
            "-w", "/testbed",
            "-e", f"OPENCODE_CONFIG_CONTENT={OPENCODE_SANDBOX_CONFIG}",
            container,
            "bash", "-lc",
            f'PROMPT="$(cat /tmp/eval_prompt.txt)" && opencode run --standalone --auto --archived --format json --model {shlex.quote(model)} "$PROMPT"',
        ]
        t0 = time.perf_counter()
        with traj_path.open("wb") as fout, stderr_path.open("wb") as ferr:
            try:
                proc = subprocess.run(cmd, stdout=fout, stderr=ferr, timeout=timeout_sec)
                exit_code = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                exit_code = 124
                # Kill lingering in-container opencode processes BEFORE extracting git diff
                subprocess.run(
                    ["docker", "exec", container, "bash", "-lc", "pkill -9 -f opencode || true; sleep 1"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
                )
        wall_sec = round(time.perf_counter() - t0, 2)

        diff_proc = subprocess.run(
            ["docker", "exec", container, "bash", "-c", DIFF_CAPTURE_BASH],
            capture_output=True, text=True, errors="replace", timeout=30,
        )
        git_status, patch_text = _parse_diff_bundle(diff_proc.stdout)
    finally:
        subprocess.run(["docker", "rm", "-f", container], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    return {
        "exit_code": exit_code,
        "timed_out": timed_out,
        "wall_time_sec": wall_sec,
        "agent_version": agent_ver,
        "git_scrub": git_scrub_info,
        "git_status": git_status,
        "patch_text": patch_text,
        "prompt_text": prompt_text,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Run hardened OpenCode on a single SWE-bench-Live task.")
    parser.add_argument("--instance-id", required=True, help="SWE-bench-Live task instance_id.")
    parser.add_argument("--config", type=Path, default=repo_root / "configs/example_config.yaml")
    parser.add_argument("--model", default=None, help="Override agent model (else env AGENT_MODEL or config).")
    parser.add_argument("--repeat-idx", type=int, default=0, help="Repeat index (0..K-1).")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/agent-eval-runs"), help="Root output directory.")
    parser.add_argument("--tasks-manifest", type=Path, default=None, help="Frozen JSONL task manifest (skips HF scan).")
    parser.add_argument("--dataset-revision", default=None, help="Optional pinned Hugging Face dataset commit SHA.")
    parser.add_argument("--timeout-sec", type=int, default=None, help="Override agent timeout in seconds.")
    parser.add_argument("--cpus", default=None, help="Docker CPU limit (default 2).")
    parser.add_argument("--memory", default=None, help="Docker memory limit (default 6g).")
    parser.add_argument("--no-git-scrub", action="store_true", help="Disable future git-history scrubbing (NOT recommended).")
    parser.add_argument("--allow-benchmark-hosts", action="store_true", help="Disable --add-host sinkholes for GitHub/HF (NOT recommended).")
    parser.add_argument("--full-repo-tests", action="store_true", help="Also run full repo test suite.")
    parser.add_argument("--full-repo-all", action="store_true", help="Run full repo tests even on failing patches.")
    parser.add_argument("--full-repo-timeout", type=int, default=300, help="Timeout (s) for full repo test suite.")
    parser.add_argument("--run-judge", action="store_true", help="Also invoke run_judge.py after tests (default: off).")
    parser.add_argument("--skip-judge", action="store_true", help="Deprecated no-op alias (judge is off by default).")
    parser.add_argument("--dry-run", action="store_true", help="Run full pipeline in mock mode (no Docker/API needed).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    bench_cfg = cfg.get("benchmark", {})
    agent_cfg = cfg.get("agent", {})
    cost_cfg = cfg.get("cost", {})
    judge_cfg = cfg.get("judge", {})

    dataset = bench_cfg.get("dataset", "SWE-bench-Live/SWE-bench-Live")
    split = bench_cfg.get("split", "lite")
    platform = bench_cfg.get("platform", "linux")
    ds_rev = args.dataset_revision or bench_cfg.get("dataset_revision") or None
    model = args.model or os.environ.get("AGENT_MODEL") or agent_cfg.get("model", "opencode/nemotron-3.5-lightning-free")
    timeout_sec = int(args.timeout_sec if args.timeout_sec is not None else agent_cfg.get("timeout_sec", 600))
    cpus = str(args.cpus or agent_cfg.get("cpus", "2"))
    memory = str(args.memory or agent_cfg.get("memory", "6g"))
    opencode_bin = str(Path(os.environ.get("OPENCODE_BIN") or agent_cfg.get("binary_path", "~/.opencode/bin/opencode")).expanduser())
    swebench_dir = Path(os.environ.get("SWEBENCH_LIVE_DIR") or bench_cfg.get("swebench_live_dir", "~/SWE-bench-Live")).expanduser()

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_model = model.replace("/", "_").replace(":", "_")
    run_id = f"{args.instance_id}__{safe_model}__r{args.repeat_idx}__{ts}"
    run_dir = args.out_dir / run_id

    row: dict[str, Any] | None = None
    if args.dry_run:
        print(f"[dry-run] Simulating hardened single-task pipeline for {args.instance_id} (model={model})...")
        prompt_text = PROMPT_TEMPLATE.format(problem_statement=f"[DRY-RUN] Simulated issue for {args.instance_id}")
        traj_lines = [
            json.dumps({"type": "step_start", "timestamp": 1700000000000, "sessionID": "ses_dryrun"}),
            json.dumps({"type": "tool_use", "timestamp": 1700000001000, "sessionID": "ses_dryrun", "part": {"type": "tool", "tool": "read", "state": {"status": "completed"}}}),
            json.dumps({"type": "tool_use", "timestamp": 1700000002000, "sessionID": "ses_dryrun", "part": {"type": "tool", "tool": "edit", "state": {"status": "completed"}}}),
            json.dumps({"type": "tool_use", "timestamp": 1700000003000, "sessionID": "ses_dryrun", "part": {"type": "tool", "tool": "shell", "state": {"status": "completed", "input": {"command": "pytest -q"}}}}),
            json.dumps({
                "type": "step_finish",
                "timestamp": 1700000004000,
                "sessionID": "ses_dryrun",
                "part": {
                    "type": "step-finish",
                    "reason": "stop",
                    "cost": 0.0,
                    "tokens": {"input": 2500, "output": 320, "reasoning": 180, "cache": {"read": 12000, "write": 0}},
                },
            }),
        ]
        patch_text = (
            "diff --git a/src/example.py b/src/example.py\n"
            "--- a/src/example.py\n"
            "+++ b/src/example.py\n"
            "@@ -10,1 +10,1 @@\n"
            "-    if not url.startswith('https://'):\n"
            "+    if not url.startswith(('https://', 'http://')):\n"
        )
        repo = args.instance_id.split("__")[0] + "/mock-repo"
        docker_image = f"mock/{args.instance_id}:dryrun"
        image_digest = "sha256:dryrun"
        agent_ver = "opencode (dry-run)"
        git_scrub_info = {"scrubbed": True, "pre_scrub_future_commits": 0, "post_scrub_future_commits": 0}
        git_status = "M src/example.py\n"
        exit_code, timed_out, wall_sec = 0, False, 4.0
        write_traj = True
    else:
        print(f"[1/5] Loading {args.instance_id} from {args.tasks_manifest or f'{dataset} ({split})'}...")
        row = load_task_row(args.instance_id, dataset, split, args.tasks_manifest, ds_rev)
        repo = row["repo"]
        docker_image = row["docker_image"]

        print(f"[2/5] Ensuring Docker image {docker_image} and running OpenCode ({model}, scrub_git={not args.no_git_scrub})...")
        # Pull only if missing locally (avoids unnecessary network overhead)
        inspect_rc = subprocess.run(["docker", "image", "inspect", docker_image], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        if inspect_rc != 0:
            subprocess.run(["docker", "pull", docker_image], check=True)
        image_digest = get_image_digest(docker_image)

        oc_res = run_opencode_docker(
            image=docker_image,
            problem_statement=row["problem_statement"],
            model=model,
            opencode_bin=opencode_bin,
            run_dir=run_dir,
            timeout_sec=timeout_sec,
            cpus=cpus,
            memory=memory,
            scrub_git=not args.no_git_scrub,
            block_network_hosts=not args.allow_benchmark_hosts,
        )
        exit_code = oc_res["exit_code"]
        timed_out = oc_res["timed_out"]
        wall_sec = oc_res["wall_time_sec"]
        agent_ver = oc_res["agent_version"]
        git_scrub_info = oc_res["git_scrub"]
        git_status = oc_res["git_status"]
        patch_text = oc_res["patch_text"]
        prompt_text = oc_res["prompt_text"]
        traj_lines = []
        write_traj = False  # already streamed directly to run_dir/trajectory.jsonl

    print(f"[3/5] Saving metadata & patch hashes to {run_dir}...")
    save_artifacts(
        run_dir=run_dir,
        instance_id=args.instance_id,
        repo=repo,
        dataset=dataset,
        split=split,
        docker_image=docker_image,
        agent_name="opencode",
        agent_version=agent_ver,
        model=model,
        repeat_idx=args.repeat_idx,
        prompt_text=prompt_text,
        trajectory_lines=traj_lines,
        patch_text=patch_text,
        exit_code=exit_code,
        timed_out=timed_out,
        wall_time_sec=wall_sec,
        dry_run=args.dry_run,
        dataset_revision=ds_rev,
        image_digest=image_digest,
        git_scrub=git_scrub_info,
        git_status_post=git_status,
        write_trajectory=write_traj,
    )

    print("[4/5] Running official unit-test grader...")
    test_res = evaluate_patch(
        run_dir=run_dir,
        instance_id=args.instance_id,
        dataset=dataset,
        split=split,
        platform=platform,
        swebench_live_dir=swebench_dir,
        dry_run=args.dry_run,
        full_repo_tests=args.full_repo_tests,
        full_repo_only_if_resolved=not args.full_repo_all,
        full_repo_timeout_sec=args.full_repo_timeout,
        task_row=row,
        gold_baselines_dir=args.out_dir / ".gold_baselines",
    )

    print("[5/5] Logging token / error / compliance / USD / wall-time cost...")
    cost_res = compute_cost_report(
        trajectory_path=run_dir / "trajectory.jsonl",
        wall_time_sec=wall_sec,
        input_per_1m_usd=float(cost_cfg.get("input_per_1m_usd", 0.30)),
        cache_read_per_1m_usd=float(cost_cfg.get("cache_read_per_1m_usd", 0.05)),
        cache_write_per_1m_usd=float(cost_cfg.get("cache_write_per_1m_usd", 0.375)),
        output_per_1m_usd=float(cost_cfg.get("output_per_1m_usd", 1.20)),
        timed_out=timed_out,
        dry_run=args.dry_run,
        git_scrubbed=bool(git_scrub_info.get("scrubbed") is True and git_scrub_info.get("post_scrub_future_commits") == 0),
    )
    (run_dir / "cost.json").write_text(json.dumps(cost_res, indent=2), encoding="utf-8")

    stderr_text = ""
    stderr_file = run_dir / "agent_stderr.log"
    if stderr_file.exists():
        stderr_text = stderr_file.read_text(encoding="utf-8", errors="replace")
    infra_reason = detect_infra_error(
        dry_run=args.dry_run,
        exit_code=exit_code,
        timed_out=timed_out,
        stderr_text=stderr_text,
        cost_res=cost_res,
        test_res=test_res,
    )
    if infra_reason is not None:
        (run_dir / "infra_error.json").write_text(
            json.dumps({"infra_error": infra_reason, "run_id": run_dir.name, "exit_code": exit_code}, indent=2),
            encoding="utf-8",
        )
        print(f"[INFRA ERROR] {infra_reason} in {run_dir}", file=sys.stderr)
        raise SystemExit(75)

    judge_res = None
    if args.run_judge and not args.skip_judge:
        prompt_path = repo_root / judge_cfg.get("prompt_path", "prompts/judge_prompt_v1.md")
        judge_model = os.environ.get("JUDGE_MODEL") or judge_cfg.get("model", "TBD_IN_PILOT")
        judge_res = run_judge(
            run_dir=run_dir,
            instance_id=args.instance_id,
            rubric_path=prompt_path,
            judge_model=judge_model,
            backend=str(judge_cfg.get("backend", "openai_compat")),
            provider_order=judge_cfg.get("provider_order"),
            opencode_bin=opencode_bin,
            gold_patch=(row.get("patch") if row else None),
            no_gold=(not bool(judge_cfg.get("reference_guided", True))),
            dataset=dataset,
            split=split,
            include_test_outcomes=bool(judge_cfg.get("include_test_outcomes", False)),
            max_patch_chars=int(judge_cfg.get("max_patch_chars", 24000)),
            repeat_judge=int(judge_cfg.get("repeat_judge", 1)),
            dry_run=args.dry_run,
        )

    print("\n================ SINGLE-TASK SUMMARY ================")
    print(f"Run dir:     {run_dir}")
    print(f"Dry run:     {args.dry_run} | Git scrubbed: {git_scrub_info}")
    print(f"Instance:    {args.instance_id} | Model: {model}")
    fr = test_res.get("full_repo_tests")
    fr_str = f" | full_repo_passed={fr.get('passed')}" if fr else ""
    print(f"Tests:       resolved={test_res['resolved']}{fr_str}")
    print(
        f"Cost/Time:   tokens={cost_res['tokens']['total']:,} | tool_errors={cost_res['num_tool_errors']} "
        f"| compliant={cost_res['compliant']} | est_usd=${cost_res['estimated_cost_usd']:.5f} | wall={wall_sec}s"
    )
    if judge_res:
        print(f"Judge:       saved -> {run_dir / 'judge_result.json'} (blind={judge_res.get('blind_to_tests')})")
    print("=====================================================")


if __name__ == "__main__":
    main()
