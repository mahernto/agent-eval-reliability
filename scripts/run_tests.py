#!/usr/bin/env python3
"""
SWE-bench-Live Docker test evaluator and differential full-repo test suite runner.

Parses bracket-balanced pytest node IDs, strips early-abort flags (`--maxfail`,
`-x`) with `LC_ALL=C.UTF-8`, and compares agent runs differentially against a
cached per-task gold baseline to separate pre-existing failures from regressions.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

_TEST_STATUS_WORDS = ("FAILED", "PASSED", "SKIPPED", "ERROR", "XFAIL", "XPASS")
# Match Python logging lines like "ERROR mcp.server.fastmcp.server:server.py:538"
_RE_PYTHON_LOG_LOC = re.compile(r"^[A-Za-z0-9_.]+:[A-Za-z0-9_.-]+\.py:\d+$")


def extract_patch_paths(patch_text: str) -> list[str]:
    """Extract sorted unique relative file paths referenced by `diff --git` headers."""
    paths: set[str] = set()
    for line in (patch_text or "").splitlines():
        if not line.startswith("diff --git "):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        for raw in (parts[2], parts[3]):
            if raw == "/dev/null":
                continue
            clean = raw[2:] if raw.startswith(("a/", "b/")) else raw
            if clean:
                paths.add(clean)
    return sorted(paths)


def _is_test_path(path: str) -> bool:
    norm = (path or "").replace("\\", "/")
    name = norm.rsplit("/", 1)[-1]
    return (
        bool(re.search(r"(^|/)tests?/", norm))
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
    )


def _pytest_node_id(rest: str) -> str:
    """Bracket-balanced pytest node ID extractor (handles spaces/' - ' inside [...])."""
    rest = rest.strip()
    depth = 0
    for i, ch in enumerate(rest):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth = max(depth - 1, 0)
        elif ch.isspace() and depth == 0:
            return rest[:i]
    if depth == 0:
        return rest
    tokens = rest.split()
    return tokens[0] if tokens else ""


def parse_pytest_statuses(output: str) -> dict[str, Any]:
    """Parse complete per-test status map and summary counts from `pytest -rA` output."""
    status_map: dict[str, str] = {}
    failed_tests: list[str] = []

    for line in (output or "").splitlines():
        if any(line.startswith(w + " ") for w in _TEST_STATUS_WORDS):
            status, _, rest = line.partition(" ")
            test_id = _pytest_node_id(rest)
            if not test_id:
                continue
            if status == "SKIPPED" and re.fullmatch(r"\[\d+\]", test_id):
                continue
            if status == "ERROR" and "::" not in test_id and _RE_PYTHON_LOG_LOC.match(test_id):
                continue
            status_map[test_id] = status
            if status in ("FAILED", "ERROR") and test_id not in failed_tests:
                failed_tests.append(test_id)

    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0, "xfailed": 0}
    summary_line = ""
    for line in reversed((output or "").splitlines()):
        if any(k in line for k in (" passed", " failed", " error", " skipped")):
            m_p = re.search(r"(\d+)\s+passed", line)
            m_f = re.search(r"(\d+)\s+failed", line)
            m_e = re.search(r"(\d+)\s+error", line)
            m_s = re.search(r"(\d+)\s+skipped", line)
            m_x = re.search(r"(\d+)\s+xfailed", line)
            if m_p or m_f or m_e:
                summary_line = line.strip()
                counts["passed"] = int(m_p.group(1)) if m_p else 0
                counts["failed"] = int(m_f.group(1)) if m_f else 0
                counts["errors"] = int(m_e.group(1)) if m_e else 0
                counts["skipped"] = int(m_s.group(1)) if m_s else 0
                counts["xfailed"] = int(m_x.group(1)) if m_x else 0
                break

    return {
        "counts": counts,
        "summary_line": summary_line,
        "failed_tests": failed_tests,
        "status_map": status_map,
    }


def sanitize_test_cmds(test_cmds: list[str]) -> list[str]:
    """Strip early-abort flags (`--maxfail=N`, `-x`) so the complete test suite executes."""
    cleaned: list[str] = []
    for raw in (test_cmds or ["pytest -rA"]):
        c = (raw or "").strip()
        if not c:
            continue
        c = re.sub(r"\s--maxfail=\d+", "", c)
        c = re.sub(r"\s--maxfail\s+\d+", "", c)
        c = re.sub(r"\s-x(?=\s|$)", "", c)
        cleaned.append(c.strip())
    return cleaned or ["pytest -rA"]


def _run_suite_in_docker(
    docker_image: str,
    model_patch_text: str,
    test_patch_text: str,
    test_cmds: list[str],
    rebuild_cmds: list[str] | None,
    timeout_sec: int,
) -> dict[str, Any]:
    cmds = sanitize_test_cmds(test_cmds)
    rebuilds = [c.strip() for c in (rebuild_cmds or []) if c and c.strip()]
    test_patch_files = extract_patch_paths(test_patch_text)
    agent_patch_files = extract_patch_paths(model_patch_text)
    agent_modified_test_patch_files = sorted(set(agent_patch_files) & set(test_patch_files))
    agent_touched_test_files = sorted({p for p in agent_patch_files if _is_test_path(p) or p in test_patch_files})
    files_to_reset = sorted(set(test_patch_files) | set(agent_touched_test_files))

    with tempfile.TemporaryDirectory(prefix="eval_suite_") as tmpdir:
        mp = Path(tmpdir) / "model.patch"
        tp = Path(tmpdir) / "test.patch"
        tpf = Path(tmpdir) / "test_patch_files.txt"
        mp.write_text(model_patch_text or "", encoding="utf-8")
        tp.write_text(test_patch_text or "", encoding="utf-8")
        tpf.write_text("\n".join(files_to_reset) + ("\n" if files_to_reset else ""), encoding="utf-8")

        shell_steps = [
            "set -e",
            "export LC_ALL=C.UTF-8 LANG=C.UTF-8",
            "cd /testbed",
            '[ -d .git ] || { g=$(find . -maxdepth 2 -mindepth 2 -type d -name .git -print -quit); [ -n "$g" ] && cd "${g%/.git}"; }',
            "PATCH_OK=1",
            "if [ -s /tmp/model.patch ]; then git apply --whitespace=nowarn /tmp/model.patch || { echo '__PATCH_APPLY_FAILED__'; PATCH_OK=0; }; fi",
            "if [ \"$PATCH_OK\" = \"0\" ]; then exit 97; fi",
            "if [ -s /tmp/test_patch_files.txt ]; then",
            "  while IFS= read -r tf; do",
            '    [ -z "$tf" ] && continue',
            '    if git cat-file -e "HEAD:$tf" 2>/dev/null; then',
            '      git checkout HEAD -- "$tf"',
            "    else",
            '      rm -f "$tf"',
            "    fi",
            "  done < /tmp/test_patch_files.txt",
            "fi",
            "if [ -s /tmp/test.patch ]; then git apply --whitespace=nowarn /tmp/test.patch || { echo '__TEST_PATCH_APPLY_FAILED__'; exit 98; }; fi",
        ]
        shell_steps.extend(rebuilds)
        shell_steps.append("set +e")
        shell_steps.append(" && ".join(cmds))
        inner_script = "\n".join(shell_steps)

        container = f"eval_fulltests_{int(time.time())}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        t0 = time.perf_counter()
        timed_out = False
        exit_code = -1
        stdout = ""
        stderr = ""

        try:
            proc = subprocess.run(
                [
                    "docker", "run", "--rm",
                    "--name", container,
                    "-v", f"{mp.resolve()}:/tmp/model.patch:ro",
                    "-v", f"{tp.resolve()}:/tmp/test.patch:ro",
                    "-v", f"{tpf.resolve()}:/tmp/test_patch_files.txt:ro",
                    "-w", "/testbed",
                    docker_image,
                    "bash", "-lc", inner_script,
                ],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout_sec,
            )
            exit_code = proc.returncode
            stdout = proc.stdout
            stderr = proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            exit_code = 124
            out_b = exc.stdout or b""
            err_b = exc.stderr or b""
            stdout = out_b.decode("utf-8", errors="replace") if isinstance(out_b, bytes) else out_b
            stderr = err_b.decode("utf-8", errors="replace") if isinstance(err_b, bytes) else err_b
            subprocess.run(["docker", "rm", "-f", container], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    wall_sec = round(time.perf_counter() - t0, 2)
    patch_applied = (exit_code != 97) and ("__PATCH_APPLY_FAILED__" not in stdout)
    test_patch_applied = (exit_code != 98) and ("__TEST_PATCH_APPLY_FAILED__" not in stdout)
    parsed = parse_pytest_statuses(stdout + "\n" + stderr)
    return {
        "test_cmds": cmds,
        "patch_applied": patch_applied,
        "test_patch_applied": test_patch_applied,
        "agent_modified_test_patch_files": agent_modified_test_patch_files,
        "agent_touched_test_files": agent_touched_test_files,
        "timed_out": timed_out,
        "exit_code": exit_code,
        "raw_exit_zero": (exit_code == 0) and not timed_out and patch_applied and test_patch_applied,
        "wall_time_sec": wall_sec,
        "stdout": stdout,
        "stderr": stderr,
        **parsed,
    }


def compute_differential_regressions(
    gold_status_map: dict[str, str],
    agent_status_map: dict[str, str],
    exclude_ids: set[str] | None = None,
) -> list[str]:
    """Tests that PASSED/XFAIL under gold patch and are no longer PASSED/XFAIL under agent patch."""
    excl = exclude_ids or set()
    regressions: list[str] = []
    for tid, g_st in sorted(gold_status_map.items()):
        if tid in excl:
            continue
        if g_st in ("PASSED", "XFAIL"):
            a_st = agent_status_map.get(tid)
            if a_st not in ("PASSED", "XFAIL"):
                regressions.append(tid)
    return regressions


def classify_differential_changes(
    gold_status_map: dict[str, str],
    agent_status_map: dict[str, str],
    f2p_ids: set[str],
    p2p_ids: set[str],
) -> dict[str, Any]:
    """Partition differential non-F2P regressions into P2P vs. out-of-PR suites.

    Handles upstream SWE-bench-Live space-truncated parametrized node IDs (unclosed '[')
    by matching `prefix + " "` only when an exact ID match is absent.
    """
    gold_pass_ids = sorted(t for t, s in gold_status_map.items() if s in ("PASSED", "XFAIL"))
    f2p_trunc_set = {s for s in f2p_ids if s.count("[") > s.count("]")}
    p2p_trunc_set = {s for s in p2p_ids if s.count("[") > s.count("]")}

    p2p_checked: list[str] = []
    out_of_pr_checked: list[str] = []
    n_hf_truncated_p2p_matched = 0

    for t in gold_pass_ids:
        t_head = t.split(maxsplit=1)[0]
        if t in f2p_ids or (t_head != t and t_head in f2p_trunc_set):
            continue
        if t in p2p_ids:
            p2p_checked.append(t)
        elif t_head != t and t_head in p2p_trunc_set:
            p2p_checked.append(t)
            n_hf_truncated_p2p_matched += 1
        else:
            out_of_pr_checked.append(t)

    p2p_regressions = [t for t in p2p_checked if agent_status_map.get(t) not in ("PASSED", "XFAIL")]
    out_of_pr_regressions = [t for t in out_of_pr_checked if agent_status_map.get(t) not in ("PASSED", "XFAIL")]
    missing_tests = [t for t in (p2p_checked + out_of_pr_checked) if t not in agent_status_map]
    newly_skipped_tests = [t for t in (p2p_checked + out_of_pr_checked) if agent_status_map.get(t) == "SKIPPED"]
    all_non_f2p_regressions = sorted(set(p2p_regressions) | set(out_of_pr_regressions))
    return {
        "p2p_regressions": p2p_regressions,
        "out_of_pr_regressions": out_of_pr_regressions,
        "missing_tests": missing_tests,
        "newly_skipped_tests": newly_skipped_tests,
        "all_non_f2p_regressions": all_non_f2p_regressions,
        "n_p2p_checked": len(p2p_checked),
        "n_out_of_pr_checked": len(out_of_pr_checked),
        "n_hf_truncated_p2p_matched": n_hf_truncated_p2p_matched,
        "out_of_pr_applicable": len(out_of_pr_checked) > 0,
    }


def run_full_repo_tests(
    run_dir: Path,
    instance_id: str,
    docker_image: str,
    test_cmds: list[str],
    test_patch: str,
    rebuild_cmds: list[str] | None = None,
    gold_patch: str | None = None,
    gold_baselines_dir: Path | None = None,
    exclude_from_regressions: set[str] | None = None,
    f2p_ids: set[str] | None = None,
    p2p_ids: set[str] | None = None,
    timeout_sec: int = 300,
    dry_run: bool = False,
) -> dict[str, Any]:
    """
    Execute the full repository test suite inside the task Docker image.
    If `gold_patch` is supplied, runs/caches the gold baseline once per task and
    reports deterministic out-of-PR `new_regressions` differentially.
    """
    if dry_run:
        return {
            "ran": False,
            "dry_run": True,
            "passed": None,
            "raw_exit_zero": None,
            "differential": False,
            "new_regressions": [],
            "exit_code": None,
            "wall_time_sec": 0.0,
            "status": "mock_not_executed",
        }

    patch_path = run_dir / "model.patch"
    if not patch_path.exists():
        return {"ran": False, "passed": None, "status": "missing_model_patch"}

    eval_out = run_dir / "evaluation"
    eval_out.mkdir(parents=True, exist_ok=True)
    (eval_out / "official_test.patch").write_text(test_patch or "", encoding="utf-8")

    # Optional cached gold baseline for differential comparison
    gold_baseline: dict[str, Any] | None = None
    if gold_patch is not None:
        base_dir = gold_baselines_dir or (run_dir.parent / ".gold_baselines")
        base_dir.mkdir(parents=True, exist_ok=True)
        cache_file = base_dir / f"{instance_id}__gold_full.json"
        if cache_file.exists():
            gold_baseline = json.loads(cache_file.read_text(encoding="utf-8"))
        else:
            g_res = _run_suite_in_docker(
                docker_image=docker_image,
                model_patch_text=gold_patch,
                test_patch_text=test_patch,
                test_cmds=test_cmds,
                rebuild_cmds=rebuild_cmds,
                timeout_sec=timeout_sec,
            )
            gold_baseline = {
                "instance_id": instance_id,
                "test_cmds": g_res["test_cmds"],
                "exit_code": g_res["exit_code"],
                "raw_exit_zero": g_res["raw_exit_zero"],
                "counts": g_res["counts"],
                "summary_line": g_res["summary_line"],
                "failed_tests": g_res["failed_tests"],
                "wall_time_sec": g_res["wall_time_sec"],
                "status_map": g_res["status_map"],
            }
            cache_file.write_text(json.dumps(gold_baseline, indent=2), encoding="utf-8")

    agent_patch_text = patch_path.read_text(encoding="utf-8")
    a_res = _run_suite_in_docker(
        docker_image=docker_image,
        model_patch_text=agent_patch_text,
        test_patch_text=test_patch,
        test_cmds=test_cmds,
        rebuild_cmds=rebuild_cmds,
        timeout_sec=timeout_sec,
    )
    (eval_out / "full_repo_tests.stdout.log").write_text(a_res["stdout"], encoding="utf-8")
    (eval_out / "full_repo_tests.stderr.log").write_text(a_res["stderr"], encoding="utf-8")

    differential = gold_baseline is not None and bool(gold_baseline.get("status_map"))
    new_regressions: list[str] = []
    p2p_regressions: list[str] = []
    out_of_pr_regressions: list[str] = []
    missing_tests: list[str] = []
    newly_skipped_tests: list[str] = []
    n_p2p_checked: int | None = None
    n_out_of_pr_checked: int | None = None
    n_hf_truncated_p2p_matched: int = 0
    out_of_pr_applicable: bool | None = None
    out_of_pr_passed: bool | None = None
    if differential and gold_baseline is not None:
        if f2p_ids is not None or p2p_ids is not None:
            diff_info = classify_differential_changes(
                gold_baseline["status_map"],
                a_res["status_map"],
                f2p_ids=f2p_ids or set(),
                p2p_ids=p2p_ids or set(),
            )
            p2p_regressions = diff_info["p2p_regressions"]
            out_of_pr_regressions = diff_info["out_of_pr_regressions"]
            missing_tests = diff_info["missing_tests"]
            newly_skipped_tests = diff_info["newly_skipped_tests"]
            new_regressions = diff_info["all_non_f2p_regressions"]
            n_p2p_checked = diff_info["n_p2p_checked"]
            n_out_of_pr_checked = diff_info["n_out_of_pr_checked"]
            n_hf_truncated_p2p_matched = diff_info["n_hf_truncated_p2p_matched"]
            out_of_pr_applicable = diff_info["out_of_pr_applicable"]
            out_of_pr_passed = (
                a_res["patch_applied"]
                and a_res["test_patch_applied"]
                and (not a_res["timed_out"])
                and len(a_res["status_map"]) > 0
                and len(out_of_pr_regressions) == 0
            ) if out_of_pr_applicable else None
        else:
            new_regressions = compute_differential_regressions(
                gold_baseline["status_map"],
                a_res["status_map"],
                exclude_ids=exclude_from_regressions,
            )
        passed = (
            a_res["patch_applied"]
            and a_res["test_patch_applied"]
            and (not a_res["timed_out"])
            and len(a_res["status_map"]) > 0
            and len(new_regressions) == 0
        )
    else:
        passed = a_res["raw_exit_zero"]

    return {
        "ran": True,
        "dry_run": False,
        "instance_id": instance_id,
        "test_cmds": a_res["test_cmds"],
        "patch_applied": a_res["patch_applied"],
        "test_patch_applied": a_res["test_patch_applied"],
        "agent_modified_test_patch_files": a_res["agent_modified_test_patch_files"],
        "agent_touched_test_files": a_res["agent_touched_test_files"],
        "differential": differential,
        "passed": passed,
        "raw_exit_zero": a_res["raw_exit_zero"],
        "timed_out": a_res["timed_out"],
        "exit_code": a_res["exit_code"],
        "wall_time_sec": a_res["wall_time_sec"],
        "summary_line": a_res["summary_line"],
        "counts": a_res["counts"],
        "failed_tests": a_res["failed_tests"][:100],
        "failed_tests_truncated": len(a_res["failed_tests"]) > 100,
        "new_regressions": new_regressions[:100],
        "p2p_regressions": p2p_regressions[:100],
        "out_of_pr_regressions": out_of_pr_regressions[:100],
        "missing_tests": missing_tests[:100],
        "newly_skipped_tests": newly_skipped_tests[:100],
        "n_p2p_checked": n_p2p_checked,
        "n_out_of_pr_checked": n_out_of_pr_checked,
        "n_hf_truncated_p2p_matched": n_hf_truncated_p2p_matched,
        "out_of_pr_applicable": out_of_pr_applicable,
        "out_of_pr_passed": out_of_pr_passed,
        "gold_baseline_summary": (
            {
                "counts": gold_baseline["counts"],
                "raw_exit_zero": gold_baseline["raw_exit_zero"],
                "failed_tests": gold_baseline["failed_tests"][:20],
            }
            if gold_baseline is not None
            else None
        ),
    }


def evaluate_patch(
    run_dir: Path,
    instance_id: str,
    dataset: str = "SWE-bench-Live/SWE-bench-Live",
    split: str = "lite",
    platform: str = "linux",
    swebench_live_dir: Path | None = None,
    dry_run: bool = False,
    full_repo_tests: bool = False,
    full_repo_only_if_resolved: bool = True,
    full_repo_timeout_sec: int = 300,
    task_row: dict[str, Any] | None = None,
    gold_baselines_dir: Path | None = None,
) -> dict[str, Any]:
    pred_path = run_dir / "predictions.json"
    if not pred_path.exists():
        raise FileNotFoundError(f"predictions.json not found in {run_dir}")

    if dry_run:
        preds = json.loads(pred_path.read_text(encoding="utf-8"))
        patch = (preds.get(instance_id) or {}).get("model_patch", "")
        result: dict[str, Any] = {
            "dry_run": True,
            "instance_id": instance_id,
            "dataset": dataset,
            "split": split,
            "resolved": None,
            "status": "mock_not_executed",
            "patch_non_empty": bool(patch.strip()),
            "eval_wall_time_sec": 0.0,
            "note": "Dry-run mode skips Docker test execution.",
        }
        if full_repo_tests:
            result["full_repo_tests"] = run_full_repo_tests(
                run_dir=run_dir,
                instance_id=instance_id,
                docker_image="mock",
                test_cmds=[],
                test_patch="",
                dry_run=True,
            )
        (run_dir / "test_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    live_dir = swebench_live_dir or Path(
        os.environ.get("SWEBENCH_LIVE_DIR", str(Path.home() / "SWE-bench-Live"))
    ).expanduser()
    if not (live_dir / "evaluation" / "evaluation.py").exists():
        raise FileNotFoundError(
            f"SWE-bench-Live repo not found at {live_dir}. "
            "Clone https://github.com/microsoft/SWE-bench-Live --recursive and set SWEBENCH_LIVE_DIR."
        )

    eval_out = run_dir / "evaluation"
    eval_out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "evaluation.evaluation",
        "--dataset", dataset,
        "--split", split,
        "--instance_ids", instance_id,
        "--platform", platform,
        "--patch_dir", str(pred_path.resolve()),
        "--output_dir", str(eval_out.resolve()),
        "--workers", "1",
        "--overwrite", "1",
    ]

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(live_dir), capture_output=True, text=True, errors="replace")
    eval_sec = round(time.perf_counter() - t0, 2)
    (eval_out / "eval_stdout.log").write_text(proc.stdout, encoding="utf-8")
    (eval_out / "eval_stderr.log").write_text(proc.stderr, encoding="utf-8")

    # Treat missing results.json as an explicit evaluation error instead of scraping stdout.
    results_json = eval_out / "results.json"
    eval_error: str | None = None
    raw_report: dict[str, Any] = {}
    if results_json.exists():
        raw_report = json.loads(results_json.read_text(encoding="utf-8"))
        if instance_id in (raw_report.get("error_ids") or []):
            resolved: bool | None = None
            eval_error = "evaluator_runtime_error"
        elif instance_id in (raw_report.get("incomplete_ids") or []):
            resolved = None
            eval_error = "evaluator_incomplete"
        else:
            resolved = instance_id in (raw_report.get("success_ids") or []) or raw_report.get("success", 0) == 1
    else:
        resolved = None
        eval_error = "missing_results_json"

    result = {
        "dry_run": False,
        "instance_id": instance_id,
        "dataset": dataset,
        "split": split,
        "resolved": resolved,
        "eval_error": eval_error,
        "eval_exit_code": proc.returncode,
        "eval_wall_time_sec": eval_sec,
        "raw_report": raw_report,
    }

    if full_repo_tests:
        if full_repo_only_if_resolved and not resolved:
            if resolved is None:
                result["full_repo_tests"] = {"ran": False, "status": f"skipped_{eval_error or 'unresolved'}"}
            else:
                result["full_repo_tests"] = {"ran": False, "status": "skipped_not_resolved"}
        else:
            row = task_row
            if row is None:
                from datasets import load_dataset
                ds = load_dataset(dataset, split=split)
                row = next((r for r in ds if r["instance_id"] == instance_id), None)
            if row is None:
                result["full_repo_tests"] = {"ran": False, "status": "instance_not_found"}
            else:
                f2p_ids = set(row.get("FAIL_TO_PASS") or [])
                p2p_ids = set(row.get("PASS_TO_PASS") or [])
                result["full_repo_tests"] = run_full_repo_tests(
                    run_dir=run_dir,
                    instance_id=instance_id,
                    docker_image=row["docker_image"],
                    test_cmds=row.get("test_cmds") or ["pytest -rA"],
                    test_patch=row.get("test_patch") or "",
                    rebuild_cmds=row.get("rebuild_cmds") or [],
                    gold_patch=row.get("patch") or "",
                    gold_baselines_dir=gold_baselines_dir,
                    f2p_ids=f2p_ids,
                    p2p_ids=p2p_ids,
                    timeout_sec=full_repo_timeout_sec,
                    dry_run=False,
                )

    (run_dir / "test_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a generated patch using SWE-bench-Live + differential suite.")
    parser.add_argument("--run-dir", required=True, type=Path, help="Run directory containing predictions.json.")
    parser.add_argument("--instance-id", required=True, help="SWE-bench-Live instance_id.")
    parser.add_argument("--dataset", default="SWE-bench-Live/SWE-bench-Live")
    parser.add_argument("--split", default="lite")
    parser.add_argument("--platform", default="linux")
    parser.add_argument("--swebench-live-dir", type=Path, default=None)
    parser.add_argument("--full-repo-tests", action="store_true", help="Also run differential full repository test suite.")
    parser.add_argument("--force-full-repo", action="store_true", help="Run full repo tests even if official tests failed.")
    parser.add_argument("--full-repo-timeout", type=int, default=300, help="Timeout in seconds for full-repo test suite.")
    parser.add_argument("--gold-baselines-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Skip Docker execution and write mock test_result.json.")
    args = parser.parse_args()

    res = evaluate_patch(
        run_dir=args.run_dir,
        instance_id=args.instance_id,
        dataset=args.dataset,
        split=args.split,
        platform=args.platform,
        swebench_live_dir=args.swebench_live_dir,
        dry_run=args.dry_run,
        full_repo_tests=args.full_repo_tests,
        full_repo_only_if_resolved=not args.force_full_repo,
        full_repo_timeout_sec=args.full_repo_timeout,
        gold_baselines_dir=args.gold_baselines_dir,
    )
    fr = res.get("full_repo_tests")
    fr_str = f" | full_repo_passed={fr.get('passed')} (diff={fr.get('differential')}, new_reg={len(fr.get('new_regressions') or [])})" if fr else ""
    print(f"Test evaluation saved to {args.run_dir / 'test_result.json'}: resolved={res['resolved']}{fr_str} (dry_run={res['dry_run']})")


if __name__ == "__main__":
    main()
