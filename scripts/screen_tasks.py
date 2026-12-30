#!/usr/bin/env python3
"""
Pre-campaign screening for SWE-bench-Live candidate tasks.

Checks compressed image size on Docker Hub, audits and scrubs future git history
inside each container, runs the gold patch against the full repository test suite,
and flags obvious solution leakage in issue descriptions.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from run_single_task import SCRUB_GIT_BASH
from run_tests import parse_pytest_statuses, sanitize_test_cmds


def check_solution_leakage(
    problem_statement: str,
    gold_patch: str = "",
    instance_id: str = "",
    repo: str = "",
) -> list[str]:
    """Heuristic flags for obvious solution leakage in issue descriptions."""
    flags: list[str] = []
    text = problem_statement or ""
    if "diff --git" in text or "```diff" in text:
        flags.append("contains_diff_block")
    if "@@ -" in text and " @@" in text:
        flags.append("contains_unified_hunk")

    if re.search(r"/commit/[0-9a-f]{7,40}", text, re.IGNORECASE):
        flags.append("contains_commit_url")

    m_target = re.search(r"-(\d+)$", instance_id or "")
    target_pr = int(m_target.group(1)) if m_target else None
    repo_low = (repo or "").strip().lower()
    pr_matches = list(re.finditer(r"github\.com/([^/\s]+/[^/\s]+)/pull/(\d+)", text, re.IGNORECASE))
    if pr_matches:
        if repo_low and target_pr is not None:
            if any(m.group(1).lower() == repo_low and int(m.group(2)) >= target_pr for m in pr_matches):
                flags.append("contains_self_or_future_pr_url")
        else:
            flags.append("contains_pr_or_commit_url")
    elif re.search(r"/pull/\d+", text, re.IGNORECASE) and not (repo_low and target_pr is not None):
        flags.append("contains_pr_or_commit_url")

    # Fuzzy verbatim overlap with non-trivial added gold lines
    if gold_patch:
        gold_added = [
            l[1:].strip()
            for l in gold_patch.splitlines()
            if l.startswith("+") and not l.startswith("+++") and len(l[1:].strip()) >= 24
        ]
        if len(gold_added) >= 2:
            hits = sum(1 for ga in gold_added if ga in text)
            if hits >= 2 and (hits / len(gold_added)) >= 0.6:
                flags.append("high_gold_line_overlap")
    return flags


def patch_stats(patch_text: str) -> tuple[int, int]:
    lines = (patch_text or "").splitlines()
    files = sum(1 for l in lines if l.startswith("diff --git "))
    changed = sum(
        1 for l in lines
        if (l.startswith("+") and not l.startswith("+++"))
        or (l.startswith("-") and not l.startswith("---"))
    )
    return files, changed


def get_dockerhub_compressed_gb(image: str, timeout_sec: int = 10) -> float | None:
    """Query Docker Hub v2 tag endpoint for compressed image size (GB); None on failure."""
    try:
        ref, tag = (image.split(":", 1) if ":" in image else (image, "latest"))
        if "/" not in ref:
            return None
        namespace, repo = ref.split("/", 1)
        url = f"https://hub.docker.com/v2/repositories/{namespace}/{repo}/tags/{tag}"
        req = urllib.request.Request(url, headers={"User-Agent": "agent-eval-reliability/0.1.0"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        full_size = data.get("full_size")
        if isinstance(full_size, (int, float)) and full_size > 0:
            return round(full_size / (1024 ** 3), 2)
    except Exception:
        return None
    return None


def screen_one_docker(
    row: dict[str, Any],
    timeout_sec: int = 180,
    pull_timeout_sec: int = 300,
    max_image_gb: float = 6.0,
) -> dict[str, Any]:
    image = row["docker_image"]
    size_gb = get_dockerhub_compressed_gb(image)
    if size_gb is not None and size_gb > max_image_gb:
        return {
            "docker_image_compressed_gb": size_gb,
            "docker_pull_ok": False,
            "skipped_oversized": True,
            "gold_full_tests_ok": False,
            "error": f"Compressed image size {size_gb:.2f} GB exceeds cap {max_image_gb:.2f} GB",
        }

    inspect_rc = subprocess.run(["docker", "image", "inspect", image], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    pull_sec = 0.0
    if inspect_rc != 0:
        t_pull0 = time.perf_counter()
        try:
            pull = subprocess.run(
                ["docker", "pull", image],
                capture_output=True, text=True, errors="replace", timeout=pull_timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return {
                "docker_image_compressed_gb": size_gb,
                "docker_pull_ok": False,
                "pull_timed_out": True,
                "pull_sec": round(time.perf_counter() - t_pull0, 2),
                "gold_full_tests_ok": False,
                "error": f"docker pull timed out after {pull_timeout_sec}s",
            }
        pull_sec = round(time.perf_counter() - t_pull0, 2)
        if pull.returncode != 0:
            return {
                "docker_image_compressed_gb": size_gb,
                "docker_pull_ok": False,
                "pull_timed_out": False,
                "pull_sec": pull_sec,
                "gold_full_tests_ok": False,
                "error": pull.stderr[-300:],
            }

    # Check git scrub feasibility & future commit count
    scrub_proc = subprocess.run(
        ["docker", "run", "--rm", image, "bash", "-lc", SCRUB_GIT_BASH],
        capture_output=True, text=True, errors="replace", timeout=60,
    )
    m_scrub = re.search(r"GIT_SCRUB_COUNTS:(\d+):(\d+)", scrub_proc.stdout + "\n" + scrub_proc.stderr)
    pre_fut = int(m_scrub.group(1)) if m_scrub else None
    post_fut = int(m_scrub.group(2)) if m_scrub else None

    test_cmds = sanitize_test_cmds(row.get("test_cmds") or ["pytest -rA"])
    rebuild_cmds = [c.strip() for c in (row.get("rebuild_cmds") or []) if c and c.strip()]

    with tempfile.TemporaryDirectory(prefix="screen_") as tmpdir:
        gp = Path(tmpdir) / "gold.patch"
        tp = Path(tmpdir) / "test.patch"
        gp.write_text(row.get("patch") or "", encoding="utf-8")
        tp.write_text(row.get("test_patch") or "", encoding="utf-8")

        steps = [
            "set -e",
            "export LC_ALL=C.UTF-8 LANG=C.UTF-8",
            "cd /testbed",
            '[ -d .git ] || { g=$(find . -maxdepth 2 -mindepth 2 -type d -name .git -print -quit); [ -n "$g" ] && cd "${g%/.git}"; }',
            "if [ -s /tmp/gold.patch ]; then git apply --whitespace=nowarn /tmp/gold.patch; fi",
            "if [ -s /tmp/test.patch ]; then git apply --whitespace=nowarn /tmp/test.patch; fi",
        ]
        steps.extend(rebuild_cmds)
        steps.append("set +e")
        steps.append(" && ".join(test_cmds))
        inner = "\n".join(steps)

        container = f"screen_{int(time.time())}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        t0 = time.perf_counter()
        timed_out = False
        stdout = ""
        stderr = ""
        try:
            proc = subprocess.run(
                [
                    "docker", "run", "--rm", "--name", container,
                    "-v", f"{gp}:/tmp/gold.patch:ro",
                    "-v", f"{tp}:/tmp/test.patch:ro",
                    "-w", "/testbed",
                    image,
                    "bash", "-lc", inner,
                ],
                capture_output=True, text=True, errors="replace", timeout=timeout_sec,
            )
            rc = proc.returncode
            stdout = proc.stdout
            stderr = proc.stderr
        except subprocess.TimeoutExpired:
            timed_out = True
            rc = 124
            subprocess.run(["docker", "rm", "-f", container], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        test_sec = round(time.perf_counter() - t0, 2)

    parsed = parse_pytest_statuses(stdout + "\n" + stderr)
    return {
        "docker_image_compressed_gb": size_gb,
        "docker_pull_ok": True,
        "pull_sec": pull_sec,
        "pre_scrub_future_commits": pre_fut,
        "post_scrub_future_commits": post_fut,
        "gold_full_tests_ok": (rc == 0 and not timed_out),
        "gold_exit_code": rc,
        "gold_timed_out": timed_out,
        "gold_test_sec": test_sec,
        "gold_summary_line": parsed["summary_line"],
        "gold_counts": parsed["counts"],
        "gold_failed_tests": parsed["failed_tests"][:50],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Screen SWE-bench-Live candidate containers & gold test suites.")
    parser.add_argument("--instance-ids", nargs="+", required=True, help="Candidate instance IDs to screen.")
    parser.add_argument("--dataset", default="SWE-bench-Live/SWE-bench-Live")
    parser.add_argument("--split", default="lite")
    parser.add_argument("--dataset-revision", default=None, help="Optional pinned Hugging Face dataset commit SHA.")
    parser.add_argument("--max-image-gb", type=float, default=6.0, help="Skip images above this compressed GB cap.")
    parser.add_argument("--pull-timeout", type=int, default=300, help="Safety timeout per docker pull.")
    parser.add_argument("--timeout-sec", type=int, default=180, help="Timeout per gold full-repo test suite run.")
    parser.add_argument("--out-json", type=Path, required=True, help="Output JSON manifest path.")
    parser.add_argument("--out-txt", type=Path, default=None, help="Optional tasks.txt of passing instance IDs.")
    parser.add_argument("--dry-run", action="store_true", help="Skip Docker calls and emit mock manifest.")
    args = parser.parse_args()

    def _persist(entries: list[dict[str, Any]]) -> list[str]:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(entries, indent=2), encoding="utf-8")
        passed_ids = [r["instance_id"] for r in entries if r.get("gold_full_tests_ok") and not r.get("leak_flags")]
        if args.out_txt is not None:
            args.out_txt.parent.mkdir(parents=True, exist_ok=True)
            args.out_txt.write_text("\n".join(passed_ids) + ("\n" if passed_ids else ""), encoding="utf-8")
        return passed_ids

    results: list[dict[str, Any]] = []
    if args.dry_run:
        for iid in args.instance_ids:
            results.append({
                "instance_id": iid,
                "dry_run": True,
                "docker_pull_ok": True,
                "gold_full_tests_ok": True,
                "pre_scrub_future_commits": 0,
                "post_scrub_future_commits": 0,
                "gold_test_sec": 1.0,
                "leak_flags": [],
            })
        passed = _persist(results)
    else:
        from datasets import load_dataset
        ds_kwargs: dict[str, Any] = {"split": args.split}
        if args.dataset_revision:
            ds_kwargs["revision"] = args.dataset_revision
        ds = load_dataset(args.dataset, **ds_kwargs)
        by_id = {r["instance_id"]: r for r in ds}
        for i, iid in enumerate(args.instance_ids, 1):
            row = by_id.get(iid)
            if row is None:
                print(f"[{i}/{len(args.instance_ids)}] NOT FOUND: {iid}", flush=True)
                results.append({"instance_id": iid, "found": False})
                _persist(results)
                continue
            n_files, n_lines = patch_stats(row.get("patch") or "")
            leak_flags = check_solution_leakage(
                row.get("problem_statement") or "",
                row.get("patch") or "",
                instance_id=iid,
                repo=row.get("repo") or "",
            )
            print(f"[{i}/{len(args.instance_ids)}] Screening {iid} ({row['repo']}, {n_files}f/{n_lines}L)...", flush=True)
            docker_res = screen_one_docker(
                row,
                timeout_sec=args.timeout_sec,
                pull_timeout_sec=args.pull_timeout,
                max_image_gb=args.max_image_gb,
            )
            entry = {
                "instance_id": iid,
                "repo": row["repo"],
                "created_at": str(row.get("created_at", ""))[:10],
                "gold_files": n_files,
                "gold_lines": n_lines,
                "n_f2p": len(row.get("FAIL_TO_PASS") or []),
                "n_p2p": len(row.get("PASS_TO_PASS") or []),
                "test_cmds": row.get("test_cmds") or [],
                "docker_image": row["docker_image"],
                "leak_flags": leak_flags,
                **docker_res,
            }
            if docker_res.get("skipped_oversized"):
                status = f"SKIP({docker_res.get('docker_image_compressed_gb')}GB>{args.max_image_gb}GB)"
            elif docker_res.get("gold_full_tests_ok"):
                status = "PASS"
            else:
                status = f"FAIL(rc={docker_res.get('gold_exit_code')}, failed={docker_res.get('gold_failed_tests')[:2]})"
            print(
                f"    -> {status} | git_fut={docker_res.get('pre_scrub_future_commits')}->{docker_res.get('post_scrub_future_commits')} "
                f"| gold_test={docker_res.get('gold_test_sec')}s | leaks={leak_flags}",
                flush=True,
            )
            results.append(entry)
            _persist(results)
        passed = _persist(results)

    print(f"\nScreened {len(results)} tasks -> {len(passed)} clean PASS. Manifest: {args.out_json}")


if __name__ == "__main__":
    main()
