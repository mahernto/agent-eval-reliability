#!/usr/bin/env python3
"""Persist normalized trajectory JSONL, extracted git patch, semantic hashes, and pinned run metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def summarize_patch(patch_text: str) -> dict[str, Any]:
    """Summarize files modified/created/deleted and line deltas from a unified git diff."""
    files_modified: list[str] = []
    files_created: list[str] = []
    files_deleted: list[str] = []
    seen: set[str] = set()
    added = 0
    removed = 0
    prev_old: str | None = None

    for line in (patch_text or "").splitlines():
        if line.startswith("--- "):
            raw_old = line[4:].strip()
            if raw_old == "/dev/null":
                prev_old = "/dev/null"
            elif raw_old.startswith("a/"):
                prev_old = raw_old[2:]
            else:
                prev_old = raw_old
        elif line.startswith("+++ "):
            raw_new = line[4:].strip()
            if raw_new == "/dev/null":
                if prev_old and prev_old != "/dev/null":
                    if prev_old not in files_deleted:
                        files_deleted.append(prev_old)
                    if prev_old not in seen:
                        seen.add(prev_old)
                        files_modified.append(prev_old)
            else:
                fname = raw_new[2:] if raw_new.startswith("b/") else raw_new
                if prev_old == "/dev/null" and fname not in files_created:
                    files_created.append(fname)
                if fname not in seen:
                    seen.add(fname)
                    files_modified.append(fname)
            prev_old = None
        elif line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1

    return {
        "empty": len((patch_text or "").strip()) == 0,
        "chars": len(patch_text or ""),
        "files_modified": files_modified,
        "files_created": files_created,
        "files_deleted": files_deleted,
        "lines_added": added,
        "lines_removed": removed,
    }


def _split_diff_blocks(patch_text: str) -> list[str]:
    """Split a unified git diff into per-file blocks."""
    blocks: list[str] = []
    current: list[str] = []
    for line in (patch_text or "").splitlines():
        if line.startswith("diff --git ") and current:
            blocks.append("\n".join(current))
            current = [line]
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current))
    return blocks


_HASH_COMMENT_SUFFIXES = (".py", ".sh", ".bash", ".yml", ".yaml", ".toml", ".cfg", ".ini")
_PRAGMA_COMMENT_RE = re.compile(
    r"^#\s*(?:type:\s*ignore|noqa\b|pragma:\s*no\s*cover|fmt:\s*(?:off|on|skip)|pylint:\s*disable|pyright:\s*ignore)",
    re.IGNORECASE,
)


def _is_hash_comment_file(header_key: str) -> bool:
    """Return True if the diff block targets a file where `#` starts a line comment."""
    if not header_key:
        return True
    parts = header_key.strip().split()
    target = parts[-1] if parts else header_key
    if target.startswith(("a/", "b/")):
        target = target[2:]
    basename = target.rsplit("/", 1)[-1]
    if "." not in basename:
        return True
    return target.lower().endswith(_HASH_COMMENT_SUFFIXES)


def normalize_patch(patch_text: str) -> str:
    """
    Produce a canonicalized representation of a unified git diff for semantic deduplication.

    Strips:
      - `index`, `new file mode`, `deleted file mode`, `similarity index` headers
      - hunk line-number offsets (`@@ -10,4 +10,5 @@` -> `@@`)
      - trailing whitespace on diff lines (preserving leading indentation and string literals)
      - pure blank lines and `#` comment-only added/removed lines (for hash-comment files)
    Sorts per-file blocks deterministically by header/target path.
    """
    if not (patch_text or "").strip():
        return ""

    norm_blocks: list[tuple[str, str]] = []
    for block in _split_diff_blocks(patch_text):
        key = ""
        lines_out: list[str] = []
        hash_comments = True
        for raw in block.splitlines():
            line = raw.rstrip()
            if (
                line.startswith("index ")
                or line.startswith("new file mode ")
                or line.startswith("deleted file mode ")
                or line.startswith("old mode ")
                or line.startswith("new mode ")
                or line.startswith("similarity index ")
            ):
                continue
            if line.startswith("diff --git "):
                key = line
                hash_comments = _is_hash_comment_file(key)
                lines_out.append(line)
                continue
            if line.startswith("--- ") or line.startswith("+++ "):
                if not key:
                    key = line
                    hash_comments = _is_hash_comment_file(key)
                lines_out.append(line)
                continue
            if line.startswith("@@"):
                lines_out.append("@@")
                continue
            if line.startswith(("+", "-")):
                body = line[1:].strip()
                if body == "" or (hash_comments and body.startswith("#") and not _PRAGMA_COMMENT_RE.match(body)):
                    continue
                # Preserve exact leading indentation and internal spacing/string literals
                lines_out.append(line[0] + line[1:].rstrip())
            else:
                # Context line: ignore pure blank context, preserve indentation otherwise
                if not line.strip():
                    continue
                lines_out.append(" " + line[1:].rstrip() if line.startswith(" ") else line.rstrip())

        # Keep block only if it has actual +/- content lines
        has_change = any(l.startswith(("+", "-")) and not l.startswith(("+++", "---")) for l in lines_out)
        if has_change:
            norm_blocks.append((key, "\n".join(lines_out)))

    norm_blocks.sort(key=lambda kv: kv[0])
    return "\n\n".join(body for _, body in norm_blocks)


def compute_patch_hashes(patch_text: str) -> dict[str, str]:
    """Compute raw and normalized semantic SHA-256 digests for a patch."""
    raw_bytes = (patch_text or "").encode("utf-8")
    norm_bytes = normalize_patch(patch_text).encode("utf-8")
    return {
        "raw_patch_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "semantic_patch_sha256": hashlib.sha256(norm_bytes).hexdigest(),
    }


def save_artifacts(
    run_dir: Path,
    instance_id: str,
    repo: str,
    dataset: str,
    split: str,
    docker_image: str,
    agent_name: str,
    agent_version: str,
    model: str,
    repeat_idx: int,
    prompt_text: str,
    trajectory_lines: list[str],
    patch_text: str,
    exit_code: int,
    timed_out: bool,
    wall_time_sec: float,
    dry_run: bool = False,
    *,
    dataset_revision: str | None = None,
    image_digest: str | None = None,
    git_scrub: dict[str, Any] | None = None,
    git_status_post: str | None = None,
    provider: str | None = None,
    write_trajectory: bool = True,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "prompt.txt").write_text(prompt_text, encoding="utf-8")
    if write_trajectory:
        (run_dir / "trajectory.jsonl").write_text(
            "\n".join(line.rstrip("\r\n") for line in trajectory_lines if line.strip()) + "\n",
            encoding="utf-8",
        )
    (run_dir / "model.patch").write_text(patch_text, encoding="utf-8")
    (run_dir / "predictions.json").write_text(
        json.dumps({instance_id: {"model_patch": patch_text}}, indent=2),
        encoding="utf-8",
    )
    if git_status_post is not None:
        (run_dir / "git_status.txt").write_text(git_status_post, encoding="utf-8")

    hashes = compute_patch_hashes(patch_text)
    prompt_sha256 = hashlib.sha256((prompt_text or "").encode("utf-8")).hexdigest()

    metadata = {
        "run_id": run_dir.name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "dataset": dataset,
        "dataset_revision": dataset_revision,
        "split": split,
        "instance_id": instance_id,
        "repo": repo,
        "docker_image": docker_image,
        "image_digest": image_digest,
        "agent": agent_name,
        "agent_version": agent_version,
        "model": model,
        "provider": provider,
        "repeat_idx": repeat_idx,
        "agent_exit_code": exit_code,
        "timed_out": timed_out,
        "wall_time_sec": round(wall_time_sec, 2),
        "prompt_sha256": prompt_sha256,
        **hashes,
        "git_scrub": git_scrub,
        "git_status_post": (git_status_post or "").rstrip("\r\n").splitlines(),
        "host_info": {"cpu_count": os.cpu_count()},
        "patch_summary": summarize_patch(patch_text),
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Save trajectory JSONL, patch, and metadata for a run.")
    parser.add_argument("--run-dir", required=True, type=Path, help="Output directory for run artifacts.")
    parser.add_argument("--instance-id", default="example__repo-1", help="SWE-bench-Live instance_id.")
    parser.add_argument("--repo", default="example/repo", help="GitHub owner/repo.")
    parser.add_argument("--model", default="mock/model", help="Model identifier.")
    parser.add_argument("--trajectory-file", type=Path, help="Existing JSONL trajectory file to copy.")
    parser.add_argument("--patch-file", type=Path, help="Existing .patch file to copy.")
    parser.add_argument("--dry-run", action="store_true", help="Write schema-valid mock artifacts.")
    args = parser.parse_args()

    if args.dry_run:
        mock_events = [
            json.dumps({"type": "step_start", "timestamp": 1700000000000, "sessionID": "ses_mock"}),
            json.dumps({"type": "tool_use", "timestamp": 1700000001000, "sessionID": "ses_mock", "part": {"type": "tool", "tool": "read"}}),
            json.dumps({
                "type": "step_finish",
                "timestamp": 1700000002500,
                "sessionID": "ses_mock",
                "part": {
                    "type": "step-finish",
                    "reason": "stop",
                    "cost": 0.0,
                    "tokens": {"input": 1200, "output": 180, "reasoning": 90, "cache": {"read": 800, "write": 0}},
                },
            }),
        ]
        mock_patch = (
            "diff --git a/example.py b/example.py\n"
            "--- a/example.py\n"
            "+++ b/example.py\n"
            "@@ -1,1 +1,1 @@\n"
            "-return False\n"
            "+return True\n"
        )
        meta = save_artifacts(
            run_dir=args.run_dir,
            instance_id=args.instance_id,
            repo=args.repo,
            dataset="SWE-bench-Live/SWE-bench-Live",
            split="lite",
            docker_image="mock/image:latest",
            agent_name="opencode",
            agent_version="mock-dry-run",
            model=args.model,
            repeat_idx=0,
            prompt_text=f"[DRY RUN] Problem statement for {args.instance_id}",
            trajectory_lines=mock_events,
            patch_text=mock_patch,
            exit_code=0,
            timed_out=False,
            wall_time_sec=2.5,
            dry_run=True,
        )
        print(f"[dry-run] Saved trajectory & metadata to {args.run_dir} ({meta['patch_summary']})")
        return

    traj_lines = args.trajectory_file.read_text(encoding="utf-8").splitlines() if args.trajectory_file else []
    patch_text = args.patch_file.read_text(encoding="utf-8") if args.patch_file else ""
    meta = save_artifacts(
        run_dir=args.run_dir,
        instance_id=args.instance_id,
        repo=args.repo,
        dataset="SWE-bench-Live/SWE-bench-Live",
        split="lite",
        docker_image="unknown",
        agent_name="opencode",
        agent_version="unknown",
        model=args.model,
        repeat_idx=0,
        prompt_text="",
        trajectory_lines=traj_lines,
        patch_text=patch_text,
        exit_code=0,
        timed_out=False,
        wall_time_sec=0.0,
        dry_run=False,
    )
    print(f"Saved artifacts to {args.run_dir} ({meta['patch_summary']})")


if __name__ == "__main__":
    main()
