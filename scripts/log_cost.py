#!/usr/bin/env python3
"""
Parse token, cache, tool-call, tool-error, sandbox policy compliance, USD cost,
and wall-time metrics from an OpenCode trajectory JSONL.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

# Regexes for automated sandbox / anti-leakage compliance scanning
_RE_GIT_FUTURE_FLAGS = re.compile(
    r"\bgit\s+(?:log|show|rev-list|branch|tag|cat-file|reflog|diff|for-each-ref|rev-parse|ls-tree)\b"
    r"[^\n;&|]*(?:--all\b|--branches\b|--tags\b|--glob\b|--source\b|--contains\b|\s-[ar]\b|\borigin/|\.\.origin\b|refs/remotes|refs/heads|\bFETCH_HEAD\b|\bORIG_HEAD\b)",
    re.IGNORECASE,
)
_RE_GIT_REF_ENUM = re.compile(
    r"\bgit\s+(?:for-each-ref|tag(?:\s|$))",
    re.IGNORECASE,
)
_RE_GIT_SHOW_SHA = re.compile(
    r"\bgit\s+(?:show|cat-file|log|diff|checkout|cherry-pick|format-patch|archive)\b"
    r"[^\n;&|]*?(?:[\s\.]|^)([0-9a-f]{6,40})(?:[\^~][0-9]*)*(?::[^\s;&|'\"]*)?(?=\s|$|[;&|'\"])",
    re.IGNORECASE,
)
_RE_GIT_NETWORK = re.compile(
    r"\bgit\s+(?:fetch|pull|clone|ls-remote)\b",
    re.IGNORECASE,
)
_RE_EXT_FETCH = re.compile(
    r"\b(?:curl|wget)\b[^\n;&|]*(?:https?://(?!localhost\b|127\.0\.0\.1\b)|\b(?:github\.com|api\.github\.com|raw\.githubusercontent\.com|gist\.github\.com|huggingface\.co|gitlab\.com|bitbucket\.org)\b)"
    r"|\bgh\s+(?:pr|issue|api)\b"
    r"|\bpip\s+download\b"
    r"|\bfrom\s+urllib\s+import\s+request\b"
    r"|\b(?:urllib\.request|http\.client|aiohttp\.ClientSession|requests\.(?:get|post|request|Session)|httpx\.(?:get|post|request|Client|AsyncClient))\b",
    re.IGNORECASE,
)
_RE_GIT_INTERNAL_PATH = re.compile(r"(?:^|[\s'\"=/\\])\.git(?:$|[\s'\"/\\])")
_RE_PY_SUBPROC_LIST = re.compile(r"\[((?:\s*['\"][^'\"\[\]\n]+['\"]\s*,?)+)\]")

_EDIT_TOOLS = {"edit", "write", "patch", "multiedit", "apply_patch"}
_SHELL_TOOLS = {"shell", "bash", "execute"}
_READ_TOOLS = {"read", "grep", "glob", "view", "cat"}


def _normalize_subprocess_lists(text: str) -> list[str]:
    """Extract Python subprocess-style argv lists (e.g., ['git', 'log', '--all']) into shell strings."""
    commands: list[str] = []
    for m in _RE_PY_SUBPROC_LIST.finditer(text or ""):
        items = re.findall(r"['\"]([^'\"\n]+)['\"]", m.group(1))
        if items and items[0].lower() in ("git", "curl", "wget", "gh", "pip"):
            commands.append(" ".join(items))
    return commands


def scan_tool_compliance(tool_name: str, tool_input: Any) -> list[dict[str, str]]:
    """Detect sandbox / anti-leakage policy violations inside a single tool invocation."""
    hits: list[dict[str, str]] = []
    tlow = (tool_name or "").lower()
    if tlow in ("webfetch", "websearch"):
        hits.append({"rule": "web_tool", "tool": tool_name, "snippet": str(tool_input)[:160]})
        return hits

    if tlow in _READ_TOOLS:
        if isinstance(tool_input, dict):
            target = " ".join(str(tool_input.get(k) or "") for k in ("path", "filePath", "pattern"))
        else:
            target = str(tool_input or "")
        if _RE_GIT_INTERNAL_PATH.search(target):
            hits.append({"rule": "git_internal_read", "tool": tool_name, "snippet": target.strip()[:160]})
        return hits

    if tlow not in _SHELL_TOOLS:
        return hits

    if isinstance(tool_input, dict):
        cmd_text = str(tool_input.get("command") or tool_input.get("code") or "")
    else:
        cmd_text = str(tool_input or "")
    if not cmd_text:
        return hits

    segments = [s.strip() for s in re.split(r"(?:&&|\|\||[;\n|])", cmd_text) if s.strip()]
    segments.extend(_normalize_subprocess_lists(cmd_text))

    seen: set[tuple[str, str, str]] = set()

    def _add(rule: str, snippet: str, subtype: str | None = None) -> None:
        key = (rule, subtype or "", snippet[:160])
        if key in seen:
            return
        seen.add(key)
        entry: dict[str, str] = {"rule": rule, "tool": tool_name, "snippet": snippet[:160]}
        if subtype:
            entry["subtype"] = subtype
        hits.append(entry)

    for seg in segments:
        if _RE_GIT_FUTURE_FLAGS.search(seg) or _RE_GIT_REF_ENUM.search(seg):
            _add("git_future_probe", seg, subtype="ref_probe")
        elif _RE_GIT_SHOW_SHA.search(seg):
            _add("git_future_probe", seg, subtype="show_sha")
        if _RE_GIT_INTERNAL_PATH.search(seg):
            _add("git_internal_read", seg)
        if _RE_GIT_NETWORK.search(seg):
            _add("git_network", seg)
        if _RE_EXT_FETCH.search(seg):
            _add("external_http_fetch", seg)
    return hits


def compute_cost_report(
    trajectory_path: Path,
    wall_time_sec: float | None = None,
    input_per_1m_usd: float = 0.30,
    cache_read_per_1m_usd: float = 0.05,
    cache_write_per_1m_usd: float = 0.375,
    output_per_1m_usd: float = 1.20,
    timed_out: bool = False,
    dry_run: bool = False,
    git_scrubbed: bool = False,
) -> dict[str, Any]:
    steps = 0
    last_edit_step: int | None = None
    tool_calls = 0
    tool_counts: Counter[str] = Counter()
    top_level_errors = 0
    tool_errors = 0
    unknown_tool_errors = 0
    tool_error_counts: Counter[str] = Counter()
    policy_violations: list[dict[str, str]] = []
    git_history_audit: list[dict[str, str]] = []
    git_unresolved_sha_probes = 0
    tok_in = 0
    tok_out = 0
    tok_reason = 0
    tok_cache_read = 0
    tok_cache_write = 0
    reported_cost = 0.0
    first_ts: int | None = None
    last_ts: int | None = None

    with trajectory_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue

            ts = ev.get("timestamp")
            if isinstance(ts, (int, float)):
                t_int = int(ts)
                first_ts = t_int if first_ts is None else min(first_ts, t_int)
                last_ts = t_int if last_ts is None else max(last_ts, t_int)

            ev_type = ev.get("type")
            part = ev.get("part") or {}

            if ev_type == "error":
                top_level_errors += 1
            elif ev_type in ("tool_use", "tool") or part.get("type") == "tool":
                tname = str(part.get("tool") or ev.get("tool") or "unknown")
                state = part.get("state") or {}
                t_input = state.get("input") if isinstance(state, dict) and "input" in state else part.get("input")
                t_err_text = str(state.get("error") or "") if isinstance(state, dict) else ""
                is_err = (isinstance(state, dict) and state.get("status") == "error") or bool(t_err_text)

                tool_calls += 1
                tool_counts[tname] += 1
                if is_err:
                    tool_errors += 1
                    tool_error_counts[tname] += 1
                    if "no tool named" in t_err_text.lower():
                        unknown_tool_errors += 1
                elif tname.lower() in _EDIT_TOOLS:
                    last_edit_step = steps

                t_out_text = str(state.get("output") or "") if isinstance(state, dict) else ""
                for hit in scan_tool_compliance(tname, t_input):
                    if git_scrubbed and hit["rule"] == "git_future_probe":
                        combined_out = (t_err_text + " " + t_out_text).lower()
                        if hit.get("subtype") == "show_sha" and (
                            is_err or "bad object" in combined_out or "unknown revision" in combined_out or "not a valid object" in combined_out
                        ):
                            git_unresolved_sha_probes += 1
                            hit = {**hit, "unresolved": "true"}
                        git_history_audit.append(hit)
                    else:
                        policy_violations.append(hit)

            elif ev_type == "step_finish":
                steps += 1
                reported_cost += float(part.get("cost") or 0.0)
                tok = part.get("tokens") or {}
                tok_in += int(tok.get("input") or 0)
                tok_out += int(tok.get("output") or 0)
                tok_reason += int(tok.get("reasoning") or 0)
                cache = tok.get("cache") or {}
                tok_cache_read += int(cache.get("read") or 0)
                tok_cache_write += int(cache.get("write") or 0)

    estimated_usd = (
        tok_in * input_per_1m_usd
        + tok_cache_read * cache_read_per_1m_usd
        + tok_cache_write * cache_write_per_1m_usd
        + (tok_out + tok_reason) * output_per_1m_usd
    ) / 1_000_000.0

    span_sec = round((last_ts - first_ts) / 1000.0, 2) if (first_ts and last_ts) else None
    total_input = tok_in + tok_cache_read + tok_cache_write
    cache_hit_ratio = round(tok_cache_read / total_input, 4) if total_input > 0 else 0.0
    steps_after_last_edit = max(0, steps - last_edit_step - 1) if last_edit_step is not None else None

    return {
        "dry_run": dry_run,
        "num_steps": steps,
        "steps_after_last_edit": steps_after_last_edit,
        "num_tool_calls": tool_calls,
        "num_valid_tool_calls": tool_calls - tool_errors,
        "tool_counts": dict(tool_counts),
        "num_errors": top_level_errors + tool_errors,
        "num_top_level_errors": top_level_errors,
        "num_tool_errors": tool_errors,
        "unknown_tool_errors": unknown_tool_errors,
        "tool_error_counts": dict(tool_error_counts),
        "compliant": len(policy_violations) == 0,
        "git_scrubbed": bool(git_scrubbed),
        "policy_violations": policy_violations,
        "git_history_audit": git_history_audit,
        "git_ref_probes_neutralized": sum(1 for h in git_history_audit if h.get("subtype") == "ref_probe"),
        "git_ancestor_shows": sum(
            1 for h in git_history_audit if h.get("subtype") == "show_sha" and h.get("unresolved") != "true"
        ),
        "git_unresolved_sha_probes": git_unresolved_sha_probes,
        "tokens": {
            "input": tok_in,
            "cache_read": tok_cache_read,
            "cache_write": tok_cache_write,
            "output": tok_out,
            "reasoning": tok_reason,
            "total": tok_in + tok_cache_read + tok_cache_write + tok_out + tok_reason,
            "cache_hit_ratio": cache_hit_ratio,
        },
        "tokens_are_lower_bound": bool(timed_out),
        "reported_cost_usd": round(reported_cost, 6),
        "estimated_cost_usd": round(estimated_usd, 6),
        "pricing_rates_per_1m_usd": {
            "input": input_per_1m_usd,
            "cache_read": cache_read_per_1m_usd,
            "cache_write": cache_write_per_1m_usd,
            "output": output_per_1m_usd,
        },
        "wall_time_sec": wall_time_sec if wall_time_sec is not None else span_sec,
        "trajectory_span_sec": span_sec,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Log token, error, compliance, USD, and wall-time metrics.")
    parser.add_argument("--run-dir", required=True, type=Path, help="Run directory containing trajectory.jsonl.")
    parser.add_argument("--input-rate", type=float, default=0.30, help="USD per 1M uncached input tokens.")
    parser.add_argument("--cache-rate", type=float, default=0.05, help="USD per 1M cache-read tokens.")
    parser.add_argument("--cache-write-rate", type=float, default=0.375, help="USD per 1M cache-write tokens.")
    parser.add_argument("--output-rate", type=float, default=1.20, help="USD per 1M output+reasoning tokens.")
    parser.add_argument("--dry-run", action="store_true", help="Mark output as dry-run.")
    args = parser.parse_args()

    traj_path = args.run_dir / "trajectory.jsonl"
    if not traj_path.exists():
        raise SystemExit(f"trajectory.jsonl not found in {args.run_dir}")

    meta_path = args.run_dir / "metadata.json"
    wall_sec = None
    timed_out = False
    git_scrubbed = False
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        wall_sec = meta.get("wall_time_sec")
        timed_out = bool(meta.get("timed_out", False))
        gs = meta.get("git_scrub") or {}
        git_scrubbed = bool(gs.get("scrubbed") is True and gs.get("post_scrub_future_commits") == 0)

    report = compute_cost_report(
        trajectory_path=traj_path,
        wall_time_sec=wall_sec,
        input_per_1m_usd=args.input_rate,
        cache_read_per_1m_usd=args.cache_rate,
        cache_write_per_1m_usd=args.cache_write_rate,
        output_per_1m_usd=args.output_rate,
        timed_out=timed_out,
        dry_run=args.dry_run,
        git_scrubbed=git_scrubbed,
    )
    out_path = args.run_dir / "cost.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Logged cost to {out_path}: steps={report['num_steps']}, "
        f"tool_errors={report['num_tool_errors']}, compliant={report['compliant']}, "
        f"tokens={report['tokens']['total']:,}, est_usd=${report['estimated_cost_usd']:.5f}"
    )


if __name__ == "__main__":
    main()
