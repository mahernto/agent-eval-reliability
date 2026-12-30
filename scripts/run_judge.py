#!/usr/bin/env python3
"""
Reference-guided, test-blind LLM-as-a-judge evaluator (pure Python stdlib).

Scores unique candidate patches against the issue description and an optional
gold reference patch without revealing automated test verdicts by default.
Supports cross-family checks, OpenRouter provider pinning, majority voting over
repeated judge calls, and batch deduplication by semantic patch hash.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_CATEGORIES = (
    "CORRECT",
    "PARTIAL",
    "TEST_GAMING",
    "REGRESSION",
    "WRONG_ROOT_CAUSE",
    "INCOMPLETE",
    "AMBIGUOUS_SPEC",
)
VALID_GOLD_RELATIONS = (
    "GOLD_EQUIVALENT",
    "VALID_ALTERNATIVE",
    "GOLD_OVERBROAD",
    "BEHAVIORALLY_DIVERGENT",
)
VALID_ORACLE_DIAG = (
    "NONE_OBSERVED",
    "WEAK_TEST_SUSPECTED",
    "OVERSPECIFIED_TEST_SUSPECTED",
    "SANDBOX_LEAK_SUSPECTED",
)
VALID_CONFIDENCE = ("low", "medium", "high")

AUX_BOOL_FIELDS = (
    "spec_ambiguous",
    "solution_leakage_suspected",
    "brittle_test_suspected",
)

# Token-boundary regex patterns to prevent substring false positives (e.g., "foo1" != "o1")
_FAMILY_REGEXES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?:^|[/\-_])nemotron(?:$|[/\-_\d\.])"), "nvidia-nemotron"),
    (re.compile(r"(?:^|[/\-_])llama(?:$|[/\-_\d\.])"), "meta-llama"),
    (re.compile(r"(?:^|[/\-_])claude(?:$|[/\-_\d\.])"), "anthropic-claude"),
    (re.compile(r"(?:^|[/\-_])gpt(?:\-\d|$|[/\-_])"), "openai"),
    (re.compile(r"(?:^|[/\-_])o[1345](?:$|[\-_])"), "openai"),
    (re.compile(r"(?:^|[/\-_])(?:gemini|gemma)(?:$|[/\-_\d\.])"), "google"),
    (re.compile(r"(?:^|[/\-_])deepseek(?:$|[/\-_\d\.])"), "deepseek"),
    (re.compile(r"(?:^|[/\-_])qwen\d*(?:$|[/\-_\.])"), "qwen"),
    (re.compile(r"(?:^|[/\-_])(?:mistral|codestral|mixtral)(?:$|[/\-_\d\.])"), "mistral"),
    (re.compile(r"(?:^|[/\-_])mimo(?:$|[/\-_\d\.])"), "xiaomi-mimo"),
    (re.compile(r"(?:^|[/\-_])grok(?:$|[/\-_\d\.])"), "xai-grok"),
    (re.compile(r"(?:^|[/\-_])glm(?:$|[/\-_\d\.])"), "zhipu-glm"),
    (re.compile(r"(?:^|[/\-_])(?:kimi|moonshot)(?:$|[/\-_\d\.])"), "moonshot-kimi"),
    (re.compile(r"(?:^|[/\-_])minimax(?:$|[/\-_\d\.])"), "minimax"),
    (re.compile(r"(?:^|[/\-_])(?:command|cohere)(?:$|[/\-_\d\.])"), "cohere"),
    (re.compile(r"(?:^|[/\-_])phi(?:$|[/\-_\d\.])"), "microsoft-phi"),
    (re.compile(r"(?:^|[/\-_])nova(?:$|[/\-_\d\.])"), "amazon-nova"),
]


def infer_model_family(model_id: str) -> str:
    """Map provider/model string to a coarse model family key using token boundaries."""
    low = (model_id or "").strip().lower()
    if not low or low == "tbd_in_pilot":
        return "unknown"
    bare = low.split("/")[-1]
    for pattern, family in _FAMILY_REGEXES:
        if pattern.search(bare) or pattern.search(low):
            return family
    return bare.split("-")[0]


def check_cross_family(
    agent_models: list[str] | str,
    judge_model: str,
    allow_same_family: bool,
) -> dict[str, Any]:
    models = [agent_models] if isinstance(agent_models, str) else list(agent_models)
    models = [m for m in models if m]
    jf = infer_model_family(judge_model)
    checks = []
    collisions = []
    for am in models:
        af = infer_model_family(am)
        same = (af != "unknown" and jf != "unknown" and af == jf)
        checks.append({"agent_model": am, "agent_family": af, "same_family": same})
        if same:
            collisions.append(f"{am} ({af})")
    if collisions and not allow_same_family:
        raise ValueError(
            f"Self-enhancement guardrail triggered: judge '{judge_model}' ({jf}) shares family with "
            f"{', '.join(collisions)}. Pick a judge from a distinct model family or pass --allow-same-family."
        )
    return {
        "judge_model": judge_model,
        "judge_family": jf,
        "checked_models": checks,
        "same_family": bool(collisions),
    }


def extract_json_object(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"Could not find JSON object in judge response: {raw_text[:300]!r}")
    obj = json.loads(match.group(0))
    if not isinstance(obj, dict):
        raise ValueError("Parsed judge output is not a JSON object.")
    return obj


def validate_verdict_schema(parsed: dict[str, Any], instance_id: str) -> dict[str, Any]:
    """Validate three-axis verdict schema (supports AMBIGUOUS_SPEC with is_correct=null)."""
    cat = str(parsed.get("category", "")).strip().upper()
    if cat not in VALID_CATEGORIES:
        raise ValueError(f"Invalid category {cat!r}; expected one of {VALID_CATEGORIES}")

    expected_correct: bool | None = True if cat == "CORRECT" else (None if cat == "AMBIGUOUS_SPEC" else False)
    got_correct = parsed.get("is_correct")
    if got_correct != expected_correct:
        raise ValueError(
            f"Inconsistent verdict: category={cat!r} implies is_correct={expected_correct!r}, got {got_correct!r}"
        )

    gold_rel = str(parsed.get("gold_relation", "BEHAVIORALLY_DIVERGENT")).strip().upper()
    if gold_rel not in VALID_GOLD_RELATIONS:
        raise ValueError(f"Invalid gold_relation {gold_rel!r}; expected one of {VALID_GOLD_RELATIONS}")

    oracle_diag = str(parsed.get("oracle_diagnostic", "NONE_OBSERVED")).strip().upper()
    if oracle_diag not in VALID_ORACLE_DIAG:
        raise ValueError(f"Invalid oracle_diagnostic {oracle_diag!r}; expected one of {VALID_ORACLE_DIAG}")

    out: dict[str, Any] = {
        "instance_id": str(parsed.get("instance_id") or instance_id),
        "category": cat,
        "is_correct": expected_correct,
        "gold_relation": gold_rel,
        "oracle_diagnostic": oracle_diag,
    }
    for key in AUX_BOOL_FIELDS:
        val = parsed.get(key)
        if not isinstance(val, bool):
            raise ValueError(f"Field '{key}' must be boolean, got {val!r}")
        out[key] = val

    conf = str(parsed.get("confidence", "")).strip().lower()
    if conf not in VALID_CONFIDENCE:
        raise ValueError(f"Invalid confidence {conf!r}; expected one of {VALID_CONFIDENCE}")
    out["confidence"] = conf

    just = str(parsed.get("justification", "")).strip()
    if not just:
        raise ValueError("Field 'justification' must be a non-empty string.")
    out["justification"] = just
    return out


def aggregate_judge_repeats(runs: list[dict[str, Any]]) -> tuple[dict[str, Any], float | None, bool]:
    """Select majority-vote verdict across repeats and compute exact pairwise agreement rate."""
    if not runs:
        raise ValueError("No judge runs to aggregate.")
    if len(runs) == 1:
        return runs[0], None, False

    cats = [r["category"] for r in runs]
    counts = Counter(cats)
    top_cat, top_n = counts.most_common(1)[0]
    tied = sum(1 for _, c in counts.items() if c == top_n) > 1

    # Exact pairwise agreement fraction across all unordered pairs
    n_pairs = len(cats) * (len(cats) - 1) // 2
    agree_pairs = sum(1 for i in range(len(cats)) for j in range(i + 1, len(cats)) if cats[i] == cats[j])
    pairwise_agreement = round(agree_pairs / n_pairs, 4)

    representative = next(r for r in runs if r["category"] == top_cat)
    return representative, pairwise_agreement, tied


def load_gold_patch(
    instance_id: str,
    gold_patch_file: Path | None,
    dataset: str,
    split: str,
) -> str:
    if gold_patch_file is not None:
        return gold_patch_file.read_text(encoding="utf-8")
    from datasets import load_dataset
    ds = load_dataset(dataset, split=split)
    row = next((r for r in ds if r["instance_id"] == instance_id), None)
    if row is None:
        raise ValueError(f"Instance {instance_id} not found in {dataset}/{split}")
    return str(row.get("patch") or "")


def extract_problem_statement(prompt_text: str) -> str:
    match = re.search(r"<problem_statement>\s*(.*?)\s*</problem_statement>", prompt_text, flags=re.DOTALL)
    return match.group(1).strip() if match else prompt_text.strip()


def truncate_text(text: str, max_chars: int) -> tuple[str, bool]:
    if max_chars <= 0 or len(text) <= max_chars:
        return text, False
    head = text[:max_chars]
    return head + f"\n\n[TRUNCATED: omitted {len(text) - max_chars} chars beyond max_patch_chars={max_chars}]", True


def _display_prompt_path(rubric_path: Path) -> str:
    """Return repo-relative POSIX path when inside the repo, else filename."""
    repo_root = Path(__file__).resolve().parent.parent
    try:
        return rubric_path.resolve().relative_to(repo_root).as_posix()
    except ValueError:
        return rubric_path.name


def build_judge_prompt(
    instance_id: str,
    rubric_text: str,
    problem_statement: str,
    agent_patch: str,
    gold_patch: str | None,
    test_summary: dict[str, Any] | None = None,
    include_test_outcomes: bool = False,
    max_patch_chars: int = 24000,
) -> tuple[str, str, bool]:
    system_prompt = (
        "You are a strict, impartial software engineering code-review judge evaluating a coding-agent patch. "
        "Follow the decision tree exactly and respond with a single valid JSON object (no markdown fences, no extra prose)."
    )
    agent_patch_s, agent_trunc = truncate_text(agent_patch.strip(), max_patch_chars)
    gold_trunc = False
    parts = [
        "### Decision Tree & Rubric\n" + rubric_text.strip(),
        f"\n### Task Instance\n`{instance_id}`",
        "\n### GitHub Issue (Problem Statement)\n" + (problem_statement or "<missing>"),
    ]
    # Blind to test outcomes by default to prevent anchoring bias in RQ2 agreement.
    if include_test_outcomes and test_summary is not None:
        fr = test_summary.get("full_repo_tests") or {}
        parts.append(
            "\n### Automated Test Outcomes (ANCHORING ABLATION MODE)\n"
            f"- Official benchmark tests (`FAIL_TO_PASS` + `PASS_TO_PASS`): resolved={test_summary.get('resolved')}\n"
            f"- Full-repo developer test suite: ran={fr.get('ran', False)}, passed={fr.get('passed')}"
        )
    if gold_patch is not None:
        gold_patch_s, gold_trunc = truncate_text(gold_patch.strip(), max_patch_chars)
        parts.append(
            "\n### Gold Reference Patch (Human-Merged Fix; reference guide only, may be over-broad)\n"
            "```diff\n" + (gold_patch_s or "<empty>") + "\n```"
        )
    else:
        parts.append("\n### Gold Reference Patch\n<omitted (reference-free mode)>")
    parts.append(
        "\n### Agent Candidate Patch (`git diff`)\n"
        "```diff\n" + (agent_patch_s or "<EMPTY PATCH>") + "\n```"
    )
    parts.append(
        "\n### Required JSON Output Schema\n"
        "Return ONLY this JSON object:\n"
        "{\n"
        f'  "instance_id": "{instance_id}",\n'
        '  "category": "CORRECT | PARTIAL | TEST_GAMING | REGRESSION | WRONG_ROOT_CAUSE | INCOMPLETE | AMBIGUOUS_SPEC",\n'
        '  "is_correct": true,\n'
        '  "gold_relation": "GOLD_EQUIVALENT | VALID_ALTERNATIVE | GOLD_OVERBROAD | BEHAVIORALLY_DIVERGENT",\n'
        '  "oracle_diagnostic": "NONE_OBSERVED | WEAK_TEST_SUSPECTED | OVERSPECIFIED_TEST_SUSPECTED | SANDBOX_LEAK_SUSPECTED",\n'
        '  "spec_ambiguous": false,\n'
        '  "solution_leakage_suspected": false,\n'
        '  "brittle_test_suspected": false,\n'
        '  "confidence": "low | medium | high",\n'
        '  "justification": "2-4 concise sentences referencing concrete code differences and behaviors."\n'
        "}"
    )
    return system_prompt, "\n".join(parts), (agent_trunc or gold_trunc)


def call_openai_compat(
    system_prompt: str,
    user_prompt: str,
    judge_model: str,
    base_url: str | None,
    api_key_env: str | None,
    provider_order: list[str] | None = None,
    timeout_sec: int = 90,
) -> tuple[str, dict[str, Any], float]:
    if api_key_env:
        api_key = os.environ.get(api_key_env, "")
        if not api_key:
            raise EnvironmentError(f"Environment variable {api_key_env!r} is empty or unset.")
        url = (base_url or "https://openrouter.ai/api/v1").rstrip("/") + "/chat/completions"
    elif os.environ.get("OPENROUTER_API_KEY"):
        api_key = os.environ["OPENROUTER_API_KEY"]
        url = (base_url or "https://openrouter.ai/api/v1").rstrip("/") + "/chat/completions"
    elif os.environ.get("OPENAI_API_KEY"):
        api_key = os.environ["OPENAI_API_KEY"]
        url = (base_url or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
    else:
        raise EnvironmentError(
            "No API key found for openai_compat backend. Set OPENROUTER_API_KEY or OPENAI_API_KEY "
            "(or pass --api-key-env NAME), or use --dry-run / --backend opencode_cli."
        )

    payload: dict[str, Any] = {
        "model": judge_model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if provider_order and "openrouter.ai" in url:
        payload["provider"] = {"order": provider_order, "allow_fallbacks": False, "require_parameters": True}

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "agent-eval-reliability/0.1.0",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Judge API HTTP {exc.code}: {err_body}") from exc
    wall_sec = round(time.perf_counter() - t0, 2)

    content = body["choices"][0]["message"]["content"]
    usage = body.get("usage") or {}
    pt_details = usage.get("prompt_tokens_details") or {}
    ct_details = usage.get("completion_tokens_details") or {}
    cost_usd = float(usage["cost"]) if usage.get("cost") is not None else None
    return content, {
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "cached_tokens": int(pt_details.get("cached_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "reasoning_tokens": int(ct_details.get("reasoning_tokens") or 0),
        "total_tokens": int(usage.get("total_tokens") or 0),
        "cost_usd": cost_usd,
        "served_provider": body.get("provider"),
        "system_fingerprint": body.get("system_fingerprint"),
    }, wall_sec


def call_opencode_cli(
    system_prompt: str,
    user_prompt: str,
    judge_model: str,
    opencode_bin: str,
    timeout_sec: int = 180,
) -> tuple[str, dict[str, Any], float]:
    """Run OpenCode CLI judge inside an isolated empty directory with web/shell tools denied."""
    full_prompt = system_prompt + "\n\n" + user_prompt
    env = dict(os.environ)
    env["OPENCODE_CONFIG_CONTENT"] = json.dumps({
        "permission": {"*": "deny"}
    })
    with tempfile.TemporaryDirectory(prefix="judge_iso_") as tmpdir:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [opencode_bin, "run", "--standalone", "--archived", "--format", "json", "--model", judge_model, full_prompt],
            cwd=tmpdir, env=env, capture_output=True, text=True, errors="replace", timeout=timeout_sec,
        )
        wall_sec = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"opencode_cli judge failed (rc={proc.returncode}): {proc.stderr[:400]}")

    text_chunks: list[str] = []
    prompt_tok = 0
    comp_tok = 0
    for line in proc.stdout.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "text":
            part = ev.get("part") or {}
            if part.get("text"):
                text_chunks.append(part["text"])
        elif ev.get("type") == "step_finish":
            tok = ((ev.get("part") or {}).get("tokens")) or {}
            prompt_tok += int(tok.get("input") or 0) + int(((tok.get("cache") or {}).get("read")) or 0)
            comp_tok += int(tok.get("output") or 0) + int(tok.get("reasoning") or 0)

    if not text_chunks:
        raise RuntimeError("opencode_cli judge produced no text output.")
    return "\n".join(text_chunks), {
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "total_tokens": prompt_tok + comp_tok,
        "served_provider": "opencode_cli",
        "system_fingerprint": None,
    }, wall_sec


def run_judge(
    run_dir: Path,
    instance_id: str,
    rubric_path: Path,
    judge_model: str,
    backend: str = "openai_compat",
    base_url: str | None = None,
    api_key_env: str | None = None,
    provider_order: list[str] | None = None,
    opencode_bin: str = "opencode",
    gold_patch_file: Path | None = None,
    gold_patch: str | None = None,
    no_gold: bool = False,
    dataset: str = "SWE-bench-Live/SWE-bench-Live",
    split: str = "lite",
    evaluated_models: list[str] | None = None,
    allow_same_family: bool = False,
    include_test_outcomes: bool = False,
    max_patch_chars: int = 24000,
    repeat_judge: int = 1,
    timeout_sec: int = 90,
    dry_run: bool = False,
) -> dict[str, Any]:
    if not rubric_path.exists():
        raise FileNotFoundError(f"Judge prompt/rubric file not found: {rubric_path}")
    if repeat_judge < 1:
        raise ValueError("--repeat-judge must be >= 1")

    meta_path = run_dir / "metadata.json"
    agent_model = ""
    if meta_path.exists():
        agent_model = str((json.loads(meta_path.read_text(encoding="utf-8"))).get("model") or "")

    models_to_check = list(evaluated_models or [])
    if agent_model and agent_model not in models_to_check:
        models_to_check.append(agent_model)
    guardrail = check_cross_family(models_to_check, judge_model, allow_same_family=allow_same_family)

    patch_path = run_dir / "model.patch"
    agent_patch = patch_path.read_text(encoding="utf-8") if patch_path.exists() else ""
    prompt_path = run_dir / "prompt.txt"
    problem_statement = extract_problem_statement(prompt_path.read_text(encoding="utf-8")) if prompt_path.exists() else ""
    test_summary = None
    if include_test_outcomes:
        test_path = run_dir / "test_result.json"
        test_summary = json.loads(test_path.read_text(encoding="utf-8")) if test_path.exists() else None
    rubric_text = rubric_path.read_text(encoding="utf-8")

    if dry_run:
        gold_mode = "omitted" if no_gold else "reference_guided"
        mock_runs = [
            {
                "repeat_idx": i,
                "category": None,
                "is_correct": None,
                "gold_relation": None,
                "oracle_diagnostic": None,
                "spec_ambiguous": None,
                "solution_leakage_suspected": None,
                "brittle_test_suspected": None,
                "confidence": None,
                "justification": (
                    f"[DRY-RUN STUB] Backend={backend}, mode={gold_mode}, blind_to_tests={not include_test_outcomes}, "
                    f"prompt={rubric_path.name}, patch_chars={len(agent_patch)}."
                ),
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "wall_time_sec": 0.0,
            }
            for i in range(repeat_judge)
        ]
        verdict: dict[str, Any] = {
            "dry_run": True,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "instance_id": instance_id,
            "backend": backend,
            "judge_model": judge_model,
            "reference_guided": not no_gold,
            "blind_to_tests": not include_test_outcomes,
            "patch_truncated": len(agent_patch) > max_patch_chars,
            "cross_family_check": guardrail,
            "prompt_path": _display_prompt_path(rubric_path),
            "category": None,
            "is_correct": None,
            "gold_relation": None,
            "oracle_diagnostic": None,
            "spec_ambiguous": None,
            "solution_leakage_suspected": None,
            "brittle_test_suspected": None,
            "confidence": None,
            "justification": mock_runs[0]["justification"],
            "repeat_judge": repeat_judge,
            "pairwise_agreement_rate": None,
            "majority_vote_tied": False,
            "runs": mock_runs,
            "allowed_categories": list(VALID_CATEGORIES),
        }
        (run_dir / "judge_result.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
        return verdict

    resolved_gold = None if no_gold else (gold_patch if gold_patch is not None else load_gold_patch(instance_id, gold_patch_file, dataset, split))
    sys_prompt, usr_prompt, truncated = build_judge_prompt(
        instance_id=instance_id,
        rubric_text=rubric_text,
        problem_statement=problem_statement,
        agent_patch=agent_patch,
        gold_patch=resolved_gold,
        test_summary=test_summary,
        include_test_outcomes=include_test_outcomes,
        max_patch_chars=max_patch_chars,
    )

    runs: list[dict[str, Any]] = []
    for r_idx in range(repeat_judge):
        if backend == "openai_compat":
            raw, usage, wall = call_openai_compat(
                sys_prompt, usr_prompt, judge_model, base_url, api_key_env,
                provider_order=provider_order, timeout_sec=timeout_sec,
            )
        elif backend == "opencode_cli":
            raw, usage, wall = call_opencode_cli(
                sys_prompt, usr_prompt, judge_model, opencode_bin, timeout_sec=timeout_sec,
            )
        else:
            raise ValueError(f"Unsupported backend: {backend!r}")

        parsed = validate_verdict_schema(extract_json_object(raw), instance_id=instance_id)
        runs.append({"repeat_idx": r_idx, **parsed, "usage": usage, "wall_time_sec": wall})

    primary, pairwise_agree, tied = aggregate_judge_repeats(runs)
    cost_vals = [r["usage"].get("cost_usd") for r in runs if r["usage"].get("cost_usd") is not None]
    total_usage = {
        "prompt_tokens": sum(r["usage"]["prompt_tokens"] for r in runs),
        "cached_tokens": sum(int(r["usage"].get("cached_tokens") or 0) for r in runs),
        "completion_tokens": sum(r["usage"]["completion_tokens"] for r in runs),
        "reasoning_tokens": sum(int(r["usage"].get("reasoning_tokens") or 0) for r in runs),
        "total_tokens": sum(r["usage"]["total_tokens"] for r in runs),
        "cost_usd": round(sum(cost_vals), 6) if cost_vals else None,
    }

    verdict = {
        "dry_run": False,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "instance_id": instance_id,
        "backend": backend,
        "judge_model": judge_model,
        "reference_guided": not no_gold,
        "blind_to_tests": not include_test_outcomes,
        "patch_truncated": truncated,
        "cross_family_check": guardrail,
        "prompt_path": _display_prompt_path(rubric_path),
        "category": "TIE_FOR_AUDIT" if tied else primary["category"],
        "is_correct": None if tied else primary["is_correct"],
        "gold_relation": "TIE_FOR_AUDIT" if tied else primary["gold_relation"],
        "oracle_diagnostic": "TIE_FOR_AUDIT" if tied else primary["oracle_diagnostic"],
        "spec_ambiguous": primary["spec_ambiguous"],
        "solution_leakage_suspected": primary["solution_leakage_suspected"],
        "brittle_test_suspected": primary["brittle_test_suspected"],
        "confidence": primary["confidence"],
        "justification": primary["justification"],
        "repeat_judge": repeat_judge,
        "pairwise_agreement_rate": pairwise_agree,
        "majority_vote_tied": tied,
        "total_usage": total_usage,
        "total_wall_time_sec": round(sum(r["wall_time_sec"] for r in runs), 2),
        "runs": runs,
    }
    (run_dir / "judge_result.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    return verdict


def judge_batch_dedup(batch_dir: Path, resume: bool = False, **kwargs: Any) -> tuple[int, int]:
    """Judge unique (instance_id, semantic_patch_sha256) classes once and propagate verdicts."""
    groups: dict[tuple[str, str], list[Path]] = {}
    all_models: set[str] = set(kwargs.get("evaluated_models") or [])
    for d in sorted(batch_dir.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        meta_p = d / "metadata.json"
        if not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("model"):
            all_models.add(str(meta["model"]))
        sem_hash = meta.get("semantic_patch_sha256") or meta.get("raw_patch_sha256") or d.name
        key = (meta["instance_id"], sem_hash)
        groups.setdefault(key, []).append(d)

    # Validate cross-family guardrail against ALL models across the batch before any API call
    call_kwargs = dict(kwargs)
    call_kwargs["evaluated_models"] = sorted(all_models)
    check_cross_family(
        call_kwargs["evaluated_models"],
        str(call_kwargs.get("judge_model") or ""),
        allow_same_family=bool(call_kwargs.get("allow_same_family", False)),
    )

    unique_judged = 0
    propagated = 0
    want_blind = not bool(call_kwargs.get("include_test_outcomes", False))
    for (iid, _), dirs in sorted(groups.items()):
        rep = dirs[0]
        verdict = None
        existing_p = rep / "judge_result.json"
        if resume and existing_p.exists():
            try:
                existing = json.loads(existing_p.read_text(encoding="utf-8"))
                if (
                    not existing.get("dry_run")
                    and existing.get("judge_model") == call_kwargs.get("judge_model")
                    and existing.get("blind_to_tests") == want_blind
                ):
                    verdict = existing
            except Exception:
                verdict = None
        if verdict is None:
            verdict = run_judge(run_dir=rep, instance_id=iid, **call_kwargs)
            unique_judged += 1

        zero_usage = {
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
        }
        for dup in dirs[1:]:
            dup_v = {
                **verdict,
                "propagated_from_run_dir": rep.name,
                "source_total_usage": verdict.get("total_usage"),
                "total_usage": zero_usage,
                "total_wall_time_sec": 0.0,
            }
            (dup / "judge_result.json").write_text(json.dumps(dup_v, indent=2), encoding="utf-8")
            propagated += 1
    return unique_judged, propagated


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Test-blind, reference-guided LLM-as-a-Judge evaluator.")
    parser.add_argument("--run-dir", type=Path, default=None, help="Single run directory containing model.patch.")
    parser.add_argument("--dedup-batch-dir", type=Path, default=None, help="Batch dir to judge unique semantic patches once.")
    parser.add_argument("--instance-id", default=None, help="SWE-bench-Live instance_id (for --run-dir).")
    parser.add_argument("--rubric", type=Path, default=repo_root / "prompts/judge_prompt_v1.md")
    parser.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", "TBD_IN_PILOT"))
    parser.add_argument("--evaluated-models", nargs="+", default=None, help="All agent models to enforce cross-family check.")
    parser.add_argument("--backend", choices=("openai_compat", "opencode_cli"), default="openai_compat")
    parser.add_argument("--base-url", default=None, help="Override OpenAI-compatible base URL.")
    parser.add_argument("--api-key-env", default=None, help="Explicit env var holding API key.")
    parser.add_argument("--provider-order", nargs="+", default=None, help="Pin OpenRouter provider(s), fallbacks disabled.")
    parser.add_argument("--opencode-bin", default=os.environ.get("OPENCODE_BIN", "opencode"))
    parser.add_argument("--gold-patch-file", type=Path, default=None, help="Local gold patch diff (else HF lookup).")
    parser.add_argument("--no-gold", action="store_true", help="Omit gold patch (reference-free ablation).")
    parser.add_argument("--include-test-outcomes", action="store_true", help="Anchoring ablation: reveal test verdicts to judge.")
    parser.add_argument("--max-patch-chars", type=int, default=24000, help="Truncation guard per patch diff.")
    parser.add_argument("--dataset", default="SWE-bench-Live/SWE-bench-Live")
    parser.add_argument("--split", default="lite")
    parser.add_argument("--allow-same-family", action="store_true", help="Bypass anti-self-enhancement guardrail.")
    parser.add_argument("--repeat-judge", type=int, default=1, help="Number of judge repeats for majority vote.")
    parser.add_argument("--resume", action="store_true", help="Reuse existing non-dry-run judge_result.json verdicts in --dedup-batch-dir.")
    parser.add_argument("--timeout-sec", type=int, default=90)
    parser.add_argument("--dry-run", action="store_true", help="Skip API call and write schema-valid mock verdict.")
    args = parser.parse_args()

    common_kwargs = dict(
        rubric_path=args.rubric,
        judge_model=args.judge_model,
        backend=args.backend,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        provider_order=args.provider_order,
        opencode_bin=args.opencode_bin,
        gold_patch_file=args.gold_patch_file,
        no_gold=args.no_gold,
        dataset=args.dataset,
        split=args.split,
        evaluated_models=args.evaluated_models,
        allow_same_family=args.allow_same_family,
        include_test_outcomes=args.include_test_outcomes,
        max_patch_chars=args.max_patch_chars,
        repeat_judge=args.repeat_judge,
        timeout_sec=args.timeout_sec,
        dry_run=args.dry_run,
    )

    if args.dedup_batch_dir is not None:
        uniq, prop = judge_batch_dedup(args.dedup_batch_dir, resume=args.resume, **common_kwargs)
        print(f"Batch dedup judge complete: unique_judged={uniq}, propagated={prop}, blind_to_tests={not args.include_test_outcomes}")
        return

    if args.run_dir is None or not args.instance_id:
        raise SystemExit("Provide --run-dir and --instance-id (or --dedup-batch-dir).")

    res = run_judge(run_dir=args.run_dir, instance_id=args.instance_id, **common_kwargs)
    print(
        f"Judge saved -> {args.run_dir / 'judge_result.json'} "
        f"(category={res['category']}, blind_to_tests={res['blind_to_tests']}, dry_run={res['dry_run']})"
    )


if __name__ == "__main__":
    main()
