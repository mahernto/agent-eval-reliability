#!/usr/bin/env python3
"""
Statistical analysis for repeated coding-agent evaluations (pure Python stdlib).

Computes per-task metrics (resolve rate, UMVUE pass^k, pass@k), CR1 repo-clustered
standard errors, paired two-model comparisons with sign-flip permutation tests,
MDE-vs-cost projections, inter-rater agreement (Cohen's kappa, Gwet's AC1), and
stratified power-tuned PPI++.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Reference API pricing tiers (USD per 1M tokens): (input, cache_read, cache_write, output+reasoning)
PRICING_TIERS: dict[str, tuple[float, float, float, float]] = {
    "budget": (0.30, 0.05, 0.375, 1.20),
    "mid": (2.00, 0.50, 2.50, 8.00),
    "frontier": (3.00, 0.30, 3.75, 15.00),
}

MIN_CLUSTERS_FOR_INFERENCE = 10


def _z_value(alpha: float = 0.05) -> float:
    common = {0.10: 1.644854, 0.05: 1.959964, 0.01: 2.575829}
    if round(alpha, 4) in common:
        return common[round(alpha, 4)]
    target = 1.0 - alpha / 2.0
    lo, hi = 0.0, 6.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cdf = 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0)))
        if cdf < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for regularized incomplete beta function (Numerical Recipes)."""
    max_it = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_it + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _t_cdf(t: float, df: int) -> float:
    x = df / (df + t * t)
    ib = _betainc(df / 2.0, 0.5, x)
    return (1.0 - 0.5 * ib) if t >= 0.0 else (0.5 * ib)


def _t_quantile(df: int, alpha: float = 0.05) -> float:
    """Two-sided Student-t critical value t_{df, 1-alpha/2}."""
    if df < 1:
        return float("nan")
    if df > 500:
        return _z_value(alpha)
    target = 1.0 - alpha / 2.0
    lo, hi = 0.0, 200.0 if df == 1 else 20.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _t_cdf(mid, df) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of pass@k: 1 - C(n - c, k) / C(n, k)."""
    if k <= 0 or n <= 0 or k > n:
        return float("nan")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def pass_pow_k(n: int, c: int, k: int) -> float:
    """Exact unbiased estimator (UMVUE) of pass^k: C(c, k) / C(n, k)."""
    if k <= 0 or n <= 0 or k > n:
        return float("nan")
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


def pass_pow_k_plugin(n: int, c: int, k: int) -> float:
    """Biased plug-in estimator (c / n)^k (kept only for transparency/comparison)."""
    if n <= 0 or k <= 0:
        return float("nan")
    return (c / n) ** k


def usd_cost(
    tokens_in: float,
    tokens_cache: float,
    tokens_out_total: float,
    tier: str,
    tokens_cache_write: float = 0.0,
) -> float:
    pi, pc, pcw, po = PRICING_TIERS[tier]
    return (tokens_in * pi + tokens_cache * pc + tokens_cache_write * pcw + tokens_out_total * po) / 1_000_000.0


def cohen_kappa(y_true: list[Any], y_pred: list[Any]) -> float:
    """Chance-adjusted Cohen's kappa for nominal labels."""
    n = len(y_true)
    if n == 0 or len(y_pred) != n:
        raise ValueError("y_true and y_pred must have equal non-zero length.")
    cats = sorted(set(y_true) | set(y_pred), key=str)
    p_o = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    ct = Counter(y_true)
    cp = Counter(y_pred)
    p_e = sum((ct[c] / n) * (cp[c] / n) for c in cats)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def gwets_ac1(y_true: list[Any], y_pred: list[Any]) -> float:
    """Gwet's AC1 agreement coefficient (robust to high-prevalence kappa paradox)."""
    n = len(y_true)
    if n == 0 or len(y_pred) != n:
        raise ValueError("y_true and y_pred must have equal non-zero length.")
    cats = sorted(set(y_true) | set(y_pred), key=str)
    q = len(cats)
    if q <= 1:
        return 1.0
    p_o = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    ct = Counter(y_true)
    cp = Counter(y_pred)
    pi = {c: (ct[c] + cp[c]) / (2.0 * n) for c in cats}
    p_e = sum(pi[c] * (1.0 - pi[c]) for c in cats) / (q - 1.0)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def load_runs(runs_dir: Path, include_dry_run: bool = False) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not runs_dir.exists():
        raise FileNotFoundError(f"Runs directory not found: {runs_dir}")

    for d in sorted(runs_dir.iterdir()):
        if not d.is_dir() or d.name.startswith("."):
            continue
        meta_p = d / "metadata.json"
        test_p = d / "test_result.json"
        cost_p = d / "cost.json"
        if not (meta_p.exists() and test_p.exists() and cost_p.exists()):
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("dry_run") and not include_dry_run:
            continue
        test = json.loads(test_p.read_text(encoding="utf-8"))
        cost = json.loads(cost_p.read_text(encoding="utf-8"))
        tok = cost.get("tokens") or {}
        fr = test.get("full_repo_tests") or {}
        in_tok = int(tok.get("input", 0))
        cache_tok = int(tok.get("cache_read", 0))
        cache_write_tok = int(tok.get("cache_write", 0))
        out_tok = int(tok.get("output", 0)) + int(tok.get("reasoning", 0))
        resolved = test.get("resolved")
        if resolved is None:
            continue
        records.append({
            "run_dir": d.name,
            "instance_id": meta["instance_id"],
            "repo": meta.get("repo") or meta["instance_id"].split("__")[0],
            "model": meta["model"],
            "repeat_idx": int(meta.get("repeat_idx", 0)),
            "resolved": 1 if resolved else 0,
            "compliant": bool(cost.get("compliant", True)),
            "semantic_patch_sha256": meta.get("semantic_patch_sha256") or meta.get("raw_patch_sha256") or d.name,
            "full_repo_ran": bool(fr.get("ran", False)),
            "full_repo_passed": (1 if fr.get("passed") is True else (0 if fr.get("passed") is False else None)),
            "full_repo_n_out_of_pr": fr.get("n_out_of_pr_checked"),
            "full_repo_out_of_pr_applicable": fr.get("out_of_pr_applicable"),
            "agent_wall_sec": float(meta.get("wall_time_sec") or 0.0),
            "eval_wall_sec": float(test.get("eval_wall_time_sec") or 0.0),
            "timed_out": bool(meta.get("timed_out", False)),
            "num_steps": int(cost.get("num_steps") or 0),
            "num_tool_calls": int(cost.get("num_tool_calls") or 0),
            "num_tool_errors": int(cost.get("num_tool_errors") or 0),
            "tokens_input": in_tok,
            "tokens_cache_read": cache_tok,
            "tokens_cache_write": cache_write_tok,
            "tokens_output_total": out_tok,
            "tokens_total": int(tok.get("total", in_tok + cache_tok + cache_write_tok + out_tok)),
            "cache_hit_pct": 100.0 * cache_tok / max(1, in_tok + cache_tok + cache_write_tok),
        })

    if records:
        return records

    summary_jsonl = runs_dir / "summary.jsonl"
    if summary_jsonl.exists():
        for line in summary_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("dry_run") and not include_dry_run:
                continue
            if row.get("resolved") is None:
                continue
            in_tok = int(row.get("tokens_input", 0))
            cache_tok = int(row.get("tokens_cache_read", 0))
            cache_write_tok = int(row.get("tokens_cache_write", 0))
            out_tok = int(row.get("tokens_output", 0)) + int(row.get("tokens_reasoning", 0))
            records.append({
                "run_dir": row.get("run_dir", ""),
                "instance_id": row["instance_id"],
                "repo": row.get("repo") or row["instance_id"].split("__")[0],
                "model": row["model"],
                "repeat_idx": int(row.get("repeat_idx", 0)),
                "resolved": 1 if row["resolved"] else 0,
                "compliant": bool(row.get("compliant", True)),
                "semantic_patch_sha256": row.get("semantic_patch_sha256") or row.get("run_dir", ""),
                "full_repo_ran": bool(row.get("full_repo_ran", False)),
                "full_repo_passed": (
                    1 if row.get("full_repo_passed") is True
                    else (0 if row.get("full_repo_passed") is False else None)
                ),
                "full_repo_n_out_of_pr": row.get("full_repo_out_of_pr_checked"),
                "full_repo_out_of_pr_applicable": row.get("full_repo_out_of_pr_applicable"),
                "agent_wall_sec": float(row.get("agent_wall_sec") or 0.0),
                "eval_wall_sec": float(row.get("eval_wall_time_sec") or row.get("eval_wall_sec") or 0.0),
                "timed_out": bool(row.get("timed_out", False)),
                "num_steps": int(row.get("num_steps") or 0),
                "num_tool_calls": int(row.get("num_tool_calls") or 0),
                "num_tool_errors": int(row.get("num_tool_errors") or 0),
                "tokens_input": in_tok,
                "tokens_cache_read": cache_tok,
                "tokens_cache_write": cache_write_tok,
                "tokens_output_total": out_tok,
                "tokens_total": int(row.get("tokens_total", in_tok + cache_tok + cache_write_tok + out_tok)),
                "cache_hit_pct": float(row.get("cache_hit_pct") or (100.0 * cache_tok / max(1, in_tok + cache_tok + cache_write_tok))),
            })
    return records


def ppi_mean_ci(
    y_human: list[float],
    f_judge_labeled: list[float],
    f_judge_unlabeled: list[float],
    alpha: float = 0.05,
    power_tune: bool = True,
) -> dict[str, Any]:
    """
    Prediction-Powered Inference (PPI / power-tuned PPI++, Angelopoulos et al. 2023).
    When `power_tune=True`, estimates lambda* in [0, 1] so SE_PPI++ <= SE_human even when
    the automated judge is noisy or weakly correlated with humans.
    """
    n_lab = len(y_human)
    if n_lab < 2 or len(f_judge_labeled) != n_lab:
        raise ValueError("y_human and f_judge_labeled must have equal length >= 2.")
    n_unlab = len(f_judge_unlabeled)
    if n_unlab < 2:
        raise ValueError("f_judge_unlabeled must have length >= 2.")

    mean_y = statistics.fmean(y_human)
    mean_f_lab = statistics.fmean(f_judge_labeled)
    mean_f_unlab = statistics.fmean(f_judge_unlabeled)
    var_f_unlab = statistics.variance(f_judge_unlabeled)
    var_f_lab = statistics.variance(f_judge_labeled)

    if power_tune:
        cov_yf = sum((y - mean_y) * (f - mean_f_lab) for y, f in zip(y_human, f_judge_labeled)) / (n_lab - 1)
        # Optimal sample-size-weighted pooled variance estimate for denominator
        r = n_lab / n_unlab
        var_f_pool = ((n_lab - 1) * var_f_lab + (n_unlab - 1) * var_f_unlab) / max(1, n_lab + n_unlab - 2)
        if var_f_pool <= 1e-12:
            lam = 0.0
        else:
            lam = max(0.0, min(1.0, cov_yf / ((1.0 + r) * var_f_pool)))
    else:
        lam = 1.0

    residuals = [y - lam * f for y, f in zip(y_human, f_judge_labeled)]
    rect_hat = statistics.fmean(residuals)
    theta_ppi = lam * mean_f_unlab + rect_hat

    var_rect = statistics.variance(residuals)
    se_ppi = math.sqrt((lam * lam) * (var_f_unlab / n_unlab) + (var_rect / n_lab))
    z = _z_value(alpha)

    se_human = math.sqrt(statistics.variance(y_human) / n_lab)
    all_f = list(f_judge_labeled) + list(f_judge_unlabeled)

    return {
        "n_labeled": n_lab,
        "n_unlabeled": n_unlab,
        "alpha": alpha,
        "power_tuned": power_tune,
        "lambda_hat": round(lam, 4),
        "human_only": {
            "mean": round(mean_y, 4),
            "se": round(se_human, 4),
            "ci": [round(mean_y - z * se_human, 4), round(mean_y + z * se_human, 4)],
        },
        "judge_only_naive": {
            "mean": round(statistics.fmean(all_f), 4),
            "estimated_bias_y_minus_f": round(statistics.fmean(y - f for y, f in zip(y_human, f_judge_labeled)), 4),
        },
        "ppi": {
            "mean": round(theta_ppi, 4),
            "se": round(se_ppi, 4),
            "ci": [round(theta_ppi - z * se_ppi, 4), round(theta_ppi + z * se_ppi, 4)],
            "ci_width_ratio_vs_human_only": round((se_ppi / se_human) if se_human > 0 else float("nan"), 4),
        },
    }


def stratified_ppi_mean_ci(
    strata: list[dict[str, Any]],
    alpha: float = 0.05,
    power_tune: bool = True,
) -> dict[str, Any]:
    """
    Stratified PPI++ combining stratum weights w_h (summing to 1) across strata dicts:
      {"name": str, "weight": float, "y_human": [...], "f_judge_labeled": [...], "f_judge_unlabeled": [...]}
    """
    if not strata:
        raise ValueError("Provide at least one stratum.")
    w_sum = sum(float(s["weight"]) for s in strata)
    theta = 0.0
    var_ppi = 0.0
    var_human = 0.0
    theta_human = 0.0
    per_stratum: list[dict[str, Any]] = []

    for s in strata:
        w = float(s["weight"]) / w_sum
        res = ppi_mean_ci(s["y_human"], s["f_judge_labeled"], s["f_judge_unlabeled"], alpha=alpha, power_tune=power_tune)
        theta += w * res["ppi"]["mean"]
        var_ppi += (w * w) * (res["ppi"]["se"] ** 2)
        theta_human += w * res["human_only"]["mean"]
        var_human += (w * w) * (res["human_only"]["se"] ** 2)
        per_stratum.append({"name": s.get("name", ""), "weight": round(w, 4), **res})

    z = _z_value(alpha)
    se_ppi = math.sqrt(var_ppi)
    se_human = math.sqrt(var_human)
    return {
        "alpha": alpha,
        "power_tuned": power_tune,
        "human_only": {
            "mean": round(theta_human, 4),
            "se": round(se_human, 4),
            "ci": [round(theta_human - z * se_human, 4), round(theta_human + z * se_human, 4)],
        },
        "ppi": {
            "mean": round(theta, 4),
            "se": round(se_ppi, 4),
            "ci": [round(theta - z * se_ppi, 4), round(theta + z * se_ppi, 4)],
            "ci_width_ratio_vs_human_only": round((se_ppi / se_human) if se_human > 0 else float("nan"), 4),
        },
        "strata": per_stratum,
    }


def _cr1_cluster_se(task_values: list[float], task_repos: list[str]) -> tuple[float, int, float]:
    """
    CR1 finite-cluster-corrected variance of the mean across tasks grouped by repo.
    Returns (se_cr1, G_clusters, unique_unordered_bootstrap_resamples_note_val).
    """
    n = len(task_values)
    mean_v = statistics.fmean(task_values)
    by_repo: dict[str, list[float]] = defaultdict(list)
    for v, r in zip(task_values, task_repos):
        by_repo[r].append(v - mean_v)
    g = len(by_repo)
    if g < 2 or n < 2:
        return 0.0, g, 1.0
    meat = sum((sum(resids)) ** 2 for resids in by_repo.values())
    var_cr1 = (g / (g - 1.0)) * (meat / (n * n))
    return math.sqrt(max(0.0, var_cr1)), g, float(math.comb(2 * g - 1, g))


def _cluster_bootstrap_and_bayes(
    repo_to_scores: dict[str, list[float]],
    bootstrap_iters: int,
    alpha: float,
    rng: random.Random,
) -> tuple[list[float] | None, list[float] | None, int]:
    """
    Ratio-weighted nonparametric repo-cluster bootstrap & Dirichlet cluster Bayesian bootstrap.
    Returns (boot_ci, bayes_boot_ci, unique_unordered_resamples). Suppresses CIs if G < 10.
    """
    repo_keys = list(repo_to_scores.keys())
    g = len(repo_keys)
    n_unique = math.comb(2 * g - 1, g) if g >= 1 else 0
    if g < MIN_CLUSTERS_FOR_INFERENCE:
        return None, None, n_unique

    cluster_sums = [sum(repo_to_scores[k]) for k in repo_keys]
    cluster_sizes = [len(repo_to_scores[k]) for k in repo_keys]

    boot_draws: list[float] = []
    bayes_draws: list[float] = []
    for _ in range(bootstrap_iters):
        # Nonparametric cluster resample
        num = 0.0
        den = 0
        for _ in range(g):
            idx = rng.randrange(g)
            num += cluster_sums[idx]
            den += cluster_sizes[idx]
        boot_draws.append(num / den)

        # Dirichlet(1,...,1) Bayesian bootstrap over clusters
        ws = [rng.expovariate(1.0) for _ in range(g)]
        b_num = sum(w * s for w, s in zip(ws, cluster_sums))
        b_den = sum(w * m for w, m in zip(ws, cluster_sizes))
        bayes_draws.append(b_num / b_den)

    boot_draws.sort()
    bayes_draws.sort()
    lo_q, hi_q = alpha / 2.0, 1.0 - alpha / 2.0
    return (
        [_quantile(boot_draws, lo_q), _quantile(boot_draws, hi_q)],
        [_quantile(bayes_draws, lo_q), _quantile(bayes_draws, hi_q)],
        n_unique,
    )


def summarize_single_model(
    model_name: str,
    model_records: list[dict[str, Any]],
    bootstrap_iters: int,
    alpha: float,
    rng: random.Random,
) -> dict[str, Any]:
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in model_records:
        by_task[r["instance_id"]].append(r)

    per_task: list[dict[str, Any]] = []
    for iid, trows in sorted(by_task.items()):
        scores = [r["resolved"] for r in trows]
        comp_scores = [1 if (r["resolved"] == 1 and r["compliant"]) else 0 for r in trows]
        k_i = len(scores)
        c_i = sum(scores)
        mean_i = c_i / k_i
        sigma2_i = (sum((s - mean_i) ** 2 for s in scores) / (k_i - 1)) if k_i > 1 else None
        fr_vals = [r["full_repo_passed"] for r in trows if r["full_repo_passed"] is not None]
        oop_vals = [r["full_repo_n_out_of_pr"] for r in trows if r.get("full_repo_n_out_of_pr") is not None]
        toks = [r["tokens_total"] for r in trows]
        caches = [r["cache_hit_pct"] for r in trows]
        uniq_patches = len({r["semantic_patch_sha256"] for r in trows})

        per_task.append({
            "instance_id": iid,
            "repo": trows[0]["repo"],
            "model": model_name,
            "K": k_i,
            "resolved_count": c_i,
            "resolve_rate": round(mean_i, 4),
            "compliant_resolve_rate": round(sum(comp_scores) / k_i, 4),
            "non_compliant_count": sum(1 for r in trows if not r["compliant"]),
            "unique_semantic_patches": uniq_patches,
            "unstable": (0 < c_i < k_i),
            "within_task_var": round(sigma2_i, 4) if sigma2_i is not None else None,
            "pass_at_1": round(pass_at_k(k_i, c_i, 1), 4),
            "pass_at_3": round(pass_at_k(k_i, c_i, 3), 4) if k_i >= 3 else None,
            "pass_pow_3": round(pass_pow_k(k_i, c_i, 3), 4) if k_i >= 3 else None,
            "pass_pow_3_plugin": round(pass_pow_k_plugin(k_i, c_i, 3), 4) if k_i >= 3 else None,
            "pass_at_5": round(pass_at_k(k_i, c_i, 5), 4) if k_i >= 5 else None,
            "pass_pow_5": round(pass_pow_k(k_i, c_i, 5), 4) if k_i >= 5 else None,
            "pass_at_7": round(pass_at_k(k_i, c_i, 7), 4) if k_i >= 7 else None,
            "pass_pow_7": round(pass_pow_k(k_i, c_i, 7), 4) if k_i >= 7 else None,
            "full_repo_ran_count": len(fr_vals),
            "full_repo_pass_rate": round(sum(fr_vals) / len(fr_vals), 4) if fr_vals else None,
            "out_of_pr_checked": oop_vals[0] if oop_vals else None,
            "tokens_mean": int(round(statistics.fmean(toks))),
            "tokens_min": min(toks),
            "tokens_max": max(toks),
            "wall_time_sec_mean": round(statistics.fmean([r["agent_wall_sec"] + r["eval_wall_sec"] for r in trows]), 2),
            "cache_hit_pct_mean": round(statistics.fmean(caches), 1),
            "tool_errors_total": sum(r["num_tool_errors"] for r in trows),
        })

    n_tasks = len(per_task)
    task_means = [t["resolve_rate"] for t in per_task]
    task_repos = [t["repo"] for t in per_task]
    mean_resolve = statistics.fmean(task_means)
    mean_comp_resolve = statistics.fmean([t["compliant_resolve_rate"] for t in per_task])
    z = _z_value(alpha)

    if n_tasks >= 2:
        var_task_means = statistics.variance(task_means)
        se_clt = math.sqrt(var_task_means / n_tasks)
    else:
        var_task_means = 0.0
        se_clt = 0.0
    ci_clt = [max(0.0, mean_resolve - z * se_clt), min(1.0, mean_resolve + z * se_clt)]

    se_cr1, g_clusters, _ = _cr1_cluster_se(task_means, task_repos)
    t_crit = _t_quantile(g_clusters - 1, alpha) if g_clusters >= 2 else float("nan")
    ci_cr1 = (
        [max(0.0, mean_resolve - t_crit * se_cr1), min(1.0, mean_resolve + t_crit * se_cr1)]
        if g_clusters >= MIN_CLUSTERS_FOR_INFERENCE
        else None
    )

    repo_to_scores: dict[str, list[float]] = defaultdict(list)
    for t in per_task:
        repo_to_scores[t["repo"]].append(t["resolve_rate"])
    ci_boot, ci_bayes_boot, n_unique_boot = _cluster_bootstrap_and_bayes(repo_to_scores, bootstrap_iters, alpha, rng)

    # Exact Jeffreys Beta CI is ONLY valid for unclustered K=1 binary outcomes
    all_k1 = all(t["K"] == 1 for t in per_task)
    if all_k1 and g_clusters == n_tasks and n_tasks >= 1:
        c_tot = sum(t["resolved_count"] for t in per_task)
        draws = sorted(rng.betavariate(0.5 + c_tot, 0.5 + n_tasks - c_tot) for _ in range(40000))
        ci_jeffreys_k1: list[float] | None = [round(_quantile(draws, alpha / 2.0), 4), round(_quantile(draws, 1.0 - alpha / 2.0), 4)]
    else:
        ci_jeffreys_k1 = None

    multi_k_vars = [t["within_task_var"] for t in per_task if t["within_task_var"] is not None]
    sigma2_emp = statistics.fmean(multi_k_vars) if multi_k_vars else None
    if n_tasks >= 3 and sigma2_emp is not None:
        noise_term = statistics.fmean([
            (t["within_task_var"] if t["within_task_var"] is not None else sigma2_emp) / t["K"]
            for t in per_task
        ])
        var_x_est: float | None = max(0.0, var_task_means - noise_term)
    else:
        var_x_est = None

    return {
        "model": model_name,
        "n_rollouts": len(model_records),
        "n_tasks": n_tasks,
        "n_repos": g_clusters,
        "unstable_tasks": sum(1 for t in per_task if t["unstable"]),
        "non_compliant_rollouts": sum(1 for r in model_records if not r["compliant"]),
        "mean_unique_semantic_patches": round(statistics.fmean([t["unique_semantic_patches"] for t in per_task]), 2),
        "resolve_rate_task_mean": round(mean_resolve, 4),
        "compliant_resolve_rate_task_mean": round(mean_comp_resolve, 4),
        "uncertainty": {
            "alpha": alpha,
            "clt_wald_se": round(se_clt, 4),
            "clt_wald_ci": [round(x, 4) for x in ci_clt],
            "cr1_cluster_se": round(se_cr1, 4),
            "cr1_t_crit": round(t_crit, 4) if not math.isnan(t_crit) else None,
            "cr1_cluster_ci": [round(x, 4) for x in ci_cr1] if ci_cr1 else None,
            "cr1_to_clt_ratio": round(se_cr1 / se_clt, 3) if se_clt > 0 else None,
            "cluster_inference_valid": g_clusters >= MIN_CLUSTERS_FOR_INFERENCE,
            "unique_unordered_cluster_resamples": n_unique_boot,
            "repo_clustered_bootstrap_ci": [round(x, 4) for x in ci_boot] if ci_boot else None,
            "cluster_bayesian_bootstrap_ci": [round(x, 4) for x in ci_bayes_boot] if ci_bayes_boot else None,
            "jeffreys_k1_unclustered_ci": ci_jeffreys_k1,
        },
        "variance_components": {
            "var_task_means": round(var_task_means, 5),
            "sigma2_within_task_emp": round(sigma2_emp, 5) if sigma2_emp is not None else None,
            "var_x_emp": round(var_x_est, 5) if var_x_est is not None else None,
        },
        "cost_summary_task_weighted": {
            "tokens_total_mean_per_task": round(statistics.fmean([t["tokens_mean"] for t in per_task]), 1),
            "wall_time_sec_mean_per_task": round(statistics.fmean([t["wall_time_sec_mean"] for t in per_task]), 2),
            "cache_hit_pct_mean_per_task": round(statistics.fmean([t["cache_hit_pct_mean"] for t in per_task]), 1),
        },
        "per_task": per_task,
    }


def paired_model_comparison(
    model_a: dict[str, Any],
    model_b: dict[str, Any],
    bootstrap_iters: int,
    alpha: float,
    rng: random.Random,
) -> dict[str, Any] | None:
    """Miller Table 5 + small-N paired repo-clustered inference on shared tasks (A - B)."""
    map_a = {t["instance_id"]: t for t in model_a["per_task"]}
    map_b = {t["instance_id"]: t for t in model_b["per_task"]}
    shared = sorted(set(map_a) & set(map_b))
    if len(shared) < 2:
        return None

    xs_a = [map_a[i]["resolve_rate"] for i in shared]
    xs_b = [map_b[i]["resolve_rate"] for i in shared]
    diffs = [a - b for a, b in zip(xs_a, xs_b)]
    repos = [map_a[i]["repo"] for i in shared]

    mean_a = statistics.fmean(xs_a)
    mean_b = statistics.fmean(xs_b)
    mean_diff = statistics.fmean(diffs)
    se_diff_naive = math.sqrt(statistics.variance(diffs) / len(diffs))
    se_diff_cr1, g_clusters, _ = _cr1_cluster_se(diffs, repos)

    # Empirical Pearson correlation rho between paired task means
    var_a = statistics.variance(xs_a)
    var_b = statistics.variance(xs_b)
    if var_a > 1e-12 and var_b > 1e-12:
        cov_ab = sum((a - mean_a) * (b - mean_b) for a, b in zip(xs_a, xs_b)) / (len(shared) - 1)
        rho_emp: float | None = round(max(-1.0, min(1.0, cov_ab / math.sqrt(var_a * var_b))), 4)
    else:
        rho_emp = None

    t_crit = _t_quantile(g_clusters - 1, alpha) if g_clusters >= 2 else float("nan")
    ci_cr1 = (
        [round(mean_diff - t_crit * se_diff_cr1, 4), round(mean_diff + t_crit * se_diff_cr1, 4)]
        if g_clusters >= MIN_CLUSTERS_FOR_INFERENCE
        else None
    )

    repo_to_diffs: dict[str, list[float]] = defaultdict(list)
    for d, r in zip(diffs, repos):
        repo_to_diffs[r].append(d)
    ci_boot, _, _ = _cluster_bootstrap_and_bayes(repo_to_diffs, bootstrap_iters, alpha, rng)

    # Paired cluster sign-flip permutation test (two-sided): exact for G <= 15, MC otherwise
    cluster_sums = [sum(vs) for vs in repo_to_diffs.values()]
    obs_abs = abs(sum(cluster_sums))
    if 1 <= g_clusters <= 15:
        total_perms = 1 << g_clusters
        extreme = 0
        for mask in range(total_perms):
            s_perm = sum(cs if ((mask >> idx) & 1) else -cs for idx, cs in enumerate(cluster_sums))
            if abs(s_perm) >= obs_abs - 1e-12:
                extreme += 1
        p_perm = extreme / total_perms
        perm_method = "exact"
    else:
        n_perm = min(20000, bootstrap_iters)
        extreme = 0
        for _ in range(n_perm):
            s_perm = sum(cs if rng.random() < 0.5 else -cs for cs in cluster_sums)
            if abs(s_perm) >= obs_abs - 1e-12:
                extreme += 1
        p_perm = (extreme + 1) / (n_perm + 1)
        perm_method = "monte_carlo"

    return {
        "model_a": model_a["model"],
        "model_b": model_b["model"],
        "n_shared_tasks": len(shared),
        "n_repos": g_clusters,
        "mean_a": round(mean_a, 4),
        "mean_b": round(mean_b, 4),
        "diff_a_minus_b": round(mean_diff, 4),
        "empirical_rho": rho_emp,
        "paired_se_naive": round(se_diff_naive, 4),
        "paired_se_cr1": round(se_diff_cr1, 4),
        "paired_cr1_ci": ci_cr1,
        "paired_cluster_bootstrap_ci": [round(x, 4) for x in ci_boot] if ci_boot else None,
        "cluster_sign_flip_p_value": round(p_perm, 4),
        "cluster_sign_flip_method": perm_method,
        "min_attainable_p": round(2.0 / (2 ** g_clusters), 6) if g_clusters <= 30 else 0.0,
        "cluster_inference_valid": g_clusters >= MIN_CLUSTERS_FOR_INFERENCE,
    }


def analyze_records(
    records: list[dict[str, Any]],
    bootstrap_iters: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
    deff_assumed: float = 1.15,
) -> dict[str, Any]:
    if not records:
        raise ValueError("No completed non-dry-run records found.")

    rng = random.Random(seed)
    models = sorted({r["model"] for r in records})

    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_model[r["model"]].append(r)

    model_summaries = [
        summarize_single_model(m, by_model[m], bootstrap_iters=bootstrap_iters, alpha=alpha, rng=rng)
        for m in models
    ]
    comparisons: list[dict[str, Any]] = []
    for i in range(len(model_summaries)):
        for j in range(i + 1, len(model_summaries)):
            comp = paired_model_comparison(model_summaries[i], model_summaries[j], bootstrap_iters, alpha, rng)
            if comp is not None:
                comparisons.append(comp)

    # Cost profile & DEFF-adjusted Miller Eq. (10) illustrative MDE projection
    avg_in = statistics.fmean([r["tokens_input"] for r in records])
    avg_cache = statistics.fmean([r["tokens_cache_read"] for r in records])
    avg_cache_w = statistics.fmean([r["tokens_cache_write"] for r in records])
    avg_out = statistics.fmean([r["tokens_output_total"] for r in records])
    avg_wall = statistics.fmean([r["agent_wall_sec"] + r["eval_wall_sec"] for r in records])
    cost_per_run = {tier: round(usd_cost(avg_in, avg_cache, avg_out, tier, tokens_cache_write=avg_cache_w), 5) for tier in PRICING_TIERS}

    sigmas = [ms["variance_components"]["sigma2_within_task_emp"] for ms in model_summaries if ms["variance_components"]["sigma2_within_task_emp"] is not None]
    var_xs = [ms["variance_components"]["var_x_emp"] for ms in model_summaries if ms["variance_components"]["var_x_emp"] is not None]
    sigma2_used = statistics.fmean(sigmas) if sigmas else (1.0 / 6.0)
    var_x_used = statistics.fmean(var_xs) if (var_xs and statistics.fmean(var_xs) > 0) else (1.0 / 12.0)

    z_power = _z_value(0.05) + 0.841621  # alpha=0.05 two-sided, 80% power
    emp_rhos = [c["empirical_rho"] for c in comparisons if c["empirical_rho"] is not None]
    rho_center = emp_rhos[0] if emp_rhos else 0.70

    def _mde_pp(n_t: float, k_t: float, rho: float) -> float:
        omega2 = max(0.0, 2.0 * var_x_used * (1.0 - rho))
        return round(100.0 * z_power * math.sqrt((deff_assumed * omega2 + 2.0 * sigma2_used / k_t) / n_t), 1)

    mde_grid: list[dict[str, Any]] = []
    for n_grid, k_grid in [
        (10, 3), (25, 3), (50, 3), (50, 5), (80, 3), (100, 3), (100, 5)
    ]:
        total_rollouts = 2 * n_grid * k_grid
        mde_grid.append({
            "label": f"n={n_grid}, K={k_grid}",
            "n_tasks": n_grid,
            "K_repeats": k_grid,
            "total_rollouts_2_models": total_rollouts,
            "mde_rho_050_pp": _mde_pp(n_grid, k_grid, 0.50),
            "mde_rho_070_pp": _mde_pp(n_grid, k_grid, 0.70),
            "mde_rho_085_pp": _mde_pp(n_grid, k_grid, 0.85),
            "est_usd_budget": round(total_rollouts * cost_per_run["budget"], 2),
            "est_usd_mid": round(total_rollouts * cost_per_run["mid"], 2),
            "est_usd_frontier": round(total_rollouts * cost_per_run["frontier"], 2),
            "est_hours_1_worker": round((total_rollouts * avg_wall) / 3600.0, 2),
        })
    # Recommended Nested Design: 80 tasks x K=3 + 12 deep tasks x +4 extra (K=7 total) = 576 rollouts
    # Exact effective K under equal task weighting is the harmonic mean: 80 / (68/3 + 12/7) = 3.28125
    nested_rollouts = 2 * (80 * 3 + 12 * 4)
    k_harm_nested = 80.0 / (68.0 / 3.0 + 12.0 / 7.0)
    mde_grid.append({
        "label": "Nested: 80×3 + 12×(+4)",
        "n_tasks": 80,
        "K_repeats": 3.6,
        "K_eff_harmonic": round(k_harm_nested, 4),
        "total_rollouts_2_models": nested_rollouts,
        "mde_rho_050_pp": _mde_pp(80, k_harm_nested, 0.50),
        "mde_rho_070_pp": _mde_pp(80, k_harm_nested, 0.70),
        "mde_rho_085_pp": _mde_pp(80, k_harm_nested, 0.85),
        "est_usd_budget": round(nested_rollouts * cost_per_run["budget"], 2),
        "est_usd_mid": round(nested_rollouts * cost_per_run["mid"], 2),
        "est_usd_frontier": round(nested_rollouts * cost_per_run["frontier"], 2),
        "est_hours_1_worker": round((nested_rollouts * avg_wall) / 3600.0, 2),
    })

    return {
        "n_rollouts": len(records),
        "models": models,
        "model_summaries": model_summaries,
        "paired_comparisons": comparisons,
        "variance_inputs_for_mde": {
            "var_x_used": round(var_x_used, 5),
            "sigma2_used": round(sigma2_used, 5),
            "deff_assumed": deff_assumed,
            "rho_center": rho_center,
        },
        "cost_profile_per_rollout": {
            "avg_tokens_input": int(round(avg_in)),
            "avg_tokens_cache_read": int(round(avg_cache)),
            "avg_tokens_cache_write": int(round(avg_cache_w)),
            "avg_tokens_output_total": int(round(avg_out)),
            "avg_cache_hit_pct": round(100.0 * avg_cache / max(1.0, avg_in + avg_cache + avg_cache_w), 1),
            "avg_wall_time_sec": round(avg_wall, 1),
            "est_usd_per_rollout": cost_per_run,
        },
        "mde_cost_grid": mde_grid,
    }


def render_markdown(report: dict[str, Any]) -> str:
    cp = report["cost_profile_per_rollout"]
    vi = report["variance_inputs_for_mde"]
    lines = [
        "# Statistical Reliability & MDE-vs-Cost Summary",
        "",
        f"- **Total rollouts:** `{report['n_rollouts']}` | **Models:** {', '.join(f'`{m}`' for m in report['models'])}",
        "",
    ]
    for ms in report["model_summaries"]:
        u = ms["uncertainty"]
        lines.extend([
            f"## Model: `{ms['model']}`",
            f"- **Rollouts:** `{ms['n_rollouts']}` | **Tasks:** `{ms['n_tasks']}` | **Repos (G):** `{ms['n_repos']}` | "
            f"**Unstable:** `{ms['unstable_tasks']}` | **Non-compliant:** `{ms['non_compliant_rollouts']}` | "
            f"**Mean unique patches/task:** `{ms['mean_unique_semantic_patches']}`",
            f"- **Task-mean resolve rate (raw):** **{100.0 * ms['resolve_rate_task_mean']:.1f}%** | "
            f"**Compliant-only:** **{100.0 * ms['compliant_resolve_rate_task_mean']:.1f}%**",
            "",
            "| Method | SE | 95% Interval | Notes |",
            "| :--- | ---: | :---: | :--- |",
            f"| Naive CLT Wald (`±1.96·SE`) | `{u['clt_wald_se']:.4f}` | `[{u['clt_wald_ci'][0]:.3f}, {u['clt_wald_ci'][1]:.3f}]` | Baseline (under-covers at small N) |",
        ])
        if u["cluster_inference_valid"]:
            lines.extend([
                f"| CR1 Repo-Clustered (`t_{{{ms['n_repos']-1}}}`) | `{u['cr1_cluster_se']:.4f}` | `[{u['cr1_cluster_ci'][0]:.3f}, {u['cr1_cluster_ci'][1]:.3f}]` | `G/(G-1)` corrected; ratio vs CLT `{u['cr1_to_clt_ratio']}` |",
                f"| Repo-Clustered Bootstrap | — | `[{u['repo_clustered_bootstrap_ci'][0]:.3f}, {u['repo_clustered_bootstrap_ci'][1]:.3f}]` | Ratio-weighted cluster resampling |",
                f"| Cluster Bayesian Bootstrap | — | `[{u['cluster_bayesian_bootstrap_ci'][0]:.3f}, {u['cluster_bayesian_bootstrap_ci'][1]:.3f}]` | Dirichlet(`1..1`) over repo clusters |",
            ])
        else:
            lines.append(
                f"| CR1 / Cluster Bootstrap | `{u['cr1_cluster_se']:.4f}` | *not estimable* | Only `G={ms['n_repos']}` clusters (`< {MIN_CLUSTERS_FOR_INFERENCE}`; only `{u['unique_unordered_cluster_resamples']}` unique resamples) |"
            )
        if u["jeffreys_k1_unclustered_ci"]:
            lines.append(
                f"| Jeffreys (`Beta(0.5,0.5)`) | — | `[{u['jeffreys_k1_unclustered_ci'][0]:.3f}, {u['jeffreys_k1_unclustered_ci'][1]:.3f}]` | Exact unclustered `K=1` only |"
            )
        lines.extend([
            "",
            "| Instance ID | Repo | K | Resolve | Compliant | Uniq Patches | `σ²` | `pass@3` | `pass^3` (UMVUE) | Non-F2P No-Reg | Mean Tok | Tool Err |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for t in ms["per_task"]:
            p3 = f"{t['pass_at_3']:.2f}" if t["pass_at_3"] is not None else "—"
            pw3 = f"{t['pass_pow_3']:.2f}" if t["pass_pow_3"] is not None else "—"
            s2 = f"{t['within_task_var']:.3f}" if t["within_task_var"] is not None else "—"
            if t["full_repo_pass_rate"] is not None:
                oop = t.get("out_of_pr_checked")
                if oop is not None:
                    fr = f"{100*t['full_repo_pass_rate']:.0f}% ({t['full_repo_ran_count']}; {oop} oop)"
                else:
                    fr = f"{100*t['full_repo_pass_rate']:.0f}% ({t['full_repo_ran_count']})"
            else:
                fr = "—"
            lines.append(
                f"| `{t['instance_id']}` | `{t['repo']}` | {t['K']} | {t['resolved_count']}/{t['K']} ({100*t['resolve_rate']:.0f}%) "
                f"| {100*t['compliant_resolve_rate']:.0f}% | {t['unique_semantic_patches']} | {s2} | {p3} | {pw3} | {fr} | {t['tokens_mean']:,} | {t['tool_errors_total']} |"
            )
        lines.append("")

    if report["paired_comparisons"]:
        lines.extend([
            "## Paired Two-Model Comparisons (Miller Table 5 + Cluster Permutation)",
            "",
            "| Pair (`A - B`) | Shared Tasks | G | `A - B` | `ρ̂` | SE (CR1) | CR1 95% CI | Boot 95% CI | Perm `p` |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |",
        ])
        for c in report["paired_comparisons"]:
            cr1_s = f"[{c['paired_cr1_ci'][0]:+.3f}, {c['paired_cr1_ci'][1]:+.3f}]" if c["paired_cr1_ci"] else "*G<10*"
            bt_s = f"[{c['paired_cluster_bootstrap_ci'][0]:+.3f}, {c['paired_cluster_bootstrap_ci'][1]:+.3f}]" if c["paired_cluster_bootstrap_ci"] else "*G<10*"
            perm_s = f"{c['cluster_sign_flip_p_value']:.4f}" if c["cluster_inference_valid"] else "*G<10*"
            rho_s = f"{c['empirical_rho']:.2f}" if c["empirical_rho"] is not None else "n/a"
            lines.append(
                f"| `{c['model_a']}` − `{c['model_b']}` | {c['n_shared_tasks']} | {c['n_repos']} | {c['diff_a_minus_b']:+.3f} "
                f"| {rho_s} | {c['paired_se_cr1']:.4f} | {cr1_s} | {bt_s} | {perm_s} |"
            )
        lines.append("")

    lines.extend([
        "## Illustrative MDE-vs-Cost Projection (DEFF-Adjusted Miller Eq. 10, α=0.05, 80% Power)",
        "",
        f"> *Projection only (depends on pilot estimates of `var_x`, `sigma2`, `rho`, and `DEFF`).*  ",
        f"- **Inputs:** `var_x={vi['var_x_used']:.4f}`, `sigma2={vi['sigma2_used']:.4f}`, `DEFF={vi['deff_assumed']}`",
        f"- **Avg rollout:** `{cp['avg_tokens_input']:,}` in + `{cp['avg_tokens_cache_read']:,}` cache (`{cp['avg_cache_hit_pct']:.1f}%`) + `{cp['avg_tokens_output_total']:,}` out/reas | `{cp['avg_wall_time_sec']}s`",
        "",
        "| Design | Rollouts | MDE (`ρ=0.50`) | MDE (`ρ=0.70`) | MDE (`ρ=0.85`) | Budget USD | Mid USD | Frontier USD | Hours (1w) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in report["mde_cost_grid"]:
        lines.append(
            f"| {row['label']} | {row['total_rollouts_2_models']} | ±{row['mde_rho_050_pp']:.1f} pp "
            f"| ±{row['mde_rho_070_pp']:.1f} pp | ±{row['mde_rho_085_pp']:.1f} pp "
            f"| ${row['est_usd_budget']:.2f} | ${row['est_usd_mid']:.2f} | ${row['est_usd_frontier']:.2f} | {row['est_hours_1_worker']:.1f}h |"
        )
    return "\n".join(lines) + "\n"


def run_demo_ppi(seed: int = 42) -> None:
    rng = random.Random(seed)
    n_lab, n_unlab = 60, 440
    true_rate = 0.42
    y_all = [1.0 if rng.random() < true_rate else 0.0 for _ in range(n_lab + n_unlab)]
    f_all = [
        (1.0 if rng.random() < 0.90 else 0.0) if y == 1.0 else (1.0 if rng.random() < 0.17 else 0.0)
        for y in y_all
    ]
    res = ppi_mean_ci(y_all[:n_lab], f_all[:n_lab], f_all[n_lab:], power_tune=True)
    print("=== PPI++ SELF-TEST (SYNTHETIC, STDOUT ONLY, TRUE RATE = 0.42) ===")
    print(json.dumps(res, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze coding-agent reliability runs (CR1, paired tests, MDE, PPI++).")
    parser.add_argument("--runs-dir", type=Path, default=None, help="Directory of run subdirs (or summary.jsonl).")
    parser.add_argument("--include-dry-run", action="store_true", help="Include dry-run records (off by default).")
    parser.add_argument("--bootstrap-iters", type=int, default=10000)
    parser.add_argument("--deff", type=float, default=1.15, help="Assumed repo-clustering DEFF for MDE projection.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--demo-ppi", action="store_true", help="Run stdout-only synthetic PPI++ self-test.")
    args = parser.parse_args()

    if args.demo_ppi:
        run_demo_ppi(seed=args.seed)
        if args.runs_dir is None:
            return
    if args.runs_dir is None:
        raise SystemExit("Provide --runs-dir (or --demo-ppi).")

    records = load_runs(args.runs_dir, include_dry_run=args.include_dry_run)
    report = analyze_records(records, bootstrap_iters=args.bootstrap_iters, seed=args.seed, alpha=args.alpha, deff_assumed=args.deff)
    md = render_markdown(report)
    print(md)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
