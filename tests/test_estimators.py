import math
import random
import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import analyze_results as ar  # noqa: E402


class TestEstimators(unittest.TestCase):
    def test_pass_at_k_and_umvue_pass_pow_k(self):
        self.assertAlmostEqual(ar.pass_at_k(3, 1, 3), 1.0)
        self.assertAlmostEqual(ar.pass_at_k(3, 0, 3), 0.0)
        # UMVUE pass^3 with c=1, n=3 is 0.0 (plug-in gives 0.037).
        self.assertEqual(ar.pass_pow_k(3, 1, 3), 0.0)
        self.assertAlmostEqual(ar.pass_pow_k_plugin(3, 1, 3), (1 / 3) ** 3, places=6)
        self.assertAlmostEqual(ar.pass_pow_k(5, 3, 2), math.comb(3, 2) / math.comb(5, 2), places=6)
        self.assertEqual(ar.pass_pow_k(3, 3, 3), 1.0)
        self.assertTrue(math.isnan(ar.pass_pow_k(2, 1, 3)))

    def test_student_t_quantiles(self):
        self.assertAlmostEqual(ar._t_quantile(2, 0.05), 4.3027, places=3)
        self.assertAlmostEqual(ar._t_quantile(10, 0.05), 2.2281, places=3)
        self.assertAlmostEqual(ar._t_quantile(30, 0.05), 2.0423, places=3)

    def test_cr1_cluster_se_and_small_g_guard(self):
        vals = [1.0, 0.0, 1.0, 0.333333]
        repos = ["gitingest", "gitingest", "twine", "splash"]
        se_cr1, g, n_uniq = ar._cr1_cluster_se(vals, repos)
        self.assertEqual(g, 3)
        self.assertEqual(int(n_uniq), 10)  # C(2*3-1, 3) = C(5, 3) = 10
        self.assertGreater(se_cr1, 0.0)

        # Confirm G < 10 suppresses CR1 CI and cluster bootstrap CI
        recs = [
            {"instance_id": f"t{i}", "repo": repos[i], "model": "mA", "repeat_idx": 0,
             "resolved": int(vals[i] > 0.5), "compliant": True, "semantic_patch_sha256": f"h{i}",
             "full_repo_ran": False, "full_repo_passed": None, "agent_wall_sec": 10.0,
             "eval_wall_sec": 5.0, "timed_out": False, "num_steps": 5, "num_tool_calls": 4,
             "num_tool_errors": 0, "tokens_input": 1000, "tokens_cache_read": 4000,
             "tokens_cache_write": 0, "tokens_output_total": 200, "tokens_total": 5200, "cache_hit_pct": 80.0}
            for i in range(4)
        ]
        rep = ar.analyze_records(recs, bootstrap_iters=200, seed=7)
        u = rep["model_summaries"][0]["uncertainty"]
        self.assertFalse(u["cluster_inference_valid"])
        self.assertIsNone(u["cr1_cluster_ci"])
        self.assertIsNone(u["repo_clustered_bootstrap_ci"])
        self.assertEqual(u["unique_unordered_cluster_resamples"], 10)

    def test_two_models_not_pooled_and_paired_comparison(self):
        recs = []
        for i in range(12):
            repo = f"repo{i}"  # G = 12 >= 10
            for r in range(2):
                recs.append({
                    "instance_id": f"t{i}", "repo": repo, "model": "modelA", "repeat_idx": r,
                    "resolved": 1 if i < 9 else 0, "compliant": True, "semantic_patch_sha256": f"a{i}_{r}",
                    "full_repo_ran": False, "full_repo_passed": None, "agent_wall_sec": 10.0,
                    "eval_wall_sec": 5.0, "timed_out": False, "num_steps": 5, "num_tool_calls": 4,
                    "num_tool_errors": 0, "tokens_input": 1000, "tokens_cache_read": 4000,
                    "tokens_cache_write": 0, "tokens_output_total": 200, "tokens_total": 5200, "cache_hit_pct": 80.0,
                })
                recs.append({
                    "instance_id": f"t{i}", "repo": repo, "model": "modelB", "repeat_idx": r,
                    "resolved": 1 if i < 3 else 0, "compliant": True, "semantic_patch_sha256": f"b{i}_{r}",
                    "full_repo_ran": False, "full_repo_passed": None, "agent_wall_sec": 10.0,
                    "eval_wall_sec": 5.0, "timed_out": False, "num_steps": 5, "num_tool_calls": 4,
                    "num_tool_errors": 0, "tokens_input": 1000, "tokens_cache_read": 4000,
                    "tokens_cache_write": 0, "tokens_output_total": 200, "tokens_total": 5200, "cache_hit_pct": 80.0,
                })
        rep = ar.analyze_records(recs, bootstrap_iters=500, seed=42)
        self.assertEqual(len(rep["model_summaries"]), 2)
        ms_map = {m["model"]: m for m in rep["model_summaries"]}
        self.assertAlmostEqual(ms_map["modelA"]["resolve_rate_task_mean"], 0.75, places=4)
        self.assertAlmostEqual(ms_map["modelB"]["resolve_rate_task_mean"], 0.25, places=4)
        # Ensure Jeffreys CI is not emitted when K=2.
        self.assertIsNone(ms_map["modelA"]["uncertainty"]["jeffreys_k1_unclustered_ci"])
        self.assertTrue(ms_map["modelA"]["uncertainty"]["cluster_inference_valid"])
        comp = rep["paired_comparisons"][0]
        self.assertAlmostEqual(comp["diff_a_minus_b"], 0.50, places=4)
        self.assertLess(comp["cluster_sign_flip_p_value"], 0.05)

    def test_kappa_and_gwets_ac1_prevalence_paradox(self):
        # Skewed labels: 95 agreements on 1, 2 on 0, 3 disagreements
        yt = [1] * 96 + [0] * 4
        yp = [1] * 97 + [0] * 3
        k = ar.cohen_kappa(yt, yp)
        ac1 = ar.gwets_ac1(yt, yp)
        # Perfect agreement
        self.assertEqual(ar.cohen_kappa([0, 1, 0, 1], [0, 1, 0, 1]), 1.0)
        self.assertGreater(ac1, k)  # AC1 resists high-prevalence kappa paradox

    def test_ppi_plus_plus_never_worse_than_human_under_noisy_judge(self):
        rng = random.Random(123)
        y_lab = [1.0 if rng.random() < 0.5 else 0.0 for _ in range(100)]
        # Uninformative random judge.
        f_lab = [1.0 if rng.random() < 0.5 else 0.0 for _ in range(100)]
        f_unlab = [1.0 if rng.random() < 0.5 else 0.0 for _ in range(400)]

        classic = ar.ppi_mean_ci(y_lab, f_lab, f_unlab, power_tune=False)
        tuned = ar.ppi_mean_ci(y_lab, f_lab, f_unlab, power_tune=True)
        self.assertGreater(classic["ppi"]["se"], classic["human_only"]["se"])
        self.assertLessEqual(tuned["ppi"]["se"], tuned["human_only"]["se"] * 1.01)
        self.assertLess(tuned["lambda_hat"], 0.25)

    def test_stratified_ppi(self):
        rng = random.Random(99)
        strata = []
        for name, w, p in [("pass", 0.6, 0.85), ("fail", 0.4, 0.15)]:
            y_all = [1.0 if rng.random() < p else 0.0 for _ in range(250)]
            f_all = [y if rng.random() < 0.9 else 1.0 - y for y in y_all]
            strata.append({
                "name": name, "weight": w,
                "y_human": y_all[:50], "f_judge_labeled": f_all[:50], "f_judge_unlabeled": f_all[50:],
            })
        res = ar.stratified_ppi_mean_ci(strata, power_tune=True)
        self.assertLess(res["ppi"]["se"], res["human_only"]["se"])
        self.assertTrue(0.45 <= res["ppi"]["mean"] <= 0.70)

    def test_cache_write_pricing_nested_harmonic_k_and_unbalanced_var_x(self):
        # 1M cache_write tokens on frontier tier ($3.75/1M)
        self.assertAlmostEqual(ar.usd_cost(0, 0, 0, "frontier", tokens_cache_write=1_000_000), 3.75, places=6)

        # Unbalanced K in {3, 7}: verify exact mean(sigma2_i / K_i) noise subtraction
        recs = []
        # 2 tasks with K=3 (1/3 and 2/3 -> var=0.3333 each), 1 task with K=7 (4/7 -> var=0.2857)
        for tid, outcomes in [("t0", [1, 0, 0]), ("t1", [1, 1, 0]), ("t2", [1, 1, 1, 1, 0, 0, 0])]:
            for r, y in enumerate(outcomes):
                recs.append({
                    "instance_id": tid, "repo": f"r_{tid}", "model": "mA", "repeat_idx": r,
                    "resolved": y, "compliant": True, "semantic_patch_sha256": f"{tid}_{r}",
                    "full_repo_ran": False, "full_repo_passed": None, "agent_wall_sec": 10.0,
                    "eval_wall_sec": 5.0, "timed_out": False, "num_steps": 5, "num_tool_calls": 4,
                    "num_tool_errors": 0, "tokens_input": 1000, "tokens_cache_read": 4000,
                    "tokens_cache_write": 0, "tokens_output_total": 200, "tokens_total": 5200, "cache_hit_pct": 80.0,
                })
        rep = ar.analyze_records(recs, bootstrap_iters=100, seed=1)
        nested = next(r for r in rep["mde_cost_grid"] if "Nested" in r["label"])
        self.assertAlmostEqual(nested["K_eff_harmonic"], round(80.0 / (68.0 / 3.0 + 12.0 / 7.0), 4), places=4)
        self.assertAlmostEqual(nested["K_eff_harmonic"], 3.2812, places=4)

        vc = rep["model_summaries"][0]["variance_components"]
        expected_noise = ((1 / 3) / 3 + (1 / 3) / 3 + (2 / 7) / 7) / 3
        expected_var_x = max(0.0, vc["var_task_means"] - expected_noise)
        self.assertAlmostEqual(vc["var_x_emp"], round(expected_var_x, 5), places=4)

        # Depth tier pass@5/pass^5/pass@7/pass^7 populated on K=7 task and task-weighted cost present
        t2 = next(t for t in rep["model_summaries"][0]["per_task"] if t["instance_id"] == "t2")
        self.assertIsNotNone(t2["pass_at_5"])
        self.assertIsNotNone(t2["pass_pow_7"])
        self.assertEqual(t2["pass_pow_7"], 0.0)
        self.assertIn("cost_summary_task_weighted", rep["model_summaries"][0])

    def test_ppi_pooled_variance_weights_and_exact_permutation(self):
        # n_lab=20 has tiny variance (0.04), n_unlab=2000 has variance 0.25.
        # Sample-size-weighted pooling keeps var_f_pool near 0.248 (vs ~0.042 if misweighted).
        y_lab = [1.0 if i % 2 == 0 else 0.0 for i in range(20)]
        f_lab = [0.2 * y + 0.4 for y in y_lab]  # var_f_lab = 0.0105, cov_yf = 0.0526
        f_unlab = [1.0 if i % 2 == 0 else 0.0 for i in range(2000)]  # var_f_unlab = 0.2501
        res = ar.ppi_mean_ci(y_lab, f_lab, f_unlab, power_tune=True)
        # Expected lambda_hat ~ 0.0526 / (1.01 * 0.2478) ~ 0.21 (< 0.4).
        self.assertLess(res["lambda_hat"], 0.4)

        # Exact 2^G permutation check at G = 12
        recs = []
        for i in range(12):
            for r in range(2):
                recs.append({
                    "instance_id": f"t{i}", "repo": f"r{i}", "model": "mA", "repeat_idx": r,
                    "resolved": 1 if i < 10 else 0, "compliant": True, "semantic_patch_sha256": f"a{i}_{r}",
                    "full_repo_ran": False, "full_repo_passed": None, "agent_wall_sec": 10.0,
                    "eval_wall_sec": 5.0, "timed_out": False, "num_steps": 5, "num_tool_calls": 4,
                    "num_tool_errors": 0, "tokens_input": 1000, "tokens_cache_read": 4000,
                    "tokens_cache_write": 0, "tokens_output_total": 200, "tokens_total": 5200, "cache_hit_pct": 80.0,
                })
                recs.append({
                    "instance_id": f"t{i}", "repo": f"r{i}", "model": "mB", "repeat_idx": r,
                    "resolved": 0, "compliant": True, "semantic_patch_sha256": f"b{i}_{r}",
                    "full_repo_ran": False, "full_repo_passed": None, "agent_wall_sec": 10.0,
                    "eval_wall_sec": 5.0, "timed_out": False, "num_steps": 5, "num_tool_calls": 4,
                    "num_tool_errors": 0, "tokens_input": 1000, "tokens_cache_read": 4000,
                    "tokens_cache_write": 0, "tokens_output_total": 200, "tokens_total": 5200, "cache_hit_pct": 80.0,
                })
        rep = ar.analyze_records(recs, bootstrap_iters=100, seed=1)
        comp = rep["paired_comparisons"][0]
        self.assertEqual(comp["cluster_sign_flip_method"], "exact")
        self.assertAlmostEqual(comp["cluster_sign_flip_p_value"], round(2 / (1 << 10), 4), places=4)


if __name__ == "__main__":
    unittest.main()
