import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_judge as rj  # noqa: E402


class TestJudgeDesignAndSchema(unittest.TestCase):
    def test_blind_by_default_and_clean_prompt(self):
        prompt_text = (REPO_ROOT / "prompts/judge_prompt_v1.md").read_text(encoding="utf-8")
        # Decoupled prompt should omit smoke-study anchors and literature percentages.
        self.assertNotIn("gitingest-94", prompt_text)
        self.assertNotIn("66.2%", prompt_text)

        _, usr_blind, trunc = rj.build_judge_prompt(
            instance_id="demo__task-1",
            rubric_text=prompt_text,
            problem_statement="Fix bug",
            agent_patch="+x = 1",
            gold_patch="+x = 2",
            test_summary={"resolved": True, "full_repo_tests": {"ran": True, "passed": True}},
            include_test_outcomes=False,
        )
        self.assertFalse(trunc)
        self.assertNotIn("resolved=True", usr_blind)
        self.assertNotIn("Automated Test Outcomes", usr_blind)

        _, usr_ablation, _ = rj.build_judge_prompt(
            instance_id="demo__task-1",
            rubric_text=prompt_text,
            problem_statement="Fix bug",
            agent_patch="+x = 1",
            gold_patch="+x = 2",
            test_summary={"resolved": True, "full_repo_tests": {"ran": True, "passed": True}},
            include_test_outcomes=True,
        )
        self.assertIn("resolved=True", usr_ablation)

    def test_family_regex_boundaries(self):
        self.assertEqual(rj.infer_model_family("openai/o3-mini"), "openai")
        self.assertEqual(rj.infer_model_family("openai/gpt-4.1-mini"), "openai")
        self.assertEqual(rj.infer_model_family("anthropic/claude-3.7-sonnet"), "anthropic-claude")
        # Avoid false-positive match of "o1" inside "foo1-coder".
        self.assertNotEqual(rj.infer_model_family("custom/foo1-coder"), "openai")
        # Unified google family & newly added 2026 families
        self.assertEqual(rj.infer_model_family("google/gemini-2.5-pro"), "google")
        self.assertEqual(rj.infer_model_family("google/gemma-3-27b"), "google")
        self.assertEqual(rj.infer_model_family("x-ai/grok-4"), "xai-grok")
        # Check cross-family against multiple evaluated models
        with self.assertRaises(ValueError):
            rj.check_cross_family(["anthropic/claude-sonnet", "openai/gpt-4.1"], "openai/o3-mini-high", allow_same_family=False)

    def test_dedup_batch_cross_family_and_zero_cost_propagation(self):
        import json
        import tempfile

        prompt_path = REPO_ROOT / "prompts/judge_prompt_v1.md"
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td)
            for idx, model in enumerate(("anthropic/claude-sonnet", "openai/gpt-4.1")):
                rdir = bdir / f"run_{idx}"
                rdir.mkdir()
                (rdir / "metadata.json").write_text(
                    json.dumps({
                        "instance_id": "demo__t-1",
                        "model": model,
                        "semantic_patch_sha256": "samehash",
                    }),
                    encoding="utf-8",
                )
                (rdir / "model.patch").write_text("+x = 1\n", encoding="utf-8")
                (rdir / "prompt.txt").write_text("<problem_statement>Fix</problem_statement>", encoding="utf-8")

            # Collision with dirs[1] (openai) should still trigger even though dirs[0] is anthropic.
            with self.assertRaises(ValueError):
                rj.judge_batch_dedup(
                    bdir,
                    rubric_path=prompt_path,
                    judge_model="openai/o3-mini",
                    dry_run=True,
                )

            uniq, prop = rj.judge_batch_dedup(
                bdir,
                rubric_path=prompt_path,
                judge_model="google/gemini-2.5-pro",
                dry_run=True,
            )
            self.assertEqual((uniq, prop), (1, 1))
            dup_v = json.loads((bdir / "run_1" / "judge_result.json").read_text(encoding="utf-8"))
            self.assertEqual(dup_v["propagated_from_run_dir"], "run_0")
            self.assertEqual(dup_v["total_usage"]["total_tokens"], 0)
            self.assertEqual(dup_v["total_usage"]["cost_usd"], 0.0)

    def test_ambiguous_spec_and_majority_vote(self):
        parsed = rj.validate_verdict_schema({
            "instance_id": "t-1",
            "category": "AMBIGUOUS_SPEC",
            "is_correct": None,
            "gold_relation": "BEHAVIORALLY_DIVERGENT",
            "oracle_diagnostic": "WEAK_TEST_SUSPECTED",
            "spec_ambiguous": True,
            "solution_leakage_suspected": False,
            "brittle_test_suspected": False,
            "confidence": "medium",
            "justification": "Issue does not state whether http:// must be preserved.",
        }, instance_id="t-1")
        self.assertIsNone(parsed["is_correct"])

        runs = [
            {"category": "PARTIAL"},
            {"category": "CORRECT"},
            {"category": "CORRECT"},
        ]
        rep, agree, tied = rj.aggregate_judge_repeats(runs)
        self.assertEqual(rep["category"], "CORRECT")
        self.assertAlmostEqual(agree, 1 / 3, places=3)
        self.assertFalse(tied)

        _, agree_tie, tied2 = rj.aggregate_judge_repeats([{"category": "PARTIAL"}, {"category": "CORRECT"}])
        self.assertEqual(agree_tie, 0.0)
        self.assertTrue(tied2)


if __name__ == "__main__":
    unittest.main()
