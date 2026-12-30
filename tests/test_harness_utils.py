import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from run_batch import find_completed_runs  # noqa: E402
from run_single_task import _parse_scrub_counts, detect_infra_error  # noqa: E402
from screen_tasks import check_solution_leakage  # noqa: E402


class TestHarnessHardening(unittest.TestCase):
    def test_solution_leakage_ignores_ancestor_and_upstream_prs(self):
        issue = (
            "As part of https://github.com/scrapy-plugins/scrapy-splash/pull/269, url became required. "
            "Upstream https://github.com/scrapy/scrapy/pull/4835 fixes it."
        )
        self.assertEqual(
            check_solution_leakage(
                issue,
                "",
                instance_id="scrapy-plugins__scrapy-splash-324",
                repo="scrapy-plugins/scrapy-splash",
            ),
            [],
        )
        self.assertEqual(
            check_solution_leakage(
                "See solution in https://github.com/scrapy-plugins/scrapy-splash/pull/324",
                "",
                instance_id="scrapy-plugins__scrapy-splash-324",
                repo="scrapy-plugins/scrapy-splash",
            ),
            ["contains_self_or_future_pr_url"],
        )

    def test_parse_scrub_counts_and_infra_error_detection(self):
        self.assertTrue(_parse_scrub_counts("GIT_SCRUB_COUNTS:12:0:0")["scrubbed"])
        self.assertFalse(_parse_scrub_counts("GIT_SCRUB_COUNTS:12:0:1")["scrubbed"])
        self.assertTrue(_parse_scrub_counts("GIT_SCRUB_COUNTS:12:0")["scrubbed"])

        self.assertIsNotNone(
            detect_infra_error(
                dry_run=False,
                exit_code=1,
                timed_out=False,
                stderr_text="HTTP 429 Too Many Requests",
                cost_res={"num_steps": 1, "num_top_level_errors": 0},
                test_res={"resolved": False, "eval_error": None},
            )
        )
        self.assertIsNotNone(
            detect_infra_error(
                dry_run=False,
                exit_code=0,
                timed_out=False,
                stderr_text="",
                cost_res={"num_steps": 5, "num_top_level_errors": 0},
                test_res={"resolved": None, "eval_error": "missing_results_json"},
            )
        )
        # Clean agent timeout (exit 124) is not an infra error.
        self.assertIsNone(
            detect_infra_error(
                dry_run=False,
                exit_code=124,
                timed_out=True,
                stderr_text="",
                cost_res={"num_steps": 12, "num_top_level_errors": 0},
                test_res={"resolved": False, "eval_error": None},
            )
        )

    def test_find_completed_runs_skips_infra_errors(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name, has_infra, resolved in [
                ("ok_run", False, True),
                ("infra_marker", True, False),
                ("unresolved_eval", False, None),
            ]:
                d = root / name
                d.mkdir()
                (d / "metadata.json").write_text(
                    json.dumps({"instance_id": name, "model": "mA", "repeat_idx": 0, "dry_run": False}),
                    encoding="utf-8",
                )
                (d / "test_result.json").write_text(json.dumps({"resolved": resolved}), encoding="utf-8")
                (d / "cost.json").write_text(json.dumps({"tokens": {}}), encoding="utf-8")
                if has_infra:
                    (d / "infra_error.json").write_text(json.dumps({"infra_error": "http_429"}), encoding="utf-8")

            done = find_completed_runs(root)
            self.assertEqual([k[0] for k in done.keys()], ["ok_run"])


if __name__ == "__main__":
    unittest.main()
