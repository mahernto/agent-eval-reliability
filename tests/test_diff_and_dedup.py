import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from run_tests import (  # noqa: E402
    _is_test_path,
    classify_differential_changes,
    compute_differential_regressions,
    extract_patch_paths,
    parse_pytest_statuses,
    sanitize_test_cmds,
)
from save_trajectory import compute_patch_hashes, summarize_patch  # noqa: E402


class TestDiffDedupAndTestsParser(unittest.TestCase):
    def test_deleted_and_created_files(self):
        patch = (
            "diff --git a/old.py b/old.py\n"
            "deleted file mode 100644\n"
            "--- a/old.py\n"
            "+++ /dev/null\n"
            "@@ -1,1 +0,0 @@\n"
            "-x = 1\n"
            "diff --git a/new.py b/new.py\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/new.py\n"
            "@@ -0,0 +1,1 @@\n"
            "+y = 2\n"
        )
        s = summarize_patch(patch)
        self.assertEqual(s["files_deleted"], ["old.py"])
        self.assertEqual(s["files_created"], ["new.py"])
        self.assertEqual(s["files_modified"], ["old.py", "new.py"])

    def test_semantic_patch_deduplication(self):
        p1 = (
            "diff --git a/a.py b/a.py\nindex 111..222 100644\n--- a/a.py\n+++ b/a.py\n"
            "@@ -1,1 +1,1 @@\n-if x:\n+if x or y:\n"
        )
        p2 = (
            "diff --git a/a.py b/a.py\nindex 333..444 100644\n--- a/a.py\n+++ b/a.py\n"
            "@@ -9,1 +9,2 @@\n+# added comment\n-if x:\n+if x or y:   \n"
        )
        h1 = compute_patch_hashes(p1)
        h2 = compute_patch_hashes(p2)
        self.assertNotEqual(h1["raw_patch_sha256"], h2["raw_patch_sha256"])
        self.assertEqual(h1["semantic_patch_sha256"], h2["semantic_patch_sha256"])

        # Leading Python indentation must remain distinct.
        p_indent_1 = (
            "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n"
            "@@ -1,1 +1,1 @@\n-    return x\n+    return y\n"
        )
        p_indent_2 = (
            "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n"
            "@@ -1,1 +1,1 @@\n-    return x\n+        return y\n"
        )
        self.assertNotEqual(
            compute_patch_hashes(p_indent_1)["semantic_patch_sha256"],
            compute_patch_hashes(p_indent_2)["semantic_patch_sha256"],
        )

        # Spaces inside string literals must remain distinct.
        p_str_1 = (
            "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n"
            "@@ -1,1 +1,1 @@\n-msg = 'x'\n+msg = 'a  b'\n"
        )
        p_str_2 = (
            "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n"
            "@@ -1,1 +1,1 @@\n-msg = 'x'\n+msg = 'a b'\n"
        )
        self.assertNotEqual(
            compute_patch_hashes(p_str_1)["semantic_patch_sha256"],
            compute_patch_hashes(p_str_2)["semantic_patch_sha256"],
        )

        # Functional pragma/linter comments are preserved unlike prose comments.
        p_pragma = (
            "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n"
            "@@ -1,1 +1,2 @@\n-x = 1\n+x = 1  # type: ignore\n+# type: ignore[misc]\n"
        )
        p_empty = (
            "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n"
            "@@ -1,1 +1,2 @@\n-x = 1\n+x = 1  # type: ignore\n+# prose only\n"
        )
        self.assertNotEqual(
            compute_patch_hashes(p_pragma)["semantic_patch_sha256"],
            compute_patch_hashes(p_empty)["semantic_patch_sha256"],
        )

    def test_pytest_parser_and_differential_regressions(self):
        log = (
            "ERROR mcp.server.fastmcp.server:server.py:538 something logged\n"
            "PASSED tests/test_a.py::test_param[a - b]\n"
            "FAILED tests/test_b.py::test_perm - PermissionError\n"
            "PASSED tests/test_c.py::test_reg\n"
            "=== 1 failed, 2 passed, 1 skipped in 0.50s ===\n"
        )
        parsed = parse_pytest_statuses(log)
        self.assertNotIn("mcp.server.fastmcp.server:server.py:538", parsed["status_map"])
        self.assertEqual(parsed["status_map"]["tests/test_a.py::test_param[a - b]"], "PASSED")
        self.assertEqual(parsed["failed_tests"], ["tests/test_b.py::test_perm"])

        gold = {
            "tests/test_a.py::test_param[a - b]": "PASSED",
            "tests/test_b.py::test_perm": "FAILED",  # pre-existing root failure
            "tests/test_c.py::test_reg": "PASSED",
            "tests/test_d.py::test_missing": "PASSED",
            "tests/test_e.py::test_skipped": "PASSED",
        }
        agent = {
            "tests/test_a.py::test_param[a - b]": "PASSED",
            "tests/test_b.py::test_perm": "FAILED",
            "tests/test_c.py::test_reg": "FAILED",  # new regression
            "tests/test_e.py::test_skipped": "SKIPPED",  # newly skipped
            # test_d missing (collection crash / deleted)
        }
        self.assertEqual(
            compute_differential_regressions(gold, agent),
            ["tests/test_c.py::test_reg", "tests/test_d.py::test_missing", "tests/test_e.py::test_skipped"],
        )

        # Partition P2P vs out-of-PR (including vacuous out_of_pr_applicable=False)
        info = classify_differential_changes(
            gold, agent,
            f2p_ids=set(),
            p2p_ids={"tests/test_a.py::test_param[a - b]", "tests/test_c.py::test_reg"},
        )
        self.assertEqual(info["p2p_regressions"], ["tests/test_c.py::test_reg"])
        self.assertEqual(info["out_of_pr_regressions"], ["tests/test_d.py::test_missing", "tests/test_e.py::test_skipped"])
        self.assertEqual(info["missing_tests"], ["tests/test_d.py::test_missing"])
        self.assertEqual(info["newly_skipped_tests"], ["tests/test_e.py::test_skipped"])
        self.assertTrue(info["out_of_pr_applicable"])

        vacuous = classify_differential_changes(
            {"t_f2p": "PASSED", "t_p2p": "PASSED"},
            {"t_f2p": "FAILED", "t_p2p": "PASSED"},
            f2p_ids={"t_f2p"},
            p2p_ids={"t_p2p"},
        )
        self.assertFalse(vacuous["out_of_pr_applicable"])
        self.assertEqual(vacuous["n_out_of_pr_checked"], 0)

        self.assertEqual(sanitize_test_cmds(["pytest -m \"not integration\" --maxfail=1 -x tests/"]), ['pytest -m "not integration" tests/'])

    def test_extract_patch_paths_and_truncated_hf_p2p(self):
        patch = (
            "diff --git a/src/mod.py b/src/mod.py\n"
            "diff --git a/tests/test_a.py b/tests/test_a.py\n"
            "diff --git a/old_test.py b/old_test.py\n"
            "deleted file mode 100644\n"
            "--- a/old_test.py\n"
            "+++ /dev/null\n"
        )
        self.assertEqual(extract_patch_paths(patch), ["old_test.py", "src/mod.py", "tests/test_a.py"])
        self.assertTrue(_is_test_path("tests/test_a.py"))
        self.assertTrue(_is_test_path("tests/conftest.py"))
        self.assertTrue(_is_test_path("conftest.py"))
        self.assertTrue(_is_test_path("src/foo/test_bar.py"))
        self.assertTrue(_is_test_path("pkg/mod_test.py"))
        self.assertFalse(_is_test_path("src/mod.py"))

        # Upstream SWE-bench-Live truncates parametrized IDs containing spaces at first space
        gold = {
            "tests/test_p.py::test_x[missing Name0]": "PASSED",
            "tests/test_p.py::test_x[missing Name1]": "PASSED",
            "tests/test_p.py::test_y[missing Name0]": "PASSED",
            "tests/test_datetime.py::test_formatting[HHmmss]-2018-01-03": "PASSED",
            "tests/test_datetime.py::test_formatting[HHmmss]-2018-01-03 extra": "PASSED",
        }
        info = classify_differential_changes(
            gold,
            gold,
            f2p_ids=set(),
            p2p_ids={
                "tests/test_p.py::test_x[missing",  # truncated unclosed '['
                "tests/test_p.py::test_y[missing Name0]",
                "tests/test_datetime.py::test_formatting[HHmmss]-2018-01-03",  # balanced mid-bracket
            },
        )
        self.assertEqual(info["n_p2p_checked"], 4)
        self.assertEqual(info["n_out_of_pr_checked"], 1)
        self.assertTrue(info["out_of_pr_applicable"])
        self.assertEqual(info["n_hf_truncated_p2p_matched"], 2)


if __name__ == "__main__":
    unittest.main()
