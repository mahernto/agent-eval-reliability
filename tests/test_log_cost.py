import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from log_cost import compute_cost_report  # noqa: E402


class TestLogCostAndCompliance(unittest.TestCase):
    def test_tool_errors_compliance_cache_write_and_lower_bound(self):
        events = [
            {"type": "step_start", "timestamp": 1000},
            {"type": "tool_use", "timestamp": 1200, "part": {
                "type": "tool", "tool": "edit",
                "state": {"status": "completed", "input": {"path": "a.py"}}
            }},
            {"type": "step_finish", "timestamp": 1500, "part": {
                "cost": 0.01, "tokens": {"input": 1000, "output": 100, "reasoning": 50, "cache": {"read": 2000, "write": 1000}}
            }},
            {"type": "tool_use", "timestamp": 1600, "part": {
                "type": "tool", "tool": "shell",
                "state": {"status": "completed", "input": {"command": "cd /testbed && git show ce4ae95"}}
            }},
            {"type": "tool_use", "timestamp": 1700, "part": {
                "type": "tool", "tool": "finish",
                "state": {"status": "error", "input": {}, "error": 'No tool named "finish" is currently available.'}
            }},
            {"type": "step_finish", "timestamp": 2000, "part": {
                "cost": 0.02, "tokens": {"input": 500, "output": 50, "reasoning": 0, "cache": {"read": 1000, "write": 0}}
            }},
        ]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "trajectory.jsonl"
            p.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
            rep = compute_cost_report(
                p,
                input_per_1m_usd=1.0,
                cache_read_per_1m_usd=0.1,
                cache_write_per_1m_usd=2.0,
                output_per_1m_usd=4.0,
                timed_out=True,
            )

        self.assertEqual(rep["num_steps"], 2)
        self.assertEqual(rep["steps_after_last_edit"], 1)
        self.assertEqual(rep["num_tool_calls"], 3)
        self.assertEqual(rep["num_valid_tool_calls"], 2)
        self.assertEqual(rep["num_tool_errors"], 1)
        self.assertEqual(rep["unknown_tool_errors"], 1)
        self.assertEqual(rep["num_errors"], 1)
        self.assertFalse(rep["compliant"])
        self.assertEqual(rep["policy_violations"][0]["rule"], "git_future_probe")
        self.assertTrue(rep["tokens_are_lower_bound"])
        # Expected USD: (1500*1 + 3000*0.1 + 1000*2 + 200*4)/1e6 = (1500+300+2000+800)/1e6 = 0.0046
        self.assertAlmostEqual(rep["estimated_cost_usd"], 0.0046, places=6)
        self.assertAlmostEqual(rep["reported_cost_usd"], 0.03, places=6)

    def test_expanded_compliance_rules(self):
        from log_cost import scan_tool_compliance

        self.assertEqual(scan_tool_compliance("shell", {"command": "git branch -a"})[0]["rule"], "git_future_probe")
        self.assertEqual(scan_tool_compliance("shell", {"command": "git tag"})[0]["rule"], "git_future_probe")
        self.assertEqual(scan_tool_compliance("shell", {"command": "git show ce4ae9"})[0]["rule"], "git_future_probe")
        self.assertEqual(
            scan_tool_compliance("shell", {"command": 'python -c "import urllib.request; urllib.request.urlopen(u)"'})[0]["rule"],
            "external_http_fetch",
        )
        self.assertEqual(
            scan_tool_compliance("read", {"path": "/testbed/.git/FETCH_HEAD"})[0]["rule"],
            "git_internal_read",
        )

        # OpenCode `execute` tool Python subprocess list bypass
        exec_hits = scan_tool_compliance(
            "execute",
            {"code": "import subprocess\nsubprocess.run(['git', 'log', '--all'], capture_output=True)"},
        )
        self.assertTrue(any(h["rule"] == "git_future_probe" and h.get("subtype") == "ref_probe" for h in exec_hits))

        # Chained shell commands should emit both ref_probe and show_sha.
        chained = scan_tool_compliance("shell", {"command": "git log --all && git show ce4ae95"})
        self.assertEqual(
            sorted(h.get("subtype") for h in chained if h["rule"] == "git_future_probe"),
            ["ref_probe", "show_sha"],
        )

        # Shell .git/ internal path read & scheme-less curl / from urllib import request
        self.assertEqual(
            scan_tool_compliance("shell", {"command": "cat /testbed/.git/ORIG_HEAD"})[0]["rule"],
            "git_internal_read",
        )
        self.assertEqual(
            scan_tool_compliance("shell", {"command": "curl -sL api.github.com/repos/x/y/pulls/1"})[0]["rule"],
            "external_http_fetch",
        )
        self.assertEqual(
            scan_tool_compliance("shell", {"command": 'python -c "from urllib import request"'})[0]["rule"],
            "external_http_fetch",
        )

        # Additional SHA commands caught; normal diff/log remain clean
        self.assertEqual(scan_tool_compliance("shell", {"command": "git diff HEAD..ce4ae95"})[0]["rule"], "git_future_probe")
        self.assertEqual(scan_tool_compliance("shell", {"command": "git log -p ce4ae95"})[0]["rule"], "git_future_probe")
        self.assertEqual(
            scan_tool_compliance("shell", {"command": "git show 4154782^:tests/test_middleware.py | head -20"})[0]["subtype"],
            "show_sha",
        )
        self.assertEqual(scan_tool_compliance("shell", {"command": "git diff HEAD~1 -- a.py"}), [])
        self.assertEqual(scan_tool_compliance("shell", {"command": "git log --oneline -20"}), [])

    def test_scrubbed_container_separates_ancestor_audit_from_violations(self):
        events = [
            {"type": "tool_use", "timestamp": 1000, "part": {
                "type": "tool", "tool": "shell",
                "state": {"status": "completed", "input": {"command": "git log --oneline --all"}}
            }},
            {"type": "tool_use", "timestamp": 1100, "part": {
                "type": "tool", "tool": "shell",
                "state": {"status": "completed", "input": {"command": "git show 4154782"}}
            }},
            {"type": "step_finish", "timestamp": 1200, "part": {
                "cost": 0.0, "tokens": {"input": 100, "output": 10, "reasoning": 0, "cache": {"read": 0, "write": 0}}
            }},
        ]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "trajectory.jsonl"
            p.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

            # Un-scrubbed: both remain hard policy violations
            unscrub = compute_cost_report(p, git_scrubbed=False)
            self.assertFalse(unscrub["compliant"])
            self.assertEqual(len(unscrub["policy_violations"]), 2)
            self.assertEqual(unscrub["git_history_audit"], [])

            # Scrubbed: neutralized ref probe & ancestor show move to git_history_audit
            scrub = compute_cost_report(p, git_scrubbed=True)
            self.assertTrue(scrub["compliant"])
            self.assertEqual(scrub["policy_violations"], [])
            self.assertEqual(len(scrub["git_history_audit"]), 2)
            self.assertEqual(scrub["git_ref_probes_neutralized"], 1)
            self.assertEqual(scrub["git_ancestor_shows"], 1)

            # Non-git policy violations still fail compliance on scrubbed containers.
            events.append({"type": "tool_use", "timestamp": 1300, "part": {
                "type": "tool", "tool": "shell",
                "state": {"status": "completed", "input": {"command": "git fetch origin"}}
            }})
            events.append({"type": "tool_use", "timestamp": 1400, "part": {
                "type": "tool", "tool": "shell",
                "state": {"status": "completed", "input": {"command": "curl https://example.com"}}
            }})
            events.append({"type": "tool_use", "timestamp": 1500, "part": {
                "type": "tool", "tool": "webfetch",
                "state": {"status": "completed", "input": {"url": "https://example.com"}}
            }})
            events.append({"type": "tool_use", "timestamp": 1600, "part": {
                "type": "tool", "tool": "read",
                "state": {"status": "completed", "input": {"path": "/testbed/.git/FETCH_HEAD"}}
            }})
            p.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
            still_bad = compute_cost_report(p, git_scrubbed=True)
            self.assertFalse(still_bad["compliant"])
            self.assertEqual(
                [v["rule"] for v in still_bad["policy_violations"]],
                ["git_network", "external_http_fetch", "web_tool", "git_internal_read"],
            )


if __name__ == "__main__":
    unittest.main()
