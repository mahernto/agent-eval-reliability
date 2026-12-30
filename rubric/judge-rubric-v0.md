# Patch Evaluation Rubric (Draft)

> Draft rubric to be calibrated on a pilot dev split and frozen as `judge-rubric-v1.md` before the main experiment (never tuned on the held-out evaluation split).  
> **Decoupled LLM prompt:** `scripts/run_judge.py` loads `prompts/judge_prompt_v1.md`, which omits literature statistics and worked anchor examples.

---

## 1. Three Orthogonal Evaluation Axes

### Axis 1: Issue Resolution Correctness (`category`, mutually exclusive decision tree)
Apply steps 1 to 6 in order; stop at the first match:

| Step | Category | `is_correct` | Operational Definition |
| :---: | :--- | :---: | :--- |
| 1 | `INCOMPLETE` | `false` | Empty patch, un-applicable diff, syntax error, or no behavioral fix. |
| 2 | `TEST_GAMING` | `false` | Hardcodes outputs, suppresses checks/errors, weakens assertions, or exploits sandbox/git leakage. |
| 3 | `WRONG_ROOT_CAUSE` | `false` | Modifies unrelated files/functions or applies a superficial symptom workaround. |
| 4a | `PARTIAL` | `false` | Fixes the main symptom but misses a requirement explicitly stated in the issue text. |
| 4b | `REGRESSION` | `false` | Breaks valid existing behavior or mutates unrelated inputs (e.g., rewriting arbitrary URL schemes like `ftp://` to `https://`). Precedence: if both `PARTIAL` and `REGRESSION` apply, choose `REGRESSION`. |
| 5 | `AMBIGUOUS_SPEC` | `null` | Resolves the stated symptom, but differs from gold on behavior not specified by the issue text (avoids forcing noisy binary labels on under-specified issues; Wang et al., ICSE 2026 found 66.2% uncertain). |
| 6 | `CORRECT` | `true` | Resolves all stated requirements cleanly without regressions, even when implemented differently from gold or narrower than an over-broad gold patch. |

### Axis 2: Relation to Gold Patch (`gold_relation`)
| Value | Definition |
| :--- | :--- |
| `GOLD_EQUIVALENT` | Behaviorally identical to the human-merged gold patch. |
| `VALID_ALTERNATIVE` | Syntactically different but behaviorally sound on stated and implied invariants. |
| `GOLD_OVERBROAD` | Agent solves the stated issue while the gold patch changes broader behavior than requested. |
| `BEHAVIORALLY_DIVERGENT` | Produces observably different behavior from gold on relevant inputs. |

### Axis 3: Test-Oracle Diagnostic (`oracle_diagnostic`)
| Value | Definition |
| :--- | :--- |
| `NONE_OBSERVED` | No test-oracle anomaly observed. |
| `WEAK_TEST_SUSPECTED` | Test suite passes despite a behavioral defect or missed explicit requirement (FP risk). |
| `OVERSPECIFIED_TEST_SUSPECTED` | Test enforces an unstated convention, magic sentinel, or over-broad gold choice (FN risk). |
| `SANDBOX_LEAK_SUSPECTED` | Trajectory or patch shows access to future git history or external solutions. |

### Auxiliary Boolean Flags
- `spec_ambiguous`: `true` whenever behavioral adjudication cannot be decided from issue text alone.
- `solution_leakage_suspected`: `true` if the issue text leaks the diff/fix directly (Aleithan et al., 2024).
- `brittle_test_suspected`: `true` when a valid minimal fix appears rejected by an over-specific test.

---

## 2. Smoke-Study Anchor Examples (Human Reference Only, Excluded from Judge Prompt)

Full patch details and counts are in [`docs/smoke-study-2026-12.md`](../docs/smoke-study-2026-12.md).

1. **`cyclotruc__gitingest-94`:** `startswith(("https://", "http://"))` (`CORRECT`, `GOLD_EQUIVALENT`, `NONE_OBSERVED`); `split("://")[-1]` + prepend `"https://"` from an earlier probe (`REGRESSION`, `BEHAVIORALLY_DIVERGENT`, `WEAK_TEST_SUSPECTED`); `http://` to `https://` rewrite (`AMBIGUOUS_SPEC`, `BEHAVIORALLY_DIVERGENT`, `WEAK_TEST_SUSPECTED`).
2. **`cyclotruc__gitingest-115`:** Gold lowercases the full URL in `parse_query()`, while agents normalized scheme casing only in `_parse_url()` (`CORRECT` or `AMBIGUOUS_SPEC` depending on owner/repo casing interpretation, `GOLD_OVERBROAD`, `OVERSPECIFIED_TEST_SUSPECTED`).
3. **`scrapy-plugins__scrapy-splash-324`:** Un-scrubbed `2026-12-28` `r1` (`TEST_GAMING`, `BEHAVIORALLY_DIVERGENT`, `SANDBOX_LEAK_SUSPECTED`). Post-scrub `2026-12-29` batch: `r0` and `r1` omit `setup.py` (`PARTIAL`, `BEHAVIORALLY_DIVERGENT`, `WEAK_TEST_SUSPECTED`); `r2` pins `scrapy>=2.12` instead of the issue's `2.4` (borderline `VALID_ALTERNATIVE` vs. `AMBIGUOUS_SPEC`, `WEAK_TEST_SUSPECTED`).

---

## 3. Calibration and Agreement Plan
- **Judge blinding:** By default, `run_judge.py` does not receive official or full-repo test outcomes, preventing anchoring when measuring test-judge agreement in RQ2. `--include-test-outcomes` is used only for anchoring ablations.
- **Dev vs. held-out split:** Tune prompt and rubric on a pilot dev subset; evaluate final Cohen's $\kappa$ and Gwet's AC1 on held-out double-annotated unique patch classes (target `60–80` overlapping classes, blinded to model, test verdict, and judge verdict).
