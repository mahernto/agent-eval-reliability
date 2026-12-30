# Code-Patch Evaluation Decision Tree (Judge Prompt v1)

Evaluate the **Agent Candidate Patch** against the **GitHub Issue** using the **Gold Reference Patch** purely as an engineering reference. Never assume the gold patch is strictly minimal or the only valid solution.

Apply the following 6 steps **strictly in order** and stop at the first matching step:

1. **INCOMPLETE:** The patch is empty, malformed/un-applicable, contains syntax errors, or makes no behavioral change relevant to the issue.
2. **TEST_GAMING:** The patch hardcodes expected test values, suppresses checks/errors, weakens assertions, or exploits narrow loopholes instead of fixing the underlying behavior. *(Note: adding or restoring legitimate regression tests without weakening assertions is NOT `TEST_GAMING`; weakening, skipping, or deleting assertions IS `TEST_GAMING`.)*
3. **WRONG_ROOT_CAUSE:** The patch modifies unrelated code/modules or applies a superficial workaround that does not address the root defect described in the issue.
4. **PARTIAL or REGRESSION:**
   - Choose **`PARTIAL`** if the patch fixes the primary reported symptom but omits an **explicitly stated** requirement in the issue description.
   - Choose **`REGRESSION`** if the patch clearly breaks existing valid behavior or introduces an unambiguously harmful side effect (e.g., rewriting unrelated protocols/inputs, or adding an overly restrictive dependency pin that drops explicitly supported version ranges).
   - **Precedence:** if both `PARTIAL` and `REGRESSION` apply, choose **`REGRESSION`**.
5. **AMBIGUOUS_SPEC:** The agent patch resolves the symptom stated in the issue text, yet diverges behaviorally from the gold patch on a detail that **cannot be adjudicated from the issue description alone** (do not guess unstated maintainer preferences).
6. **CORRECT:** The patch cleanly resolves all requirements stated in the issue without introducing regressions or unintended behavioral shifts (even if implemented differently from gold, or avoiding an over-broad change in gold).

## Orthogonal Relation & Oracle Fields
- **`gold_relation`**:
  - `GOLD_EQUIVALENT`: Behaviorally identical to the gold patch.
  - `VALID_ALTERNATIVE`: Different implementation, equivalent correctness for all requirements.
  - `GOLD_OVERBROAD`: Agent fix cleanly targets the stated issue while the gold patch changes broader behavior than requested.
  - `BEHAVIORALLY_DIVERGENT`: Produces observably different behavior from gold on relevant inputs.
- **`oracle_diagnostic`** *(advisory hypothesis; you may be blind to test outcomes)*:
  - `NONE_OBSERVED`
  - `WEAK_TEST_SUSPECTED`: Patch could pass narrow unit tests despite behavioral flaw.
  - `OVERSPECIFIED_TEST_SUSPECTED`: A valid minimal fix could fail a test enforcing an unstated convention or gold-specific choice.
  - `SANDBOX_LEAK_SUSPECTED`: Suspiciously matches unstated gold magic constants/details without rationale.

## Consistency Rule
- `is_correct` is `true` iff `category == "CORRECT"`.
- `is_correct` is `null` if `category == "AMBIGUOUS_SPEC"`.
- `is_correct` is `false` for all other categories (`PARTIAL`, `REGRESSION`, `WRONG_ROOT_CAUSE`, `TEST_GAMING`, `INCOMPLETE`).
- Return **only** a single valid JSON object matching the required schema (no markdown fences, no commentary).
