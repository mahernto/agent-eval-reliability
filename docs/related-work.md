# Related Work

Working reading list. Each entry notes why it matters for this project.

## Core References

- **Jimenez et al. (ICLR 2024), *SWE-bench: Can Language Models Resolve Real-World GitHub Issues?***  
  Establishes the repository-scale GitHub issue-resolution task and execution-based (`FAIL_TO_PASS` / `PASS_TO_PASS`) evaluation paradigm.
- **Zhang et al. (NeurIPS 2025), *SWE-bench Goes Live!***  
  Provides the continuously updated, Dockerized benchmark (`SWE-bench-Live`) and motivates RQ1 by reporting single-run scores at `temperature=0` without repeated-trial error bars.
- **Miller (2024), *Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations***  
  Statistical foundation for RQ1: variance decomposition across tasks vs. resamples ($K$), repository-clustered standard errors, paired model comparisons, power analysis, and why lowering temperature is not a substitute for resampling.
- **Kapoor et al. (TMLR 2025), *AI Agents That Matter***  
  Motivates RQ3 by showing that accuracy-only leaderboards hide large cost differences, arguing for cost-controlled Pareto frontiers, raw token reporting, and reproducible harnesses.
- **Wang, Pradel & Liu (ICSE 2026), *Are "Solved Issues" in SWE-bench Really Solved Correctly? An Empirical Study***  
  Motivates RQ2 by showing that PR-only tests miss regressions in the broader repo suite (7.8%) and that differential testing (*PatchDiff*) reveals behavioral divergence and resolve-rate inflation (+6.4 pp) even on SWE-bench Verified.
- **Aleithan et al. (2024), *SWE-Bench+: Enhanced Coding Benchmark for LLMs***  
  Shows how solution leakage and weak unit tests inflate SWE-bench resolve rates and introduces effectiveness-aware cost (dollars per truly fixed issue).
- **Zheng et al. (NeurIPS 2023), *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena***  
  Establishes LLM-as-a-judge designs (reference-guided, single-answer, pairwise) and documents biases (position, verbosity, self-enhancement) that our rubric and calibration need to control.

## Additional Methodological References

- **García (2026), *Context Engineering*** *(Manning, Ch. 8)*: Operationalizes trajectory-based agent evals and multi-grader pipelines (code tests, LLM judges via DeepEval/Promptfoo, and human review).
- **Bowyer, Aitchison & Ivanova (ICML 2025), *Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints***: Methodological check for small-$N$ evals, motivating Bayesian/bootstrap CIs over naive CLT intervals.
- **Boyeau et al. (2024), *AutoEval Done Right* / Angelopoulos et al. (2023), *Prediction-Powered Inference* & *PPI++* / Lee et al. (2025), *How to Correctly Report LLM-as-a-Judge Evaluations***: Prediction-Powered Inference (PPI/PPI++) for unbiased confidence intervals combining a small human-labeled calibration set with larger-scale LLM-judge verdicts.
- **Ariño de la Rubia & Pafka (Sep 2026, arXiv:2609.33812), *Identical Runs, Different Results***: Shows across 584 repeated runs on an ML coding task that within-pairing variance can exceed between-pairing differences, token costs vary >20x, and `<5%` rule-breaking runs scored highest.
- **Cameron, Gelbach & Miller (2008) / Gwet (2008)**: Finite-cluster CR1 variance estimators ($G/(G-1)$ + $t_{G-1}$) and prevalence-paradox-robust AC1 inter-rater reliability.
