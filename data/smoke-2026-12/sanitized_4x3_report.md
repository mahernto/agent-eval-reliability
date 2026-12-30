# Statistical Reliability & MDE-vs-Cost Summary

- **Total rollouts:** `12` | **Models:** `opencode/nemotron-3.5-lightning-free`

## Model: `opencode/nemotron-3.5-lightning-free`
- **Rollouts:** `12` | **Tasks:** `4` | **Repos (G):** `3` | **Unstable:** `0` | **Non-compliant:** `0` | **Mean unique patches/task:** `2.25`
- **Task-mean resolve rate (raw):** **75.0%** | **Compliant-only:** **75.0%**

| Method | SE | 95% Interval | Notes |
| :--- | ---: | :---: | :--- |
| Naive CLT Wald (`±1.96·SE`) | `0.2500` | `[0.260, 1.000]` | Baseline (under-covers at small N) |
| CR1 / Cluster Bootstrap | `0.1875` | *not estimable* | Only `G=3` clusters (`< 10`; only `10` unique resamples) |

| Instance ID | Repo | K | Resolve | Compliant | Uniq Patches | `σ²` | `pass@3` | `pass^3` (UMVUE) | Non-F2P No-Reg | Mean Tok | Tool Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cyclotruc__gitingest-115` | `cyclotruc/gitingest` | 3 | 0/3 (0%) | 0% | 2 | 0.000 | 0.00 | 0.00 | 100% (3; 0 oop) | 315,195 | 0 |
| `cyclotruc__gitingest-94` | `cyclotruc/gitingest` | 3 | 3/3 (100%) | 100% | 3 | 0.000 | 1.00 | 1.00 | 100% (3; 0 oop) | 147,061 | 0 |
| `pypa__twine-1225` | `pypa/twine` | 3 | 3/3 (100%) | 100% | 1 | 0.000 | 1.00 | 1.00 | 100% (3; 0 oop) | 162,228 | 6 |
| `scrapy-plugins__scrapy-splash-324` | `scrapy-plugins/scrapy-splash` | 3 | 3/3 (100%) | 100% | 3 | 0.000 | 1.00 | 1.00 | 100% (3; 0 oop) | 902,326 | 1 |

## Illustrative MDE-vs-Cost Projection (DEFF-Adjusted Miller Eq. 10, α=0.05, 80% Power)

> *Projection only (depends on pilot estimates of `var_x`, `sigma2`, `rho`, and `DEFF`).*  
- **Inputs:** `var_x=0.2500`, `sigma2=0.0000`, `DEFF=1.15`
- **Avg rollout:** `34,488` in + `341,264` cache (`90.8%`) + `5,950` out/reas | `141.8s`

| Design | Rollouts | MDE (`ρ=0.50`) | MDE (`ρ=0.70`) | MDE (`ρ=0.85`) | Budget USD | Mid USD | Frontier USD | Hours (1w) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| n=10, K=3 | 60 | ±47.5 pp | ±36.8 pp | ±26.0 pp | $2.07 | $17.23 | $17.71 | 2.4h |
| n=25, K=3 | 150 | ±30.0 pp | ±23.3 pp | ±16.5 pp | $5.18 | $43.08 | $44.26 | 5.9h |
| n=50, K=3 | 300 | ±21.2 pp | ±16.5 pp | ±11.6 pp | $10.36 | $86.16 | $88.53 | 11.8h |
| n=50, K=5 | 500 | ±21.2 pp | ±16.5 pp | ±11.6 pp | $17.27 | $143.61 | $147.55 | 19.7h |
| n=80, K=3 | 480 | ±16.8 pp | ±13.0 pp | ±9.2 pp | $16.58 | $137.86 | $141.65 | 18.9h |
| n=100, K=3 | 600 | ±15.0 pp | ±11.6 pp | ±8.2 pp | $20.73 | $172.33 | $177.06 | 23.6h |
| n=100, K=5 | 1000 | ±15.0 pp | ±11.6 pp | ±8.2 pp | $34.55 | $287.21 | $295.10 | 39.4h |
| Nested: 80×3 + 12×(+4) | 576 | ±16.8 pp | ±13.0 pp | ±9.2 pp | $19.90 | $165.43 | $169.98 | 22.7h |
