# Instance-level statistical recalculations (December 2026)

Script: [`recalc_stats.py`](recalc_stats.py).
Data: the manuscript's published tables — Table S2 (per-instance knapsack
mean gaps), Table VI (ablation), Table S3 (per-dataset feature counts),
Tables S5a/S5b (tuning logs).

## Why the recalculation

The published Friedman p-value of 1.381e-281 is incompatible with a
12-instance chi-square analysis. With 12 blocks and 10 algorithms the
largest attainable Friedman statistic is 108, corresponding to a lower
bound of 3.75e-19 on the chi-square approximation. The underlying
run-level records and original statistical code are needed to establish
how the earlier value was calculated. The audit uses the rounded means in
Table S2, which contain no rank ties.

## Friedman test (instance level, n = 12, k = 10)

| Statistic | Value |
|---|---|
| chi2_F(9) | 99.73 |
| p (chi-square approximation) | 1.79e-17 |
| Iman-Davenport F(9, 99) | 132.60 |
| p (Iman-Davenport) | 3.8e-51 |
| Nemenyi q(0.05, k = 10) | 3.1637 |
| Nemenyi CD(0.05) | 3.910 mean ranks |

Each block represents one instance. The reported p-values use asymptotic reference distributions.

## Instance-level rank matrix

1 = best (lowest mean gap). Full CSV: [`rank_matrix.csv`](rank_matrix.csv).

| algorithm | KP50-11 | KP50-22 | KP50-33 | KP100-11 | KP100-22 | KP100-33 | KP200-11 | KP200-22 | KP200-33 | KP400-11 | KP400-22 | KP400-33 | mean rank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DCA | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1.000 |
| Standard DE | 2 | 2 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2.750 |
| Standard GA | 4 | 4 | 4 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2.500 |
| GWO | 8 | 9 | 9 | 9 | 7 | 8 | 8 | 9 | 7 | 8 | 8 | 8 | 8.167 |
| Binary PSO | 3 | 3 | 3 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 3.750 |
| ABC | 9 | 8 | 7 | 8 | 9 | 10 | 10 | 7 | 10 | 5 | 5 | 5 | 7.750 |
| HHO | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 6 | 7 | 7 | 7 | 6.250 |
| WOA | 10 | 10 | 10 | 10 | 10 | 9 | 9 | 10 | 9 | 10 | 10 | 10 | 9.750 |
| Hybrid GA-DCA | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 5 | 6 | 6 | 6 | 5.250 |
| MFO | 7 | 7 | 8 | 7 | 8 | 7 | 7 | 8 | 8 | 9 | 9 | 9 | 7.833 |

The matrix reproduces the mean ranks published in Table III exactly
(DCA 1.000, Standard GA 2.500, Standard DE 2.750, ...) — the DCA is ranked
#1 on every one of the twelve instances.

## Table III consistency check (mean gap over the 12 instances, %)

| algorithm | mean gap |
|---|---|
| DCA | 4.383 |
| Standard DE | 8.519 |
| Standard GA | 6.496 |
| GWO | 22.022 |
| Binary PSO | 11.119 |
| ABC | 20.491 |
| HHO | 19.809 |
| WOA | 23.463 |
| Hybrid GA-DCA | 15.950 |
| MFO | 21.662 |

## Conditional interpretation of Table VI (knapsack ablation)

A possible explanation is that the fitness column averages penalized
fitness while the gap column uses unpenalized profit. For penalty
coefficient 34, the hypothesis implies profit = fitness + 34 × excess.
The table below shows the implied optimum if fitness and profit are
treated as equal. The original returned masks and scoring code are
needed to verify which quantities were used.

| Variant | Mean gap (%) | Mean fitness | Implied f* |
|---|---|---|---|
| DCA - trading only | 4.0286 | 2240.9333 | 2335.00 |
| DCA - no pruning | 4.0314 | 2240.8667 | 2335.00 |
| DCA - no elitism | 4.2455 | 2235.8667 | 2335.00 |
| DCA (full) | 4.2455 | 2235.8667 | 2335.00 |
| DCA-R (reset 0.01) | 4.3512 | 2233.4000 | 2335.00 |
| DCA - no decoration | 9.2848 | 2118.2000 | 2335.00 |
| DCA - no trading | 18.1099 | 1909.8667 | 2332.23 |
| DCA - greedy only | 18.2555 | -571.0000 | -698.52 |
| Random search | 20.1056 | 1858.7333 | 2326.49 |
| DCA - pruning only | 25.0678 | 1747.4000 | 2331.97 |

Six rows are consistent with a common optimum of 2335 under the
equal-score assumption. At that optimum, a greedy-only gap of 18.2555%
implies mean profit of 1908.73. Together with mean penalized fitness of
−571.00, this implies mean capacity excess of 72.93 weight units, or
approximately 1094 units across 15 runs. These are reconstructed values
conditional on the objective interpretation. An overweight return cannot
establish feasible solution quality.

## Normalised feature-reduction ratios (from Table S3)

Reduction = 1 - (mean selected features / total features) per dataset
(breast/30, wine/13, digits/64, synthetic/120). Full CSV:
[`feature_reduction_ratios.csv`](feature_reduction_ratios.csv).

| algorithm | breast % | wine % | digits % | synthetic % | mean reduction |
|---|---|---|---|---|---|
| DCA | 69.0 | 42.3 | 46.9 | 55.9 | 53.5% |
| Standard DE | 74.3 | 52.3 | 58.6 | 67.5 | 63.2% |
| Standard GA | 76.3 | 50.8 | 58.1 | 66.8 | 63.0% |
| GWO | 79.7 | 39.2 | 54.5 | 83.1 | 64.1% |
| Binary PSO | 77.0 | 52.3 | 60.5 | 68.1 | 64.5% |
| ABC | 67.7 | 45.4 | 51.2 | 59.8 | 56.0% |
| HHO | 81.7 | 43.1 | 59.4 | 85.6 | 67.4% |
| WOA | 81.3 | 31.5 | 52.7 | 82.3 | 62.0% |
| Hybrid GA-DCA | 60.3 | 35.4 | 45.9 | 56.8 | 49.6% |
| MFO | 82.7 | 44.6 | 55.9 | 83.5 | 66.7% |

## Nominal tuning expenditure (from Tables S5a/S5b)

Knapsack tuning: 5 runs x 5,000 evaluations per configuration; feature
selection: 3 runs x 800 evaluations per configuration. Full CSV:
[`tuning_expenditure.csv`](tuning_expenditure.csv).

| algorithm | configs | knapsack FE | feature-selection FE |
|---|---|---|---|
| DCA | 10 | 250,000 | 24,000 |
| Standard GA | 10 | 250,000 | 24,000 |
| Standard DE | 10 | 250,000 | 24,000 |
| Binary PSO | 10 | 250,000 | 24,000 |
| Hybrid GA-DCA | 10 | 250,000 | 24,000 |
| ABC | 5 | 125,000 | 12,000 |
| WOA | 3 | 75,000 | 7,200 |
| MFO | 3 | 75,000 | 7,200 |
| GWO | 1 | 25,000 | 2,400 |
| HHO | 1 | 25,000 | 2,400 |
| **TOTAL** |  | **1,575,000** | **151,200** |

The listed protocol specifies the same run and evaluation caps per configuration.
The number of distinct configurations varies from 1 to 10. Nominal expenditure ranges
from 25,000 FE (GWO, HHO: one configuration) to 250,000 FE
(ten-configuration algorithms) on the knapsack, and from 2,400 to 24,000 FE
on feature selection. Actual evaluation counts require the original tuning logs.

## Reproducibility

`python recalc_stats.py` (numpy + scipy only) recomputes these table-derived statistics from the values embedded in the script. Committed output produced with numpy 2.1.3 / scipy 1.14.1.
