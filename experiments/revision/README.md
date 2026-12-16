# DCA revision experiments

Companion materials for BJML-2026-0136.R2. The corrected benchmark is independent of the earlier submitted run records. It uses baseline implementations from GitHub revision 937b440 of razahasan2000/DCA and the added revision drivers.

## Experiments completed

1. Reconstructed the earlier Friedman analysis from rounded supplementary gaps using one block per instance. This audit cannot recover unrounded original data or diagnose the original implementation without its source.
2. Replaced the old density penalty with feasibility-first knapsack scoring and reran the 10 core optimizers, the operator ablations, an informed restart baseline, and a reset-probability sweep. The tests cover 3 structural families × 3 sizes × 2 instance seeds, with 8 search seeds and at most 3,000 submitted masks per run.
3. Repeated nested feature selection on Breast Cancer, Wine, Digits, and independent synthetic data. The tests use two repetitions of five outer folds, three inner folds, separate synthetic development tuning, and at most 140 mask calls for the search methods. The conventional baselines are all features, mutual information, recursive feature elimination, and sequential forward selection.
4. Calculated per-instance and per-dataset estimates, feasibility and budget records, paired confidence intervals, exact signed-rank p-values, Holm corrections, matched-pairs rank-biserial effects, normalized feature reduction, and accuracy–reduction frontiers.

The results support conclusions for these suites and budgets. The original 12-instance and original ablation run records remain unavailable. The legacy aggregate tables are included only for audit. The archive theorem concerns unbounded, completed reset phases, with finite-budget experiments reported separately.

## Reproduce from the repository root

Use Python 3.12.16 and the pinned dependencies. From the repository root:

```sh
python3 -m pip install -r experiments/revision/requirements.txt
bash experiments/run_revision.sh check
bash experiments/run_revision.sh analyse revision-analysis
bash experiments/run_revision.sh all revision-rerun
```

`analyse` rebuilds the tables and statistics from the published run records.
`all` runs development tuning and both benchmark suites before rebuilding the
analysis. Pass a new output directory or omit it to use a fresh temporary
directory. Set `PYTHON` to the Python executable and `WORKERS` to the desired
number of worker processes. The commands preserve the published records.

Paired seeds, folds, and setting grids are in the source. Time measurements vary by host and process scheduling. Both domains were run with four worker processes and one numerical-library thread per process. The earlier pilot source and code descriptions are available at https://github.com/razahasan2000/DCA/tree/937b440.

## File guide

| File | Contents |
| --- | --- |
| results/revision/knapsack_runs.csv.gz | Per-run fitness, returned mask/weight/profit, exact optimum, gap, feasibility, excess, archive checkpoints and timing |
| results/revision/feature_runs.csv.gz | Per-fold inner and outer accuracy, feature count and mask, conditional fit and cache counts, tuning settings and timing |
| results/revision/instances.json | Development and test weights, profits, capacity, optimal profit and one exact mask per instance |
| results/revision/outer_splits.json.gz | Zero-based feature evaluation train/test indices for all dataset partitions |
| results/revision/dataset_metadata.json | Loaded dimensions and class counts |
| results/revision/*_tuning.csv | Realized development expenditure, candidate settings and selection flag |
| results/revision/*_environment.json | Runtime environment and worker configuration |
| results/revision/*_summary.csv | Corrected core, variant and baseline summaries |
| results/revision/knapsack_by_family.csv | Results disaggregated by profit family |
| results/revision/knapsack_instance_gaps.csv | Per-instance mean gaps used for ranking |
| results/revision/feature_by_dataset.csv | Per-dataset outer performance, fit count, reduction and Pareto status |
| results/revision/*_archive_pairs.csv | Matched runs/folds for archive-on versus archive-off, terminal score, both returned masks and call/cache counts |
| results/revision/*_posthoc.csv | Full paired results with two-sided p-values, multiplicity families and pointwise bootstrap intervals |
| results/revision/*_omnibus.json | Friedman chi-square and Iman–Davenport probabilities, degrees of freedom and blocked permutation cross-check |
| results/revision/*rank*.csv | Rank matrices used for the earlier audit and corrected analysis |
| results/revision/legacy_*.csv | Transcribed original supplement aggregates and derived nominal tuning totals |
| results/revision/validation_checks.json | Two-item penalty regression, class-label invariance and outer-holdout perturbation checks |
| docs/ALGORITHMS.md | Base implementation descriptions from the original repository; revision settings are in benchmark.py and the tuning logs |
| results/revision/SHA256SUMS.txt | SHA-256 hashes of the published records, relative to the repository root |

Masks use NumPy packbits in big-endian order, truncated to dimension when decoded. Capacity excess is zero for feasible submissions. Returned fitness and feasible profit agree whenever a knapsack result is feasible. In feature selection, model_fits, ranking_fits and refit_fits count disjoint categories. For mutual information and RFE a scored specification is a subset size, with one training-fold ranking per fold. Cached repeated masks still consume the candidate-call budget. Numerical warning counts are logged.

The development data and public test loaders are generated or read by benchmark.py. The three public datasets are bundled with the pinned scikit-learn release. The synthetic evaluation and development datasets use distinct generation seeds and dimensions.
