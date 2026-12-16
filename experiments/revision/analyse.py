"""Instance/dataset-level statistics and run-level validation for the revision."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, f, rankdata

from .benchmark import CORE, DATASETS, VARIANTS, CONVENTIONAL, K_RUNS, encode

SEED = 67001


def omnibus(wide, permutations=50000):
    matrix = wide.dropna().to_numpy()
    n, k = matrix.shape
    ranks = rankdata(matrix, axis=1)
    center = (k + 1) / 2
    tie = 1. - sum(np.sum(count**3 - count) for count in [
        np.unique(row, return_counts=True)[1] for row in matrix]) / (n * (k**3 - k))
    observed = float(((ranks.sum(axis=0) - n*center)**2).sum())
    stat = 12 * observed / (n*k*(k+1)*tie)
    max_stat = n * (k-1)
    ff = (n-1)*stat / (max_stat-stat) if stat < max_stat else float("inf")
    rng = np.random.default_rng(SEED)
    ge = 0
    for start in range(0, permutations, 1000):
        count = min(1000, permutations-start)
        order = rng.random((count,n,k)).argsort(axis=2)
        shuffled = np.take_along_axis(ranks[None,:,:], order, axis=2)
        permuted = ((shuffled.sum(axis=1)-n*center)**2).sum(axis=1)
        ge += int(np.sum(permuted >= observed - 1e-9))
    result = dict(blocks=n, algorithms=k, friedman=stat, df=k-1,
                  p_chi2=float(chi2.sf(stat, k-1)), iman_davenport=ff,
                  iman_df1=k-1, iman_df2=(k-1)*(n-1),
                  p_iman=float(f.sf(ff,k-1,(k-1)*(n-1))),
                  permutation_n=permutations, permutation_exceedances=ge,
                  p_permutation=(ge+1)/(permutations+1))
    return pd.DataFrame(ranks, index=wide.dropna().index, columns=wide.columns), result


def signed_rank(difference):
    nonzero = difference[np.abs(difference) > 1e-12].round(12)
    if not len(nonzero):
        return 1., 0., 0
    doubled = np.round(2*rankdata(abs(nonzero))).astype(int)
    positive, total = int(doubled[nonzero > 0].sum()), int(doubled.sum())
    counts = np.zeros(total+1, dtype=np.int64)
    counts[0] = 1
    for r in doubled:
        counts[r:] += counts[:-r].copy()
    tails = abs(2 * np.arange(total+1) - total) >= abs(2*positive-total)
    return counts[tails].sum()/2**len(nonzero), (2*positive-total)/total, len(nonzero)


def pairwise(wide, metric, family, all_pairs=False):
    rows = []
    rng = np.random.default_rng(SEED)
    pairs = list(combinations(wide.columns, 2)) if all_pairs else [
        ("DCA", comparator) for comparator in wide.columns if comparator != "DCA"]
    for first, comparator in pairs:
        diff = (wide[first]-wide[comparator]).dropna().to_numpy()
        if not len(diff):
            continue
        p, effect, n = signed_rank(diff)
        sample = diff[rng.integers(0,len(diff),size=(20000,len(diff)))].mean(axis=1)
        lo, hi = np.quantile(sample, [.025, .975])
        rows.append(dict(method=first, comparator=comparator, metric=metric, family=family,
                         blocks=len(diff), nonzero=n, mean_difference=np.mean(diff), ci_low=lo,
                         ci_high=hi, rank_biserial=effect, p_raw=p))
    table = pd.DataFrame(rows).sort_values("p_raw")
    table["p_holm"] = np.minimum(1., (table.p_raw * np.arange(len(table),0,-1)).cummax())
    return table


def legacy(root):
    reported = pd.read_csv(root/"legacy_gaps.csv").set_index("Algorithm").T
    ranks, result = omnibus(reported)
    ranks.to_csv(root/"legacy_rank_matrix.csv")
    (root/"legacy_omnibus.json").write_text(json.dumps(result, indent=2))
    frames = []
    for domain in ("knapsack", "feature"):
        log = pd.read_csv(root/f"legacy_tuning_{domain}.csv")
        log["nominal_calls"] = log.Runs * log.Budget
        agg = log.groupby("Algorithm").agg(configurations=("Configuration","size"),
                                           nominal_calls=("nominal_calls","sum")).reset_index()
        agg["domain"] = domain
        frames.append(agg)
    pd.concat(frames).to_csv(root/"legacy_tuning_expenditure.csv", index=False)


def knapsack(root):
    raw = pd.read_csv(root/"knapsack_runs.csv")
    raw["within_2pct"] = raw.gap.le(2)
    raw["feasible_call_fraction"] = raw.feasible_calls/raw.evaluations
    raw["milliseconds_per_call"] = 1000*raw.wall_seconds/raw.evaluations
    assert len(raw) == 18*len(CORE+VARIANTS)*K_RUNS
    assert not raw.duplicated(["instance","algorithm","run"]).any()
    assert (raw.evaluations <= raw.budget).all()
    instances = {f'{row["family"]}-{row["dimension"]}-{row["instance_seed"]}': row
                 for row in json.loads((root/"instances.json").read_text())}
    for row in raw.itertuples():
        record = instances[row.instance]
        x = np.unpackbits(np.frombuffer(bytes.fromhex(row.mask),dtype=np.uint8))[:row.dimension]
        weight, profit = np.array(record["weights"]) @ x, np.array(record["profits"]) @ x
        assert weight == row.weight and max(0, weight-row.capacity) == row.output_excess
        if row.feasible:
            assert profit == row.profit == row.fitness and row.gap >= 0
        else:
            assert np.isnan(row.gap) and row.output_excess > 0
    variants = raw.groupby("algorithm").agg(
        gap=("gap","mean"), median_gap=("gap","median"), sr=("within_2pct","mean"),
        mean_profit=("profit","mean"), feasible=("feasible","mean"),
        proposal_feasibility=("feasible_call_fraction","mean"), mean_excess=("mean_excess","mean"),
        max_excess=("max_excess","max"), evaluations=("evaluations","mean"),
        time=("wall_seconds","mean"), per_call=("milliseconds_per_call","mean")).reindex(CORE+VARIANTS)
    variants.to_csv(root/"knapsack_summary.csv")
    raw.groupby(["family","algorithm"])[["gap","profit","feasible","feasible_call_fraction","mean_excess"]].mean().to_csv(
        root/"knapsack_by_family.csv")
    by_instance = raw.pivot_table(index="instance", columns="algorithm", values="gap", aggfunc="mean")
    by_instance.to_csv(root/"knapsack_instance_gaps.csv")
    assert (raw.loc[raw.algorithm.isin(CORE)].gap.notna()).all()
    ranks, result = omnibus(by_instance[CORE])
    ranks.to_csv(root/"knapsack_ranks.csv")
    (root/"knapsack_omnibus.json").write_text(json.dumps(result, indent=2))
    comparisons = pairwise(by_instance[CORE], "gap", "knapsack.core.all", True)
    planned = pairwise(by_instance[CORE+VARIANTS], "gap", "knapsack.DCA.planned")
    pd.concat([planned,comparisons]).to_csv(root/"knapsack_posthoc.csv", index=False)
    archive_pairs(raw, ["instance","run"], root/"knapsack_archive_pairs.csv")


def archive_pairs(raw, index, path):
    keep = ["terminal_population_score","fitness","evaluations","cache_hits","mask"]
    full = raw.loc[raw.algorithm.eq("DCA")].set_index(index)[keep]
    off = raw.loc[raw.algorithm.eq("No archive")].set_index(index)[keep]
    both = full.join(off, lsuffix="_archive", rsuffix="_disabled", validate="one_to_one")
    for col in ["terminal_population_score","evaluations","cache_hits"]:
        assert np.allclose(both[col+"_archive"], both[col+"_disabled"],rtol=0,atol=1e-12)
    assert np.allclose(both.fitness_disabled, both.terminal_population_score_disabled,rtol=0,atol=1e-12)
    assert (both.fitness_archive >= both.fitness_disabled-1e-12).all()
    both.to_csv(path)


def feature(root):
    raw = pd.read_csv(root/"feature_runs.csv")
    assert len(raw) == 4*10*len(CORE+VARIANTS+CONVENTIONAL)
    assert not raw.duplicated(["dataset","algorithm","repeat","fold"]).any()
    assert raw.outer_accuracy.between(0,1).all()
    assert (raw.evaluations <= raw.budget).all()
    assert (raw.refit_fits == (raw["count"]>0)).all()
    assert np.allclose(raw.reduction,1-raw["count"]/raw.dimension)
    raw["optimism"] = raw.inner_accuracy-raw.outer_accuracy
    metrics = ["outer_accuracy","inner_accuracy","optimism","count","reduction","fitness","evaluations",
               "cache_hits","model_fits","ranking_fits","refit_fits","wall_seconds","search_warnings","refit_warnings"]
    by_dataset = raw.groupby(["dataset","algorithm"],sort=False)[metrics].mean()
    by_dataset["pareto"] = False
    for name in DATASETS:
        values = by_dataset.loc[name,["outer_accuracy","reduction"]].to_numpy()
        dominant = (values[:,None,:] >= values[None,:,:]-1e-12).all(axis=2) & (
            values[:,None,:] > values[None,:,:]+1e-12).any(axis=2)
        by_dataset.loc[name,"pareto"] = ~dominant.any(axis=0)
    by_dataset.to_csv(root/"feature_by_dataset.csv")
    pooled = by_dataset[metrics].groupby("algorithm").mean().reindex(CORE+VARIANTS+CONVENTIONAL)
    values = pooled[["outer_accuracy","reduction"]].to_numpy()
    dominant = (values[:,None,:] >= values[None,:,:]-1e-12).all(axis=2) & (
        values[:,None,:] > values[None,:,:]+1e-12).any(axis=2)
    pooled["pareto"] = ~dominant.any(axis=0)
    pooled.to_csv(root/"feature_summary.csv")
    assess = []
    for metric in ("outer_accuracy","count","reduction","fitness"):
        wide = by_dataset[metric].unstack("algorithm")
        assess.append(pairwise(wide[CORE+VARIANTS+CONVENTIONAL],metric,"feature.DCA."+metric))
    pd.concat(assess).to_csv(root/"feature_posthoc.csv", index=False)
    archive_pairs(raw,["dataset","repeat","fold"],root/"feature_archive_pairs.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--part",choices=["all","legacy","knapsack","feature"],default="all")
    args = parser.parse_args()
    for name, function in [("legacy",legacy),("knapsack",knapsack),("feature",feature)]:
        if args.part in ("all",name):
            function(args.output)


if __name__ == "__main__":
    main()
