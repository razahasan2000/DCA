"""Corrected, seeded DCA revision benchmarks. Run from the repository root."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import os
from pathlib import Path
import platform
import time
import warnings

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.datasets import load_breast_cancer, load_digits, load_wine, make_classification
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from dcalib.algorithms import ALGORITHM_ORDER, build_algorithms
from dcalib.problems.knapsack import generate_instance

CORE = ALGORITHM_ORDER
VARIANTS = ["No greedy", "No pruning", "No trading", "No archive", "Greedy only",
            "Pruning only", "Trading only", "Random search", "Guided restart",
            "DCA-R 0.01", "DCA-R 0.05", "DCA-R 0.20"]
CONVENTIONAL = ["All features", "Mutual information", "RFE", "Sequential forward"]
FAMILIES = ["strongly_correlated", "uncorrelated", "weakly_correlated_3w"]
DATASETS = ["Breast Cancer", "Wine", "Digits", "Synthetic"]
FEATURE_FEE = 0.002
K_BUDGET, K_POP = 3000, 20
F_BUDGET, F_POP = 140, 12
K_RUNS = 8
OUTPUT = {}
CONFIG = {
    "DCA": [{"k_survey": 4, "p_prune": .10, "p_trade": .20},
            {"k_survey": 6, "p_prune": .20, "p_trade": .50}],
    "Standard DE": [{"f": .5, "cr": .7, "bounds": [-5, 5]}, {"f": .8, "cr": .5, "bounds": [-5, 5]}],
    "Standard GA": [{"p_crossover": .8, "p_mutation": .03, "tournament_size": 3},
                    {"p_crossover": .8, "p_mutation": .08, "tournament_size": 2}],
    "Binary PSO": [{"w": .5, "c1": 1.5, "c2": 1.5, "v_max": 6.},
                   {"w": .7, "c1": 1.5, "c2": 2., "v_max": 6.}],
    "ABC": [{"limit": 10}, {"limit": 20}],
    "GWO": [{}], "HHO": [{}],
    "WOA": [{"b": .5}, {"b": 1.}],
    "MFO": [{"b": .5}, {"b": 1.}],
    "Hybrid GA-DCA": [{"p_crossover": .8, "tournament_size": 3, "local_search_steps": 2, "k_survey": 4},
                      {"p_crossover": .8, "tournament_size": 3, "local_search_steps": 5, "k_survey": 4}],
}


def exact_solution(weights, profits, capacity):
    dp = np.zeros((len(weights) + 1, capacity + 1), dtype=int)
    for i, (w, v) in enumerate(zip(weights, profits), 1):
        dp[i] = dp[i - 1]
        dp[i, w:] = np.maximum(dp[i, w:], dp[i - 1, :-w] + v)
    x = np.zeros(len(weights), dtype=int)
    remaining = capacity
    for i in range(len(weights), 0, -1):
        if dp[i, remaining] > dp[i - 1, remaining]:
            x[i - 1] = 1
            remaining -= weights[i - 1]
    assert profits @ x == dp[-1, -1] and weights @ x <= capacity
    return dp[-1, -1], x


def encode(mask):
    return np.packbits(mask.astype(np.uint8)).tobytes().hex()


def data(name):
    if name == "Synthetic":
        return make_classification(n_samples=800, n_features=120, n_informative=20,
                                   n_redundant=10, n_clusters_per_class=2, weights=[.5, .5],
                                   flip_y=.03, class_sep=1., random_state=1142)
    if name == "Development":
        return make_classification(n_samples=300, n_features=40, n_informative=10,
                                   n_redundant=5, n_clusters_per_class=2, weights=[.5, .5],
                                   flip_y=.03, class_sep=1., random_state=8849)
    loaders = {"Breast Cancer": load_breast_cancer, "Wine": load_wine, "Digits": load_digits}
    return loaders[name](return_X_y=True)


def model():
    return LogisticRegression(C=1., solver="lbfgs", max_iter=500, tol=1e-4, fit_intercept=True)


def relevance(X, y):
    center = X - X.mean(axis=0)
    total = np.square(center).sum(axis=0)
    between = sum(len(group) * np.square(group.mean(axis=0)) for group in
                  (center[y == label] for label in np.unique(y)))
    return np.divide(between, total, out=np.zeros_like(total), where=total > 0)


class BudgetStop(Exception):
    pass


class Evaluator:
    """One submitted mask consumes one call, including the empty mask and cache hits."""
    def __init__(self, quality, budget, archive=True):
        self.item_quality = quality
        self.dim = len(quality)
        self.budget = budget
        self.archive_on = archive
        self.best = None
        self.best_score = -np.inf
        self.n_evaluations = self.cache_hits = self.fits = self.rank_fits = 0
        self.n_feasible = self.excess_sum = self.max_excess = self.warnings = 0
        self.cache = {}
        self.checkpoints = {}
        self.generations = None

    def quality(self, index):
        return self.item_quality[index]

    def evaluate(self, x):
        if self.n_evaluations == self.budget:
            raise BudgetStop
        self.n_evaluations += 1
        key = encode(x)
        if key in self.cache:
            score, excess = self.cache[key]
            self.cache_hits += 1
        else:
            score, excess = self.score(x)
            self.cache[key] = score, excess
        if excess is not None:
            self.n_feasible += int(excess == 0)
            self.excess_sum += excess
            self.max_excess = max(self.max_excess, excess)
        if self.archive_on and score > self.best_score:
            self.best_score, self.best = score, x.copy()
        if self.archive_on and self.n_evaluations in (1, 25, 50, 100, 140, 250, 500, 1000, 2000, self.budget):
            self.checkpoints[self.n_evaluations] = self.best_score
        return score

    def fit(self, X, y, ranking=False):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            estimator = model().fit(X, y)
        self.warnings += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        if ranking:
            self.rank_fits += 1
        else:
            self.fits += 1
        return estimator


class Knapsack(Evaluator):
    def __init__(self, family, dim, seed, budget, archive):
        self.weights, self.profits, self.capacity = generate_instance(seed, dim, family)
        super().__init__(self.profits / self.weights, budget, archive)

    def score(self, x):
        excess = max(0, int(self.weights @ x) - self.capacity)
        return (float(-excess) if excess else float(self.profits @ x)), excess


class Features(Evaluator):
    def __init__(self, X, y, fold_seed, budget, archive):
        super().__init__(relevance(X, y), budget, archive)
        self.X, self.y = X, y
        self.splits = list(StratifiedKFold(3, shuffle=True, random_state=fold_seed).split(X, y))
        self.folds = []
        for train, valid in self.splits:
            scaler = StandardScaler().fit(X[train])
            self.folds.append((scaler.transform(X[train]), y[train], scaler.transform(X[valid]), y[valid]))

    @staticmethod
    def majority(y):
        labels, counts = np.unique(y, return_counts=True)
        return labels[np.argmax(counts)]

    def accuracy(self, x, yt, v, yv, mask):
        if not mask.any():
            return float(np.mean(yv == self.majority(yt)))
        self.last_classifier = self.fit(x[:, mask], yt)
        return self.last_classifier.score(v[:, mask], yv)

    def score(self, x):
        mask = x.astype(bool)
        score = np.mean([self.accuracy(*fold, mask) for fold in self.folds])
        return float(score - FEATURE_FEE * mask.sum()), None


def dca(problem, rng, size, config, label):
    """DCA and variants. Only applied moves modify the population."""
    options = dict(config)
    if label in ("No greedy", "Pruning only", "Trading only"):
        options["k_survey"] = 0
    if label in ("No pruning", "Greedy only", "Trading only"):
        options["p_prune"] = 0.
    if label in ("No trading", "Greedy only", "Pruning only"):
        options["p_trade"] = 0.
    reset = float(label.split()[-1]) if label.startswith("DCA-R ") else 0.
    pop = (rng.random((size, problem.dim)) < .5).astype(int)
    scores = np.array([problem.evaluate(mask) for mask in pop])
    epochs = 0
    idle = 0
    try:
        while problem.n_evaluations < problem.budget:
            before = problem.n_evaluations
            for i in range(size):
                available = np.flatnonzero(pop[i] == 0)
                k = min(options["k_survey"], len(available))
                for j in rng.choice(available, k, replace=False):
                    proposal = pop[i].copy()
                    proposal[j] = 1
                    score = problem.evaluate(proposal)
                    if score > scores[i]:
                        pop[i], scores[i] = proposal, score
                if rng.random() < options["p_prune"]:
                    chosen = np.flatnonzero(pop[i])
                    if chosen.size:
                        proposal = pop[i].copy()
                        proposal[rng.choice(chosen)] = 0
                        score = problem.evaluate(proposal)
                        pop[i], scores[i] = proposal, score
            for _ in range(size):
                if rng.random() >= options["p_trade"]:
                    continue
                i, j = rng.choice(size, 2, replace=False)
                if scores[i] < scores[j] or (scores[i] == scores[j] and j < i):
                    i, j = j, i
                give = np.flatnonzero(pop[i])
                get = np.flatnonzero((pop[j] == 1) & (pop[i] == 0))
                if give.size and get.size:
                    proposal = pop[i].copy()
                    proposal[give[np.argmin(problem.item_quality[give])]] = 0
                    proposal[get[np.argmax(problem.item_quality[get])]] = 1
                    score = problem.evaluate(proposal)
                    if score > scores[i]:
                        pop[i], scores[i] = proposal, score
            if reset:
                for i in range(size):
                    if rng.random() < reset:
                        proposal = rng.integers(0, 2, size=problem.dim)
                        score = problem.evaluate(proposal)
                        pop[i], scores[i] = proposal, score
            epochs += 1
            # If repeated passes have no eligible move, stop rather than invent calls.
            idle = idle + 1 if problem.n_evaluations == before else 0
            if idle == 100 or (idle and label == "Greedy only"):
                break
    except BudgetStop:
        pass
    problem.generations = epochs
    current = int(np.argmax(scores))
    problem.terminal_score = float(scores[current])
    return pop[current].copy(), float(scores[current])


def guided_restart(problem, rng):
    """Single-solution local search supplied the same item quality as DCA."""
    order = np.argsort(-problem.item_quality, kind="stable")
    while True:
        mask = rng.integers(0, 2, size=problem.dim)
        score = problem.evaluate(mask)
        for step in range(4 * problem.dim):
            proposed = mask.copy()
            get = order[mask[order] == 0]
            give = order[mask[order] == 1][::-1]
            operator = step % 3
            if operator != 1 and len(get):
                proposed[rng.choice(get[:4])] = 1
            if operator != 0 and len(give):
                proposed[rng.choice(give[:4])] = 0
            value = problem.evaluate(proposed)
            if value > score:
                mask, score = proposed, value


def rfe_order(problem, X, y):
    columns = np.arange(X.shape[1])
    removed = []
    while len(columns) > 1:
        weights = problem.fit(X[:, columns], y, ranking=True).coef_
        j = int(np.argmin(np.square(weights).sum(axis=0)))
        removed.append(columns[j])
        columns = np.delete(columns, j)
    return np.r_[columns, removed[::-1]]


def conventional(problem, name, seed):
    dim = problem.dim
    if name == "All features":
        mask = np.ones(dim, dtype=int)
        return mask, problem.evaluate(mask)
    if name == "Sequential forward":
        mask = np.zeros(dim, dtype=int)
        problem.evaluate(mask)
        while not mask.all():
            candidates = []
            for j in range(dim):
                if mask[j] == 0:
                    candidate = mask.copy()
                    candidate[j] = 1
                    candidates.append((problem.evaluate(candidate), -j, candidate))
            _, _, mask = max(candidates, key=lambda row: row[:2])
        return problem.best, problem.best_score
    # These calls evaluate a selection pipeline at one candidate subset size.
    def order(x, y):
        if name == "RFE":
            return rfe_order(problem, x, y)
        return np.argsort(-mutual_info_classif(x, y, random_state=seed), kind="stable")
    fold_orders = [order(x, y) for x, y, _, _ in problem.folds]
    sizes = sorted({1, dim, *[max(1, round(p * dim)) for p in (.1, .2, .35, .5, .75)]})
    scores = {}
    for size in sizes:
        fold_scores = []
        problem.n_evaluations += 1
        for (x, y, v, yv), columns in zip(problem.folds, fold_orders):
            mask = np.isin(np.arange(dim), columns[:size])
            fold_scores.append(problem.accuracy(x, y, v, yv, mask))
        scores[size] = float(np.mean(fold_scores) - FEATURE_FEE * size)
    size = max(sizes, key=scores.get)
    full = StandardScaler().fit_transform(problem.X)
    return np.isin(np.arange(dim), order(full, problem.y)[:size]).astype(int), scores[size]


def search(problem, label, config, seed, size):
    rng = np.random.default_rng(seed)
    try:
        if label in CONVENTIONAL:
            return conventional(problem, label, seed)
        if label == "Random search":
            while True:
                problem.evaluate(rng.integers(0, 2, size=problem.dim))
        if label == "Guided restart":
            guided_restart(problem, rng)
        if label == "DCA" or label in VARIANTS:
            terminal, score = dca(problem, rng, size, config, label)
            if not problem.archive_on:
                assert problem.best is None and problem.best_score == -np.inf
                return terminal, score
        else:
            algo = build_algorithms()[label]
            for key, value in config.items():
                setattr(algo, key, value)
            algo.optimize(problem, rng, size, max(1, int(np.ceil(problem.budget / size))))
    except BudgetStop:
        pass
    assert problem.best is not None
    return problem.best, problem.best_score


def task(args):
    kind, target, algo, config, run, seed, budget, pop_size = args
    start = time.perf_counter()
    if kind == "knapsack":
        family, dimension, instance_seed, optimum = target
        problem = Knapsack(family, dimension, instance_seed, budget, algo != "No archive")
        problem.evaluate(np.zeros(problem.dim, dtype=int))
    else:
        dataset, repeat, fold, train, test = target
        X, y = OUTPUT[dataset]
        inner_seed = 27000 + 100 * repeat + fold
        problem = Features(X[train], y[train], inner_seed, budget, algo != "No archive")
    mask, fitness = search(problem, algo, config, seed, pop_size)
    record = dict(algorithm=algo, run=run, seed=seed, dimension=problem.dim, budget=budget,
                  evaluations=problem.n_evaluations, cache_hits=problem.cache_hits,
                  model_fits=problem.fits, ranking_fits=problem.rank_fits,
                  search_warnings=problem.warnings, fitness=fitness, mask=encode(mask),
                  terminal_population_score=getattr(problem, "terminal_score", None),
                  full_generations=problem.generations,
                  config=json.dumps(config, sort_keys=True), wall_seconds=time.perf_counter() - start)
    if kind == "knapsack":
        weight, profit = int(problem.weights @ mask), int(problem.profits @ mask)
        feasible = weight <= problem.capacity
        assert (feasible and fitness == profit and profit <= optimum) or (
            not feasible and fitness == -(weight - problem.capacity))
        record.update(instance=f"{family}-{dimension}-{instance_seed}", family=family,
                      instance_seed=instance_seed, optimum=optimum, capacity=problem.capacity,
                      feasible=feasible, profit=profit if feasible else None, weight=weight,
                      output_excess=max(0, weight-problem.capacity),
                      gap=100 * (optimum-profit) / optimum if feasible else None,
                      feasible_calls=problem.n_feasible, mean_excess=problem.excess_sum/problem.n_evaluations,
                      max_excess=problem.max_excess, checkpoints=json.dumps(problem.checkpoints))
    else:
        count = int(mask.sum())
        record.update(dataset=dataset, repeat=repeat, fold=fold, inner_seed=inner_seed, count=count,
                      reduction=1. - count/problem.dim, inner_accuracy=fitness + FEATURE_FEE*count,
                      refit_fits=0, refit_warnings=0, outer_accuracy=None)
        if len(test):
            scaler = StandardScaler().fit(X[train])
            before, warns = problem.fits, problem.warnings
            record["outer_accuracy"] = problem.accuracy(scaler.transform(X[train]), y[train],
                                                       scaler.transform(X[test]), y[test], mask.astype(bool))
            record["refit_fits"] = problem.fits - before
            record["refit_warnings"] = problem.warnings - warns
    assert 0 < record["evaluations"] <= budget
    if kind == "feature":
        if algo not in ("Mutual information", "RFE"):
            assert record["model_fits"] <= 3 * (record["evaluations"] - record["cache_hits"])
        else:
            assert record["model_fits"] == 3 * record["evaluations"]
    return record


def initialize():
    global OUTPUT, LIMIT
    LIMIT = threadpool_limits(limits=1)
    OUTPUT = {name: data(name) for name in [*DATASETS, "Development"]}


def instance(family, dim, seed):
    w, p, capacity = generate_instance(seed, dim, family)
    optimum, mask = exact_solution(w, p, capacity)
    excess = max(0, int(w @ mask) - capacity)
    return (family, dim, seed, int(optimum)), dict(
        family=family, dimension=dim, instance_seed=seed, weights=w.tolist(), profits=p.tolist(),
        capacity=capacity, optimum=int(optimum), optimal_mask=encode(mask), optimal_weight=int(w @ mask),
        optimal_excess=excess)


def tuning(pool, kind, dest):
    args = []
    if kind == "knapsack":
        targets = [instance(family, 75, 997)[0] for family in FAMILIES]
        budget, pop_size = 1200, K_POP
    else:
        targets = [("Development", 0, 0, np.arange(300), np.array([], dtype=int))]
        budget, pop_size = 90, F_POP
    for target, name, run in product(targets, CORE, range(2)):
        for i, config in enumerate(CONFIG[name]):
            args.append((kind, target, name, config, run, 30000+run, budget, pop_size))
    frame = pd.DataFrame(pool.map(task, args, chunksize=1))
    scores = frame.groupby(["algorithm", "config"]).fitness.mean()
    choice = {name: json.loads(scores.loc[name].idxmax()) for name in CORE}
    frame["selected"] = [json.loads(c) == choice[a] for a, c in zip(frame.algorithm, frame.config)]
    frame.to_csv(dest / f"{kind}_tuning.csv", index=False)
    return choice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["knapsack", "feature"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    initialize()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=initialize) as pool:
        choice = tuning(pool, a.kind, a.output)
        print(a.kind, "tuning complete", flush=True)
        args = []
        if a.kind == "knapsack":
            instances = [instance(family, dim, seed) for family, dim, seed in
                         product(FAMILIES, [50, 100, 200], [11, 22])]
            records = [row for _, row in instances]
            development_records = [instance(family, 75, 997)[1] for family in FAMILIES]
            (a.output / "instances.json").write_text(json.dumps(records + development_records, indent=2))
            for (target, _), name, run in product(instances, CORE + VARIANTS, range(K_RUNS)):
                args.append((a.kind, target, name, choice.get(name, choice["DCA"]), run,
                             41000+run, K_BUDGET, K_POP))
        else:
            metadata, splits = {}, {}
            for dataset in [*DATASETS, "Development"]:
                X, y = OUTPUT[dataset]
                metadata[dataset] = dict(shape=list(X.shape), class_counts=np.bincount(y).tolist())
                if dataset == "Development":
                    continue
                for repeat in range(2):
                    skf = StratifiedKFold(5, shuffle=True, random_state=51000 + repeat)
                    for fold, (train, test) in enumerate(skf.split(X, y)):
                        splits[f"{dataset}-{repeat}-{fold}"] = dict(train=train.tolist(), test=test.tolist())
                        for name in CORE + VARIANTS + CONVENTIONAL:
                            args.append((a.kind, (dataset, repeat, fold, train, test), name,
                                         choice.get(name, choice["DCA"]) if name not in CONVENTIONAL else {},
                                         repeat*5+fold, 42000+repeat*5+fold, F_BUDGET, F_POP))
            (a.output / "dataset_metadata.json").write_text(json.dumps(metadata, indent=2))
            (a.output / "outer_splits.json").write_text(json.dumps(splits, indent=2))
        out = []
        for row in pool.map(task, args, chunksize=1):
            out.append(row)
            if len(out) % 100 == 0:
                print(a.kind, len(out), "/", len(args), flush=True)
        pd.DataFrame(out).to_csv(a.output / f"{a.kind}_runs.csv", index=False)
    meta = dict(python=platform.python_version(), system=platform.platform(), numpy=np.__version__,
                scipy=scipy.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
                workers=a.workers, logical_cpus=os.cpu_count())
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            meta["cpu"] = line.split(":", 1)[1].strip()
            break
    (a.output / f"{a.kind}_environment.json").write_text(json.dumps(meta, indent=2))
    print(a.kind, "complete", len(out), flush=True)


if __name__ == "__main__":
    main()
